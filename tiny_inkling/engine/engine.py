from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from tiny_inkling.engine.decode import DecodeRunner
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.engine.kv_manager import KVManager, RequestState, _lcp_len
from tiny_inkling.engine.planner import plan, plan_cut
from tiny_inkling.engine.prefill import ChunkState, PrefillRunner
from tiny_inkling.model.inkling2 import Inkling2ForCausalLM

class RequestStatus(Enum):
  WAITING = "waiting"
  LOADING = "loading"
  PREFILLING = "prefilling"
  JOINING = "joining"
  DECODING = "decoding"
  FINISHED = "finished"
  CANCELLED = "cancelled"

@dataclass
class _StagingJob:
  req: RequestState
  chunks: list[tuple[int, int, int, bool]] = field(default_factory=list)
  chunk_idx: int = 0
  slice_idx: int = 0
  chunk_state: ChunkState | None = None
  cut: int | None = None
  first_token: int | None = None

class Engine:
  def __init__(
    self,
    model: Inkling2ForCausalLM,
    arena: KVArena,
    mgr: KVManager | None = None,
    *,
    slices_per_step: int = 1,
    chunk_sizes: tuple[int, ...] = (128, 512),
    decode_buckets: tuple[int, ...] | None = None,
    min_cut_savings: int = 256,
    skip_last_layer: bool = True,
    stop_on_eos: bool = True,
  ) -> None:
    self.model = model
    self.arena = arena
    self.mgr = mgr if mgr is not None else KVManager(arena)
    self.slices_per_step = slices_per_step
    self.min_cut_savings = min_cut_savings
    self.stop_on_eos = stop_on_eos
    self.runner = PrefillRunner(model, arena, chunk_sizes=chunk_sizes, skip_last_layer=skip_last_layer)
    self.decoder = DecodeRunner(model, arena, batch_buckets=decode_buckets)
    self._status: dict[int, RequestStatus] = {}
    self._job: _StagingJob | None = None
    self._pending_tokens: dict[int, int] = {}

  def status(self, req_id: int) -> RequestStatus:
    return self._status[req_id]

  def submit(self, prompt_ids: Sequence[int], *, max_new_tokens: int = 64) -> int:
    rid = self.mgr.submit(prompt_ids, max_new_tokens=max_new_tokens)
    self._status[rid] = RequestStatus.WAITING
    return rid

  def pop(self, req_id: int) -> list[int]:
    if self._status[req_id] not in (RequestStatus.FINISHED, RequestStatus.CANCELLED): raise ValueError(f"req {req_id} is still {self._status[req_id].value}")
    del self._status[req_id]
    return self.mgr.requests.pop(req_id).generated_ids

  def _start_prefill_job(self, job: _StagingJob) -> None:
    req = job.req
    job.chunks = list(plan(req.pos, len(req.all_tokens), job.cut, self.runner.chunk_sizes))
    job.chunk_idx = 0
    job.slice_idx = 0
    job.chunk_state = None
    self._status[req.req_id] = RequestStatus.PREFILLING

  def _save_snap(self, req: RequestState, pos: int) -> None:
    blks = list(req.blocks[: math.ceil(pos / self.arena.block_size)])
    snap = self.arena.pack_snapshot(pos, self.arena.staging_cursor, blks, staging=True)
    self.mgr.register_snapshot(req.all_tokens[:pos], blks, pos, snap)

  def admit_next(self) -> RequestState | None:
    if not self.mgr.staging_free or not self.mgr.free_slots or not self.mgr.waiting: return None
    rid = self.mgr.waiting[0]
    toks = self.mgr.requests[rid].all_tokens
    m = self.mgr.match(toks)
    best_div = m.divergence_pos
    for other_id in self.mgr.waiting:
      if other_id == rid: continue
      lcp = _lcp_len(toks, self.mgr.requests[other_id].all_tokens)
      if lcp > (best_div or 0) and lcp < len(toks): best_div = lcp
    cut = plan_cut(m.matched_len, best_div, len(toks), block_size=self.arena.block_size, min_savings=self.min_cut_savings)
    admitted = self.mgr.admit(rid, defer_load=True)
    if admitted is None: return None
    self._job = _StagingJob(req=admitted, cut=cut)
    if admitted.matched_snap is not None:
      self._status[rid] = RequestStatus.LOADING
      self.arena.load_packed_snapshot(admitted.matched_snap, admitted.blocks)
      admitted.matched_snap = None
    self._start_prefill_job(self._job)
    return admitted

  def decode_step(self) -> dict[int, int]:
    if not self.mgr.active_slots: return {}
    next_tokens = {r.req_id: self._pending_tokens[r.req_id] for r in self.mgr.active_slots.values() if r.req_id in self._pending_tokens}
    for req in list(self.mgr.active_slots.values()):
      if req.req_id in next_tokens and len(req.all_tokens) == req.pos:
        req.generated_ids.append(int(next_tokens[req.req_id]))
    active, b_sz = self.mgr.prepare_decode_step()
    active_ids = {r.req_id for r in active}
    for rid in list(next_tokens):
      if rid not in active_ids:
        self._pending_tokens.pop(rid, None)
        if rid in self.mgr.waiting: self._status[rid] = RequestStatus.WAITING
    if self._job is not None and self.mgr.staging_owner != self._job.req.req_id:
      jrid = self._job.req.req_id
      self._job = None
      if jrid in self.mgr.waiting: self._status[jrid] = RequestStatus.WAITING
    if b_sz == 0: return {}
    ids = [0] * b_sz
    for req in active: ids[req.slot] = int(next_tokens[req.req_id])
    sampled = self.decoder.step(ids)
    for req in active: req.pos += 1
    emitted: dict[int, int] = {}
    eos = self.model.config.eos_token_id
    for req in active:
      rid, tok = req.req_id, sampled[req.slot]
      emitted[rid] = tok
      if (self.stop_on_eos and tok == eos) or len(req.generated_ids) + 1 >= req.max_new_tokens:
        req.generated_ids.append(tok)
        self._pending_tokens.pop(rid, None)
        self.mgr.finish(rid)
        self._status[rid] = RequestStatus.FINISHED
      else:
        self._pending_tokens[rid] = tok
    return emitted

  def run_slices(self, n_slices: int) -> dict[int, int]:
    emitted: dict[int, int] = {}
    n = self.runner.num_slices
    for _ in range(max(0, n_slices)):
      job = self._job
      if job is None or self._status.get(job.req.req_id) != RequestStatus.PREFILLING: break
      req = job.req
      pos, n_valid, chunk_size, is_end = job.chunks[job.chunk_idx]
      if job.chunk_state is None:
        job.chunk_state = self.runner.prepare_chunk(
          req.all_tokens[pos : pos + n_valid],
          pos=pos,
          chunk_size=chunk_size,
          is_final=is_end,
        )
        job.slice_idx = 0
      logits = self.runner.run_slice(job.chunk_state, job.slice_idx)
      job.slice_idx += 1
      if job.slice_idx < n: continue
      self.runner.finish_chunk(job.chunk_state)
      req.pos += n_valid
      job.chunk_state = None
      job.slice_idx = 0
      if job.cut is not None and req.pos == job.cut:
        self._save_snap(req, req.pos)
        job.cut = None
      if req.pos == len(req.all_tokens):
        assert logits is not None
        tok0 = int(logits[0, 0].argmax().realize().item())
        job.first_token = tok0
        self._save_snap(req, req.pos)
        self._status[req.req_id] = RequestStatus.JOINING
        self._job = None
        if len(req.generated_ids) + 1 >= req.max_new_tokens or (self.stop_on_eos and tok0 == self.model.config.eos_token_id):
          req.generated_ids.append(tok0)
          self.mgr._release_slot(req.slot)
          self.mgr.allocator.decref(req.blocks)
          req.blocks = []
          req.slot = -1
          req.finished = True
          self.mgr.release_staging(req.req_id)
          self._status[req.req_id] = RequestStatus.FINISHED
        else:
          self.mgr.join(req)
          self._pending_tokens[req.req_id] = tok0
          self._status[req.req_id] = RequestStatus.DECODING
        emitted[req.req_id] = tok0
        break
      job.chunk_idx += 1
    return emitted

  def step(self) -> dict[int, int]:
    if self.mgr.staging_free: self.admit_next()
    emitted: dict[int, int] = {}
    decoding = bool(self.mgr.active_slots)
    if decoding: emitted.update(self.decode_step())
    if self._job is not None and self._status.get(self._job.req.req_id) == RequestStatus.PREFILLING:
      emitted.update(self.run_slices(self.slices_per_step if decoding else self.runner.num_slices))
    return emitted

  def cancel(self, req_id: int) -> None:
    if self._job is not None and self._job.req.req_id == req_id: self._job = None
    self._pending_tokens.pop(req_id, None)
    self.mgr.cancel(req_id)
    self._status[req_id] = RequestStatus.CANCELLED

  def has_work(self) -> bool:
    return bool(self.mgr.waiting or self.mgr.active_slots or self._job is not None)

  def run_until_done(self) -> dict[int, list[int]]:
    while self.has_work(): self.step()
    return {rid: list(req.generated_ids) for rid, req in self.mgr.requests.items() if self._status.get(rid) != RequestStatus.CANCELLED}
