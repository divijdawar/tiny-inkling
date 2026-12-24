from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from tinygrad import Tensor, dtypes

from tiny_inkling.engine.kv import KVArena, Snapshot

def _lcp_len(a: Sequence[int], b: Sequence[int]) -> int:
  n = min(len(a), len(b))
  i = 0
  while i < n and a[i] == b[i]: i += 1
  return i

class BlockAllocator:
  def __init__(self, num_blocks: int) -> None:
    if num_blocks < 2: raise ValueError("num_blocks must be >= 2 (block 0 is reserved dummy)")
    self.num_blocks = num_blocks
    self.free_list: list[int] = list(range(num_blocks - 1, 0, -1))
    self.refcount: list[int] = [1] + [0] * (num_blocks - 1)

  @property
  def num_free(self) -> int: return len(self.free_list)

  def alloc(self, n: int = 1) -> list[int]:
    if len(self.free_list) < n: raise MemoryError(f"need {n} blocks, only {len(self.free_list)} free")
    out: list[int] = []
    for _ in range(n):
      b = self.free_list.pop()
      self.refcount[b] = 1
      out.append(b)
    return out

  def incref(self, blocks: Iterable[int]) -> None:
    for b in blocks:
      if b == 0: continue
      assert self.refcount[b] > 0, f"incref on freed block {b}"
      self.refcount[b] += 1

  def decref(self, blocks: Iterable[int]) -> None:
    for b in blocks:
      if b == 0: continue
      assert self.refcount[b] > 0, f"double free on block {b}"
      self.refcount[b] -= 1
      if self.refcount[b] == 0: self.free_list.append(b)

@dataclass
class RadixNode:
  chunk: tuple[int, ...] = ()
  block_id: int = 0
  depth: int = 0
  parent: RadixNode | None = None
  children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
  snapshots: dict[tuple[int, ...], int] = field(default_factory=dict)
  last_used: int = 0

@dataclass(frozen=True)
class MatchResult:
  snap: Snapshot | None
  full_blocks: list[int]
  matched_len: int
  divergence_pos: int | None

class SnapshotStore:
  def __init__(self, max_bytes: int = 4 * 1024 * 1024 * 1024) -> None:
    self.max_bytes = max_bytes
    self.total_bytes = 0
    self._next_id = 1
    self.entries: OrderedDict[int, tuple[Snapshot, RadixNode, tuple[int, ...]]] = OrderedDict()

  def put(self, snap: Snapshot, node: RadixNode, tail: tuple[int, ...]) -> int:
    existing = node.snapshots.get(tail)
    if existing is not None and existing in self.entries:
      self.entries.move_to_end(existing)
      return existing
    if snap.nbytes > self.max_bytes: return 0
    while self.entries and self.total_bytes + snap.nbytes > self.max_bytes:
      old_id, (old_snap, old_node, old_tail) = self.entries.popitem(last=False)
      self.total_bytes -= old_snap.nbytes
      if old_node.snapshots.get(old_tail) == old_id: del old_node.snapshots[old_tail]
    sid = self._next_id
    self._next_id += 1
    self.entries[sid] = (snap, node, tail)
    self.total_bytes += snap.nbytes
    node.snapshots[tail] = sid
    return sid

  def get(self, sid: int) -> Snapshot | None:
    item = self.entries.get(sid)
    if item is None: return None
    self.entries.move_to_end(sid)
    return item[0]

  def remove(self, sid: int) -> None:
    item = self.entries.pop(sid, None)
    if item is None: return
    snap, node, tail = item
    self.total_bytes -= snap.nbytes
    if node.snapshots.get(tail) == sid: del node.snapshots[tail]

class RadixTree:
  def __init__(self, block_size: int) -> None:
    self.block_size = block_size
    self.root = RadixNode()
    self._tick = 0

  def _touch(self, node: RadixNode) -> None:
    self._tick += 1
    node.last_used = self._tick

  def insert_full_blocks(self, tokens: Sequence[int], blocks: Sequence[int], allocator: BlockAllocator) -> RadixNode:
    cur, bs = self.root, self.block_size
    self._touch(cur)
    for i, blk in enumerate(blocks):
      chunk = tuple(tokens[i * bs : (i + 1) * bs])
      assert len(chunk) == bs
      nxt = cur.children.get(chunk)
      if nxt is None:
        allocator.incref((blk,))
        nxt = RadixNode(chunk=chunk, block_id=blk, depth=cur.depth + 1, parent=cur)
        cur.children[chunk] = nxt
      self._touch(nxt)
      cur = nxt
    return cur

  def match(self, tokens: Sequence[int], store: SnapshotStore) -> MatchResult:
    bs, n_tok = self.block_size, len(tokens)
    cur = self.root
    self._touch(cur)
    path: list[RadixNode] = [cur]
    blocks: list[int] = []
    pos_blk = 0
    while pos_blk + bs <= n_tok:
      nxt = cur.children.get(tuple(tokens[pos_blk : pos_blk + bs]))
      if nxt is None: break
      self._touch(nxt)
      path.append(nxt)
      blocks.append(nxt.block_id)
      cur = nxt
      pos_blk += bs

    best_snap: Snapshot | None = None
    best_blocks: list[int] = []
    best_pos = 0
    for node in path:
      base = node.depth * bs
      for tail, sid in list(node.snapshots.items()):
        end = base + len(tail)
        if best_pos < end < n_tok and tuple(tokens[base:end]) == tail:
          snap = store.get(sid)
          if snap is not None:
            best_snap, best_blocks, best_pos = snap, blocks[: node.depth], end

    deep = path[-1]
    base = deep.depth * bs
    rem = tokens[base:]
    best_lcp = 0
    for key in deep.children: best_lcp = max(best_lcp, _lcp_len(rem, key))
    for tail in deep.snapshots: best_lcp = max(best_lcp, _lcp_len(rem, tail))
    div_pos = base + best_lcp
    has_branch = bool(deep.children or deep.snapshots)
    divergence_pos = div_pos if (has_branch and best_pos < div_pos < n_tok) else None
    return MatchResult(snap=best_snap, full_blocks=best_blocks, matched_len=best_pos, divergence_pos=divergence_pos)

  def _nodes(self) -> list[RadixNode]:
    out = list(self.root.children.values())
    for n in out: out.extend(n.children.values())
    return out

  def num_evictable(self, allocator: BlockAllocator) -> int:
    ok: set[int] = set()
    for n in reversed(self._nodes()):
      if allocator.refcount[n.block_id] == 1 and all(id(c) in ok for c in n.children.values()): ok.add(id(n))
    return len(ok)

  def evict_one_leaf(self, allocator: BlockAllocator, store: SnapshotStore) -> bool:
    leaves = [n for n in self._nodes() if not n.children and allocator.refcount[n.block_id] == 1]
    if not leaves: return False
    victim = min(leaves, key=lambda n: n.last_used)
    for sid in list(victim.snapshots.values()): store.remove(sid)
    allocator.decref((victim.block_id,))
    assert victim.parent is not None
    del victim.parent.children[victim.chunk]
    return True

@dataclass
class RequestState:
  req_id: int
  prompt_ids: list[int]
  generated_ids: list[int] = field(default_factory=list)
  max_new_tokens: int = 64
  slot: int = -1
  pos: int = 0
  blocks: list[int] = field(default_factory=list)
  matched_len: int = 0
  matched_snap: Snapshot | None = None
  divergence_pos: int | None = None
  admit_seq: int = 0
  finished: bool = False

  @property
  def all_tokens(self) -> list[int]: return self.prompt_ids + self.generated_ids

class KVManager:
  def __init__(
    self,
    arena: KVArena,
    *,
    snapshot_max_bytes: int = 4 * 1024 * 1024 * 1024,
    headroom_blocks: int = 1,
  ) -> None:
    self.arena = arena
    self.block_size = arena.block_size
    self.headroom_blocks = headroom_blocks
    self.allocator = BlockAllocator(arena.num_blocks)
    self.radix = RadixTree(arena.block_size)
    self.snapshots = SnapshotStore(max_bytes=snapshot_max_bytes)
    self.free_slots: list[int] = list(range(arena.max_slots))
    self.active_slots: dict[int, RequestState] = {}
    self.requests: dict[int, RequestState] = {}
    self.waiting: deque[int] = deque()
    self.staging_owner: int | None = None
    self._next_req_id = 1
    self._next_admit_seq = 1

  @property
  def staging_free(self) -> bool: return self.staging_owner is None

  def submit(self, prompt_ids: Sequence[int], *, max_new_tokens: int = 64) -> int:
    if not prompt_ids: raise ValueError("prompt_ids must be non-empty")
    if max_new_tokens < 1: raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
    needed_blks = math.ceil((len(prompt_ids) + max_new_tokens) / self.block_size)
    pool_blks = self.arena.num_blocks - 1 - self.headroom_blocks
    if needed_blks > self.arena.max_blocks or needed_blks > pool_blks:
      raise ValueError(f"request needs {needed_blks} blocks (max_blocks={self.arena.max_blocks}, pool={pool_blks} after headroom)")
    rid = self._next_req_id
    self._next_req_id += 1
    self.requests[rid] = RequestState(req_id=rid, prompt_ids=list(prompt_ids), max_new_tokens=max_new_tokens)
    self.waiting.append(rid)
    return rid

  def match(self, tokens: Sequence[int]) -> MatchResult:
    return self.radix.match(tokens, self.snapshots)

  def _reserve_slot(self) -> int:
    self.free_slots.sort()
    return self.free_slots.pop(0)

  def _release_slot(self, slot: int) -> None:
    self.arena.clear_slot(slot)
    self.active_slots.pop(slot, None)
    self.free_slots.append(slot)
    self.free_slots.sort()

  def register_snapshot(self, tokens: Sequence[int], blocks: Sequence[int], pos: int, snap: Snapshot) -> None:
    n_full = pos // self.block_size
    node = self.radix.insert_full_blocks(tokens[: n_full * self.block_size], blocks[:n_full], self.allocator)
    tail = tuple(tokens[n_full * self.block_size : pos])
    if tail in node.snapshots and node.snapshots[tail] in self.snapshots.entries:
      self.snapshots.get(node.snapshots[tail])
      return
    self.snapshots.put(snap, node, tail)

  def _snapshot_prefix(self, tokens: Sequence[int], blocks: Sequence[int], pos: int, *, slot: int | None = None, staging: bool = False) -> None:
    n_full = pos // self.block_size
    node = self.radix.insert_full_blocks(tokens[: n_full * self.block_size], blocks[:n_full], self.allocator)
    tail = tuple(tokens[n_full * self.block_size : pos])
    if tail in node.snapshots and node.snapshots[tail] in self.snapshots.entries:
      self.snapshots.get(node.snapshots[tail])
      return
    snap = self.arena.take_snapshot(slot=slot, staging=staging)
    self.snapshots.put(snap, node, tail)

  def requeue_staging(self) -> bool:
    rid = self.staging_owner
    if rid is None: return False
    req = self.requests[rid]
    if req.slot in self.active_slots: return False
    if req.slot >= 0: self._release_slot(req.slot)
    if req.blocks:
      self.allocator.decref(req.blocks)
      req.blocks = []
    self.arena.reset_staging()
    self.staging_owner = None
    req.slot = -1
    req.pos = 0
    req.matched_len = 0
    req.matched_snap = None
    req.divergence_pos = None
    self.waiting.appendleft(rid)
    return True

  def ensure_free_blocks(self, needed: int, *, allow_preempt: bool = False, protect_req_id: int | None = None) -> bool:
    if not allow_preempt and self.allocator.num_free + self.radix.num_evictable(self.allocator) < needed: return False
    while self.allocator.num_free < needed:
      if self.radix.evict_one_leaf(self.allocator, self.snapshots): continue
      if not allow_preempt: return False
      victims = [r for r in self.active_slots.values() if r.req_id != protect_req_id]
      if victims:
        newest = max(victims, key=lambda r: r.admit_seq)
        self.preempt(newest.req_id)
        continue
      if self.staging_owner is not None and self.staging_owner != protect_req_id and self.requeue_staging():
        continue
      return False
    return True

  def admit(self, req_id: int | None = None, *, headroom_blocks: int | None = None, defer_load: bool = False) -> RequestState | None:
    if self.staging_owner is not None or not self.free_slots: return None
    if req_id is None:
      if not self.waiting: return None
      rid = self.waiting[0]
    else:
      if req_id not in self.waiting: return None
      rid = req_id
    req = self.requests[rid]
    tokens = req.all_tokens
    m = self.match(tokens)
    total_blks = math.ceil(len(tokens) / self.block_size)
    if total_blks > self.arena.max_blocks: raise ValueError(f"prompt requires {total_blks} blocks > max_blocks={self.arena.max_blocks}")
    shared_blks = len(m.full_blocks)
    new_prompt_blks = total_blks - shared_blks
    hr = self.headroom_blocks if headroom_blocks is None else headroom_blocks
    self.allocator.incref(m.full_blocks)
    if not self.ensure_free_blocks(new_prompt_blks + hr, allow_preempt=False):
      self.allocator.decref(m.full_blocks)
      return None

    if req_id is None: self.waiting.popleft()
    else: self.waiting.remove(rid)
    slot = self._reserve_slot()
    new_blocks = self.allocator.alloc(new_prompt_blks)
    req.blocks = list(m.full_blocks) + new_blocks
    req.slot = slot
    req.pos = m.matched_len
    req.matched_len = m.matched_len
    req.matched_snap = m.snap if defer_load else None
    req.divergence_pos = m.divergence_pos
    req.admit_seq = self._next_admit_seq
    self._next_admit_seq += 1

    self.staging_owner = req.req_id
    if m.snap is not None:
      if not defer_load: self.arena.load_snapshot_to_staging(m.snap, req.blocks)
    else:
      self.arena.reset_staging()
      self.arena.set_staging_blocks(req.blocks)
    return req

  def release_staging(self, req_id: int | None = None) -> None:
    if req_id is None or self.staging_owner == req_id: self.staging_owner = None

  def join(self, req: RequestState, *, keep_staging: bool = False) -> None:
    assert req.slot >= 0
    self.arena.join_staging(req.slot)
    self.active_slots[req.slot] = req
    if not keep_staging and self.staging_owner == req.req_id: self.staging_owner = None

  def prefill(self, model: Any, req: RequestState, *, chunk_size: int = 512) -> Tensor:
    tokens = req.all_tokens
    total = len(tokens)
    assert req.pos < total, f"nothing left to prefill for req {req.req_id} (pos={req.pos}, len={total})"
    logits: Tensor | None = None
    cur = req.pos
    while cur < total:
      end = min(total, cur + chunk_size)
      if req.divergence_pos is not None and cur < req.divergence_pos < end: end = req.divergence_pos
      chunk = Tensor([tokens[cur:end]], dtype=dtypes.int32, device=self.arena.device)
      logits = model(chunk, cache=self.arena, staging=True, last_token_only=(end == total))
      cur = end
      req.pos = cur
      if req.divergence_pos is not None and cur == req.divergence_pos:
        self._snapshot_prefix(tokens, req.blocks, cur, staging=True)
        req.divergence_pos = None
    self._snapshot_prefix(tokens, req.blocks, total, staging=True)
    self.join(req)
    assert logits is not None
    return logits

  def active_batch_size(self) -> int:
    return (max(self.active_slots) + 1) if self.active_slots else 0

  def prepare_decode_step(self) -> tuple[list[RequestState], int]:
    reqs = sorted(self.active_slots.values(), key=lambda r: r.admit_seq)
    for req in reqs:
      if req.slot not in self.active_slots: continue
      blk_idx = req.pos // self.block_size
      if blk_idx >= len(req.blocks):
        if blk_idx >= self.arena.max_blocks: raise MemoryError(f"req {req.req_id} exceeded max_blocks={self.arena.max_blocks}")
        if not self.ensure_free_blocks(1, allow_preempt=True, protect_req_id=req.req_id):
          raise MemoryError("Out of KV blocks and cannot preempt any other request")
        blk = self.allocator.alloc(1)[0]
        req.blocks.append(blk)
        self.arena.set_slot_block(req.slot, blk_idx, blk)
    active = sorted(self.active_slots.values(), key=lambda r: r.slot)
    return active, self.active_batch_size()

  def step_decode(self, model: Any, next_tokens: dict[int, int]) -> dict[int, Tensor]:
    for req in list(self.active_slots.values()):
      if req.req_id in next_tokens and len(req.all_tokens) == req.pos:
        req.generated_ids.append(int(next_tokens[req.req_id]))
    active, b_sz = self.prepare_decode_step()
    if b_sz == 0: return {}
    ids = [0] * b_sz
    for req in active: ids[req.slot] = int(next_tokens[req.req_id])
    logits = model(Tensor([[t] for t in ids], dtype=dtypes.int32, device=self.arena.device), cache=self.arena, staging=False, last_token_only=True)
    for req in active: req.pos += 1
    return {req.req_id: logits[req.slot, 0] for req in active}

  def preempt(self, req_id: int) -> None:
    req = self.requests[req_id]
    assert req.slot >= 0
    self._snapshot_prefix(req.all_tokens, req.blocks, req.pos, slot=req.slot)
    self._release_slot(req.slot)
    self.allocator.decref(req.blocks)
    req.slot = -1
    req.blocks = []
    req.pos = 0
    req.matched_len = 0
    req.matched_snap = None
    req.divergence_pos = None
    self.waiting.appendleft(req_id)

  def cancel(self, req_id: int) -> None:
    req = self.requests[req_id]
    if req_id in self.waiting: self.waiting.remove(req_id)
    if req.slot >= 0: self._release_slot(req.slot)
    if req.blocks:
      self.allocator.decref(req.blocks)
      req.blocks = []
    if self.staging_owner == req_id:
      self.arena.reset_staging()
      self.staging_owner = None
    req.matched_snap = None
    req.slot = -1
    req.finished = True

  def finish(self, req_id: int) -> None:
    req = self.requests[req_id]
    if req.slot >= 0:
      self._snapshot_prefix(req.all_tokens, req.blocks, req.pos, slot=req.slot)
      self._release_slot(req.slot)
    if req.blocks:
      self.allocator.decref(req.blocks)
      req.blocks = []
    if self.staging_owner == req_id:
      self.arena.reset_staging()
      self.staging_owner = None
    req.slot = -1
    req.finished = True
