from __future__ import annotations

import numpy as np
import pytest
from tinygrad import Tensor, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.engine.engine import Engine, RequestStatus
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.engine.kv_manager import KVManager
from tests.test_model_parity import _populate_random_model

def _make_engine(
  *,
  kv_dtype=dtypes.float32,
  max_slots: int = 2,
  num_blocks: int = 32,
  block_size: int = 64,
  sliding_window_size: int = 8,
  rel_extent: int = 8,
  slices_per_step: int = 1,
  min_cut_savings: int = 256,
  seed: int = 42,
):
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=sliding_window_size, rel_extent=rel_extent)
  model = _populate_random_model(cfg, quantized_experts=False, seed=seed)
  for l in model.model.layers: l.mlp.moe_token_chunk = 512
  arena = KVArena(cfg, max_slots=max_slots, num_blocks=num_blocks, block_size=block_size, kv_dtype=kv_dtype)
  mgr = KVManager(arena, headroom_blocks=1)
  eng = Engine(
    model,
    arena,
    mgr,
    slices_per_step=slices_per_step,
    chunk_sizes=(128, 512),
    min_cut_savings=min_cut_savings,
    stop_on_eos=False,
  )
  return model, arena, mgr, eng

def test_interleaved_decode_bit_identical_and_rotated_join() -> None:
  model, arena, mgr, eng = _make_engine(num_blocks=16, block_size=4, slices_per_step=1, min_cut_savings=256, seed=7)
  p_a = [3, 17, 5, 42, 99, 12, 8, 61, 4, 23]
  p_b = [11, 29, 7, 53, 19, 88, 2, 14, 37, 45, 6]

  # Baseline: A alone (warms PrefillRunner TinyJit graphs)
  ra_solo = eng.submit(p_a, max_new_tokens=10)
  out_solo = eng.run_until_done()[ra_solo]

  # Reset arena/manager while reusing compiled PrefillRunner graphs
  arena.reset()
  eng.mgr = KVManager(arena, headroom_blocks=1)
  eng._status.clear()
  eng._pending_tokens.clear()
  eng._job = None

  # Concurrent: start A, decode 1 step (rotates cursor), then submit B while A keeps decoding
  ra = eng.submit(p_a, max_new_tokens=10)
  eng.step()  # prefill A + emit tok0
  eng.step()
  assert eng.status(ra) == RequestStatus.DECODING
  cur_before_b = arena.cursor

  rb = eng.submit(p_b, max_new_tokens=3)
  saw_mid_slice = False
  join_cursor: int | None = None
  while eng.has_work():
    was_prefilling = eng.status(rb) == RequestStatus.PREFILLING
    eng.step()
    if eng.status(rb) == RequestStatus.PREFILLING and eng._job is not None and 0 < eng._job.slice_idx < eng.runner.num_slices:
      saw_mid_slice = True
    if was_prefilling and eng.status(rb) == RequestStatus.DECODING:
      join_cursor = arena.cursor

  assert saw_mid_slice
  assert join_cursor is not None and join_cursor != (len(p_b) % arena.swa_window) and arena.cursor != cur_before_b
  assert eng.mgr.requests[ra].generated_ids == out_solo
  ref_b = model.generate_greedy(p_b, max_new_tokens=3, kv_dtype=dtypes.float32, stop_on_eos=False)
  assert eng.mgr.requests[rb].generated_ids == ref_b

def test_cancel_waiting_prefilling_and_decoding() -> None:
  _, arena, mgr, eng = _make_engine(num_blocks=16, block_size=4, slices_per_step=1, seed=13)
  init_free = mgr.allocator.num_free
  init_slots = len(mgr.free_slots)

  # 1. Cancel WAITING
  rw = eng.submit([1, 2, 3, 4, 5], max_new_tokens=3)
  assert eng.status(rw) == RequestStatus.WAITING
  eng.cancel(rw)
  assert eng.status(rw) == RequestStatus.CANCELLED
  assert not mgr.waiting and mgr.allocator.num_free == init_free and len(mgr.free_slots) == init_slots and mgr.staging_free

  # 2. Cancel DECODING
  rd = eng.submit([3, 4, 5, 6, 7, 8], max_new_tokens=12)
  eng.step()
  assert eng.status(rd) == RequestStatus.DECODING

  # 3. Cancel PREFILLING mid-slice while rd continues decoding
  rp = eng.submit([9, 10, 11, 12, 13, 14], max_new_tokens=4)
  eng.step()
  assert eng.status(rp) == RequestStatus.PREFILLING
  assert eng._job is not None and 0 < eng._job.slice_idx < eng.runner.num_slices
  eng.cancel(rp)
  assert eng.status(rp) == RequestStatus.CANCELLED and mgr.staging_free and eng._job is None
  assert eng.status(rd) == RequestStatus.DECODING

  eng.cancel(rd)
  assert eng.status(rd) == RequestStatus.CANCELLED
  assert len(mgr.free_slots) == init_slots and mgr.staging_free and not eng.has_work()
  while mgr.radix.evict_one_leaf(mgr.allocator, mgr.snapshots): pass
  assert mgr.allocator.num_free == init_free

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
def test_cut_snapshot_and_resume_parity(kv_dtype) -> None:
  model, arena, mgr, eng = _make_engine(
    kv_dtype=kv_dtype,
    num_blocks=32,
    block_size=64,
    slices_per_step=1,
    min_cut_savings=256,
    seed=21,
  )

  rng = np.random.default_rng(21)
  shared = rng.integers(1, 100, size=270).tolist()
  p_a = shared + rng.integers(1, 100, size=30).tolist()
  p_b = shared + rng.integers(1, 100, size=30).tolist()

  ra = eng.submit(p_a, max_new_tokens=3)
  rb = eng.submit(p_b, max_new_tokens=3)

  # Admit A: B shares 270 >= 256 uncached tokens, so A gets cut=256
  admitted_a = eng.admit_next()
  assert admitted_a is not None and admitted_a.req_id == ra
  assert eng._job is not None and eng._job.cut == 256
  assert eng.status(rb) == RequestStatus.WAITING

  out = eng.run_until_done()
  assert eng.status(ra) == RequestStatus.FINISHED and eng.status(rb) == RequestStatus.FINISHED
  assert mgr.requests[rb].matched_len == 256

  ref_b = model.generate_greedy(p_b, max_new_tokens=3, kv_dtype=kv_dtype, stop_on_eos=False)
  if kv_dtype == dtypes.float32:
    assert out[rb] == ref_b
    # Also resume a <7-token tail past cut=256 (verifies exact last-layer conv state saved at cut!)
    p_short = shared[:256] + [7, 13, 29]
    rs = eng.submit(p_short, max_new_tokens=2)
    out_s = eng.run_until_done()
    assert mgr.requests[rs].matched_len == 256
    assert out_s[rs] == model.generate_greedy(p_short, max_new_tokens=2, kv_dtype=dtypes.float32, stop_on_eos=False)
  else:
    # In FP8 KV, verify logits from resumed prompt stay close to cold prompt
    assert len(out[rb]) == 3 and len(ref_b) == 3
    cold = model(
      Tensor([p_b], dtype=dtypes.int32),
      cache=model.create_cache(batch_size=1, max_full_tokens=384, block_size=64, kv_dtype=kv_dtype),
      last_token_only=True,
    ).numpy()[0, 0]
    m_b = mgr.match(p_b)
    assert m_b.snap is not None and m_b.matched_len == 256
    new_blks = mgr.allocator.alloc(5 - len(m_b.full_blocks))
    blks = list(m_b.full_blocks) + new_blks
    mgr.allocator.incref(m_b.full_blocks)
    try:
      arena.load_snapshot_to_staging(m_b.snap, blks)
      resumed = model(
        Tensor([p_b[m_b.matched_len :]], dtype=dtypes.int32),
        cache=arena,
        staging=True,
        last_token_only=True,
      ).numpy()[0, 0]
      assert float(np.max(np.abs(resumed - cold))) < 0.5
    finally:
      mgr.allocator.decref(blks)

def test_submit_rejects_unfit_requests() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  arena = KVArena(cfg, max_slots=2, num_blocks=6, max_blocks_per_slot=4, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=1)
  with pytest.raises(ValueError): mgr.submit([1, 2, 3], max_new_tokens=0)
  with pytest.raises(ValueError): mgr.submit([1, 2, 3], max_new_tokens=-2)
  # Per-slot limit: max_blocks=4 -> max 16 tokens (headroom only counts against the pool)
  with pytest.raises(ValueError): mgr.submit([1] * 17, max_new_tokens=1)
  with pytest.raises(ValueError): mgr.submit([1] * 14, max_new_tokens=3)
  # Pool limit: num_blocks=6 -> 5 allocatable, headroom=2 -> max 3 data blocks (12 tokens)
  mgr_pool = KVManager(KVArena(cfg, max_slots=2, num_blocks=6, max_blocks_per_slot=6, block_size=4, kv_dtype=dtypes.float32), headroom_blocks=2)
  with pytest.raises(ValueError): mgr_pool.submit([1] * 10, max_new_tokens=3)
  assert not mgr.waiting and not mgr.requests and not mgr_pool.waiting
  # Boundary that fits: 16 tokens = 4 blocks <= max_blocks, and + 1 headroom <= 5 pool
  rid = mgr.submit([1] * 14, max_new_tokens=2)
  assert rid in mgr.waiting

def test_long_prefill_requeued_when_decode_needs_block() -> None:
  model, arena, mgr, eng = _make_engine(num_blocks=5, block_size=4, slices_per_step=1, min_cut_savings=256, seed=31)
  mgr.headroom_blocks = 0
  p1 = [1, 2, 3, 4, 9, 10, 11]
  p2 = [5, 6, 7, 8, 13, 14, 15, 16]
  r1 = eng.submit(p1, max_new_tokens=3)
  eng.step()  # prefill r1 (2 blocks) -> DECODING at pos=7
  assert eng.status(r1) == RequestStatus.DECODING

  r2 = eng.submit(p2, max_new_tokens=3)
  eng.step()  # admits r2 (takes remaining 2 blocks -> 0 free), decodes r1 (pos=7->8), runs 1 slice of r2
  assert eng.status(r2) == RequestStatus.PREFILLING and mgr.allocator.num_free == 0

  # Next step: r1 needs block 2 at pos=8 -> no decoding victim -> requeues r2 cleanly instead of MemoryError
  eng.step()
  assert eng.status(r1) == RequestStatus.FINISHED or eng.status(r1) == RequestStatus.DECODING
  assert eng.status(r2) == RequestStatus.WAITING and eng._job is None and mgr.staging_free

  out = eng.run_until_done()
  assert out[r1] == model.generate_greedy(p1, max_new_tokens=3, kv_dtype=dtypes.float32, stop_on_eos=False)
  assert out[r2] == model.generate_greedy(p2, max_new_tokens=3, kv_dtype=dtypes.float32, stop_on_eos=False)
