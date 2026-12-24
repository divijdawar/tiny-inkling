from __future__ import annotations

import numpy as np
import pytest
from tinygrad import Tensor, UOp, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.engine.kv_manager import BlockAllocator, KVManager, RadixTree, SnapshotStore
from tests.test_model_parity import _populate_random_model

@pytest.mark.parametrize("kv_dtype,tol", [(dtypes.float32, 1e-5), (dtypes.bfloat16, 5e-2), (dtypes.fp8e4m3, 0.35)])
def test_arena_swa_shared_cursor_and_full_scatter(kv_dtype, tol: float) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6)
  arena = KVArena(cfg, max_slots=1, num_blocks=10, block_size=4, kv_dtype=kv_dtype)
  arena.init_contiguous_slots(1)
  rng = np.random.default_rng(101)
  k_all = rng.normal(0.0, 1.5, size=(1, 2, 14, 16)).astype(np.float32)
  v_all = rng.normal(0.0, 0.8, size=(1, 2, 14, 16)).astype(np.float32)

  k_ctx, _, dist, valid = arena.swa(0, Tensor(k_all[:, :, :7, :]), Tensor(v_all[:, :, :7, :]))
  assert k_ctx.shape == (1, 2, 7, 16) and dist.shape == (1, 1, 7, 7) and valid.shape == (1, 1, 7, 7)
  kf, _, df, vf = arena.full(0, Tensor(k_all[:, :, :7, :]), Tensor(v_all[:, :, :7, :]))
  assert np.allclose(kf.numpy()[:, :, :7, :], k_all[:, :, :7, :], atol=tol, rtol=tol)
  assert df.shape == (1, 1, 7, 8) and vf.numpy()[0, 0, 6, :7].all() and not vf.numpy()[0, 0, 6, 7]
  arena.advance(7)

  for t in range(7, 14):
    k_ctx, v_ctx, age, valid = arena.swa(0, Tensor(k_all[:, :, t : t + 1, :]), Tensor(v_all[:, :, t : t + 1, :]))
    age_np, val_np = age.numpy().reshape(-1), valid.numpy().reshape(-1)
    assert val_np.all() and sorted(age_np.tolist()) == list(range(6))
    for col in range(6):
      src_t = t - int(age_np[col])
      assert np.allclose(k_ctx.numpy()[0, :, col, :], k_all[0, :, src_t, :], atol=tol, rtol=tol)
      assert np.allclose(v_ctx.numpy()[0, :, col, :], v_all[0, :, src_t, :], atol=tol, rtol=tol)
    nb_val = (t + 4) // 4
    nb = UOp.variable("nb", 1, 10).bind(nb_val)
    kf, _, _, vf = arena.full(0, Tensor(k_all[:, :, t : t + 1, :]), Tensor(v_all[:, :, t : t + 1, :]), n_blocks=nb)
    assert np.allclose(kf[:, :, : t + 1, :].numpy(), k_all[:, :, : t + 1, :], atol=tol, rtol=tol)
    assert vf[0, 0, 0, : t + 1].numpy().all() and not vf[0, 0, 0, t + 1 : nb_val * 4].numpy().any()
    arena.advance(1)

def test_conv_state_chunked_vs_single_shot() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing()
  a1 = KVArena(cfg, max_slots=1, num_blocks=4, block_size=4, kv_dtype=dtypes.float32)
  a2 = KVArena(cfg, max_slots=1, num_blocks=4, block_size=4, kv_dtype=dtypes.float32)
  x = np.random.default_rng(303).normal(size=(1, 32, 9)).astype(np.float32)
  ctx_full = a1.conv(0, 0, Tensor(x)).numpy()
  ctx_a = a2.conv(0, 0, Tensor(x[:, :, :5])).numpy()
  ctx_b = a2.conv(0, 0, Tensor(x[:, :, 5:])).numpy()
  assert np.allclose(ctx_full[:, :, :8], ctx_a, atol=0.0) and np.allclose(ctx_full[:, :, 5:], ctx_b, atol=0.0)

def test_block_allocator_dummy_and_refcounts() -> None:
  alloc = BlockAllocator(5)
  assert alloc.num_free == 4 and alloc.refcount[0] == 1
  blks = alloc.alloc(2)
  assert 0 not in blks and alloc.num_free == 2
  alloc.incref(blks)
  alloc.decref(blks)
  assert alloc.num_free == 2
  alloc.decref(blks)
  assert alloc.num_free == 4

def test_radix_deep_chain_eviction_counts() -> None:
  n = 1500
  alloc, tree, store = BlockAllocator(n + 1), RadixTree(1), SnapshotStore()
  blks = alloc.alloc(n)
  tree.insert_full_blocks(list(range(n)), blks, alloc)
  assert tree.num_evictable(alloc) == 0
  alloc.decref(blks[1:])
  assert tree.num_evictable(alloc) == n - 1
  assert tree.evict_one_leaf(alloc, store) and alloc.num_free == 1 and tree.num_evictable(alloc) == n - 2

def test_failed_admission_keeps_prefix_cache() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  mgr = KVManager(KVArena(cfg, max_slots=2, num_blocks=9, block_size=4, kv_dtype=dtypes.float32), headroom_blocks=0)
  held, cached = mgr.allocator.alloc(4), mgr.allocator.alloc(2)
  mgr.radix.insert_full_blocks(list(range(8)), cached, mgr.allocator)
  mgr.allocator.decref(cached)
  rid = mgr.submit([9] * 18, max_new_tokens=1)
  assert mgr.admit(rid) is None and mgr.radix.num_evictable(mgr.allocator) == 2
  mgr.allocator.decref(held)
  assert mgr.admit(rid) is not None

def test_multislot_staging_join_and_prefix_snapshot_parity() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _populate_random_model(cfg, quantized_experts=False, seed=42)
  arena = KVArena(cfg, max_slots=2, num_blocks=16, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=1)

  p1 = [3, 17, 5, 42, 99, 12, 8, 61, 4, 23]
  p2 = [3, 17, 5, 42, 99, 12, 7, 19, 31]

  r1_id = mgr.submit(p1, max_new_tokens=4)
  r1 = mgr.admit(r1_id)
  assert r1 is not None and r1.matched_len == 0
  l1_0 = mgr.prefill(model, r1, chunk_size=3).numpy()[0, 0]
  ref1_0 = model(Tensor([p1], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  assert float(np.max(np.abs(l1_0 - ref1_0))) < 1e-4
  tok1 = int(np.argmax(l1_0))

  # Advance shared cursor before r2 joins so join_staging must rotate the ring
  out = mgr.step_decode(model, {r1_id: tok1})
  tok1_b = int(np.argmax(out[r1_id].numpy()))

  r2_id = mgr.submit(p2, max_new_tokens=3)
  r2 = mgr.admit(r2_id)
  assert r2 is not None and r2.divergence_pos == 6
  l2_0 = mgr.prefill(model, r2, chunk_size=5).numpy()[0, 0]
  ref2_0 = model(Tensor([p2], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  assert float(np.max(np.abs(l2_0 - ref2_0))) < 1e-4
  tok2 = int(np.argmax(l2_0))

  # Decode both slots together with heterogeneous positions (11 vs 9) and shared cursor
  out = mgr.step_decode(model, {r1_id: tok1_b, r2_id: tok2})
  ref1_2 = model(Tensor([p1 + [tok1, tok1_b]], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  ref2_1 = model(Tensor([p2 + [tok2]], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  assert float(np.max(np.abs(out[r1_id].numpy() - ref1_2))) < 1e-4
  assert float(np.max(np.abs(out[r2_id].numpy() - ref2_1))) < 1e-4

  mgr.finish(r1_id)
  mgr.finish(r2_id)

  # Third prompt sharing the 6-token divergence prefix resumes from the divergence snapshot
  p3 = [3, 17, 5, 42, 99, 12, 55, 2, 14]
  r3_id = mgr.submit(p3, max_new_tokens=2)
  r3 = mgr.admit(r3_id)
  assert r3 is not None and r3.matched_len == 6
  l3_0 = mgr.prefill(model, r3, chunk_size=4).numpy()[0, 0]
  ref3_0 = model(Tensor([p3], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  assert float(np.max(np.abs(l3_0 - ref3_0))) < 1e-4
  mgr.finish(r3_id)

def test_eviction_and_preemption_under_block_pressure() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _populate_random_model(cfg, quantized_experts=False, seed=88)
  # 5 blocks total: block 0 dummy + 4 allocatable blocks (block_size=4)
  arena = KVArena(cfg, max_slots=2, num_blocks=5, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=0)
  r1_id = mgr.submit([1, 2, 3, 4, 9, 10, 11, 12], max_new_tokens=4)
  r1 = mgr.admit(r1_id)
  assert r1 is not None
  t1 = int(np.argmax(mgr.prefill(model, r1, chunk_size=8).numpy()[0, 0]))

  r2_id = mgr.submit([5, 6, 7, 8, 13, 14, 15, 16], max_new_tokens=4)
  r2 = mgr.admit(r2_id)
  assert r2 is not None and mgr.allocator.num_free == 0
  t2 = int(np.argmax(mgr.prefill(model, r2, chunk_size=8).numpy()[0, 0]))

  # Both have 8 tokens (2 full blocks each = 4 blocks total, 0 free). Next decode crosses block boundary -> r2 preempted!
  out = mgr.step_decode(model, {r1_id: t1, r2_id: t2})
  assert r1_id in out and r2_id not in out and r2_id in mgr.waiting
  mgr.finish(r1_id)

  # Re-admit preempted r2 and verify resumed logits match uncached reference
  r2_resumed = mgr.admit(r2_id)
  assert r2_resumed is not None
  l2_resumed = mgr.prefill(model, r2_resumed, chunk_size=8).numpy()[0, 0]
  ref2 = model(Tensor([[5, 6, 7, 8, 13, 14, 15, 16, t2]], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
  assert float(np.max(np.abs(l2_resumed - ref2))) < 1e-4
  mgr.finish(r2_id)

def test_single_staging_owner_and_cancel() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  arena = KVArena(cfg, max_slots=2, num_blocks=16, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=1)
  r1_id = mgr.submit([1, 2, 3, 4], max_new_tokens=2)
  r2_id = mgr.submit([5, 6, 7, 8], max_new_tokens=2)
  r1 = mgr.admit()
  assert r1 is not None and r1.req_id == r1_id and not mgr.staging_free
  assert mgr.admit() is None and mgr.admit(r2_id) is None and r2_id in mgr.waiting
  mgr.cancel(r1_id)
  assert mgr.staging_free and mgr.allocator.num_free == 15 and len(mgr.free_slots) == 2
  r2 = mgr.admit()
  assert r2 is not None and r2.req_id == r2_id and not mgr.staging_free
  mgr.join(r2)
  assert mgr.staging_free

def test_swa_fp8_rounding_matches_stored_precision() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=8)
  arena = KVArena(cfg, max_slots=1, num_blocks=4, block_size=4, kv_dtype=dtypes.fp8e4m3)
  arena.init_contiguous_slots(1)
  rng = np.random.default_rng(7)
  k = rng.normal(0.0, 1.0, size=(1, 2, 4, 16)).astype(np.float32)
  v = rng.normal(0.0, 0.5, size=(1, 2, 4, 16)).astype(np.float32)
  k_write, v_write, _, _ = arena.swa(0, Tensor(k), Tensor(v), commit=True)
  kw, vw = k_write.numpy(), v_write.numpy()
  arena.advance(4)
  k2 = rng.normal(0.0, 1.0, size=(1, 2, 1, 16)).astype(np.float32)
  v2 = rng.normal(0.0, 0.5, size=(1, 2, 1, 16)).astype(np.float32)
  k_read, v_read, _, _ = arena.swa(0, Tensor(k2), Tensor(v2))
  assert np.array_equal(kw, k_read.numpy()[:, :, :4, :])
  assert np.array_equal(vw, v_read.numpy()[:, :, :4, :])
  assert np.linalg.norm(kw - k) / np.linalg.norm(k) > 0.01
