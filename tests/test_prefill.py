from __future__ import annotations

import math

import numpy as np
import pytest
from tinygrad import Tensor, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.engine.kv import KVArena, Snapshot
from tiny_inkling.engine.planner import plan, plan_cut
from tiny_inkling.engine.prefill import PrefillRunner
from tests.test_model_parity import _populate_random_model

def _assert_snap_close(a: Snapshot, b: Snapshot, atol: float = 1e-4) -> None:
  assert a.pos == b.pos
  assert a.kv_dtype == b.kv_dtype
  if a.kv_dtype == dtypes.fp8e4m3:
    assert np.array_equal(a.swa_k, b.swa_k)
    assert np.array_equal(a.swa_v, b.swa_v)
    if a.partial_kv is None:
      assert b.partial_kv is None
    else:
      assert b.partial_kv is not None and np.array_equal(a.partial_kv, b.partial_kv)
  else:
    assert np.allclose(a.swa_k, b.swa_k, atol=atol, rtol=atol)
    assert np.allclose(a.swa_v, b.swa_v, atol=atol, rtol=atol)
    if a.partial_kv is None:
      assert b.partial_kv is None
    else:
      assert b.partial_kv is not None and np.allclose(a.partial_kv, b.partial_kv, atol=atol, rtol=atol)
  assert len(a.conv) == len(b.conv)
  for l_idx, (la, lb) in enumerate(zip(a.conv, b.conv)):
    for c_idx, (ca, cb) in enumerate(zip(la, lb)):
      assert np.allclose(ca, cb, atol=atol, rtol=atol), f"conv mismatch at layer={l_idx} conv={c_idx}: max={np.max(np.abs(ca - cb))}"

def _make_staging_arena(cfg: Inkling2TextConfig, max_tokens: int, *, block_size: int = 64, kv_dtype=dtypes.float32) -> KVArena:
  max_blks = max(1, math.ceil(max_tokens / block_size))
  arena = KVArena(cfg, max_slots=1, num_blocks=1 + max_blks, max_blocks_per_slot=max_blks, block_size=block_size, kv_dtype=kv_dtype)
  arena.reset_staging()
  arena.set_staging_blocks(list(range(1, 1 + max_blks)))
  return arena

def _reset_staging_full(arena: KVArena) -> None:
  arena.reset_staging()
  arena.set_staging_blocks(list(range(1, 1 + arena.max_blocks)))
  for t in arena.staging_swa_k + arena.staging_swa_v:
    t.assign(Tensor.zeros_like(t)).realize()

def _make_model(cfg: Inkling2TextConfig, seed: int):
  model = _populate_random_model(cfg, quantized_experts=False, seed=seed)
  for l in model.model.layers: l.mlp.moe_token_chunk = 512
  return model

def _ref_run(model, cfg: Inkling2TextConfig, tokens: list[int], *, block_size: int = 64, kv_dtype=dtypes.float32) -> tuple[np.ndarray, Snapshot]:
  arena = _make_staging_arena(cfg, len(tokens), block_size=block_size, kv_dtype=kv_dtype)
  logits = model(Tensor([tokens], dtype=dtypes.int32, device=model.device), cache=arena, last_token_only=True, staging=True).numpy()[0, 0]
  return logits, arena.take_snapshot(staging=True)

@pytest.fixture(scope="module")
def shared_env():
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=64, rel_extent=64)
  model = _make_model(cfg, seed=19)
  a_f32_full = _make_staging_arena(cfg, 1100, kv_dtype=dtypes.float32)
  r_f32_full = PrefillRunner(model, a_f32_full, skip_last_layer=False)
  a_f32_skip = _make_staging_arena(cfg, 1100, kv_dtype=dtypes.float32)
  r_f32_skip = PrefillRunner(model, a_f32_skip, skip_last_layer=True)
  a_fp8_skip = _make_staging_arena(cfg, 1100, kv_dtype=dtypes.fp8e4m3)
  r_fp8_skip = PrefillRunner(model, a_fp8_skip, skip_last_layer=True)
  return cfg, model, (a_f32_full, r_f32_full), (a_f32_skip, r_f32_skip), (a_fp8_skip, r_fp8_skip)

@pytest.mark.parametrize("total", [1, 7, 8, 127, 128, 129, 511, 512, 513, 519, 520, 1100])
def test_plan_lengths(total: int) -> None:
  chunks = list(plan(0, total))
  assert chunks
  cursor = 0
  for i, (pos, n, cs, is_final) in enumerate(chunks):
    assert pos == cursor
    assert cs in (128, 512)
    assert 1 <= n <= cs
    assert is_final == (i == len(chunks) - 1)
    cursor += n
  assert cursor == total
  if len(chunks) > 1:
    assert chunks[-1][1] >= 8

def test_plan_with_cut() -> None:
  c1 = list(plan(0, 1100, cut=512))
  assert c1 == [(0, 512, 512, True), (512, 512, 512, False), (1024, 76, 128, True)]

  c2 = list(plan(0, 1000, cut=513))
  assert c2[0] == (0, 504, 512, False)
  assert c2[1] == (504, 9, 128, True)
  assert c2[2] == (513, 487, 512, True)

  c3 = list(plan(512, 1100, cut=512))
  assert c3 == [(512, 512, 512, False), (1024, 76, 128, True)]

  assert list(plan(0, 519)) == [(0, 504, 512, False), (504, 15, 128, True)]
  assert list(plan(0, 520)) == [(0, 512, 512, False), (512, 8, 128, True)]
  assert list(plan(0, 513)) == [(0, 504, 512, False), (504, 9, 128, True)]
  assert list(plan(0, 200, chunk_sizes=(128,))) == [(0, 128, 128, False), (128, 72, 128, True)]

def test_plan_cut() -> None:
  assert plan_cut(0, None, 1000) is None
  assert plan_cut(0, 520, 1000) == 512
  assert plan_cut(0, 255, 1000) is None
  assert plan_cut(0, 256, 1000) == 256
  assert plan_cut(256, 511, 1000) is None
  assert plan_cut(256, 512, 1000) == 512
  assert plan_cut(0, 520, 512) is None
  assert plan_cut(0, 512, 512) is None
  assert plan_cut(0, 512, 513) == 512
  assert plan_cut(0, 130, 500, block_size=64, min_savings=128) == 128

def test_prefill_runner_num_graphs(shared_env) -> None:
  _, _, (_, r_f32_full), (_, r_f32_skip), (_, r_fp8_skip) = shared_env
  assert r_f32_full.num_graphs == 18
  assert r_f32_skip.num_graphs == 18
  assert r_fp8_skip.num_graphs == 18

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
@pytest.mark.parametrize("length", [1, 7, 8, 127, 129, 511, 513, 1100])
def test_prefill_parity_lengths(shared_env, kv_dtype, length: int) -> None:
  cfg, model, _, (a_f32_skip, r_f32_skip), (a_fp8_skip, r_fp8_skip) = shared_env
  arena, runner = (a_f32_skip, r_f32_skip) if kv_dtype == dtypes.float32 else (a_fp8_skip, r_fp8_skip)
  tokens = np.random.default_rng(1000 + length).integers(0, cfg.unpadded_vocab_size, size=length).tolist()

  _reset_staging_full(arena)
  got_logits = runner.prefill(tokens).numpy()[0, 0]
  got_snap = arena.take_snapshot(staging=True)

  ref_logits, ref_snap = _ref_run(model, cfg, tokens, kv_dtype=kv_dtype)
  if kv_dtype == dtypes.float32:
    assert float(np.max(np.abs(got_logits - ref_logits))) < 1e-4
    _assert_snap_close(got_snap, ref_snap, atol=1e-4)
    if length <= 513:
      uncached = model(Tensor([tokens], dtype=dtypes.int32, device=model.device), cache=None, last_token_only=True).numpy()[0, 0]
      assert float(np.max(np.abs(got_logits - uncached))) < 1e-4
  else:
    # FP8 is discrete: a 1-ULP float32 reduction order diff (padded W+C vs unpadded C) can flip an FP8 rounding boundary.
    assert np.all(np.isfinite(got_logits))
    for c_idx in range(4):
      assert np.allclose(got_snap.conv[0][c_idx], ref_snap.conv[0][c_idx], atol=1e-4)
    cos = float(np.dot(got_logits, ref_logits) / (np.linalg.norm(got_logits) * np.linalg.norm(ref_logits) + 1e-12))
    assert cos > 0.90, f"fp8 cosine={cos} max_diff={float(np.max(np.abs(got_logits - ref_logits)))}"

@pytest.mark.parametrize("length", [1, 7, 8, 127, 129, 511, 513])
def test_prefill_skip_last_layer_parity(shared_env, length: int) -> None:
  cfg, _, (a_full, r_full), (a_skip, r_skip), _ = shared_env
  tokens = np.random.default_rng(3000 + length).integers(0, cfg.unpadded_vocab_size, size=length).tolist()

  _reset_staging_full(a_full)
  logits_full = r_full.prefill(tokens).numpy()[0, 0]
  snap_full = a_full.take_snapshot(staging=True)

  _reset_staging_full(a_skip)
  logits_skip = r_skip.prefill(tokens).numpy()[0, 0]
  snap_skip = a_skip.take_snapshot(staging=True)

  assert float(np.max(np.abs(logits_skip - logits_full))) < 1e-4
  _assert_snap_close(snap_skip, snap_full, atol=1e-4)

  last_l = len(cfg.logical_schedule()) - 1
  for c_idx in (0, 1, 2, 3):
    assert np.allclose(snap_skip.conv[last_l][c_idx], snap_full.conv[last_l][c_idx], atol=1e-4)

def test_prefill_skip_last_layer_with_cut_snapshot(shared_env) -> None:
  cfg, model, _, (arena, runner), _ = shared_env
  tokens = np.random.default_rng(4000).integers(0, cfg.unpadded_vocab_size, size=700).tolist()

  _reset_staging_full(arena)
  cut = 512
  for p, n, cs, is_final in plan(0, cut, cut):
    st = runner.prepare_chunk(tokens[p : p + n], chunk_size=cs, is_final=is_final)
    for s in range(runner.num_slices): runner.run_slice(st, s)
    runner.finish_chunk(st)
  snap_cut = arena.take_snapshot(staging=True)

  _, ref_cut_snap = _ref_run(model, cfg, tokens[:cut], kv_dtype=dtypes.float32)
  _assert_snap_close(snap_cut, ref_cut_snap, atol=1e-4)

  logits_700 = runner.prefill(tokens[cut:]).numpy()[0, 0]
  snap_700 = arena.take_snapshot(staging=True)
  ref_700_logits, ref_700_snap = _ref_run(model, cfg, tokens, kv_dtype=dtypes.float32)
  assert float(np.max(np.abs(logits_700 - ref_700_logits))) < 1e-4
  _assert_snap_close(snap_700, ref_700_snap, atol=1e-4)

  # Resume from cut=512 with a 3-token tail (<7 tokens, exercises Mode C fallback with saved conv state)
  _reset_staging_full(arena)
  arena.load_snapshot_to_staging(snap_cut, list(range(1, 1 + arena.max_blocks)))
  l_short = runner.prefill(tokens[cut : cut + 3]).numpy()[0, 0]
  ref_short_logits, ref_short_snap = _ref_run(model, cfg, tokens[: cut + 3], kv_dtype=dtypes.float32)
  assert float(np.max(np.abs(l_short - ref_short_logits))) < 1e-4
  _assert_snap_close(arena.take_snapshot(staging=True), ref_short_snap, atol=1e-4)
