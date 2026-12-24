from __future__ import annotations

import numpy as np
import pytest
from tinygrad import Tensor, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.engine.decode import DecodeRunner
from tiny_inkling.engine.engine import Engine, RequestStatus
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.engine.kv_manager import KVManager
from tests.test_model_parity import _populate_random_model

def _make_model(cfg: Inkling2TextConfig, *, seed: int = 31, router_margin: bool = False):
  model = _populate_random_model(cfg, quantized_experts=False, seed=seed)
  for l in model.model.layers:
    l.mlp.moe_token_chunk = 512
    if router_margin:
      margin = np.arange(cfg.n_routed_experts, dtype=np.float32) * 1.5
      l.mlp.gate_bias = (l.mlp.gate_bias + Tensor(margin)).realize()
  return model

def test_decode_buckets() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _make_model(cfg, seed=1)
  for max_slots, exp in ((1, (1,)), (2, (1, 2)), (4, (1, 2, 4)), (6, (1, 2, 4, 6)), (8, (1, 2, 4, 8))):
    arena = KVArena(cfg, max_slots=max_slots, num_blocks=max_slots + 2, block_size=4, kv_dtype=dtypes.float32)
    dec = DecodeRunner(model, arena)
    assert dec.buckets == exp and dec.num_graphs == len(exp)
  arena8 = KVArena(cfg, max_slots=8, num_blocks=10, block_size=4, kv_dtype=dtypes.float32)
  dec8 = DecodeRunner(model, arena8)
  assert [dec8.bucket_for(i) for i in range(1, 9)] == [1, 2, 4, 4, 8, 8, 8, 8]
  with pytest.raises(ValueError): DecodeRunner(model, arena8, batch_buckets=(1, 16))
  with pytest.raises(ValueError): dec8.bucket_for(9)

@pytest.mark.parametrize("kv_dtype", [dtypes.float32, dtypes.fp8e4m3])
def test_decode_runner_max_slots_captured_parity(kv_dtype) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _make_model(cfg, seed=31, router_margin=(kv_dtype == dtypes.fp8e4m3))
  arena = KVArena(cfg, max_slots=4, num_blocks=20, block_size=4, kv_dtype=kv_dtype)
  mgr = KVManager(arena, headroom_blocks=0)
  dec = DecodeRunner(model, arena, batch_buckets=(4,), return_logits=True)
  assert dec.num_graphs == 1

  p0 = [3, 17, 5, 42, 99]
  p2 = [8, 61, 4, 23, 12, 7, 19]
  r0_id = mgr.submit(p0, max_new_tokens=10)
  r1_id = mgr.submit([1, 2, 3], max_new_tokens=2)
  r2_id = mgr.submit(p2, max_new_tokens=10)

  # Place r0 in slot 0, r1 in slot 1, r2 in slot 2, then cancel r1 so slots {0, 2} are active and {1, 3} are idle
  r0 = mgr.admit(r0_id); assert r0 is not None and r0.slot == 0
  l0 = mgr.prefill(model, r0, chunk_size=8).numpy()[0, 0]
  r1 = mgr.admit(r1_id); assert r1 is not None and r1.slot == 1
  mgr.prefill(model, r1, chunk_size=8)
  r2 = mgr.admit(r2_id); assert r2 is not None and r2.slot == 2
  l2 = mgr.prefill(model, r2, chunk_size=8).numpy()[0, 0]
  mgr.cancel(r1_id)

  seq0 = list(p0) + [int(np.argmax(l0))]
  seq2 = list(p2) + [int(np.argmax(l2))]

  # 8 captured steps: wraps cursor past W=6 and grows n_blocks across block_size=4 boundaries
  if kv_dtype == dtypes.fp8e4m3:
    ref_arena = KVArena(cfg, max_slots=4, num_blocks=20, block_size=4, kv_dtype=kv_dtype)
    ref_mgr = KVManager(ref_arena, headroom_blocks=0)
    rr0 = ref_mgr.admit(ref_mgr.submit(p0, max_new_tokens=10)); assert rr0 is not None
    ref_mgr.prefill(model, rr0, chunk_size=8)
    rr1_id = ref_mgr.submit([1, 2, 3], max_new_tokens=2)
    rr1 = ref_mgr.admit(rr1_id); assert rr1 is not None
    ref_mgr.prefill(model, rr1, chunk_size=8)
    rr2 = ref_mgr.admit(ref_mgr.submit(p2, max_new_tokens=10)); assert rr2 is not None
    ref_mgr.prefill(model, rr2, chunk_size=8)
    ref_mgr.cancel(rr1_id)

  for _ in range(8):
    mgr.prepare_decode_step()
    logits = dec.run([seq0[-1], 0, seq2[-1], 0]).numpy()
    r0.pos += 1; r2.pos += 1
    ref0 = model(Tensor([seq0], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
    ref2 = model(Tensor([seq2], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]
    if kv_dtype == dtypes.float32:
      assert float(np.max(np.abs(logits[0] - ref0))) < 1e-4
      assert float(np.max(np.abs(logits[2] - ref2))) < 1e-4
      seq0.append(int(np.argmax(logits[0])))
      seq2.append(int(np.argmax(logits[2])))
    else:
      uncap = ref_mgr.step_decode(model, {rr0.req_id: seq0[-1], rr2.req_id: seq2[-1]})
      assert float(np.max(np.abs(logits[0] - uncap[rr0.req_id].numpy()))) < 1e-4
      assert float(np.max(np.abs(logits[2] - uncap[rr2.req_id].numpy()))) < 1e-4
      cos0 = float(np.dot(logits[0], ref0) / (np.linalg.norm(logits[0]) * np.linalg.norm(ref0)))
      cos2 = float(np.dot(logits[2], ref2) / (np.linalg.norm(logits[2]) * np.linalg.norm(ref2)))
      assert cos0 > 0.85 and cos2 > 0.85, f"fp8 decode cos=({cos0:.4f}, {cos2:.4f})"
      seq0.append(int(np.argmax(ref0)))
      seq2.append(int(np.argmax(ref2)))

def test_decode_runner_power_of_two_buckets_dynamic_slots() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _make_model(cfg, seed=47)
  arena = KVArena(cfg, max_slots=4, num_blocks=24, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=0)
  dec = DecodeRunner(model, arena)
  assert dec.buckets == (1, 2, 4)

  prompts = {
    0: [3, 17, 5, 42, 99],
    1: [8, 61, 4, 23, 12, 7],
    2: [11, 29, 7, 53, 19, 88, 2],
  }
  r0 = mgr.admit(mgr.submit(prompts[0], max_new_tokens=6)); assert r0 is not None and r0.slot == 0
  t0 = int(np.argmax(mgr.prefill(model, r0, chunk_size=8).numpy()[0, 0]))
  gen: dict[int, list[int]] = {0: [t0]}

  # 1 active slot -> B=1 bucket
  assert dec.bucket_for(mgr.active_batch_size()) == 1
  for _ in range(2):
    r0.generated_ids.append(gen[0][-1])
    mgr.prepare_decode_step()
    out = dec.step([gen[0][-1]])
    r0.pos += 1
    gen[0].append(out[0])

  # Add slot 1 -> B=2 bucket
  r1 = mgr.admit(mgr.submit(prompts[1], max_new_tokens=5)); assert r1 is not None and r1.slot == 1
  gen[1] = [int(np.argmax(mgr.prefill(model, r1, chunk_size=8).numpy()[0, 0]))]
  assert dec.bucket_for(mgr.active_batch_size()) == 2
  for _ in range(2):
    r0.generated_ids.append(gen[0][-1]); r1.generated_ids.append(gen[1][-1])
    mgr.prepare_decode_step()
    out = dec.step([gen[0][-1], gen[1][-1]])
    r0.pos += 1; r1.pos += 1
    gen[0].append(out[0]); gen[1].append(out[1])

  # Add slot 2, finish slot 1 (leaving sparse slots {0, 2}) -> B=4 bucket without compaction
  r2 = mgr.admit(mgr.submit(prompts[2], max_new_tokens=4)); assert r2 is not None and r2.slot == 2
  gen[2] = [int(np.argmax(mgr.prefill(model, r2, chunk_size=8).numpy()[0, 0]))]
  mgr.finish(r1.req_id)
  assert mgr.active_batch_size() == 3 and dec.bucket_for(3) == 4
  for _ in range(3):
    r0.generated_ids.append(gen[0][-1]); r2.generated_ids.append(gen[2][-1])
    mgr.prepare_decode_step()
    out = dec.step([gen[0][-1], 0, gen[2][-1]])
    r0.pos += 1; r2.pos += 1
    gen[0].append(out[0]); gen[2].append(out[2])

  for k, toks in gen.items():
    ref = model.generate_greedy(prompts[k], max_new_tokens=len(toks), kv_dtype=dtypes.float32, stop_on_eos=False)
    assert toks == ref

def test_engine_preemption_during_decode_no_duplicate_token() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _make_model(cfg, seed=88)
  # 5 blocks total: block 0 dummy + 4 allocatable blocks (block_size=4).
  # p1 (7 tok = 2 blks) + p2 (8 tok = 2 blks) -> 0 free blocks once both enter DECODING.
  # Next decode crosses pos=8 for r1 (oldest) -> preempts newest r2 AFTER r2's emitted token is appended!
  arena = KVArena(cfg, max_slots=2, num_blocks=5, block_size=4, kv_dtype=dtypes.float32)
  mgr = KVManager(arena, headroom_blocks=0)
  eng = Engine(model, arena, mgr, slices_per_step=8, chunk_sizes=(128,), stop_on_eos=False)

  p1 = [1, 2, 3, 4, 9, 10, 11]
  p2 = [5, 6, 7, 8, 13, 14, 15, 16]
  r1 = eng.submit(p1, max_new_tokens=4)
  r2 = eng.submit(p2, max_new_tokens=4)

  emitted_log: dict[int, list[int]] = {r1: [], r2: []}
  saw_preempt = False
  for _ in range(40):
    if not eng.has_work(): break
    em = eng.step()
    for rid, tok in em.items(): emitted_log[rid].append(tok)
    if eng.status(r2) == RequestStatus.WAITING and len(emitted_log[r2]) > 0:
      saw_preempt = True
      assert mgr.requests[r2].generated_ids == emitted_log[r2]

  assert saw_preempt
  ref1 = model.generate_greedy(p1, max_new_tokens=4, kv_dtype=dtypes.float32, stop_on_eos=False)
  ref2 = model.generate_greedy(p2, max_new_tokens=4, kv_dtype=dtypes.float32, stop_on_eos=False)
  assert mgr.requests[r1].generated_ids == ref1 and emitted_log[r1] == ref1
  assert mgr.requests[r2].generated_ids == ref2 and emitted_log[r2] == ref2
