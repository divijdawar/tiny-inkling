from __future__ import annotations

import math

import numpy as np
from tinygrad import Tensor, dtypes

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.model.inkling2 import DynamicShortConv, Inkling2ForCausalLM, StaticShortConv, l2_clip, log_scale, situ, softcap
from tiny_inkling.weights.quant import DenseExpertWeight, MXFP8ExpertWeight, NVFP4ExpertWeight, quantize_to_mxfp8, quantize_to_nvfp4

def _populate_random_model(cfg: Inkling2TextConfig, *, quantized_experts: bool = True, seed: int = 123) -> Inkling2ForCausalLM:
  rng = np.random.default_rng(seed)
  t = lambda s, sc=0.08, off=0.0: Tensor(rng.normal(0.0, sc, size=s).astype(np.float32) + off, dtype=dtypes.float32).realize()
  model = Inkling2ForCausalLM(cfg, dtype=dtypes.float32, moe_token_chunk=4)
  lm = model.model
  lm.embed_weight = t((cfg.vocab_size, cfg.hidden_size), 0.3)
  lm.embed_norm.weight = t((cfg.hidden_size,), 0.2, 1.0)
  lm.norm.weight = t((cfg.hidden_size,), 0.2, 1.0)
  lm.final_input.query = t((cfg.hidden_size,), 0.2)
  lm.message_input.query = t((cfg.num_loop_layers, 4, cfg.hidden_size), 0.2)
  model.lm_head_weight = t((cfg.unpadded_vocab_size, cfg.hidden_size), 0.15)

  for i, layer in enumerate(lm.layers):
    if layer.attention_input is not None: layer.attention_input.query = t(layer.attention_input.query.shape, 0.2)
    layer.mlp_input.query = t(layer.mlp_input.query.shape, 0.2)
    if layer.is_sliding:
      layer.input_layernorm.weight = t((cfg.hidden_size,), 0.1, 1.0)
    else:
      layer.q_input_layernorm.weight = t((cfg.hidden_size,), 0.1, 1.0)
      layer.k_input_layernorm.weight = t((cfg.hidden_size,), 0.1, 1.0)
      layer.v_input_layernorm.weight = t((cfg.hidden_size,), 0.1, 1.0)
    layer.post_attention_layernorm.weight = t((cfg.hidden_size,), 0.1, 1.0)
    layer.post_attention_conv.weight = t(layer.post_attention_conv.weight.shape, 0.25)
    layer.post_mlp_conv.weight = t(layer.post_mlp_conv.weight.shape, 0.25)

    attn = layer.self_attn
    attn.q_proj_weight = t(attn.q_proj_weight.shape, 0.1)
    attn.k_proj_weight = t(attn.k_proj_weight.shape, 0.1)
    attn.v_proj_weight = t(attn.v_proj_weight.shape, 0.1)
    attn.o_proj_weight = t(attn.o_proj_weight.shape, 0.1)
    attn.gate_attn_weight = t(attn.gate_attn_weight.shape, 0.1)
    attn.sink_proj_weight = t(attn.sink_proj_weight.shape, 0.2)
    attn.q_l2_scale = t(attn.q_l2_scale.shape, 0.1, 1.0)
    attn.rel_bias.linear_weight = t(attn.rel_bias.linear_weight.shape, 0.1)
    attn.rel_bias.l2_scale = t(attn.rel_bias.l2_scale.shape, 0.1, 1.0)
    attn.rel_bias.proj = t(attn.rel_bias.proj.shape, 0.1)
    if isinstance(attn.k_sconv, StaticShortConv):
      attn.k_sconv.weight = t(attn.k_sconv.weight.shape, 0.25)
      attn.v_sconv.weight = t(attn.v_sconv.weight.shape, 0.25)
    else:
      attn.k_sconv.static_weight, attn.k_sconv.weight_proj = t(attn.k_sconv.static_weight.shape, 0.25), t(attn.k_sconv.weight_proj.shape, 0.1)
      attn.v_sconv.static_weight, attn.v_sconv.weight_proj = t(attn.v_sconv.static_weight.shape, 0.25), t(attn.v_sconv.weight_proj.shape, 0.1)
    if layer.is_loop_layer:
      for g in (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate, layer.mlp_message_gate):
        g.down_weight, g.forget_weight, g.gain_weight = t(g.down_weight.shape, 0.1), t(g.forget_weight.shape, 0.15), t(g.gain_weight.shape, 0.15)
    layer.mlp.gate_weight, layer.mlp.gate_bias = t(layer.mlp.gate_weight.shape, 0.2), t(layer.mlp.gate_bias.shape, 0.05)

    w13 = rng.normal(0.0, 0.1, size=(cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size)).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, size=(cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size)).astype(np.float32)
    if quantized_experts and i < cfg.num_hidden_layers - 2:
      for attr, w, il in (("w13", w13, True), ("w2", w2, False)):
        wu, su, am, dn = quantize_to_nvfp4(w)
        setattr(layer.mlp, attr, NVFP4ExpertWeight(Tensor(wu, dtype=dtypes.uint8), Tensor(su, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3), Tensor(am), Tensor(dn), il))
    elif quantized_experts:
      for attr, w, il in (("w13", w13, True), ("w2", w2, False)):
        wf, se = quantize_to_mxfp8(w)
        setattr(layer.mlp, attr, MXFP8ExpertWeight(Tensor(wf, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3), Tensor(se, dtype=dtypes.uint8), il))
    else:
      layer.mlp.w13, layer.mlp.w2 = DenseExpertWeight(Tensor(w13), True), DenseExpertWeight(Tensor(w2), False)
  return model

def test_primitive_ops_parity() -> None:
  rng = np.random.default_rng(9)
  x = rng.normal(0.0, 5.0, size=(2, 4, 16)).astype(np.float32)
  assert np.allclose(situ(Tensor(x), 4.0).numpy(), 4.0 * np.tanh(x / 4.0) / (1.0 + np.exp(-x)), atol=1e-5)
  assert np.allclose(softcap(Tensor(x), 25.0).numpy(), 25.0 * np.tanh(x / 25.0), atol=1e-5)
  assert np.allclose(l2_clip(Tensor(x), 8.0).numpy(), x * np.minimum(8.0 / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6), 1.0), atol=1e-5)
  pos = np.array([[0, 3, 7, 15]], dtype=np.int32)
  x4 = rng.normal(size=(1, 4, 2, 8)).astype(np.float32)
  tau = 1.0 + 0.1 * np.log(np.maximum((pos.astype(np.float32) + 1.0) / 4.0, 1.0))
  assert np.allclose(log_scale(Tensor(x4), Tensor(pos), 4, 0.1).numpy(), x4 * tau[..., None, None], atol=1e-6)

def test_dynamic_short_conv_exact_lag() -> None:
  rng = np.random.default_rng(17)
  b, t_len, h_kv, hd, k, hidden = 1, 6, 2, 4, 4, 8
  c = h_kv * hd
  conv = DynamicShortConv(c, hidden, h_kv, k, 0, dtypes.float32)
  stat_w, proj_w = rng.normal(size=(k, c)).astype(np.float32), rng.normal(size=(h_kv * k, hidden)).astype(np.float32)
  conv.static_weight, conv.weight_proj = Tensor(stat_w), Tensor(proj_w)
  x, dyn_in = rng.normal(size=(b, t_len, c)).astype(np.float32), rng.normal(size=(b, t_len, hidden)).astype(np.float32)
  got = conv(Tensor(x), Tensor(dyn_in)).numpy()
  dyn_w, stat_h = (dyn_in @ proj_w.T).reshape(b, t_len, h_kv, k), stat_w.T.reshape(h_kv, hd, k)
  ref = np.zeros_like(x)
  for ti in range(t_len):
    acc = sum(
      x[:, ti - lag, :].reshape(b, h_kv, hd) * (stat_h[None, :, :, lag] + dyn_w[:, ti, :, None, lag])
      for lag in range(k) if ti - lag >= 0
    )
    ref[:, ti, :] = (acc.reshape(b, c) + x[:, ti, :]) / math.sqrt(2 * k + 1)
  assert np.allclose(got, ref, atol=1e-5)

def test_prefill_chunked_and_decode_exact_equivalence() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _populate_random_model(cfg, quantized_experts=True, seed=77)
  tokens = [3, 17, 5, 42, 99, 12, 8, 61, 4, 23]

  logits_uncached = model(Tensor([tokens], dtype=dtypes.int32), cache=None).numpy()
  cache = model.create_cache(batch_size=1, max_full_tokens=24, block_size=4, kv_dtype=dtypes.float32)
  chunks = [model(Tensor([tokens[:5]], dtype=dtypes.int32), cache=cache).numpy(), model(Tensor([tokens[5:8]], dtype=dtypes.int32), cache=cache).numpy()]
  chunks += [model(Tensor([[tok]], dtype=dtypes.int32), cache=cache).numpy() for tok in tokens[8:]]
  logits_cached = np.concatenate(chunks, axis=1)
  assert float(np.max(np.abs(logits_uncached - logits_cached))) < 1e-4
  assert np.array_equal(np.argmax(logits_uncached, axis=-1), np.argmax(logits_cached, axis=-1))

  prompt = [3, 17, 5, 42, 99]
  greedy_cached = model.generate_greedy(prompt, max_new_tokens=3, kv_dtype=dtypes.float32, stop_on_eos=False)
  seq, greedy_uncached = list(prompt), []
  for _ in range(3):
    nxt = int(np.argmax(model(Tensor([seq], dtype=dtypes.int32), cache=None, last_token_only=True).numpy()[0, 0]))
    greedy_uncached.append(nxt)
    seq.append(nxt)
  assert greedy_cached == greedy_uncached

def test_fp8_kv_cache_high_cosine_parity() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _populate_random_model(cfg, quantized_experts=True, seed=99)
  # Ensure router top-k doesn't flip on 2.9% FP8 KV rounding noise in an untrained random model
  margin = np.arange(cfg.n_routed_experts, dtype=np.float32) * 1.5
  for l in model.model.layers: l.mlp.gate_bias = (l.mlp.gate_bias + Tensor(margin)).realize()
  tokens = [4, 11, 27, 8, 63, 15, 2, 41]
  c_f32 = model.create_cache(batch_size=1, max_full_tokens=24, block_size=4, kv_dtype=dtypes.float32)
  c_fp8 = model.create_cache(batch_size=1, max_full_tokens=24, block_size=4, kv_dtype=dtypes.fp8e4m3)
  model(Tensor([tokens[:-1]], dtype=dtypes.int32), cache=c_f32)
  model(Tensor([tokens[:-1]], dtype=dtypes.int32), cache=c_fp8)
  l_f32 = model(Tensor([[tokens[-1]]], dtype=dtypes.int32), cache=c_f32).numpy().reshape(-1)
  l_fp8 = model(Tensor([[tokens[-1]]], dtype=dtypes.int32), cache=c_fp8).numpy().reshape(-1)
  cos = float(np.dot(l_f32, l_fp8) / (np.linalg.norm(l_f32) * np.linalg.norm(l_fp8)))
  assert cos > 0.95, f"FP8 KV cosine similarity too low: {cos}"

def test_cross_pass_loop_messages_are_active() -> None:
  cfg = Inkling2TextConfig.tiny_for_testing(sliding_window_size=6, rel_extent=6)
  model = _populate_random_model(cfg, quantized_experts=False, seed=55)
  ids = Tensor([[1, 2, 3, 4]], dtype=dtypes.int32)
  out_base = model(ids).numpy()
  for phys in range(cfg.loop_core_start, cfg.loop_core_end):
    layer = model.model.layers[phys]
    for g in (layer.q_message_gate, layer.k_message_gate, layer.v_message_gate, layer.mlp_message_gate):
      g.gain_weight, g.forget_weight = Tensor.zeros_like(g.gain_weight), Tensor.zeros_like(g.forget_weight)
  assert not np.allclose(out_base, model(ids).numpy(), atol=1e-4)
