from __future__ import annotations

from pathlib import Path

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.nn.state import safe_save

from tiny_inkling.config import Inkling2TextConfig
from tiny_inkling.model.inkling2 import Inkling2ForCausalLM
from tiny_inkling.weights.loader import load_inkling2_weights
from tiny_inkling.weights.quant import (
  E2M1_VALUES, MXFP8ExpertWeight, NVFP4ExpertWeight,
  dequantize_mxfp8, dequantize_nvfp4, quantize_to_mxfp8, quantize_to_nvfp4,
)

def _np_ref_nvfp4(w_u8: np.ndarray, s_f32: np.ndarray, amax: np.ndarray, denom: np.ndarray) -> np.ndarray:
  lut = np.array(E2M1_VALUES, dtype=np.float32)
  vals = np.stack([lut[w_u8 & 0xF], lut[w_u8 >> 4]], axis=-1).reshape(*s_f32.shape, 16)
  factor = (amax.astype(np.float32) / denom.astype(np.float32))[:, None, None, None]
  return (vals * s_f32[..., None] * factor).reshape(w_u8.shape[0], w_u8.shape[1], w_u8.shape[2] * 2)

def test_nvfp4_bit_exact() -> None:
  w = np.random.default_rng(7).normal(0.0, 0.4, size=(4, 32, 64)).astype(np.float32)
  w_u8, s_u8, amax, denom = quantize_to_nvfp4(w)
  w_u8[0, 0, 0], w_u8[0, 0, 1] = (15 << 4) | 8, (7 << 4) | 0
  s_tg = Tensor(s_u8, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3)
  ref = _np_ref_nvfp4(w_u8, s_tg.cast(dtypes.float32).numpy(), amax, denom)
  got = dequantize_nvfp4(Tensor(w_u8, dtype=dtypes.uint8), s_tg, Tensor(amax), Tensor(denom), dtypes.float32).numpy()
  assert np.allclose(got, ref, atol=0.0, rtol=0.0)

def test_mxfp8_bit_exact() -> None:
  w = np.random.default_rng(11).normal(0.0, 2.0, size=(4, 32, 64)).astype(np.float32)
  w_fp8_u8, s_e8m0 = quantize_to_mxfp8(w)
  w_tg = Tensor(w_fp8_u8, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3)
  ref = (w_tg.cast(dtypes.float32).numpy().reshape(4, 32, 2, 32) * np.exp2(s_e8m0.astype(np.float32) - 127.0)[..., None]).reshape(4, 32, 64)
  got = dequantize_mxfp8(w_tg, Tensor(s_e8m0, dtype=dtypes.uint8), dtypes.float32).numpy()
  assert np.allclose(got, ref, atol=0.0, rtol=0.0)

def test_interleaved_w13_matches_hf_interleave() -> None:
  rng = np.random.default_rng(13)
  e, inter, h = 4, 16, 32
  w13 = rng.normal(0.0, 0.2, size=(e, 2 * inter, h)).astype(np.float32)
  x = rng.normal(0.0, 1.0, size=(e, h)).astype(np.float32)
  w13_hf = w13.reshape(e, inter, 2, h).transpose(0, 2, 1, 3).reshape(e, 2 * inter, h)
  gate_hf, up_hf = np.split(np.einsum("eh,erh->er", x, w13_hf), 2, axis=-1)
  pair = np.einsum("eh,erh->er", x, w13).reshape(e, inter, 2)
  assert np.allclose(pair[..., 0], gate_hf, atol=1e-6) and np.allclose(pair[..., 1], up_hf, atol=1e-6)

def _write_synthetic_checkpoint(path: Path, cfg: Inkling2TextConfig, seed: int = 42) -> None:
  rng = np.random.default_rng(seed)
  rand = lambda s, sc=0.05: rng.normal(0.0, sc, size=s).astype(np.float32)
  tensors: dict[str, np.ndarray | Tensor] = {
    "model.llm.embed.weight": rand((cfg.vocab_size, cfg.hidden_size)),
    "model.llm.embed_norm.weight": np.ones(cfg.hidden_size, dtype=np.float32),
    "model.llm.norm.weight": np.ones(cfg.hidden_size, dtype=np.float32),
    "model.llm.unembed.weight": rand((cfg.vocab_size, cfg.hidden_size)),
    "model.llm.attn_res.output_query": rand((cfg.hidden_size,)),
    "model.llm.middle_cycle_cross_pass_queries": rand((2 * cfg.num_loop_layers, cfg.hidden_size)),
    "model.llm.middle_cycle_cross_pass_kv_queries": rand((2 * cfg.num_loop_layers, cfg.hidden_size)),
    "model.visual.proj_in.weight": rand((cfg.hidden_size, 16)),
  }
  for i in range(cfg.num_hidden_layers):
    sl = cfg.is_sliding_layer(i)
    if i > 0: tensors[f"model.llm.attn_res.attn_queries.{i - 1}"] = rand((cfg.hidden_size,) if sl else (3, cfg.hidden_size))
    tensors[f"model.llm.attn_res.mlp_queries.{i}"] = rand((cfg.hidden_size,))
    pfx = f"model.llm.layers.{i}"
    nh = cfg.swa_num_attention_heads if sl else cfg.num_attention_heads
    nkv = cfg.swa_num_key_value_heads if sl else cfg.num_key_value_heads
    hd = cfg.swa_head_dim if sl else cfg.head_dim
    rext = cfg.sliding_window_size if sl else cfg.rel_extent
    if sl:
      tensors[f"{pfx}.attn_norm.weight"] = np.ones(cfg.hidden_size, dtype=np.float32)
      tensors[f"{pfx}.attn.k_sconv.weight"] = rand((nkv * hd, 1, cfg.sconv_kernel_size))
      tensors[f"{pfx}.attn.v_sconv.weight"] = rand((nkv * hd, 1, cfg.sconv_kernel_size))
    else:
      for k in ("q", "k", "v"): tensors[f"{pfx}.{k}_input_norm.weight"] = np.ones(cfg.hidden_size, dtype=np.float32)
      for kv in ("k", "v"):
        tensors[f"{pfx}.attn.{kv}_sconv.static_w"] = rand((cfg.sconv_kernel_size, nkv * hd))
        tensors[f"{pfx}.attn.{kv}_sconv.weight_proj"] = rand((nkv * cfg.sconv_kernel_size, cfg.hidden_size))
    tensors[f"{pfx}.mlp_norm.weight"] = np.ones(cfg.hidden_size, dtype=np.float32)
    tensors[f"{pfx}.attn_sconv.weight"] = rand((cfg.hidden_size, 1, cfg.sconv_kernel_size))
    tensors[f"{pfx}.mlp_sconv.weight"] = rand((cfg.hidden_size, 1, cfg.sconv_kernel_size))
    tensors[f"{pfx}.attn.wq_du.weight"] = rand((nh * hd, cfg.hidden_size))
    tensors[f"{pfx}.attn.wk_dv.weight"] = rand((nkv * hd, cfg.hidden_size))
    tensors[f"{pfx}.attn.wv_dv.weight"] = rand((nkv * hd, cfg.hidden_size))
    tensors[f"{pfx}.attn.wo_ud.weight"] = rand((cfg.hidden_size, nh * hd))
    tensors[f"{pfx}.attn.gate_attn.weight"] = rand((nh * hd, cfg.hidden_size))
    tensors[f"{pfx}.attn.attn_sink_proj.weight"] = rand((nh, cfg.hidden_size))
    tensors[f"{pfx}.attn.q_l2_clip.scale"] = np.ones((nh, hd), dtype=np.float32)
    tensors[f"{pfx}.attn.wr_du.weight"] = rand((nh * cfg.d_rel, cfg.hidden_size))
    tensors[f"{pfx}.attn.rel_l2_clip.scale"] = np.ones((nh, cfg.d_rel), dtype=np.float32)
    tensors[f"{pfx}.attn.rel_logits_proj.proj"] = rand((cfg.d_rel, rext))
    if cfg.is_loop_layer(i):
      for c in ("attn", "k", "v", "mlp"):
        tensors[f"{pfx}.controllers.{c}.down_weight"] = rand((cfg.loop_gate_rank, 2 * cfg.hidden_size))
        tensors[f"{pfx}.controllers.{c}.forget_weight"] = rand((cfg.hidden_size, cfg.loop_gate_rank))
        tensors[f"{pfx}.controllers.{c}.gain_weight"] = rand((cfg.hidden_size, cfg.loop_gate_rank))
    tensors[f"{pfx}.mlp.gate.weight"] = rand((cfg.n_routed_experts, cfg.hidden_size))
    tensors[f"{pfx}.mlp.gate.bias"] = rand((cfg.n_routed_experts,), 0.01)
    w13, w2 = rand((cfg.n_routed_experts, 2 * cfg.intermediate_size, cfg.hidden_size)), rand((cfg.n_routed_experts, cfg.hidden_size, cfg.intermediate_size))
    if i < cfg.num_hidden_layers - 2:
      for wn, w in (("w13", w13), ("w2", w2)):
        wu, su, am, dn = quantize_to_nvfp4(w)
        tensors[f"{pfx}.mlp.experts.{wn}_weight"] = Tensor(wu, dtype=dtypes.uint8)
        tensors[f"{pfx}.mlp.experts.{wn}_weight_scale"] = Tensor(su, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3)
        tensors[f"{pfx}.mlp.experts.{wn}_weight_amax"] = Tensor(am, dtype=dtypes.float32)
        tensors[f"{pfx}.mlp.experts.{wn}_weight_outer_scale_denominator"] = Tensor(dn, dtype=dtypes.float32)
    else:
      for wn, w in (("w13", w13), ("w2", w2)):
        wf, se = quantize_to_mxfp8(w)
        tensors[f"{pfx}.mlp.experts.{wn}_weight"] = Tensor(wf, dtype=dtypes.uint8).bitcast(dtypes.fp8e4m3)
        tensors[f"{pfx}.mlp.experts.{wn}_weight_scale"] = Tensor(se, dtype=dtypes.uint8)
  safe_save({k: (v if isinstance(v, Tensor) else Tensor(v)) for k, v in tensors.items()}, str(path))

def test_streaming_loader_roundtrip(tmp_path: Path) -> None:
  cfg = Inkling2TextConfig.tiny_for_testing()
  ckpt = tmp_path / "model.safetensors"
  _write_synthetic_checkpoint(ckpt, cfg)
  model = Inkling2ForCausalLM(cfg, dtype=dtypes.float32)
  stats = load_inkling2_weights(model, ckpt, compute_dtype=dtypes.float32, skip_vision=True, strict=True)
  assert stats["skipped_vision_tensors"] == 1 and stats["unexpected_tensors"] == 0
  assert isinstance(model.model.layers[0].mlp.w13, NVFP4ExpertWeight)
  assert isinstance(model.model.layers[-1].mlp.w13, MXFP8ExpertWeight)
  assert model.lm_head_weight.shape == (cfg.unpadded_vocab_size, cfg.hidden_size)
  logits = model(Tensor([[1, 5, 12, 3]], dtype=dtypes.int32)).numpy()
  assert logits.shape == (1, 4, cfg.unpadded_vocab_size) and np.all(np.isfinite(logits))
  assert np.max(np.abs(logits)) <= cfg.final_logit_softcapping + 1e-5
