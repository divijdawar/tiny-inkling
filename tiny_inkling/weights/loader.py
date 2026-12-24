from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from tinygrad import Device, Tensor, dtypes
from tinygrad.dtype import DType
from tinygrad.nn.state import safe_load

from tiny_inkling.weights.quant import DenseExpertWeight, MXFP8ExpertWeight, NVFP4ExpertWeight

if TYPE_CHECKING:
  from tiny_inkling.model.inkling2 import Inkling2ForCausalLM

def _discover_shards(path: str | Path) -> list[Path]:
  p = Path(path)
  if p.is_file():
    if p.name.endswith(".index.json"):
      idx = json.loads(p.read_text(encoding="utf-8"))
      return [p.parent / n for n in sorted(set(idx["weight_map"].values()))]
    return [p]
  index_file = p / "model.safetensors.index.json"
  if index_file.exists():
    idx = json.loads(index_file.read_text(encoding="utf-8"))
    return [p / n for n in sorted(set(idx["weight_map"].values()))]
  shards = sorted(p.glob("*.safetensors"))
  if not shards: raise FileNotFoundError(f"No .safetensors files in {p}")
  return shards

def _to_dev(t: Tensor, device: str, dtype: DType | None = None) -> Tensor:
  out = t.to(device)
  return (out.cast(dtype) if dtype is not None and out.dtype != dtype else out).realize()

def load_inkling2_weights(
  model: Inkling2ForCausalLM,
  checkpoint_path: str | Path,
  *,
  device: str | None = None,
  compute_dtype: DType = dtypes.bfloat16,
  skip_vision: bool = True,
  strict: bool = True,
) -> dict[str, int]:
  dev, cfg, lm = device or Device.DEFAULT, model.config, model.model
  disk: dict[str, Tensor] = {}
  for shard in _discover_shards(checkpoint_path): disk.update(safe_load(str(shard)))
  loaded: set[str] = set()

  def take(k: str, dtype: DType | None = None) -> Tensor:
    if k not in disk: raise KeyError(f"Missing tensor: {k}")
    loaded.add(k)
    return _to_dev(disk[k], dev, dtype)

  lm.embed_weight = take("model.llm.embed.weight", compute_dtype)
  lm.embed_norm.weight = take("model.llm.embed_norm.weight", compute_dtype)
  lm.norm.weight = take("model.llm.norm.weight", compute_dtype)
  if "model.llm.unembed.weight" not in disk: raise KeyError("Missing tensor: model.llm.unembed.weight")
  loaded.add("model.llm.unembed.weight")
  model.lm_head_weight = _to_dev(disk["model.llm.unembed.weight"][: cfg.unpadded_vocab_size], dev, compute_dtype)

  lm.final_input.query = take("model.llm.attn_res.output_query", dtypes.float32)
  for i, layer in enumerate(lm.layers):
    if i > 0: layer.attention_input.query = take(f"model.llm.attn_res.attn_queries.{i - 1}", dtypes.float32)
    layer.mlp_input.query = take(f"model.llm.attn_res.mlp_queries.{i}", dtypes.float32)

  q_mlp = take("model.llm.middle_cycle_cross_pass_queries", dtypes.float32).reshape(cfg.num_loop_layers, 2, cfg.hidden_size)
  kv_q = take("model.llm.middle_cycle_cross_pass_kv_queries", dtypes.float32).reshape(cfg.num_loop_layers, 2, cfg.hidden_size)
  lm.message_input.query = Tensor.cat(q_mlp[:, 0:1, :], kv_q, q_mlp[:, 1:2, :], dim=1).contiguous().realize()

  for i, layer in enumerate(lm.layers):
    pfx, attn = f"model.llm.layers.{i}", layer.self_attn
    if layer.is_sliding:
      layer.input_layernorm.weight = take(f"{pfx}.attn_norm.weight", compute_dtype)
      attn.k_sconv.weight = take(f"{pfx}.attn.k_sconv.weight", dtypes.float32)
      attn.v_sconv.weight = take(f"{pfx}.attn.v_sconv.weight", dtypes.float32)
    else:
      layer.q_input_layernorm.weight = take(f"{pfx}.q_input_norm.weight", compute_dtype)
      layer.k_input_layernorm.weight = take(f"{pfx}.k_input_norm.weight", compute_dtype)
      layer.v_input_layernorm.weight = take(f"{pfx}.v_input_norm.weight", compute_dtype)
      attn.k_sconv.static_weight = take(f"{pfx}.attn.k_sconv.static_w", dtypes.float32)
      attn.k_sconv.weight_proj = take(f"{pfx}.attn.k_sconv.weight_proj", compute_dtype)
      attn.v_sconv.static_weight = take(f"{pfx}.attn.v_sconv.static_w", dtypes.float32)
      attn.v_sconv.weight_proj = take(f"{pfx}.attn.v_sconv.weight_proj", compute_dtype)

    layer.post_attention_layernorm.weight = take(f"{pfx}.mlp_norm.weight", compute_dtype)
    layer.post_attention_conv.weight = take(f"{pfx}.attn_sconv.weight", dtypes.float32)
    layer.post_mlp_conv.weight = take(f"{pfx}.mlp_sconv.weight", dtypes.float32)

    attn.q_proj_weight = take(f"{pfx}.attn.wq_du.weight", compute_dtype)
    attn.k_proj_weight = take(f"{pfx}.attn.wk_dv.weight", compute_dtype)
    attn.v_proj_weight = take(f"{pfx}.attn.wv_dv.weight", compute_dtype)
    attn.o_proj_weight = take(f"{pfx}.attn.wo_ud.weight", compute_dtype)
    attn.gate_attn_weight = take(f"{pfx}.attn.gate_attn.weight", compute_dtype)
    attn.sink_proj_weight = take(f"{pfx}.attn.attn_sink_proj.weight", compute_dtype)
    attn.q_l2_scale = take(f"{pfx}.attn.q_l2_clip.scale", dtypes.float32)
    attn.rel_bias.linear_weight = take(f"{pfx}.attn.wr_du.weight", compute_dtype)
    attn.rel_bias.l2_scale = take(f"{pfx}.attn.rel_l2_clip.scale", dtypes.float32)
    attn.rel_bias.proj = take(f"{pfx}.attn.rel_logits_proj.proj", compute_dtype)

    if layer.is_loop_layer:
      for ckpt_k, attr in (("attn", "q_message_gate"), ("k", "k_message_gate"), ("v", "v_message_gate"), ("mlp", "mlp_message_gate")):
        g = getattr(layer, attr)
        g.down_weight = take(f"{pfx}.controllers.{ckpt_k}.down_weight", compute_dtype)
        g.forget_weight = take(f"{pfx}.controllers.{ckpt_k}.forget_weight", dtypes.float32)
        g.gain_weight = take(f"{pfx}.controllers.{ckpt_k}.gain_weight", dtypes.float32)

    layer.mlp.gate_weight = take(f"{pfx}.mlp.gate.weight", dtypes.float32)
    layer.mlp.gate_bias = take(f"{pfx}.mlp.gate.bias", dtypes.float32)

    for wname, is_w13 in (("w13", True), ("w2", False)):
      wk, sk = f"{pfx}.mlp.experts.{wname}_weight", f"{pfx}.mlp.experts.{wname}_weight_scale"
      ak, dk = f"{pfx}.mlp.experts.{wname}_weight_amax", f"{pfx}.mlp.experts.{wname}_weight_outer_scale_denominator"
      if ak in disk:
        bank = NVFP4ExpertWeight(take(wk, dtypes.uint8), take(sk, dtypes.fp8e4m3), take(ak, dtypes.float32), take(dk, dtypes.float32), is_w13)
      elif sk in disk:
        bank = MXFP8ExpertWeight(take(wk, dtypes.fp8e4m3), take(sk, dtypes.uint8), is_w13)
      else:
        bank = DenseExpertWeight(take(wk, compute_dtype), is_w13)
      setattr(layer.mlp, wname, bank)

  skipped = sum(1 for k in disk if k not in loaded and skip_vision and k.startswith("model.visual."))
  unexpected = [k for k in disk if k not in loaded and not (skip_vision and k.startswith("model.visual."))]
  if strict and unexpected: raise ValueError(f"Unexpected tensors ({len(unexpected)}): {unexpected[:10]}")
  return {"loaded_tensors": len(loaded), "skipped_vision_tensors": skipped, "unexpected_tensors": len(unexpected)}
