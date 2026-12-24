from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

@dataclass(frozen=True)
class LogicalLayerSpec:
  logical_idx: int
  phys_idx: int
  pass_idx: int
  loop_layer_idx: int
  is_sliding: bool
  is_block_boundary: bool
  swa_slot_idx: int
  full_slot_idx: int

@dataclass
class Inkling2TextConfig:
  vocab_size: int = 201024
  unpadded_vocab_size: int = 200058
  hidden_size: int = 2304
  num_hidden_layers: int = 24
  num_attention_heads: int = 24
  num_key_value_heads: int = 8
  head_dim: int = 128
  swa_num_attention_heads: int = 24
  swa_num_key_value_heads: int = 8
  swa_head_dim: int = 128
  sliding_window_size: int = 1024
  d_rel: int = 16
  rel_extent: int = 1024
  log_scaling_n_floor: int = 8192
  log_scaling_alpha: float = 0.1
  rms_norm_eps: float = 1e-6
  qk_l2_clip_threshold: float = 22.627416997969522
  rel_l2_clip_threshold: float = 8.0
  local_layer_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22)
  sconv_kernel_size: int = 4
  final_logit_softcapping: float = 30.0
  n_layers_per_attn_res_block: int = 6
  n_routed_experts: int = 128
  num_experts_per_tok: int = 8
  intermediate_size: int = 1152
  mlp_gate_softcap: float = 4.0
  mlp_up_softcap: float = 25.0
  route_scale: float = 8.0
  loop_core_start: int = 6
  loop_core_end: int = 18
  loop_num_passes: int = 3
  loop_gate_rank: int = 64
  model_max_length: int = 1048576
  eos_token_id: int = 200006

  def __post_init__(self) -> None:
    self.local_layer_ids = tuple(int(i) for i in self.local_layer_ids)
    if self.loop_num_passes < 1: raise ValueError(f"loop_num_passes={self.loop_num_passes}")
    if self.loop_core_start <= 0 or self.loop_core_start % self.n_layers_per_attn_res_block != 0:
      raise ValueError(f"loop_core_start={self.loop_core_start}")
    if self.loop_core_end % self.n_layers_per_attn_res_block != 0:
      raise ValueError(f"loop_core_end={self.loop_core_end}")

  @property
  def num_loop_layers(self) -> int: return self.loop_core_end - self.loop_core_start

  @property
  def total_logical_layers(self) -> int:
    return self.num_hidden_layers + (self.loop_num_passes - 1) * self.num_loop_layers

  def is_sliding_layer(self, phys_idx: int) -> bool: return phys_idx in self.local_layer_ids

  def is_loop_layer(self, phys_idx: int) -> bool: return self.loop_core_start <= phys_idx < self.loop_core_end

  def logical_schedule(self) -> list[LogicalLayerSpec]:
    visits = [(p, 0, -1) for p in range(self.loop_core_start)]
    for pass_idx in range(self.loop_num_passes):
      visits += [(p, pass_idx, o) for o, p in enumerate(range(self.loop_core_start, self.loop_core_end))]
    visits += [(p, 0, -1) for p in range(self.loop_core_end, self.num_hidden_layers)]

    schedule, swa_i, full_i = [], 0, 0
    for logical_idx, (phys, pass_idx, loop_offset) in enumerate(visits):
      sliding = self.is_sliding_layer(phys)
      schedule.append(LogicalLayerSpec(
        logical_idx, phys, pass_idx, loop_offset, sliding,
        phys % self.n_layers_per_attn_res_block == 0,
        swa_i if sliding else -1, -1 if sliding else full_i,
      ))
      if sliding: swa_i += 1
      else: full_i += 1
    return schedule

  @property
  def num_logical_swa_layers(self) -> int: return sum(s.is_sliding for s in self.logical_schedule())

  @property
  def num_logical_full_layers(self) -> int: return sum(not s.is_sliding for s in self.logical_schedule())

  @classmethod
  def from_dict(cls, d: dict[str, Any], eos_token_id: int = 200006) -> Inkling2TextConfig:
    loop = d.get("loop_config") or {}
    n_layers = int(d.get("num_hidden_layers", 24))
    local_ids = d.get("local_layer_ids") or [i for i in range(n_layers) if (i + 1) % 6 != 0]
    return cls(
      vocab_size=int(d.get("vocab_size", 201024)),
      unpadded_vocab_size=int(d.get("unpadded_vocab_size", 200058)),
      hidden_size=int(d.get("hidden_size", 2304)),
      num_hidden_layers=n_layers,
      num_attention_heads=int(d.get("num_attention_heads", 24)),
      num_key_value_heads=int(d.get("num_key_value_heads", 8)),
      head_dim=int(d.get("head_dim", 128)),
      swa_num_attention_heads=int(d.get("swa_num_attention_heads", d.get("num_attention_heads", 24))),
      swa_num_key_value_heads=int(d.get("swa_num_key_value_heads", d.get("num_key_value_heads", 8))),
      swa_head_dim=int(d.get("swa_head_dim", d.get("head_dim", 128))),
      sliding_window_size=int(d.get("sliding_window_size", 1024)),
      d_rel=int(d.get("d_rel", 16)),
      rel_extent=int(d.get("rel_extent", 1024)),
      log_scaling_n_floor=int(d.get("log_scaling_n_floor", 8192)),
      log_scaling_alpha=float(d.get("log_scaling_alpha", 0.1)),
      rms_norm_eps=float(d.get("rms_norm_eps", 1e-6)),
      qk_l2_clip_threshold=float(d.get("qk_l2_clip_threshold", 22.627416997969522)),
      rel_l2_clip_threshold=float(d.get("rel_l2_clip_threshold", 8.0)),
      local_layer_ids=tuple(int(i) for i in local_ids),
      sconv_kernel_size=int(d.get("sconv_kernel_size", d.get("conv_kernel_size", 4))),
      final_logit_softcapping=float(d.get("final_logit_softcapping", 30.0)),
      n_layers_per_attn_res_block=int(d.get("n_layers_per_attn_res_block", 6)),
      n_routed_experts=int(d.get("n_routed_experts", 128)),
      num_experts_per_tok=int(d.get("num_experts_per_tok", 8)),
      intermediate_size=int(d.get("intermediate_size", d.get("moe_intermediate_size", 1152))),
      mlp_gate_softcap=float(d.get("mlp_gate_softcap", 4.0)),
      mlp_up_softcap=float(d.get("mlp_up_softcap", 25.0)),
      route_scale=float(d.get("route_scale", d.get("routed_scaling_factor", 8.0))),
      loop_core_start=int(loop.get("core_start", d.get("loop_layer_index_start", 6))),
      loop_core_end=int(loop.get("core_end", d.get("loop_layer_index_end", 18))),
      loop_num_passes=int(loop.get("num_passes", d.get("loop_num_passes", 3))),
      loop_gate_rank=int(loop.get("gate_rank", d.get("loop_gate_rank", 64))),
      model_max_length=int(d.get("model_max_length", d.get("max_position_embeddings", 1048576))),
      eos_token_id=int(d.get("eos_token_id", eos_token_id)),
    )

  @classmethod
  def tiny_for_testing(cls, *, sliding_window_size: int = 8, rel_extent: int = 8) -> Inkling2TextConfig:
    return cls(
      vocab_size=128, unpadded_vocab_size=120, hidden_size=64, num_hidden_layers=8,
      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
      swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16,
      sliding_window_size=sliding_window_size, d_rel=8, rel_extent=rel_extent,
      log_scaling_n_floor=4, local_layer_ids=(0, 2, 4, 6), n_layers_per_attn_res_block=2,
      n_routed_experts=8, num_experts_per_tok=2, intermediate_size=32,
      loop_core_start=2, loop_core_end=6, loop_num_passes=3, loop_gate_rank=16,
      model_max_length=1024, eos_token_id=119,
    )

@dataclass
class Inkling2Config:
  model_type: str = "inkling2_loop"
  dtype: str = "bfloat16"
  eos_token_id: int = 200006
  text_config: Inkling2TextConfig = field(default_factory=Inkling2TextConfig)
  quantization_config: dict[str, Any] = field(default_factory=dict)

  @classmethod
  def from_dict(cls, raw: dict[str, Any]) -> Inkling2Config:
    eos = int(raw.get("eos_token_id", 200006))
    text_raw = raw.get("text_config", raw)
    return cls(
      model_type=str(raw.get("model_type", "inkling2_loop")),
      dtype=str(raw.get("dtype", text_raw.get("torch_dtype", "bfloat16"))),
      eos_token_id=eos,
      text_config=Inkling2TextConfig.from_dict(text_raw, eos_token_id=eos),
      quantization_config=dict(raw.get("quantization_config") or {}),
    )

  @classmethod
  def from_json(cls, path: str | Path) -> Inkling2Config:
    p = Path(path)
    if p.is_dir(): p = p / "config.json"
    return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))
