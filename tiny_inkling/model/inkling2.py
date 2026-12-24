from __future__ import annotations

import math

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.dtype import DType

from tiny_inkling.config import Inkling2TextConfig, LogicalLayerSpec
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.weights.quant import DenseExpertWeight, ExpertWeightBank

def softcap(x: Tensor, beta: float) -> Tensor: return (x / beta).tanh() * beta

def situ(x: Tensor, beta: float = 4.0) -> Tensor: return (x / beta).tanh() * beta * x.sigmoid()

def unweighted_rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
  xf = x.cast(dtypes.float32)
  return (xf * (xf.square().mean(axis=-1, keepdim=True) + eps).rsqrt()).cast(x.dtype)

def l2_clip(x: Tensor, threshold: float) -> Tensor:
  xf = x.cast(dtypes.float32)
  norm = xf.square().sum(axis=-1, keepdim=True).sqrt()
  return (xf * (threshold / (norm + 1e-6)).minimum(1.0)).cast(x.dtype)

def log_scale(x: Tensor, position_ids: Tensor, n_floor: int, alpha: float) -> Tensor:
  tau = 1.0 + float(alpha) * ((position_ids.cast(dtypes.float32) + 1.0) / float(n_floor)).maximum(1.0).log()
  return (x.cast(dtypes.float32) * tau.unsqueeze(-1).unsqueeze(-1)).cast(x.dtype)

def repeat_kv(x: Tensor, n_rep: int) -> Tensor:
  if n_rep == 1: return x
  b, h_kv, s, d = x.shape
  return x.unsqueeze(2).expand(b, h_kv, n_rep, s, d).reshape(b, h_kv * n_rep, s, d)

class RMSNorm:
  def __init__(self, dim: int, eps: float = 1e-6, dtype: DType = dtypes.bfloat16, device: str | None = None):
    self.eps = eps
    self.weight = Tensor.ones(dim, dtype=dtype, device=device)

  def __call__(self, x: Tensor) -> Tensor:
    xf = x.cast(dtypes.float32)
    return (self.weight.cast(dtypes.float32) * (xf * (xf.square().mean(axis=-1, keepdim=True) + self.eps).rsqrt())).cast(x.dtype)

class BlockAttentionResidual:
  def __init__(self, hidden_size: int, num_queries: int = 1, eps: float = 1e-6, device: str | None = None):
    self.num_queries, self.hidden_size, self.eps = num_queries, hidden_size, eps
    self.query = Tensor.zeros((hidden_size,) if num_queries == 1 else (num_queries, hidden_size), dtype=dtypes.float32, device=device)

  def __call__(self, block_states: Tensor | None, partial: Tensor) -> tuple[Tensor, ...]:
    p = partial.cast(dtypes.float32).unsqueeze(-2)
    stacked = unweighted_rms_norm(p if block_states is None else Tensor.cat(block_states.cast(dtypes.float32), p, dim=-2), self.eps)
    q = self.query.cast(dtypes.float32).reshape(1, 1, self.num_queries, self.hidden_size)
    out = ((q @ stacked.transpose(-2, -1)) * (self.hidden_size ** -0.5)).softmax(axis=-1) @ stacked
    return tuple(out[:, :, i, :] for i in range(self.num_queries))

class MessageAttentionResidual:
  def __init__(self, num_loop_layers: int, hidden_size: int, eps: float = 1e-6, device: str | None = None):
    self.hidden_size, self.eps = hidden_size, eps
    self.query = Tensor.zeros(num_loop_layers, 4, hidden_size, dtype=dtypes.float32, device=device)

  def __call__(self, prev_blocks: Tensor | None, prev_hidden: Tensor, loop_layer_idx: int) -> Tensor:
    p = prev_hidden.cast(dtypes.float32).unsqueeze(-2)
    stacked = unweighted_rms_norm(p if prev_blocks is None else Tensor.cat(prev_blocks.cast(dtypes.float32), p, dim=-2), self.eps)
    q = self.query[loop_layer_idx].cast(dtypes.float32).reshape(1, 1, 4, self.hidden_size)
    return ((q @ stacked.transpose(-2, -1)) * (self.hidden_size ** -0.5)).softmax(axis=-1) @ stacked

class MessageGate:
  def __init__(self, hidden_size: int, gate_rank: int, eps: float = 1e-6, dtype: DType = dtypes.bfloat16, device: str | None = None):
    self.eps = eps
    self.down_weight = Tensor.zeros(gate_rank, 2 * hidden_size, dtype=dtype, device=device)
    self.forget_weight = Tensor.zeros(hidden_size, gate_rank, dtype=dtypes.float32, device=device)
    self.gain_weight = Tensor.zeros(hidden_size, gate_rank, dtype=dtypes.float32, device=device)

  def __call__(self, h: Tensor, m: Tensor) -> Tensor:
    hf, mf = h.cast(dtypes.float32), m.cast(dtypes.float32)
    cat = Tensor.cat(unweighted_rms_norm(hf, self.eps), unweighted_rms_norm(mf, self.eps), dim=-1)
    proj = (cat.cast(self.down_weight.dtype) @ self.down_weight.T).cast(dtypes.float32)
    return (1.0 - (proj @ self.forget_weight.cast(dtypes.float32).T).tanh()) * hf + (proj @ self.gain_weight.cast(dtypes.float32).T).tanh() * mf

class StaticShortConv:
  def __init__(self, channels: int, kernel_size: int, conv_idx: int, device: str | None = None):
    self.channels, self.kernel_size, self.conv_idx = channels, kernel_size, conv_idx
    self.weight = Tensor.zeros(channels, 1, kernel_size, dtype=dtypes.float32, device=device)

  def __call__(self, x: Tensor, *, cache: KVArena | None = None, logical_idx: int = 0, staging: bool = False) -> Tensor:
    _, seq_len, c = x.shape
    k, xf = self.kernel_size, x.cast(dtypes.float32)
    x_bct = xf.transpose(1, 2)
    ctx = cache.conv(logical_idx, self.conv_idx, x_bct, staging=staging) if cache is not None else x_bct.pad((None, None, (k - 1, 0)))
    w = self.weight.cast(dtypes.float32).squeeze(1)
    acc = ctx[:, :, k - 1 : k - 1 + seq_len] * w[:, k - 1].reshape(1, c, 1)
    for lag in range(1, k):
      off = k - 1 - lag
      acc = acc + ctx[:, :, off : off + seq_len] * w[:, off].reshape(1, c, 1)
    return ((acc.transpose(1, 2) + xf) / math.sqrt(k + 1)).cast(x.dtype)

class DynamicShortConv:
  def __init__(self, channels: int, input_size: int, num_heads: int, kernel_size: int, conv_idx: int, dtype: DType = dtypes.bfloat16, device: str | None = None):
    self.channels, self.num_heads, self.head_dim, self.kernel_size, self.conv_idx = channels, num_heads, channels // num_heads, kernel_size, conv_idx
    self.static_weight = Tensor.zeros(kernel_size, channels, dtype=dtypes.float32, device=device)
    self.weight_proj = Tensor.zeros(num_heads * kernel_size, input_size, dtype=dtype, device=device)

  def __call__(self, x: Tensor, dynamic_input: Tensor, *, cache: KVArena | None = None, logical_idx: int = 0, staging: bool = False) -> Tensor:
    b, seq_len, c = x.shape
    k, xf = self.kernel_size, x.cast(dtypes.float32)
    dyn_w = (dynamic_input @ self.weight_proj.T).reshape(b, seq_len, self.num_heads, k).cast(dtypes.float32)
    weights = self.static_weight.cast(dtypes.float32).T.reshape(1, 1, self.num_heads, self.head_dim, k) + dyn_w.unsqueeze(-2)
    x_bct = xf.transpose(1, 2)
    ctx = cache.conv(logical_idx, self.conv_idx, x_bct, staging=staging) if cache is not None else x_bct.pad((None, None, (k - 1, 0)))
    lags = [ctx[:, :, (k - 1 - lag) : (k - 1 - lag) + seq_len] for lag in range(k)]
    windows = Tensor.stack(*lags, dim=-1).permute(0, 2, 1, 3).reshape(b, seq_len, self.num_heads, self.head_dim, k)
    return (((windows * weights).sum(axis=-1).reshape(b, seq_len, c) + xf) / math.sqrt(2 * k + 1)).cast(x.dtype)

class RelativePositionBias:
  def __init__(self, config: Inkling2TextConfig, num_heads: int, rel_extent: int, log_scaling: bool, dtype: DType = dtypes.bfloat16, device: str | None = None):
    self.num_heads, self.d_rel, self.rel_extent, self.log_scaling = num_heads, config.d_rel, rel_extent, log_scaling
    self.clip_threshold, self.n_floor, self.alpha = config.rel_l2_clip_threshold, config.log_scaling_n_floor, config.log_scaling_alpha
    self.linear_weight = Tensor.zeros(num_heads * config.d_rel, config.hidden_size, dtype=dtype, device=device)
    self.l2_scale = Tensor.ones(num_heads, config.d_rel, dtype=dtypes.float32, device=device)
    self.proj = Tensor.zeros(config.d_rel, rel_extent, dtype=dtype, device=device)

  def __call__(self, h: Tensor, rel_dist: Tensor, position_ids: Tensor) -> Tensor:
    b, q_len, _ = h.shape
    kv_len = rel_dist.shape[-1]
    rs = (h @ self.linear_weight.T).reshape(b, q_len, self.num_heads, self.d_rel)
    rs = l2_clip(rs.cast(dtypes.float32) * self.l2_scale.cast(dtypes.float32), self.clip_threshold).cast(rs.dtype)
    if self.log_scaling: rs = log_scale(rs, position_ids, self.n_floor, self.alpha)
    rel_logits = (rs @ self.proj).transpose(1, 2)
    rd = rel_dist.reshape(1, 1, q_len, kv_len) if rel_dist.ndim == 2 else rel_dist
    idx = rd.clip(0, self.rel_extent - 1).cast(dtypes.int32).expand(b, self.num_heads, q_len, kv_len)
    return ((rd >= 0) * (rd < self.rel_extent)).where(rel_logits.gather(-1, idx), 0.0)

class Inkling2Attention:
  def __init__(self, config: Inkling2TextConfig, phys_idx: int, is_sliding: bool, dtype: DType = dtypes.bfloat16, device: str | None = None):
    self.config, self.phys_idx, self.is_sliding, self.log_scaling = config, phys_idx, is_sliding, not is_sliding
    self.head_dim = config.swa_head_dim if is_sliding else config.head_dim
    self.num_heads = config.swa_num_attention_heads if is_sliding else config.num_attention_heads
    self.num_kv_heads = config.swa_num_key_value_heads if is_sliding else config.num_key_value_heads
    self.num_kv_groups = self.num_heads // self.num_kv_heads
    self.sliding_window = config.sliding_window_size if is_sliding else None
    self.rel_extent = config.sliding_window_size if is_sliding else config.rel_extent
    self.scaling = self.head_dim ** -0.5

    q_dim, kv_dim = self.num_heads * self.head_dim, self.num_kv_heads * self.head_dim
    self.q_proj_weight = Tensor.zeros(q_dim, config.hidden_size, dtype=dtype, device=device)
    self.k_proj_weight = Tensor.zeros(kv_dim, config.hidden_size, dtype=dtype, device=device)
    self.v_proj_weight = Tensor.zeros(kv_dim, config.hidden_size, dtype=dtype, device=device)
    self.o_proj_weight = Tensor.zeros(config.hidden_size, q_dim, dtype=dtype, device=device)
    self.gate_attn_weight = Tensor.zeros(q_dim, config.hidden_size, dtype=dtype, device=device)
    self.sink_proj_weight = Tensor.zeros(self.num_heads, config.hidden_size, dtype=dtype, device=device)
    self.q_l2_scale = Tensor.ones(self.num_heads, self.head_dim, dtype=dtypes.float32, device=device)

    if is_sliding:
      self.k_sconv: StaticShortConv | DynamicShortConv = StaticShortConv(kv_dim, config.sconv_kernel_size, 0, device)
      self.v_sconv: StaticShortConv | DynamicShortConv = StaticShortConv(kv_dim, config.sconv_kernel_size, 1, device)
    else:
      self.k_sconv = DynamicShortConv(kv_dim, config.hidden_size, self.num_kv_heads, config.sconv_kernel_size, 0, dtype, device)
      self.v_sconv = DynamicShortConv(kv_dim, config.hidden_size, self.num_kv_heads, config.sconv_kernel_size, 1, dtype, device)
    self.rel_bias = RelativePositionBias(config, self.num_heads, self.rel_extent, self.log_scaling, dtype, device)

  def __call__(
    self,
    q_h: Tensor,
    k_h: Tensor,
    v_h: Tensor,
    *,
    position_ids: Tensor,
    spec: LogicalLayerSpec,
    cache: KVArena | None = None,
    staging: bool = False,
    cursor: int | UOp | None = None,
    n_blocks: int | UOp | None = None,
  ) -> Tensor:
    b, q_len, _ = q_h.shape
    q = (q_h @ self.q_proj_weight.T).reshape(b, q_len, self.num_heads, self.head_dim)
    q = l2_clip(q.cast(dtypes.float32) * self.q_l2_scale.cast(dtypes.float32), self.config.qk_l2_clip_threshold).cast(q.dtype)
    if self.log_scaling: q = log_scale(q, position_ids, self.config.log_scaling_n_floor, self.config.log_scaling_alpha)
    q = q.transpose(1, 2)

    k = k_h @ self.k_proj_weight.T
    k = self.k_sconv(k, k_h, cache=cache, logical_idx=spec.logical_idx, staging=staging) if isinstance(self.k_sconv, DynamicShortConv) else self.k_sconv(k, cache=cache, logical_idx=spec.logical_idx, staging=staging)
    k = l2_clip(k.reshape(b, q_len, self.num_kv_heads, self.head_dim), self.config.qk_l2_clip_threshold).transpose(1, 2)

    v = v_h @ self.v_proj_weight.T
    v = self.v_sconv(v, v_h, cache=cache, logical_idx=spec.logical_idx, staging=staging) if isinstance(self.v_sconv, DynamicShortConv) else self.v_sconv(v, cache=cache, logical_idx=spec.logical_idx, staging=staging)
    v = unweighted_rms_norm(v.reshape(b, q_len, self.num_kv_heads, self.head_dim), self.config.rms_norm_eps).transpose(1, 2)

    if cache is not None:
      if self.is_sliding:
        k_ctx, v_ctx, rel_dist, valid = cache.swa(spec.swa_slot_idx, k, v, staging=staging, cursor=cursor, commit=(q_len == 1))
      else:
        k_ctx, v_ctx, rel_dist, valid = cache.full(spec.full_slot_idx, k, v, staging=staging, n_blocks=n_blocks)
    else:
      k_ctx, v_ctx = k, v
      q_idx = Tensor.arange(q_len, dtype=dtypes.int32).to(q.device)
      rel_dist = (q_idx.unsqueeze(1) - q_idx.unsqueeze(0)).reshape(1, 1, q_len, q_len)
      valid = (rel_dist >= 0) * (rel_dist < self.sliding_window) if self.sliding_window is not None else (rel_dist >= 0)

    scores = (q @ repeat_kv(k_ctx, self.num_kv_groups).transpose(-2, -1)) * self.scaling + self.rel_bias(q_h, rel_dist, position_ids)
    scores = valid.where(scores.cast(dtypes.float32), float("-inf"))
    sinks = (q_h @ self.sink_proj_weight.T).transpose(1, 2).unsqueeze(-1).cast(dtypes.float32)
    probs = Tensor.cat(scores, sinks, dim=-1).softmax(axis=-1)[..., :-1].cast(q.dtype)

    out = (probs @ repeat_kv(v_ctx, self.num_kv_groups)).transpose(1, 2).reshape(b, q_len, self.num_heads * self.head_dim)
    if cache is not None and self.is_sliding and q_len > 1:
      if cache.has_swa_prior(staging): out = out.realize()
      cache.commit_swa(spec.swa_slot_idx, k, v, staging=staging)
    gate = (q_h @ self.gate_attn_weight.T).cast(dtypes.float32).sigmoid()
    return (out.cast(dtypes.float32) * gate).cast(out.dtype) @ self.o_proj_weight.T

class SparseMoeBlock:
  def __init__(self, config: Inkling2TextConfig, dtype: DType = dtypes.bfloat16, device: str | None = None, moe_token_chunk: int = 8):
    self.num_experts, self.top_k, self.hidden_size = config.n_routed_experts, config.num_experts_per_tok, config.hidden_size
    self.intermediate_size, self.route_scale = config.intermediate_size, config.route_scale
    self.gate_softcap, self.up_softcap, self.moe_token_chunk = config.mlp_gate_softcap, config.mlp_up_softcap, moe_token_chunk
    self.gate_weight = Tensor.zeros(self.num_experts, self.hidden_size, dtype=dtypes.float32, device=device)
    self.gate_bias = Tensor.zeros(self.num_experts, dtype=dtypes.float32, device=device)
    self.w13: ExpertWeightBank = DenseExpertWeight(Tensor.zeros(self.num_experts, 2 * self.intermediate_size, self.hidden_size, dtype=dtype, device=device), False)
    self.w2: ExpertWeightBank = DenseExpertWeight(Tensor.zeros(self.num_experts, self.hidden_size, self.intermediate_size, dtype=dtype, device=device), False)

  def _route(self, flat_x: Tensor) -> tuple[Tensor, Tensor]:
    scores = (flat_x.cast(dtypes.float32) @ self.gate_weight.cast(dtypes.float32).T).sigmoid()
    _, idx = (scores + self.gate_bias.cast(dtypes.float32)).topk(self.top_k, dim=-1)
    idx = idx.cast(dtypes.int32)
    w = scores.gather(-1, idx)
    return (w / (w.sum(axis=-1, keepdim=True) + 1e-20)) * self.route_scale, idx

  def _situ_glu(self, gu: Tensor, dtype: DType) -> Tensor:
    if self.w13.interleaved_w13:
      pair = gu.cast(dtypes.float32).reshape(*gu.shape[:-1], self.intermediate_size, 2)
      gate, up = pair[..., 0], pair[..., 1]
    else:
      gate, up = gu[..., : self.intermediate_size].cast(dtypes.float32), gu[..., self.intermediate_size :].cast(dtypes.float32)
    return (situ(gate, self.gate_softcap) * softcap(up, self.up_softcap)).cast(dtype)

  def __call__(self, h: Tensor) -> Tensor:
    in_dtype, (b, seq_len, d) = h.dtype, h.shape
    n, flat_x = b * seq_len, h.reshape(b * seq_len, d)
    weights, idx = self._route(flat_x)
    Tensor.realize(weights, idx)

    chunks = []
    for s in range(0, n, max(1, self.moe_token_chunk)):
      e = min(n, s + max(1, self.moe_token_chunk))
      w13 = self.w13.gather_dequantize(idx[s:e], in_dtype)
      act = self._situ_glu((flat_x[s:e].reshape(e - s, 1, 1, d) @ w13.transpose(-2, -1)).squeeze(-2), in_dtype)
      w2 = self.w2.gather_dequantize(idx[s:e], in_dtype)
      out = (act.unsqueeze(-2) @ w2.transpose(-2, -1)).squeeze(-2)
      chunks.append((out.cast(dtypes.float32) * weights[s:e].unsqueeze(-1)).sum(axis=1).cast(in_dtype).realize())
    return (chunks[0] if len(chunks) == 1 else Tensor.cat(*chunks, dim=0)).reshape(b, seq_len, d)

class Inkling2DecoderLayer:
  def __init__(self, config: Inkling2TextConfig, phys_idx: int, dtype: DType = dtypes.bfloat16, device: str | None = None, moe_token_chunk: int = 8):
    self.phys_idx, self.is_sliding = phys_idx, config.is_sliding_layer(phys_idx)
    self.is_loop_layer = config.is_loop_layer(phys_idx)
    self.is_block_boundary = (phys_idx % config.n_layers_per_attn_res_block) == 0
    self.attention_input = BlockAttentionResidual(config.hidden_size, 1 if self.is_sliding else 3, config.rms_norm_eps, device) if phys_idx > 0 else None
    self.mlp_input = BlockAttentionResidual(config.hidden_size, 1, config.rms_norm_eps, device)
    if self.is_sliding:
      self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
    else:
      self.q_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
      self.k_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
      self.v_input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
    self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, device)
    self.self_attn = Inkling2Attention(config, phys_idx, self.is_sliding, dtype, device)
    self.mlp = SparseMoeBlock(config, dtype, device, moe_token_chunk)
    self.post_attention_conv = StaticShortConv(config.hidden_size, config.sconv_kernel_size, 2, device)
    self.post_mlp_conv = StaticShortConv(config.hidden_size, config.sconv_kernel_size, 3, device)
    if self.is_loop_layer:
      self.q_message_gate = MessageGate(config.hidden_size, config.loop_gate_rank, config.rms_norm_eps, dtype, device)
      self.k_message_gate = MessageGate(config.hidden_size, config.loop_gate_rank, config.rms_norm_eps, dtype, device)
      self.v_message_gate = MessageGate(config.hidden_size, config.loop_gate_rank, config.rms_norm_eps, dtype, device)
      self.mlp_message_gate = MessageGate(config.hidden_size, config.loop_gate_rank, config.rms_norm_eps, dtype, device)

  def __call__(
    self,
    h: Tensor,
    block_states: Tensor | None,
    *,
    messages: Tensor | None = None,
    position_ids: Tensor,
    spec: LogicalLayerSpec,
    cache: KVArena | None = None,
    staging: bool = False,
    cursor: int | UOp | None = None,
    n_blocks: int | UOp | None = None,
  ) -> Tensor:
    in_dtype, block_res, mlp_msg = h.dtype, h, None
    if self.is_sliding:
      x = self.attention_input(block_states, h)[0] if self.attention_input is not None else h
      if messages is None:
        q_h = k_h = v_h = self.input_layernorm(x).cast(in_dtype)
      else:
        q_m, k_m, v_m, mlp_msg = (messages[:, :, i, :] for i in range(4))
        q_h = self.input_layernorm(self.q_message_gate(x, q_m)).cast(in_dtype)
        k_h = self.input_layernorm(self.k_message_gate(x, k_m)).cast(in_dtype)
        v_h = self.input_layernorm(self.v_message_gate(x, v_m)).cast(in_dtype)
    else:
      q_r, k_r, v_r = (h, h, h) if self.attention_input is None else self.attention_input(block_states, h)
      if messages is not None:
        q_m, k_m, v_m, mlp_msg = (messages[:, :, i, :] for i in range(4))
        q_r, k_r, v_r = self.q_message_gate(q_r, q_m), self.k_message_gate(k_r, k_m), self.v_message_gate(v_r, v_m)
      q_h, k_h, v_h = self.q_input_layernorm(q_r).cast(in_dtype), self.k_input_layernorm(k_r).cast(in_dtype), self.v_input_layernorm(v_r).cast(in_dtype)

    attn_out = self.post_attention_conv(
      self.self_attn(q_h, k_h, v_h, position_ids=position_ids, spec=spec, cache=cache, staging=staging, cursor=cursor, n_blocks=n_blocks),
      cache=cache, logical_idx=spec.logical_idx, staging=staging,
    ).cast(dtypes.float32)

    if self.is_block_boundary:
      br = block_res.unsqueeze(-2)
      inner_blocks, residual = (br if block_states is None else Tensor.cat(block_states, br, dim=-2)), attn_out
    else:
      inner_blocks, residual = block_states, block_res.cast(dtypes.float32) + attn_out

    h_mlp = self.mlp_input(inner_blocks, residual)[0]
    if mlp_msg is not None: h_mlp = self.mlp_message_gate(h_mlp, mlp_msg)
    mlp_out = self.post_mlp_conv(self.mlp(self.post_attention_layernorm(h_mlp).cast(in_dtype)), cache=cache, logical_idx=spec.logical_idx, staging=staging)
    return (residual + mlp_out.cast(dtypes.float32)).cast(in_dtype).contiguous().realize()

class Inkling2LoopTextModel:
  def __init__(self, config: Inkling2TextConfig, dtype: DType = dtypes.bfloat16, device: str | None = None, moe_token_chunk: int = 8):
    self.config, self.dtype, self.device = config, dtype, device or Device.DEFAULT
    self.schedule = config.logical_schedule()
    self.embed_weight = Tensor.zeros(config.vocab_size, config.hidden_size, dtype=dtype, device=self.device)
    self.embed_norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, self.device)
    self.layers = [Inkling2DecoderLayer(config, i, dtype, self.device, moe_token_chunk) for i in range(config.num_hidden_layers)]
    self.message_input = MessageAttentionResidual(config.num_loop_layers, config.hidden_size, config.rms_norm_eps, self.device)
    self.final_input = BlockAttentionResidual(config.hidden_size, 1, config.rms_norm_eps, self.device)
    self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, dtype, self.device)

  @staticmethod
  def _append_block(blocks: Tensor | None, state: Tensor) -> Tensor:
    s = state.unsqueeze(-2)
    return s if blocks is None else Tensor.cat(blocks, s, dim=-2)

  def __call__(
    self,
    input_ids: Tensor,
    *,
    cache: KVArena | None = None,
    start_pos: int | None = None,
    staging: bool = False,
    cursor: int | UOp | None = None,
    n_blocks: int | UOp | None = None,
    advance: bool = True,
  ) -> Tensor:
    b, seq_len = input_ids.shape
    if cache is not None and start_pos is None:
      position_ids = cache.position_ids(b, seq_len, staging=staging)
    else:
      pos = 0 if start_pos is None else start_pos
      position_ids = Tensor.arange(pos, pos + seq_len, dtype=dtypes.int32).to(self.device).unsqueeze(0).expand(b, seq_len)

    h = self.embed_norm(self.embed_weight[input_ids])
    embed_dtype, blocks = h.dtype, None
    spec_map = {(s.phys_idx, s.pass_idx): s for s in self.schedule}
    c_start, c_end = self.config.loop_core_start, self.config.loop_core_end
    kw = dict(position_ids=position_ids, cache=cache, staging=staging, cursor=cursor, n_blocks=n_blocks)

    for phys in range(c_start):
      nh = self.layers[phys](h, blocks, spec=spec_map[(phys, 0)], **kw)
      if self.layers[phys].is_block_boundary: blocks = self._append_block(blocks, h)
      h = nh

    pre_h, pre_blocks = h, blocks
    n_pre = 0 if pre_blocks is None else int(pre_blocks.shape[-2])

    for phys in range(c_start, c_end):
      nh = self.layers[phys](h, blocks, spec=spec_map[(phys, 0)], **kw)
      if self.layers[phys].is_block_boundary: blocks = self._append_block(blocks, h)
      h = nh

    for pass_idx in range(1, self.config.loop_num_passes):
      assert blocks is not None
      prev_blocks = blocks[:, :, n_pre + 1 :, :] if int(blocks.shape[-2]) > n_pre + 1 else None
      prev_h, h, blocks = h, pre_h, pre_blocks
      for loop_i, phys in enumerate(range(c_start, c_end)):
        msg = self.message_input(prev_blocks, prev_h, loop_i)
        nh = self.layers[phys](h, blocks, messages=msg, spec=spec_map[(phys, pass_idx)], **kw)
        if self.layers[phys].is_block_boundary: blocks = self._append_block(blocks, h)
        h = nh

    for phys in range(c_end, self.config.num_hidden_layers):
      nh = self.layers[phys](h, blocks, spec=spec_map[(phys, 0)], **kw)
      if self.layers[phys].is_block_boundary: blocks = self._append_block(blocks, h)
      h = nh

    h = self.norm(self.final_input(blocks, h)[0]).cast(embed_dtype)
    if cache is not None and advance: cache.advance(seq_len, staging=staging)
    return h

class Inkling2ForCausalLM:
  def __init__(self, config: Inkling2TextConfig, dtype: DType = dtypes.bfloat16, device: str | None = None, moe_token_chunk: int = 8):
    self.config, self.dtype, self.device = config, dtype, device or Device.DEFAULT
    self.model = Inkling2LoopTextModel(config, dtype, self.device, moe_token_chunk)
    self.lm_head_weight = Tensor.zeros(config.unpadded_vocab_size, config.hidden_size, dtype=dtype, device=self.device)

  def create_cache(
    self,
    *,
    batch_size: int = 1,
    max_full_tokens: int = 4096,
    block_size: int = 64,
    kv_dtype: DType | None = None,
    init_contiguous: bool = True,
  ) -> KVArena:
    per_slot = max(1, math.ceil(max_full_tokens / block_size))
    arena = KVArena(
      self.config,
      max_slots=batch_size,
      num_blocks=1 + batch_size * per_slot,
      max_blocks_per_slot=per_slot,
      block_size=block_size,
      kv_dtype=kv_dtype or self.dtype,
      device=self.device,
    )
    if init_contiguous: arena.init_contiguous_slots(batch_size)
    return arena

  def __call__(
    self,
    input_ids: Tensor,
    *,
    cache: KVArena | None = None,
    start_pos: int | None = None,
    last_token_only: bool = False,
    staging: bool = False,
    cursor: int | UOp | None = None,
    n_blocks: int | UOp | None = None,
    advance: bool = True,
  ) -> Tensor:
    h = self.model(input_ids, cache=cache, start_pos=start_pos, staging=staging, cursor=cursor, n_blocks=n_blocks, advance=advance)
    if last_token_only: h = h[:, -1:, :]
    return softcap((h @ self.lm_head_weight.T).cast(dtypes.float32), self.config.final_logit_softcapping)

  def generate_greedy(self, prompt_ids: list[int], *, max_new_tokens: int = 64, kv_dtype: DType | None = None, max_full_tokens: int | None = None, stop_on_eos: bool = True) -> list[int]:
    cache = self.create_cache(batch_size=1, max_full_tokens=max_full_tokens or (len(prompt_ids) + max_new_tokens + 64), kv_dtype=kv_dtype)
    tok = int(self(Tensor([prompt_ids], dtype=dtypes.int32, device=self.device), cache=cache, last_token_only=True)[0, 0].argmax().item())
    out = [tok]
    for _ in range(max_new_tokens - 1):
      if stop_on_eos and tok == self.config.eos_token_id: break
      tok = int(self(Tensor([[tok]], dtype=dtypes.int32, device=self.device), cache=cache, last_token_only=True)[0, 0].argmax().item())
      out.append(tok)
    return out
