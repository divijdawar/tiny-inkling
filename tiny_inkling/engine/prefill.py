from __future__ import annotations

import math
from dataclasses import dataclass

from tinygrad import Tensor, UOp, TinyJit, dtypes

from tiny_inkling.config import LogicalLayerSpec
from tiny_inkling.engine.kv import KVArena
from tiny_inkling.engine.planner import plan
from tiny_inkling.model.inkling2 import (
  DynamicShortConv,
  Inkling2Attention,
  Inkling2DecoderLayer,
  Inkling2ForCausalLM,
  StaticShortConv,
  l2_clip,
  log_scale,
  repeat_kv,
  softcap,
  unweighted_rms_norm,
)

def _gather_seq(x: Tensor, idx: Tensor) -> Tensor:
  n = idx.shape[0]
  if x.ndim == 3: return x.gather(1, idx.reshape(1, n, 1).expand(1, n, x.shape[2]))
  return x.gather(1, idx.reshape(1, n, 1, 1).expand(1, n, x.shape[2], x.shape[3]))

def _static_conv_tail(conv: StaticShortConv, x: Tensor, out_len: int) -> Tensor:
  k, c, ctx = conv.kernel_size, conv.channels, x.cast(dtypes.float32).transpose(1, 2)
  w = conv.weight.cast(dtypes.float32).squeeze(1)
  off0 = k - 1
  base = ctx[:, :, off0 : off0 + out_len]
  acc = base * w[:, off0].reshape(1, c, 1)
  for lag in range(1, k):
    off = off0 - lag
    acc = acc + ctx[:, :, off : off + out_len] * w[:, off].reshape(1, c, 1)
  return ((acc + base).transpose(1, 2) / math.sqrt(k + 1)).cast(x.dtype)

@dataclass
class ChunkState:
  tokens_t: Tensor
  pos_t: Tensor
  cursor_t: Tensor
  n_valid_t: Tensor
  block_table: Tensor
  n_blocks: int
  pos: int
  n_valid: int
  chunk_size: int
  is_final: bool
  next_slice: int = 0

class PrefillRunner:
  def __init__(
    self,
    model: Inkling2ForCausalLM,
    arena: KVArena,
    *,
    chunk_sizes: tuple[int, ...] = (128, 512),
    skip_last_layer: bool = True,
  ) -> None:
    self.model, self.arena, self.config = model, arena, model.config
    self.device, self.in_dtype = model.device, model.dtype
    self.chunk_sizes = tuple(sorted(chunk_sizes))
    if not chunk_sizes or self.chunk_sizes[0] < 16: raise ValueError(f"chunk_sizes must all be >= 16, got {chunk_sizes}")
    self.skip_last_layer = skip_last_layer
    self.schedule = self.config.logical_schedule()
    self.slice_size = self.config.n_layers_per_attn_res_block
    assert len(self.schedule) % self.slice_size == 0
    self.num_slices = len(self.schedule) // self.slice_size
    self.n_pre = self.config.loop_core_start // self.slice_size
    self.n_core = (self.config.loop_core_end - self.config.loop_core_start) // self.slice_size
    self.n_coda = (self.config.num_hidden_layers - self.config.loop_core_end) // self.slice_size
    self.k_conv = self.config.sconv_kernel_size
    self.n_attn_tail = 2 * self.k_conv - 1
    self.n_mlp_tail = self.k_conv

    h_dim = self.config.hidden_size
    max_c = max(self.chunk_sizes)
    max_blk = self.n_pre + self.n_core + max(0, self.n_coda - 1)
    self.carry_h = Tensor.zeros(1, max_c, h_dim, dtype=dtypes.float32, device=self.device).contiguous().realize()
    self.carry_blocks = Tensor.zeros(1, max_c, max_blk, h_dim, dtype=dtypes.float32, device=self.device).contiguous().realize()
    self.carry_pre_h = Tensor.zeros(1, max_c, h_dim, dtype=dtypes.float32, device=self.device).contiguous().realize()
    self.carry_prev_blocks = Tensor.zeros(1, max_c, max(1, self.n_core - 1), h_dim, dtype=dtypes.float32, device=self.device).contiguous().realize()
    self.carry_prev_h = Tensor.zeros(1, max_c, h_dim, dtype=dtypes.float32, device=self.device).contiguous().realize()

    self._nb_var = UOp.variable("nb_m1", 0, max(1, arena.max_blocks - 1))
    self._arange_tail = Tensor.arange(self.n_attn_tail, dtype=dtypes.int32).to(self.device).contiguous().realize()
    self._slice_graphs: dict[tuple[int, int], object] = {}
    self._final_graphs: dict[int, object] = {}
    for c in self.chunk_sizes:
      for s in range(self.num_slices):
        self._slice_graphs[(c, s)] = self._make_slice_jit(c, s, is_final=False)
      self._final_graphs[c] = self._make_slice_jit(c, self.num_slices - 1, is_final=True)

  @property
  def num_graphs(self) -> int:
    return len(self._slice_graphs) + len(self._final_graphs)

  def _make_slice_jit(self, chunk_size: int, slice_idx: int, *, is_final: bool):
    @TinyJit
    def prefill_slice(tokens: Tensor, pos: Tensor, cursor: Tensor, n_valid: Tensor, block_table: Tensor, n_blocks_m1: UOp):
      return self._exec_slice(chunk_size, slice_idx, is_final, tokens, pos, cursor, n_valid, block_table, n_blocks_m1 + 1)
    return prefill_slice

  def _slice_info(self, slice_idx: int) -> tuple[str, int, int]:
    if slice_idx < self.n_pre: return "pre", 0, slice_idx
    core_end = self.n_pre + self.config.loop_num_passes * self.n_core
    if slice_idx < core_end:
      off = slice_idx - self.n_pre
      return "core", off // self.n_core, off % self.n_core
    return "coda", 0, slice_idx - core_end

  def _static_conv(self, conv: StaticShortConv, x: Tensor, logical_idx: int, n_valid: Tensor) -> Tensor:
    _, seq_len, c = x.shape
    k, xf = conv.kernel_size, x.cast(dtypes.float32)
    ctx = self.arena.conv(logical_idx, conv.conv_idx, xf.transpose(1, 2), staging=True, n_valid=n_valid)
    w = conv.weight.cast(dtypes.float32).squeeze(1)
    acc = ctx[:, :, k - 1 : k - 1 + seq_len] * w[:, k - 1].reshape(1, c, 1)
    for lag in range(1, k):
      off = k - 1 - lag
      acc = acc + ctx[:, :, off : off + seq_len] * w[:, off].reshape(1, c, 1)
    return ((acc.transpose(1, 2) + xf) / math.sqrt(k + 1)).cast(x.dtype)

  def _dynamic_conv(self, conv: DynamicShortConv, x: Tensor, dyn_in: Tensor, logical_idx: int, n_valid: Tensor) -> Tensor:
    b, seq_len, c = x.shape
    k, xf = conv.kernel_size, x.cast(dtypes.float32)
    dyn_w = (dyn_in @ conv.weight_proj.T).reshape(b, seq_len, conv.num_heads, k).cast(dtypes.float32)
    weights = conv.static_weight.cast(dtypes.float32).T.reshape(1, 1, conv.num_heads, conv.head_dim, k) + dyn_w.unsqueeze(-2)
    ctx = self.arena.conv(logical_idx, conv.conv_idx, xf.transpose(1, 2), staging=True, n_valid=n_valid)
    lags = [ctx[:, :, (k - 1 - lag) : (k - 1 - lag) + seq_len] for lag in range(k)]
    windows = Tensor.stack(*lags, dim=-1).permute(0, 2, 1, 3).reshape(b, seq_len, conv.num_heads, conv.head_dim, k)
    return (((windows * weights).sum(axis=-1).reshape(b, seq_len, c) + xf) / math.sqrt(2 * k + 1)).cast(x.dtype)

  def _compute_kv(self, attn: Inkling2Attention, k_h: Tensor, v_h: Tensor, spec: LogicalLayerSpec, n_valid: Tensor) -> tuple[Tensor, Tensor]:
    b, q_len, _ = k_h.shape
    k = k_h @ attn.k_proj_weight.T
    k = self._dynamic_conv(attn.k_sconv, k, k_h, spec.logical_idx, n_valid) if isinstance(attn.k_sconv, DynamicShortConv) else self._static_conv(attn.k_sconv, k, spec.logical_idx, n_valid)
    k = l2_clip(k.reshape(b, q_len, attn.num_kv_heads, attn.head_dim), self.config.qk_l2_clip_threshold).transpose(1, 2)
    v = v_h @ attn.v_proj_weight.T
    v = self._dynamic_conv(attn.v_sconv, v, v_h, spec.logical_idx, n_valid) if isinstance(attn.v_sconv, DynamicShortConv) else self._static_conv(attn.v_sconv, v, spec.logical_idx, n_valid)
    v = unweighted_rms_norm(v.reshape(b, q_len, attn.num_kv_heads, attn.head_dim), self.config.rms_norm_eps).transpose(1, 2)
    return k, v

  def _std_attn(self, attn: Inkling2Attention, q: Tensor, q_h: Tensor, k_ctx: Tensor, v_ctx: Tensor, rel_dist: Tensor, valid: Tensor, position_ids: Tensor) -> Tensor:
    b, q_len, _ = q_h.shape
    scores = (q @ repeat_kv(k_ctx, attn.num_kv_groups).transpose(-2, -1)) * attn.scaling + attn.rel_bias(q_h, rel_dist, position_ids)
    scores = valid.where(scores.cast(dtypes.float32), float("-inf"))
    sinks = (q_h @ attn.sink_proj_weight.T).transpose(1, 2).unsqueeze(-1).cast(dtypes.float32)
    probs = Tensor.cat(scores, sinks, dim=-1).softmax(axis=-1)[..., :-1].cast(q.dtype)
    return (probs @ repeat_kv(v_ctx, attn.num_kv_groups)).transpose(1, 2).reshape(b, q_len, attn.num_heads * attn.head_dim)

  def _run_attn(
    self,
    attn: Inkling2Attention,
    q_h: Tensor,
    k_h: Tensor,
    v_h: Tensor,
    *,
    position_ids: Tensor,
    spec: LogicalLayerSpec,
    pos: Tensor,
    cursor: Tensor,
    n_valid: Tensor,
    block_table: Tensor,
    n_blocks: int | UOp,
  ) -> Tensor:
    b, q_len, _ = q_h.shape
    q = (q_h @ attn.q_proj_weight.T).reshape(b, q_len, attn.num_heads, attn.head_dim)
    q = l2_clip(q.cast(dtypes.float32) * attn.q_l2_scale.cast(dtypes.float32), self.config.qk_l2_clip_threshold).cast(q.dtype)
    if attn.log_scaling: q = log_scale(q, position_ids, self.config.log_scaling_n_floor, self.config.log_scaling_alpha)
    q = q.transpose(1, 2)
    k, v = self._compute_kv(attn, k_h, v_h, spec, n_valid)
    if attn.is_sliding:
      k_ctx, v_ctx, rel_dist, valid = self.arena.swa(spec.swa_slot_idx, k, v, staging=True, cursor=cursor, commit=True, pos=pos, n_valid=n_valid)
    else:
      k_ctx, v_ctx, rel_dist, valid = self.arena.full(spec.full_slot_idx, k, v, staging=True, n_blocks=n_blocks, pos=pos, n_valid=n_valid, block_table=block_table)
    out = self._std_attn(attn, q, q_h, k_ctx, v_ctx, rel_dist, valid, position_ids)
    gate = (q_h @ attn.gate_attn_weight.T).cast(dtypes.float32).sigmoid()
    return (out.cast(dtypes.float32) * gate).cast(out.dtype) @ attn.o_proj_weight.T

  def _run_layer(
    self,
    layer: Inkling2DecoderLayer,
    h: Tensor,
    blocks: Tensor | None,
    *,
    messages: Tensor | None,
    position_ids: Tensor,
    spec: LogicalLayerSpec,
    pos: Tensor,
    cursor: Tensor,
    n_valid: Tensor,
    block_table: Tensor,
    n_blocks: int | UOp,
  ) -> Tensor:
    in_dtype, block_res, mlp_msg = h.dtype, h, None
    if layer.is_sliding:
      x = layer.attention_input(blocks, h)[0] if layer.attention_input is not None else h
      if messages is None:
        q_h = k_h = v_h = layer.input_layernorm(x).cast(in_dtype)
      else:
        q_m, k_m, v_m, mlp_msg = (messages[:, :, i, :] for i in range(4))
        q_h = layer.input_layernorm(layer.q_message_gate(x, q_m)).cast(in_dtype)
        k_h = layer.input_layernorm(layer.k_message_gate(x, k_m)).cast(in_dtype)
        v_h = layer.input_layernorm(layer.v_message_gate(x, v_m)).cast(in_dtype)
    else:
      q_r, k_r, v_r = (h, h, h) if layer.attention_input is None else layer.attention_input(blocks, h)
      if messages is not None:
        q_m, k_m, v_m, mlp_msg = (messages[:, :, i, :] for i in range(4))
        q_r, k_r, v_r = layer.q_message_gate(q_r, q_m), layer.k_message_gate(k_r, k_m), layer.v_message_gate(v_r, v_m)
      q_h, k_h, v_h = layer.q_input_layernorm(q_r).cast(in_dtype), layer.k_input_layernorm(k_r).cast(in_dtype), layer.v_input_layernorm(v_r).cast(in_dtype)

    raw_attn = self._run_attn(layer.self_attn, q_h, k_h, v_h, position_ids=position_ids, spec=spec, pos=pos, cursor=cursor, n_valid=n_valid, block_table=block_table, n_blocks=n_blocks)
    attn_out = self._static_conv(layer.post_attention_conv, raw_attn, spec.logical_idx, n_valid).cast(dtypes.float32)

    if layer.is_block_boundary:
      br = block_res.unsqueeze(-2)
      inner_blocks, residual = (br if blocks is None else Tensor.cat(blocks, br, dim=-2)), attn_out
    else:
      inner_blocks, residual = blocks, block_res.cast(dtypes.float32) + attn_out

    h_mlp = layer.mlp_input(inner_blocks, residual)[0]
    if mlp_msg is not None: h_mlp = layer.mlp_message_gate(h_mlp, mlp_msg)
    raw_mlp = layer.mlp(layer.post_attention_layernorm(h_mlp).cast(in_dtype))
    mlp_out = self._static_conv(layer.post_mlp_conv, raw_mlp, spec.logical_idx, n_valid)
    return (residual + mlp_out.cast(dtypes.float32)).cast(in_dtype).contiguous().realize()

  def _lm_head(self, blocks1: Tensor, h1: Tensor, in_dtype) -> Tensor:
    h_final = self.model.model.norm(self.model.model.final_input(blocks1, h1)[0]).cast(in_dtype)
    return softcap((h_final @ self.model.lm_head_weight.T).cast(dtypes.float32), self.config.final_logit_softcapping).contiguous().realize()

  def _run_last_skip(self, layer: Inkling2DecoderLayer, h: Tensor, blocks: Tensor, spec: LogicalLayerSpec, is_final: bool, pos: Tensor, n_valid: Tensor, block_table: Tensor, n_blocks: int | UOp) -> Tensor | None:
    in_dtype, attn = h.dtype, layer.self_attn
    q_r, k_r, v_r = layer.attention_input(blocks, h)
    k_h, v_h = layer.k_input_layernorm(k_r).cast(in_dtype), layer.v_input_layernorm(v_r).cast(in_dtype)
    k, v = self._compute_kv(attn, k_h, v_h, spec, n_valid)
    self.arena.write_full(spec.full_slot_idx, k, v, staging=True, pos=pos, n_valid=n_valid, block_table=block_table)
    if not is_final: return None

    idx7 = (n_valid.reshape(1) - self.n_attn_tail).maximum(0) + self._arange_tail
    q_pos7 = pos.reshape(1, 1) + idx7.reshape(1, self.n_attn_tail)
    q_h7 = layer.q_input_layernorm(_gather_seq(q_r, idx7)).cast(in_dtype)
    q7 = (q_h7 @ attn.q_proj_weight.T).reshape(1, self.n_attn_tail, attn.num_heads, attn.head_dim)
    q7 = log_scale(l2_clip(q7.cast(dtypes.float32) * attn.q_l2_scale.cast(dtypes.float32), self.config.qk_l2_clip_threshold).cast(q7.dtype), q_pos7, self.config.log_scaling_n_floor, self.config.log_scaling_alpha).transpose(1, 2)

    k_ctx, v_ctx, rel_dist, valid = self.arena.read_full(spec.full_slot_idx, q_pos7, q7.dtype, staging=True, n_blocks=n_blocks, pos=pos, block_table=block_table)
    out7 = self._std_attn(attn, q7, q_h7, k_ctx, v_ctx, rel_dist, valid, q_pos7)

    gate7 = (q_h7 @ attn.gate_attn_weight.T).cast(dtypes.float32).sigmoid()
    raw_attn7 = (out7.cast(dtypes.float32) * gate7).cast(out7.dtype) @ attn.o_proj_weight.T
    self.arena.set_conv_state(spec.logical_idx, 2, raw_attn7[:, self.k_conv : self.n_attn_tail, :].cast(dtypes.float32).transpose(1, 2), staging=True)
    attn_out4 = _static_conv_tail(layer.post_attention_conv, raw_attn7, self.n_mlp_tail).cast(dtypes.float32)

    idx4 = idx7[self.n_attn_tail - self.n_mlp_tail :]
    residual4 = _gather_seq(h, idx4).cast(dtypes.float32) + attn_out4
    blocks4 = _gather_seq(blocks, idx4)
    raw_mlp4 = layer.mlp(layer.post_attention_layernorm(layer.mlp_input(blocks4, residual4)[0]).cast(in_dtype))
    self.arena.set_conv_state(spec.logical_idx, 3, raw_mlp4[:, 1 : self.k_conv, :].cast(dtypes.float32).transpose(1, 2), staging=True)
    mlp_out1 = _static_conv_tail(layer.post_mlp_conv, raw_mlp4, 1).cast(dtypes.float32)

    h1 = (residual4[:, -1:, :] + mlp_out1).cast(in_dtype)
    return self._lm_head(blocks4[:, -1:, :, :], h1, in_dtype)

  def _exec_slice(
    self,
    c: int,
    slice_idx: int,
    is_final: bool,
    tokens: Tensor,
    pos: Tensor,
    cursor: Tensor,
    n_valid: Tensor,
    block_table: Tensor,
    n_blocks: int | UOp,
    *,
    force_full_last: bool = False,
  ) -> Tensor | None:
    kind, pass_idx, sub_block = self._slice_info(slice_idx)
    specs = self.schedule[slice_idx * self.slice_size : (slice_idx + 1) * self.slice_size]
    position_ids = self.arena.position_ids(1, c, staging=True, pos=pos)
    in_dtype = self.in_dtype
    prev_blocks: Tensor | None = None
    prev_h: Tensor | None = None

    if kind == "pre":
      if sub_block == 0:
        h = self.model.model.embed_norm(self.model.model.embed_weight[tokens]).cast(in_dtype)
        blocks: Tensor | None = None
      else:
        h = self.carry_h[:, :c].cast(in_dtype)
        blocks = self.carry_blocks[:, :c, :sub_block].cast(in_dtype)
    elif kind == "core":
      if sub_block == 0:
        h = self.carry_pre_h[:, :c].cast(in_dtype)
        blocks = self.carry_blocks[:, :c, : self.n_pre].cast(in_dtype)
      else:
        h = self.carry_h[:, :c].cast(in_dtype)
        blocks = self.carry_blocks[:, :c, : self.n_pre + sub_block].cast(in_dtype)
      if pass_idx > 0:
        prev_blocks = self.carry_prev_blocks[:, :c, : self.n_core - 1].cast(in_dtype) if self.n_core > 1 else None
        prev_h = self.carry_prev_h[:, :c].cast(in_dtype)
    else:
      h = self.carry_h[:, :c].cast(in_dtype)
      blocks = self.carry_blocks[:, :c, : self.n_pre + self.n_core + sub_block].cast(in_dtype)

    is_last_slice = slice_idx == self.num_slices - 1
    run_specs = specs[:-1] if is_last_slice else specs
    for spec in run_specs:
      layer = self.model.model.layers[spec.phys_idx]
      msg = self.model.model.message_input(prev_blocks, prev_h, spec.loop_layer_idx) if (kind == "core" and pass_idx > 0) else None
      nh = self._run_layer(layer, h, blocks, messages=msg, position_ids=position_ids, spec=spec, pos=pos, cursor=cursor, n_valid=n_valid, block_table=block_table, n_blocks=n_blocks)
      if layer.is_block_boundary: blocks = self.model.model._append_block(blocks, h)
      h = nh

    if not is_last_slice:
      assert blocks is not None
      if kind == "pre":
        self.carry_blocks[:, :c, sub_block : sub_block + 1].assign(blocks[:, :, sub_block : sub_block + 1].cast(dtypes.float32)).realize()
        if sub_block == self.n_pre - 1: self.carry_pre_h[:, :c].assign(h.cast(dtypes.float32)).realize()
      elif kind == "core":
        b_idx = self.n_pre + sub_block
        self.carry_blocks[:, :c, b_idx : b_idx + 1].assign(blocks[:, :, b_idx : b_idx + 1].cast(dtypes.float32)).realize()
        if sub_block == self.n_core - 1 and pass_idx < self.config.loop_num_passes - 1:
          self.carry_prev_h[:, :c].assign(h.cast(dtypes.float32)).realize()
          if self.n_core > 1:
            self.carry_prev_blocks[:, :c, : self.n_core - 1].assign(blocks[:, :, self.n_pre + 1 : self.n_pre + self.n_core].cast(dtypes.float32)).realize()
      else:
        b_idx = self.n_pre + self.n_core + sub_block
        self.carry_blocks[:, :c, b_idx : b_idx + 1].assign(blocks[:, :, b_idx : b_idx + 1].cast(dtypes.float32)).realize()
      self.carry_h[:, :c].assign(h.cast(dtypes.float32)).realize()
      return None

    last_spec = specs[-1]
    last_layer = self.model.model.layers[last_spec.phys_idx]
    assert blocks is not None
    if self.skip_last_layer and not force_full_last and not last_layer.is_sliding and not last_layer.is_block_boundary:
      return self._run_last_skip(last_layer, h, blocks, last_spec, is_final, pos, n_valid, block_table, n_blocks)

    nh = self._run_layer(last_layer, h, blocks, messages=None, position_ids=position_ids, spec=last_spec, pos=pos, cursor=cursor, n_valid=n_valid, block_table=block_table, n_blocks=n_blocks)
    if last_layer.is_block_boundary: blocks = self.model.model._append_block(blocks, h)
    if not is_final: return None
    idx1 = (n_valid.reshape(1) - 1).maximum(0)
    return self._lm_head(_gather_seq(blocks, idx1), _gather_seq(nh, idx1), in_dtype)

  def prepare_chunk(
    self,
    tokens: list[int],
    *,
    pos: int | None = None,
    cursor: int | None = None,
    chunk_size: int | None = None,
    is_final: bool = True,
    block_table: Tensor | None = None,
  ) -> ChunkState:
    n_valid = len(tokens)
    if chunk_size is None:
      c = next((cs for cs in self.chunk_sizes if cs >= n_valid), self.chunk_sizes[-1])
    else:
      c = chunk_size
    assert 1 <= n_valid <= c and c in self.chunk_sizes
    p = self.arena.staging_pos if pos is None else pos
    cur = self.arena.staging_cursor if cursor is None else cursor
    bt = self.arena.staging_block_table if block_table is None else block_table
    padded = list(tokens) + [0] * (c - n_valid)
    tokens_t = Tensor([padded], dtype=dtypes.int32, device=self.device).contiguous().realize()
    pos_t = Tensor([p], dtype=dtypes.int32, device=self.device).contiguous().realize()
    cursor_t = Tensor([cur], dtype=dtypes.int32, device=self.device).contiguous().realize()
    n_valid_t = Tensor([n_valid], dtype=dtypes.int32, device=self.device).contiguous().realize()
    nb = max(1, math.ceil((p + n_valid) / self.arena.block_size))
    return ChunkState(tokens_t, pos_t, cursor_t, n_valid_t, bt, nb, p, n_valid, c, is_final, 0)

  def run_slice(self, state: ChunkState, slice_idx: int | None = None) -> Tensor | None:
    if slice_idx is None: slice_idx = state.next_slice
    state.next_slice = slice_idx + 1
    nb_uop = self._nb_var.bind(state.n_blocks - 1)
    if slice_idx == self.num_slices - 1 and state.is_final:
      if self.skip_last_layer and state.n_valid < self.n_attn_tail:
        return self._exec_slice(state.chunk_size, slice_idx, True, state.tokens_t, state.pos_t, state.cursor_t, state.n_valid_t, state.block_table, state.n_blocks, force_full_last=True)
      return self._final_graphs[state.chunk_size](state.tokens_t, state.pos_t, state.cursor_t, state.n_valid_t, state.block_table, nb_uop)
    return self._slice_graphs[(state.chunk_size, slice_idx)](state.tokens_t, state.pos_t, state.cursor_t, state.n_valid_t, state.block_table, nb_uop)

  def finish_chunk(self, state: ChunkState) -> None:
    self.arena.advance(state.n_valid, staging=True)

  def prefill(self, tokens: list[int], *, cut: int | None = None) -> Tensor:
    pos0, total = self.arena.staging_pos, self.arena.staging_pos + len(tokens)
    logits: Tensor | None = None
    for p, n, cs, is_final in plan(pos0, total, cut, self.chunk_sizes):
      st = self.prepare_chunk(tokens[p - pos0 : p - pos0 + n], chunk_size=cs, is_final=is_final)
      for s in range(self.num_slices):
        out = self.run_slice(st, s)
        if out is not None: logits = out
      self.finish_chunk(st)
    assert logits is not None
    return logits
