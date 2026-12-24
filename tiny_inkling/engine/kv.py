from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.dtype import DType
from tinygrad.uop.ops import KernelInfo

from tiny_inkling.config import Inkling2TextConfig

FP8_MAX = 448.0
FP8_K_SCALE = 16.0
FP8_V_SCALE = 32.0

def _raw_dtype(dt: DType) -> DType:
  if dt == dtypes.fp8e4m3: return dtypes.uint8
  if dt == dtypes.bfloat16: return dtypes.uint16
  return dt

def _np_raw_dtype(dt: DType) -> np.dtype:
  if dt == dtypes.fp8e4m3: return np.dtype(np.uint8)
  if dt == dtypes.bfloat16: return np.dtype(np.uint16)
  return np.dtype(np.float32)

def _align4(n: int) -> int: return (n + 3) & ~3

def _to_raw_np(t: Tensor) -> np.ndarray:
  rd = _raw_dtype(t.dtype)
  return (t.clone().bitcast(rd) if rd != t.dtype else t.contiguous()).numpy()

def _from_raw_np(arr: np.ndarray, dt: DType, device: str) -> Tensor:
  rd = _raw_dtype(dt)
  t = Tensor(arr, dtype=rd, device=device)
  return t.bitcast(dt) if rd != dt else t

def _scatter_kv(pool: Tensor, k: Tensor, v: Tensor, blk: Tensor, off: Tensor) -> Tensor:
  def fxn(p: UOp, ku: UOp, vu: UOp, bu: UOp, ou: UOp) -> UOp:
    b_sz, h_sz, q_sz, d_sz = ku.shape
    b, q, h, d = UOp.range(b_sz, 0), UOp.range(q_sz, 1), UOp.range(h_sz, 2), UOp.range(d_sz, 3)
    bi, oi = bu[b, q].cast(dtypes.weakint), ou[b, q].cast(dtypes.weakint)
    return UOp.group(
      p[bi, 0, h, oi, d].store(ku[b, h, q, d]),
      p[bi, 1, h, oi, d].store(vu[b, h, q, d]),
    ).end(b, q, h, d).sink(arg=KernelInfo(name="kv_scatter"))
  return pool.custom_kernel(k, v, blk, off, fxn=fxn)[0]

@dataclass
class Snapshot:
  pos: int
  swa_k: np.ndarray
  swa_v: np.ndarray
  conv: list[list[np.ndarray]]
  partial_kv: np.ndarray | None
  kv_dtype: DType
  packed: np.ndarray | None = None

  @property
  def nbytes(self) -> int:
    if self.packed is not None: return int(self.packed.nbytes)
    c = sum(a.nbytes for lc in self.conv for a in lc)
    return self.swa_k.nbytes + self.swa_v.nbytes + c + (0 if self.partial_kv is None else self.partial_kv.nbytes)

class KVArena:
  def __init__(
    self,
    config: Inkling2TextConfig,
    *,
    max_slots: int = 8,
    num_blocks: int = 64,
    max_blocks_per_slot: int | None = None,
    block_size: int = 64,
    kv_dtype: DType = dtypes.fp8e4m3,
    device: str | None = None,
  ) -> None:
    if num_blocks < 2: raise ValueError("num_blocks must be >= 2 (block 0 is reserved dummy)")
    self.config, self.max_slots, self.num_blocks, self.block_size = config, max_slots, num_blocks, block_size
    self.max_blocks = max_blocks_per_slot if max_blocks_per_slot is not None else num_blocks
    self.bt_pad = 8
    self.bt_cols = self.max_blocks + self.bt_pad
    self.kv_dtype, self.use_fp8_kv, self.device = kv_dtype, kv_dtype == dtypes.fp8e4m3, device or Device.DEFAULT
    self.schedule = config.logical_schedule()
    self.num_swa, self.num_full = config.num_logical_swa_layers, config.num_logical_full_layers
    self.swa_window = config.sliding_window_size
    self._swa_pow2 = (self.swa_window & (self.swa_window - 1)) == 0
    self.num_swa_kv_heads, self.swa_head_dim = config.swa_num_key_value_heads, config.swa_head_dim
    self.num_full_kv_heads, self.head_dim = config.num_key_value_heads, config.head_dim
    self.conv_state_len = config.sconv_kernel_size - 1

    swa_shape = (max_slots, self.num_swa_kv_heads, self.swa_window, self.swa_head_dim)
    self.swa_k = [Tensor.zeros(*swa_shape, dtype=kv_dtype, device=self.device).contiguous().realize() for _ in range(self.num_swa)]
    self.swa_v = [Tensor.zeros(*swa_shape, dtype=kv_dtype, device=self.device).contiguous().realize() for _ in range(self.num_swa)]

    full_shape = (num_blocks, 2, self.num_full_kv_heads, block_size, self.head_dim)
    self.full_pools = [Tensor.zeros(*full_shape, dtype=kv_dtype, device=self.device).contiguous().realize() for _ in range(self.num_full)]

    self.conv_states: list[list[Tensor]] = []
    self.staging_conv: list[list[Tensor]] = []
    for s in self.schedule:
      kv_d = (self.num_swa_kv_heads * self.swa_head_dim) if s.is_sliding else (self.num_full_kv_heads * self.head_dim)
      dims = (kv_d, kv_d, config.hidden_size, config.hidden_size)
      self.conv_states.append([Tensor.zeros(max_slots, d, self.conv_state_len, dtype=dtypes.float32, device=self.device).contiguous().realize() for d in dims])
      self.staging_conv.append([Tensor.zeros(1, d, self.conv_state_len, dtype=dtypes.float32, device=self.device).contiguous().realize() for d in dims])

    stg_swa_shape = (1, self.num_swa_kv_heads, self.swa_window, self.swa_head_dim)
    self.staging_swa_k = [Tensor.zeros(*stg_swa_shape, dtype=kv_dtype, device=self.device).contiguous().realize() for _ in range(self.num_swa)]
    self.staging_swa_v = [Tensor.zeros(*stg_swa_shape, dtype=kv_dtype, device=self.device).contiguous().realize() for _ in range(self.num_swa)]

    self.block_table = Tensor.zeros(max_slots, self.bt_cols, dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.pos = Tensor.full((max_slots,), -1, dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.cursor = 0
    self.cursor_t = Tensor([0], dtype=dtypes.int32, device=self.device).contiguous().realize()

    self.staging_block_table = Tensor.zeros(1, self.bt_cols, dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.staging_pos = 0
    self.staging_pos_t = Tensor([0], dtype=dtypes.int32, device=self.device).contiguous().realize()
    self.staging_cursor = 0
    self.staging_cursor_t = Tensor([0], dtype=dtypes.int32, device=self.device).contiguous().realize()

    self._host_pos = [-1] * max_slots
    self._host_bt = [[0] * self.bt_cols for _ in range(max_slots)]
    self._host_staging_bt = [0] * self.bt_cols
    self._ring_cols = Tensor.arange(self.swa_window, dtype=dtypes.int32).to(self.device).contiguous().realize()
    self._full_pos = Tensor.arange(self.bt_cols * block_size, dtype=dtypes.int32).to(self.device).contiguous().realize()
    self._conv_offs = Tensor.arange(self.conv_state_len, dtype=dtypes.int32).to(self.device).reshape(1, 1, self.conv_state_len).contiguous().realize()

    self._swa_snap_shape = (self.num_swa, self.num_swa_kv_heads, self.swa_window, self.swa_head_dim)
    self._pkv_snap_shape = (self.num_full, 2, self.num_full_kv_heads, block_size, self.head_dim)
    off = 0
    sk_n = math.prod(self._swa_snap_shape) * kv_dtype.itemsize
    self._pk_sk = (off, sk_n); off = _align4(off + sk_n)
    self._pk_sv = (off, sk_n); off = _align4(off + sk_n)
    self._pk_conv: list[list[tuple[int, int, tuple[int, int]]]] = []
    for lc in self.staging_conv:
      row_l: list[tuple[int, int, tuple[int, int]]] = []
      for c in lc:
        sh = (int(c.shape[1]), int(c.shape[2]))
        nb = sh[0] * sh[1] * 4
        row_l.append((off, nb, sh)); off = _align4(off + nb)
      self._pk_conv.append(row_l)
    pkv_n = math.prod(self._pkv_snap_shape) * kv_dtype.itemsize
    self._pk_pkv = (off, pkv_n); off = _align4(off + pkv_n)
    self._pack_nbytes = off
    self._pack_buf: Tensor | None = None
    self._load_buf: Tensor | None = None

  @property
  def seq_len(self) -> int: return max(0, self._host_pos[0])

  @property
  def max_pos(self) -> int: return max((p for p in self._host_pos if p >= 0), default=0)

  def _enc_k(self, k: Tensor) -> Tensor:
    if self.use_fp8_kv: return (k.cast(dtypes.float32) * FP8_K_SCALE).clip(-FP8_MAX, FP8_MAX).cast(dtypes.fp8e4m3)
    return k if k.dtype == self.kv_dtype else k.cast(self.kv_dtype)

  def _enc_v(self, v: Tensor) -> Tensor:
    if self.use_fp8_kv: return (v.cast(dtypes.float32) * FP8_V_SCALE).clip(-FP8_MAX, FP8_MAX).cast(dtypes.fp8e4m3)
    return v if v.dtype == self.kv_dtype else v.cast(self.kv_dtype)

  def _dec_k(self, k: Tensor, out_dtype: DType) -> Tensor:
    if self.use_fp8_kv: return (k.cast(dtypes.float32) * (1.0 / FP8_K_SCALE)).cast(out_dtype)
    return k if k.dtype == out_dtype else k.cast(out_dtype)

  def _dec_v(self, v: Tensor, out_dtype: DType) -> Tensor:
    if self.use_fp8_kv: return (v.cast(dtypes.float32) * (1.0 / FP8_V_SCALE)).cast(out_dtype)
    return v if v.dtype == out_dtype else v.cast(out_dtype)

  def encode_kv(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    kq, vq = self._enc_k(k).contiguous(), self._enc_v(v).contiguous()
    if self.use_fp8_kv: Tensor.realize(kq, vq)
    return kq, vq

  def decode_kv(self, kq: Tensor, vq: Tensor, out_dtype: DType) -> tuple[Tensor, Tensor]:
    return self._dec_k(kq, out_dtype), self._dec_v(vq, out_dtype)

  def _age(self, cur_t: Tensor) -> Tensor:
    w = self.swa_window
    return ((cur_t - self._ring_cols) & (w - 1)) if self._swa_pow2 else (((cur_t - self._ring_cols) + w) % w)

  def _old_age_0(self, cur_t: Tensor) -> Tensor:
    w = self.swa_window
    if self._swa_pow2: return (((cur_t - 1) - self._ring_cols) & (w - 1)) + 1
    return ((((cur_t - 1) - self._ring_cols) + 2 * w) % w) + 1

  def _ring_idx(self, shift: int) -> Tensor:
    return ((self._ring_cols + Tensor([shift], dtype=dtypes.int32, device=self.device)) % self.swa_window).contiguous().realize()

  def _write_ring_inplace(self, buf: Tensor, src: Tensor, cur: int | UOp, b: int) -> None:
    w, q = self.swa_window, int(src.shape[2])
    if q == 1:
      buf[:b, :, cur : cur + 1, :].assign(src).realize()
      return
    assert isinstance(cur, int)
    if q >= w:
      tail, start = src[:, :, -w:, :], (cur + q - w) % w
      if start == 0:
        buf[:b].assign(tail).realize()
      else:
        split = w - start
        buf[:b, :, start:w, :].assign(tail[:, :, :split, :]).realize()
        buf[:b, :, :start, :].assign(tail[:, :, split:, :]).realize()
      return
    end = cur + q
    if end <= w:
      buf[:b, :, cur:end, :].assign(src).realize()
    else:
      split = w - cur
      buf[:b, :, cur:w, :].assign(src[:, :, :split, :]).realize()
      buf[:b, :, : end - w, :].assign(src[:, :, split:, :]).realize()

  def _write_ring_masked(self, buf: Tensor, src: Tensor, cur_t: Tensor, n_valid: Tensor) -> None:
    w, q_len, b = self.swa_window, int(src.shape[2]), int(src.shape[0])
    off = ((self._ring_cols - cur_t.reshape(1)) + w) % w
    mask = (off < n_valid.reshape(1)).reshape(1, 1, w, 1)
    if q_len <= w: idx = off.clip(0, q_len - 1)
    else: idx = (off + ((n_valid.reshape(1) - 1 - off).maximum(0) // w) * w).clip(0, q_len - 1)
    picked = src[:, :, idx, :]
    dst = buf if b == buf.shape[0] else buf[:b]
    dst.assign(mask.where(picked, dst)).realize()

  def has_swa_prior(self, staging: bool = False) -> bool:
    return (self.staging_pos > 0) if staging else (self.max_pos > 0)

  def position_ids(self, batch_size: int, seq_len: int, *, staging: bool = False, pos: Tensor | None = None) -> Tensor:
    pos_t = pos if pos is not None else (self.staging_pos_t if staging else self.pos[:batch_size])
    offs = Tensor.arange(seq_len, dtype=dtypes.int32).to(self.device).unsqueeze(0)
    return pos_t.maximum(0).unsqueeze(1) + offs

  def swa(
    self,
    swa_idx: int,
    k: Tensor,
    v: Tensor,
    *,
    staging: bool = False,
    cursor: int | UOp | Tensor | None = None,
    commit: bool = True,
    pos: Tensor | None = None,
    n_valid: Tensor | None = None,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, _, q_len, _ = k.shape
    ring_k = self.staging_swa_k[swa_idx] if staging else self.swa_k[swa_idx]
    ring_v = self.staging_swa_v[swa_idx] if staging else self.swa_v[swa_idx]
    capture = pos is not None or n_valid is not None or isinstance(cursor, Tensor)
    cur = (self.staging_cursor if staging else self.cursor) if cursor is None else cursor
    cur_t = cursor if isinstance(cursor, Tensor) else (self.staging_cursor_t if staging else self.cursor_t)
    pos_t = pos if pos is not None else (self.staging_pos_t if staging else self.pos[:b])
    kq, vq = self.encode_kv(k, v)

    if q_len == 1 and (not capture or commit):
      if capture:
        nv = n_valid if n_valid is not None else Tensor([1], dtype=dtypes.int32, device=self.device)
        self._write_ring_masked(ring_k, kq, cur_t, nv)
        self._write_ring_masked(ring_v, vq, cur_t, nv)
      else:
        assert not isinstance(cur, Tensor)
        self._write_ring_inplace(ring_k, kq, cur, b)
        self._write_ring_inplace(ring_v, vq, cur, b)
      age = self._age(cur_t).reshape(1, 1, 1, self.swa_window)
      valid = age <= pos_t.reshape(b, 1, 1, 1)
      return self._dec_k(ring_k[:b], k.dtype), self._dec_v(ring_v[:b], v.dtype), age, valid

    k_eff, v_eff = self.decode_kv(kq, vq, k.dtype)
    q_idx = Tensor.arange(q_len, dtype=dtypes.int32).to(self.device)
    dist_self = q_idx.unsqueeze(1) - q_idx.unsqueeze(0)
    valid_self = ((dist_self >= 0) * (dist_self < self.swa_window)).reshape(1, 1, q_len, q_len).expand(b, 1, q_len, q_len)

    if not capture and not self.has_swa_prior(staging):
      if commit:
        assert not isinstance(cur, Tensor)
        self._write_ring_inplace(ring_k, kq, cur, b)
        self._write_ring_inplace(ring_v, vq, cur, b)
      return k_eff, v_eff, dist_self.reshape(1, 1, q_len, q_len).clone(self.device), valid_self.clone(self.device)

    old_age_0 = self._old_age_0(cur_t)
    dist_old = old_age_0.unsqueeze(0) + q_idx.unsqueeze(1)
    valid_old = (old_age_0.reshape(1, 1, 1, self.swa_window) <= pos_t.reshape(b, 1, 1, 1)) * (dist_old.reshape(1, 1, q_len, self.swa_window) < self.swa_window)
    if commit:
      old_k, old_v = ring_k[:b].clone().realize(), ring_v[:b].clone().realize()
      if capture:
        nv = n_valid if n_valid is not None else Tensor([q_len], dtype=dtypes.int32, device=self.device)
        self._write_ring_masked(ring_k, kq, cur_t, nv)
        self._write_ring_masked(ring_v, vq, cur_t, nv)
      else:
        assert not isinstance(cur, Tensor)
        self._write_ring_inplace(ring_k, kq, cur, b)
        self._write_ring_inplace(ring_v, vq, cur, b)
    else:
      old_k, old_v = ring_k[:b], ring_v[:b]
    k_ctx = Tensor.cat(self._dec_k(old_k, k.dtype), k_eff, dim=2)
    v_ctx = Tensor.cat(self._dec_v(old_v, v.dtype), v_eff, dim=2)
    rel_dist = Tensor.cat(dist_old, dist_self, dim=1).reshape(1, 1, q_len, self.swa_window + q_len)
    valid = Tensor.cat(valid_old, valid_self, dim=3)
    return k_ctx, v_ctx, rel_dist, valid

  def commit_swa(
    self,
    swa_idx: int,
    k: Tensor,
    v: Tensor,
    *,
    staging: bool = False,
    cursor: int | Tensor | None = None,
    n_valid: Tensor | None = None,
    encoded: bool = False,
  ) -> None:
    b, q_len = int(k.shape[0]), int(k.shape[2])
    ring_k = self.staging_swa_k[swa_idx] if staging else self.swa_k[swa_idx]
    ring_v = self.staging_swa_v[swa_idx] if staging else self.swa_v[swa_idx]
    kq, vq = (k, v) if encoded else self.encode_kv(k, v)
    if isinstance(cursor, Tensor) or n_valid is not None:
      cur_t = cursor if isinstance(cursor, Tensor) else (self.staging_cursor_t if staging else self.cursor_t)
      nv = n_valid if n_valid is not None else Tensor([q_len], dtype=dtypes.int32, device=self.device)
      self._write_ring_masked(ring_k, kq, cur_t, nv)
      self._write_ring_masked(ring_v, vq, cur_t, nv)
      return
    cur = (self.staging_cursor if staging else self.cursor) if cursor is None else cursor
    self._write_ring_inplace(ring_k, kq, cur, b)
    self._write_ring_inplace(ring_v, vq, cur, b)

  def write_full(
    self,
    full_idx: int,
    k: Tensor,
    v: Tensor,
    *,
    staging: bool = False,
    pos: Tensor | None = None,
    n_valid: Tensor | None = None,
    block_table: Tensor | None = None,
  ) -> tuple[Tensor, Tensor]:
    b, _, q_len, _ = k.shape
    pos_t = pos if pos is not None else (self.staging_pos_t if staging else self.pos[:b])
    bt = block_table if block_table is not None else (self.staging_block_table if staging else self.block_table[:b])
    offs = Tensor.arange(q_len, dtype=dtypes.int32).to(self.device).unsqueeze(0)
    q_pos = pos_t.unsqueeze(1) + offs
    t_safe = q_pos.maximum(0)
    blk_idx = (t_safe // self.block_size).minimum(bt.shape[1] - 1)
    phys_blk = bt.gather(1, blk_idx)
    if n_valid is not None: phys_blk = (offs < n_valid.reshape(1, 1)).where(phys_blk, 0)
    blk_off = t_safe % self.block_size
    kq, vq = self._enc_k(k).contiguous(), self._enc_v(v).contiguous()
    _scatter_kv(self.full_pools[full_idx], kq, vq, phys_blk.contiguous(), blk_off.contiguous()).realize()
    return kq, vq

  def read_full(
    self,
    full_idx: int,
    q_pos: Tensor,
    out_dtype: DType,
    *,
    staging: bool = False,
    n_blocks: int | UOp | None = None,
    pos: Tensor | None = None,
    block_table: Tensor | None = None,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, q_len = int(q_pos.shape[0]), int(q_pos.shape[1])
    pos_t = pos if pos is not None else (self.staging_pos_t if staging else self.pos[:b])
    bt = block_table if block_table is not None else (self.staging_block_table if staging else self.block_table[:b])
    if n_blocks is None:
      max_t = (self.staging_pos if staging else self.max_pos) + q_len
      nb: int | UOp = max(1, math.ceil(max_t / self.block_size))
    else:
      nb = n_blocks
    kv_len = nb * self.block_size
    g = self.full_pools[full_idx][bt[:, :nb]].permute(2, 0, 3, 1, 4, 5).reshape(2, b, self.num_full_kv_heads, kv_len, self.head_dim)
    k_ctx, v_ctx = self.decode_kv(g[0], g[1], out_dtype)
    kv_pos = self._full_pos[:kv_len]
    rel_dist = (q_pos.unsqueeze(-1) - kv_pos.reshape(1, 1, -1)).unsqueeze(1)
    valid = (rel_dist >= 0) * (pos_t.reshape(b, 1, 1, 1) >= 0)
    return k_ctx, v_ctx, rel_dist, valid

  def full(
    self,
    full_idx: int,
    k: Tensor,
    v: Tensor,
    *,
    staging: bool = False,
    n_blocks: int | UOp | None = None,
    pos: Tensor | None = None,
    n_valid: Tensor | None = None,
    block_table: Tensor | None = None,
  ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, _, q_len, _ = k.shape
    pos_t = pos if pos is not None else (self.staging_pos_t if staging else self.pos[:b])
    offs = Tensor.arange(q_len, dtype=dtypes.int32).to(self.device).unsqueeze(0)
    q_pos = pos_t.unsqueeze(1) + offs
    self.write_full(full_idx, k, v, staging=staging, pos=pos_t, n_valid=n_valid, block_table=block_table)
    return self.read_full(full_idx, q_pos, k.dtype, staging=staging, n_blocks=n_blocks, pos=pos_t, block_table=block_table)

  def conv(self, logical_idx: int, conv_idx: int, x_bct: Tensor, *, staging: bool = False, n_valid: Tensor | None = None) -> Tensor:
    b, c = int(x_bct.shape[0]), int(x_bct.shape[1])
    buf = self.staging_conv[logical_idx][conv_idx] if staging else self.conv_states[logical_idx][conv_idx]
    ctx = Tensor.cat(buf[:b], x_bct.cast(dtypes.float32), dim=2).contiguous().realize()
    if n_valid is None:
      buf[:b].assign(ctx[:, :, -self.conv_state_len :]).realize()
    else:
      idx = (n_valid.reshape(1, 1, 1) + self._conv_offs).expand(b, c, self.conv_state_len)
      buf[:b].assign(ctx.gather(2, idx)).realize()
    return ctx

  def set_conv_state(self, logical_idx: int, conv_idx: int, state: Tensor, *, staging: bool = True) -> None:
    buf = self.staging_conv[logical_idx][conv_idx] if staging else self.conv_states[logical_idx][conv_idx]
    buf.assign(state.cast(dtypes.float32)).realize()

  def advance(self, n: int, *, staging: bool = False) -> None:
    if staging:
      self.staging_pos += n
      self.staging_cursor = (self.staging_cursor + n) % self.swa_window
      self.staging_pos_t.assign(Tensor([self.staging_pos], dtype=dtypes.int32, device=self.device)).realize()
      self.staging_cursor_t.assign(Tensor([self.staging_cursor], dtype=dtypes.int32, device=self.device)).realize()
      return
    self.cursor = (self.cursor + n) % self.swa_window
    self.cursor_t.assign(Tensor([self.cursor], dtype=dtypes.int32, device=self.device)).realize()
    self._host_pos = [p + n if p >= 0 else -1 for p in self._host_pos]
    self.pos.assign((self.pos >= 0).where(self.pos + n, self.pos)).realize()

  def set_slot_block(self, slot: int, logical_blk: int, phys_blk: int) -> None:
    if logical_blk >= self.max_blocks: raise ValueError(f"logical_blk={logical_blk} >= max_blocks={self.max_blocks}")
    self._host_bt[slot][logical_blk] = phys_blk
    self.block_table.assign(Tensor(self._host_bt, dtype=dtypes.int32, device=self.device)).realize()

  def set_slot_blocks(self, slot: int, blocks: Sequence[int]) -> None:
    if len(blocks) > self.max_blocks: raise ValueError(f"{len(blocks)} blocks > max_blocks={self.max_blocks}")
    row = [0] * self.bt_cols
    row[: len(blocks)] = blocks
    self._host_bt[slot] = row
    self.block_table[slot : slot + 1, :].assign(Tensor([row], dtype=dtypes.int32, device=self.device)).realize()

  def set_staging_blocks(self, blocks: Sequence[int]) -> None:
    if len(blocks) > self.max_blocks: raise ValueError(f"{len(blocks)} blocks > max_blocks={self.max_blocks}")
    row = [0] * self.bt_cols
    row[: len(blocks)] = blocks
    self._host_staging_bt = row
    self.staging_block_table.assign(Tensor([row], dtype=dtypes.int32, device=self.device)).realize()

  def set_slot_pos(self, slot: int, pos: int) -> None:
    self._host_pos[slot] = pos
    self.pos[slot : slot + 1].assign(Tensor([pos], dtype=dtypes.int32, device=self.device)).realize()

  def clear_slot(self, slot: int) -> None:
    self.set_slot_pos(slot, -1)
    self.set_slot_blocks(slot, [])
    for lc in self.conv_states:
      for c in lc: c[slot : slot + 1].assign(Tensor.zeros(1, c.shape[1], c.shape[2], dtype=dtypes.float32, device=self.device)).realize()

  def reset_staging(self) -> None:
    self.staging_pos = 0
    self.staging_cursor = 0
    self.staging_pos_t.assign(Tensor([0], dtype=dtypes.int32, device=self.device)).realize()
    self.staging_cursor_t.assign(Tensor([0], dtype=dtypes.int32, device=self.device)).realize()
    self.set_staging_blocks([])
    for i in range(self.num_swa):
      self.staging_swa_k[i].assign(Tensor.zeros_like(self.staging_swa_k[i])).realize()
      self.staging_swa_v[i].assign(Tensor.zeros_like(self.staging_swa_v[i])).realize()
    for lc in self.staging_conv:
      for c in lc: c.assign(Tensor.zeros_like(c)).realize()

  def join_staging(self, slot: int) -> None:
    idx = self._ring_idx((self.staging_cursor - self.cursor) % self.swa_window)
    for i in range(self.num_swa):
      self.swa_k[i][slot : slot + 1].assign(self.staging_swa_k[i][:, :, idx]).realize()
      self.swa_v[i][slot : slot + 1].assign(self.staging_swa_v[i][:, :, idx]).realize()
    for l_idx in range(len(self.schedule)):
      for c_idx in range(4):
        self.conv_states[l_idx][c_idx][slot : slot + 1].assign(self.staging_conv[l_idx][c_idx]).realize()
    self._host_bt[slot] = list(self._host_staging_bt)
    self.block_table[slot : slot + 1, :].assign(self.staging_block_table).realize()
    self.set_slot_pos(slot, self.staging_pos)

  def _get_pack_buf(self) -> Tensor:
    if self._pack_buf is None:
      self._pack_buf = Tensor.zeros(self._pack_nbytes, dtype=dtypes.uint8, device=self.device).contiguous().realize()
    return self._pack_buf

  def _get_load_buf(self) -> Tensor:
    if self._load_buf is None:
      self._load_buf = Tensor.zeros(self._pack_nbytes, dtype=dtypes.uint8, device=self.device).contiguous().realize()
    return self._load_buf

  def _to_u8(self, t: Tensor, nbytes: int) -> list[Tensor]:
    u8 = t.contiguous().bitcast(dtypes.uint8).reshape(-1)
    pad = _align4(nbytes) - nbytes
    return [u8, Tensor.zeros(pad, dtype=dtypes.uint8, device=self.device)] if pad else [u8]

  def _unpack_host_snapshot(self, host_u8: np.ndarray, pos: int) -> Snapshot:
    raw_dt = _np_raw_dtype(self.kv_dtype)
    sk_off, sk_n = self._pk_sk
    sv_off, sv_n = self._pk_sv
    sk = np.frombuffer(host_u8, dtype=raw_dt, count=sk_n // raw_dt.itemsize, offset=sk_off).reshape(self._swa_snap_shape)
    sv = np.frombuffer(host_u8, dtype=raw_dt, count=sv_n // raw_dt.itemsize, offset=sv_off).reshape(self._swa_snap_shape)
    conv = [
      [np.frombuffer(host_u8, dtype=np.float32, count=nb // 4, offset=off).reshape(sh) for off, nb, sh in row_l]
      for row_l in self._pk_conv
    ]
    rem = pos % self.block_size
    if rem > 0:
      pk_off, pk_n = self._pk_pkv
      pkv_full = np.frombuffer(host_u8, dtype=raw_dt, count=pk_n // raw_dt.itemsize, offset=pk_off).reshape(self._pkv_snap_shape)
      partial_kv: np.ndarray | None = pkv_full[:, :, :, :rem, :]
    else:
      partial_kv = None
    return Snapshot(pos=pos, swa_k=sk, swa_v=sv, conv=conv, partial_kv=partial_kv, kv_dtype=self.kv_dtype, packed=host_u8)

  def _pack_host_snapshot(self, snap: Snapshot) -> np.ndarray:
    if snap.packed is not None: return snap.packed
    out = np.zeros(self._pack_nbytes, dtype=np.uint8)
    sk_off, sk_n = self._pk_sk
    sv_off, sv_n = self._pk_sv
    out[sk_off : sk_off + sk_n] = np.ascontiguousarray(snap.swa_k).view(np.uint8).reshape(-1)
    out[sv_off : sv_off + sv_n] = np.ascontiguousarray(snap.swa_v).view(np.uint8).reshape(-1)
    for l_idx, row_l in enumerate(self._pk_conv):
      for c_idx, (off, nb, _) in enumerate(row_l):
        out[off : off + nb] = np.ascontiguousarray(snap.conv[l_idx][c_idx], dtype=np.float32).view(np.uint8).reshape(-1)
    if snap.partial_kv is not None:
      rem = snap.pos % self.block_size
      if rem > 0:
        raw_dt = _np_raw_dtype(self.kv_dtype)
        pk_off, pk_n = self._pk_pkv
        dst = np.frombuffer(out, dtype=raw_dt, count=pk_n // raw_dt.itemsize, offset=pk_off).reshape(self._pkv_snap_shape)
        dst[:, :, :, :rem, :] = snap.partial_kv
    return out

  def _unpack_device_to_staging(self, load_buf: Tensor, pos: int, blocks: Sequence[int]) -> None:
    sk_off, sk_n = self._pk_sk
    sv_off, sv_n = self._pk_sv
    sk_all = load_buf[sk_off : sk_off + sk_n].bitcast(self.kv_dtype).reshape(self._swa_snap_shape)
    sv_all = load_buf[sv_off : sv_off + sv_n].bitcast(self.kv_dtype).reshape(self._swa_snap_shape)
    for i in range(self.num_swa):
      self.staging_swa_k[i].assign(sk_all[i : i + 1]).realize()
      self.staging_swa_v[i].assign(sv_all[i : i + 1]).realize()
    for l_idx, row_l in enumerate(self._pk_conv):
      for c_idx, (off, nb, sh) in enumerate(row_l):
        self.staging_conv[l_idx][c_idx].assign(load_buf[off : off + nb].bitcast(dtypes.float32).reshape(1, sh[0], sh[1])).realize()
    rem = pos % self.block_size
    if rem > 0:
      partial_block = blocks[pos // self.block_size]
      assert partial_block > 0
      pk_off, pk_n = self._pk_pkv
      pkv_all = load_buf[pk_off : pk_off + pk_n].bitcast(self.kv_dtype).reshape(self._pkv_snap_shape)
      for f in range(self.num_full):
        self.full_pools[f][partial_block, :, :, :rem, :].assign(pkv_all[f, :, :, :rem, :]).realize()
    self.set_staging_blocks(blocks)
    self.staging_pos = pos
    self.staging_cursor = 0
    self.staging_pos_t.assign(Tensor([pos], dtype=dtypes.int32, device=self.device)).realize()
    self.staging_cursor_t.assign(Tensor([0], dtype=dtypes.int32, device=self.device)).realize()

  def pack_snapshot(
    self,
    pos: int,
    cursor: int,
    blocks: Sequence[int],
    *,
    staging: bool = True,
    slot: int | None = None,
  ) -> Snapshot:
    idx = self._ring_idx(cursor)
    if staging:
      sk_all = Tensor.cat(*[self.staging_swa_k[i][:, :, idx] for i in range(self.num_swa)], dim=0)
      sv_all = Tensor.cat(*[self.staging_swa_v[i][:, :, idx] for i in range(self.num_swa)], dim=0)
      conv_all = [self.staging_conv[l][c][0] for l in range(len(self.schedule)) for c in range(4)]
    else:
      assert slot is not None
      sk_all = Tensor.cat(*[self.swa_k[i][slot : slot + 1][:, :, idx] for i in range(self.num_swa)], dim=0)
      sv_all = Tensor.cat(*[self.swa_v[i][slot : slot + 1][:, :, idx] for i in range(self.num_swa)], dim=0)
      conv_all = [self.conv_states[l][c][slot] for l in range(len(self.schedule)) for c in range(4)]
    rem = pos % self.block_size
    if rem > 0:
      blk_t = Tensor([blocks[pos // self.block_size]], dtype=dtypes.int32, device=self.device).realize()
      pkv_all = Tensor.cat(*[p[blk_t] for p in self.full_pools], dim=0)
    else:
      pkv_all = Tensor.zeros(*self._pkv_snap_shape, dtype=self.kv_dtype, device=self.device)
    parts: list[Tensor] = []
    parts += self._to_u8(sk_all, self._pk_sk[1])
    parts += self._to_u8(sv_all, self._pk_sv[1])
    conv_it = iter(conv_all)
    for row_l in self._pk_conv:
      for _, nb, _ in row_l: parts += self._to_u8(next(conv_it), nb)
    parts += self._to_u8(pkv_all, self._pk_pkv[1])
    pack_buf = self._get_pack_buf()
    pack_buf.assign(Tensor.cat(*parts, dim=0)).realize()
    Device[self.device].synchronize()
    buf = pack_buf.uop.buffer
    host_u8 = np.empty(self._pack_nbytes, dtype=np.uint8)
    buf.allocator._copyout(memoryview(host_u8), buf._buf)
    return self._unpack_host_snapshot(host_u8, pos)

  def load_packed_snapshot(self, snap: Snapshot, blocks: Sequence[int]) -> None:
    packed = np.ascontiguousarray(self._pack_host_snapshot(snap))
    load_buf = self._get_load_buf()
    buf = load_buf.uop.buffer
    buf.allocator._copyin(buf._buf, memoryview(packed))
    self._unpack_device_to_staging(load_buf, snap.pos, blocks)

  def take_snapshot(self, *, slot: int | None = None, staging: bool = False) -> Snapshot:
    if staging:
      pos, idx, bt = self.staging_pos, self._ring_idx(self.staging_cursor), self._host_staging_bt
      sk = np.stack([_to_raw_np(self.staging_swa_k[i][:, :, idx][0]) for i in range(self.num_swa)], axis=0)
      sv = np.stack([_to_raw_np(self.staging_swa_v[i][:, :, idx][0]) for i in range(self.num_swa)], axis=0)
      conv = [[self.staging_conv[l][c][0].numpy() for c in range(4)] for l in range(len(self.schedule))]
    else:
      assert slot is not None
      pos, idx, bt = self._host_pos[slot], self._ring_idx(self.cursor), self._host_bt[slot]
      sk = np.stack([_to_raw_np(self.swa_k[i][slot : slot + 1][:, :, idx][0]) for i in range(self.num_swa)], axis=0)
      sv = np.stack([_to_raw_np(self.swa_v[i][slot : slot + 1][:, :, idx][0]) for i in range(self.num_swa)], axis=0)
      conv = [[self.conv_states[l][c][slot].numpy() for c in range(4)] for l in range(len(self.schedule))]
    rem = pos % self.block_size
    if rem > 0:
      blk_t = Tensor([bt[pos // self.block_size]], dtype=dtypes.int32, device=self.device).realize()
      partial_kv = np.concatenate([_to_raw_np(p[blk_t])[:, :, :, :rem] for p in self.full_pools], axis=0)
    else:
      partial_kv = None
    return Snapshot(pos=pos, swa_k=sk, swa_v=sv, conv=conv, partial_kv=partial_kv, kv_dtype=self.kv_dtype)

  def load_snapshot_to_staging(self, snap: Snapshot, blocks: Sequence[int]) -> None:
    if snap.packed is not None:
      self.load_packed_snapshot(snap, blocks)
      return
    for i in range(self.num_swa):
      self.staging_swa_k[i].assign(_from_raw_np(snap.swa_k[i], self.kv_dtype, self.device).unsqueeze(0)).realize()
      self.staging_swa_v[i].assign(_from_raw_np(snap.swa_v[i], self.kv_dtype, self.device).unsqueeze(0)).realize()
    for l_idx in range(len(self.schedule)):
      for c_idx in range(4):
        self.staging_conv[l_idx][c_idx].assign(Tensor(snap.conv[l_idx][c_idx], dtype=dtypes.float32, device=self.device).unsqueeze(0)).realize()
    if snap.partial_kv is not None:
      rem = snap.pos % self.block_size
      partial_block = blocks[snap.pos // self.block_size]
      assert partial_block > 0
      for f in range(self.num_full):
        self.full_pools[f][partial_block, :, :, :rem, :].assign(_from_raw_np(snap.partial_kv[f], self.kv_dtype, self.device)).realize()
    self.set_staging_blocks(blocks)
    self.staging_pos = snap.pos
    self.staging_cursor = 0
    self.staging_pos_t.assign(Tensor([snap.pos], dtype=dtypes.int32, device=self.device)).realize()
    self.staging_cursor_t.assign(Tensor([0], dtype=dtypes.int32, device=self.device)).realize()

  def init_contiguous_slots(self, n_slots: int = 1) -> None:
    per_slot = (self.num_blocks - 1) // n_slots
    if per_slot < 1: raise ValueError("Not enough blocks for requested contiguous slots")
    for s in range(n_slots):
      start = 1 + s * per_slot
      self.set_slot_blocks(s, list(range(start, start + min(per_slot, self.max_blocks))))
      self.set_slot_pos(s, 0)

  def reset(self) -> None:
    self.cursor = 0
    self.cursor_t.assign(Tensor([0], dtype=dtypes.int32, device=self.device)).realize()
    for s in range(self.max_slots): self.clear_slot(s)
    self.reset_staging()

  def vram_bytes(self) -> dict[str, int]:
    swa = sum(t.nbytes() for t in self.swa_k) + sum(t.nbytes() for t in self.swa_v)
    full = sum(t.nbytes() for t in self.full_pools)
    conv = sum(c.nbytes() for lc in self.conv_states for c in lc)
    staging = sum(t.nbytes() for t in self.staging_swa_k) + sum(t.nbytes() for t in self.staging_swa_v) + sum(c.nbytes() for lc in self.staging_conv for c in lc)
    meta = self.block_table.nbytes() + self.pos.nbytes() + self.staging_block_table.nbytes()
    return {"swa_bytes": swa, "full_bytes": full, "conv_bytes": conv, "staging_bytes": staging, "meta_bytes": meta, "total_bytes": swa + full + conv + staging + meta}
