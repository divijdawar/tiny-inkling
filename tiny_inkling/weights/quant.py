from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.dtype import DType

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_E2M1_NP = np.array(E2M1_VALUES, dtype=np.float32)
_E2M1_LUT: dict[str, Tensor] = {}

def _e2m1_lut(device: str) -> Tensor:
  if device not in _E2M1_LUT:
    _E2M1_LUT[device] = Tensor(E2M1_VALUES, dtype=dtypes.float32, device=device).contiguous().realize()
  return _E2M1_LUT[device]

def dequantize_nvfp4(weight_u8: Tensor, scale_fp8: Tensor, amax: Tensor, denom: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor:
  lead, rows, cols = weight_u8.shape[:-2], weight_u8.shape[-2], weight_u8.shape[-1] * 2
  codes = weight_u8.cast(dtypes.int32)
  nibbles = (codes & 0xF).stack(codes >> 4, dim=-1).reshape(*lead, rows, cols // 16, 16)
  vals = _e2m1_lut(weight_u8.device)[nibbles] * scale_fp8.cast(dtypes.float32).unsqueeze(-1)
  factor = (amax.cast(dtypes.float32) / denom.cast(dtypes.float32).reshape(())).reshape(*lead, 1, 1, 1)
  return (vals * factor).reshape(*lead, rows, cols).cast(dtype)

def dequantize_mxfp8(weight_fp8: Tensor, scale_u8: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor:
  lead, rows, cols = weight_fp8.shape[:-2], weight_fp8.shape[-2], weight_fp8.shape[-1]
  vals = weight_fp8.cast(dtypes.float32).reshape(*lead, rows, cols // 32, 32)
  return (vals * (scale_u8.cast(dtypes.float32) - 127.0).exp2().unsqueeze(-1)).reshape(*lead, rows, cols).cast(dtype)

class ExpertWeightBank:
  interleaved_w13: bool
  def gather_dequantize(self, idx: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor: raise NotImplementedError
  def dequantize_all(self, dtype: DType = dtypes.bfloat16) -> Tensor: raise NotImplementedError

@dataclass
class DenseExpertWeight(ExpertWeightBank):
  weight: Tensor
  interleaved_w13: bool = False
  def gather_dequantize(self, idx: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor: return self.weight[idx].cast(dtype)
  def dequantize_all(self, dtype: DType = dtypes.bfloat16) -> Tensor: return self.weight.cast(dtype)

@dataclass
class NVFP4ExpertWeight(ExpertWeightBank):
  weight: Tensor
  scale: Tensor
  amax: Tensor
  outer_scale_denominator: Tensor
  interleaved_w13: bool = True
  def gather_dequantize(self, idx: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor:
    return dequantize_nvfp4(self.weight[idx], self.scale[idx], self.amax[idx], self.outer_scale_denominator, dtype)
  def dequantize_all(self, dtype: DType = dtypes.bfloat16) -> Tensor:
    return dequantize_nvfp4(self.weight, self.scale, self.amax, self.outer_scale_denominator, dtype)

@dataclass
class MXFP8ExpertWeight(ExpertWeightBank):
  weight: Tensor
  scale: Tensor
  interleaved_w13: bool = True
  def gather_dequantize(self, idx: Tensor, dtype: DType = dtypes.bfloat16) -> Tensor:
    return dequantize_mxfp8(self.weight[idx], self.scale[idx], dtype)
  def dequantize_all(self, dtype: DType = dtypes.bfloat16) -> Tensor:
    return dequantize_mxfp8(self.weight, self.scale, dtype)

def _fp32_to_fp8_u8(x: np.ndarray) -> np.ndarray:
  return Tensor(np.ascontiguousarray(x, dtype=np.float32), device="CPU").cast(dtypes.fp8e4m3).bitcast(dtypes.uint8).numpy()

def quantize_to_nvfp4(w: np.ndarray, outer_scale_denominator: float = 6.0 * 448.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  e, rows, cols = w.shape
  wf = w.astype(np.float32)
  amax = np.maximum(np.max(np.abs(wf), axis=(1, 2)), 1e-12).astype(np.float32)
  denom = np.array([outer_scale_denominator], dtype=np.float32)
  factor = amax / denom[0]
  blocks = wf.reshape(e, rows, cols // 16, 16)
  raw_scale = np.clip(np.max(np.abs(blocks), axis=-1) / np.maximum(6.0 * factor[:, None, None], 1e-30), 0.0, 448.0)
  scale_u8 = _fp32_to_fp8_u8(raw_scale)
  scale_q = Tensor(scale_u8, dtype=dtypes.uint8, device="CPU").bitcast(dtypes.fp8e4m3).cast(dtypes.float32).numpy()
  scaled = blocks / np.maximum(scale_q * factor[:, None, None], 1e-30)[..., None]
  codes = np.argmin(np.abs(scaled[..., None] - _E2M1_NP), axis=-1).astype(np.uint8).reshape(e, rows, cols // 2, 2)
  return (codes[..., 0] & 0xF) | ((codes[..., 1] & 0xF) << 4), scale_u8, amax, denom

def quantize_to_mxfp8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  e, rows, cols = w.shape
  blocks = w.astype(np.float32).reshape(e, rows, cols // 32, 32)
  exp = np.clip(np.ceil(np.log2(np.maximum(np.max(np.abs(blocks), axis=-1), 1e-30) / 448.0)).astype(np.int32), -127, 127)
  scaled = np.clip(blocks * np.exp2(-exp.astype(np.float32))[..., None], -448.0, 448.0).reshape(e, rows, cols)
  return _fp32_to_fp8_u8(scaled), (exp + 127).astype(np.uint8)
