from __future__ import annotations

import math
from typing import Sequence

from tinygrad import Tensor, TinyJit, UOp, dtypes

from tiny_inkling.engine.kv import KVArena
from tiny_inkling.model.inkling2 import Inkling2ForCausalLM

def _default_buckets(max_slots: int) -> tuple[int, ...]:
  out, b = [], 1
  while b < max_slots:
    out.append(b)
    b *= 2
  out.append(max_slots)
  return tuple(out)

class DecodeRunner:
  def __init__(
    self,
    model: Inkling2ForCausalLM,
    arena: KVArena,
    *,
    batch_buckets: tuple[int, ...] | None = None,
    return_logits: bool = False,
  ) -> None:
    self.model, self.arena, self.return_logits = model, arena, return_logits
    self.buckets = tuple(sorted(set(batch_buckets or _default_buckets(arena.max_slots))))
    if not self.buckets or self.buckets[0] < 1 or self.buckets[-1] > arena.max_slots:
      raise ValueError(f"invalid batch_buckets={self.buckets} for max_slots={arena.max_slots}")
    self._cur_var = UOp.variable("cur", 0, max(1, arena.swa_window - 1))
    self._nb_var = UOp.variable("nb_m1", 0, max(1, arena.max_blocks - 1))
    self._graphs = {b: self._make_jit() for b in self.buckets}

  @property
  def num_graphs(self) -> int: return len(self._graphs)

  def bucket_for(self, active_batch_size: int) -> int:
    for b in self.buckets:
      if b >= active_batch_size: return b
    raise ValueError(f"active_batch_size={active_batch_size} exceeds buckets={self.buckets}")

  def _make_jit(self):
    @TinyJit
    def decode_step(tokens: Tensor, cursor: UOp, n_blocks_m1: UOp) -> Tensor:
      logits = self.model(
        tokens, cache=self.arena, staging=False, last_token_only=True,
        cursor=cursor, n_blocks=n_blocks_m1 + 1, advance=False,
      )[:, 0, :]
      return (logits if self.return_logits else logits.argmax(axis=-1)).realize()
    return decode_step

  def run(self, slot_tokens: Sequence[int]) -> Tensor:
    n = len(slot_tokens)
    b = self.bucket_for(n)
    ids = list(slot_tokens) + [0] * (b - n)
    toks = Tensor([[t] for t in ids], dtype=dtypes.int32, device=self.arena.device).contiguous().realize()
    nb = max(1, math.ceil((self.arena.max_pos + 1) / self.arena.block_size))
    out = self._graphs[b](toks, self._cur_var.bind(self.arena.cursor), self._nb_var.bind(nb - 1))
    self.arena.advance(1, staging=False)
    return out[:n]

  def step(self, slot_tokens: Sequence[int]) -> list[int]:
    assert not self.return_logits
    return [int(x) for x in self.run(slot_tokens).numpy()]
