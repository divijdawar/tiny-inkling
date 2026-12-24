from __future__ import annotations

def plan(pos: int, total: int, cut: int | None = None, chunk_sizes: tuple[int, ...] = (128, 512)):
  while pos < total:
    end = cut if cut and pos < cut else total
    left = end - pos
    n = min(left, max(chunk_sizes))
    if 0 < left - n < 8: n -= 8
    yield pos, n, min(c for c in chunk_sizes if c >= n), pos + n == end
    pos += n

def plan_cut(matched_len: int, divergence_pos: int | None, total: int, *, block_size: int = 64, min_savings: int = 256) -> int | None:
  if divergence_pos is None: return None
  cut = (divergence_pos // block_size) * block_size
  return cut if cut - matched_len >= min_savings and cut < total else None
