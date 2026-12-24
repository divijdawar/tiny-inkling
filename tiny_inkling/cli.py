from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

from tinygrad import Device, dtypes

from tiny_inkling.config import Inkling2Config
from tiny_inkling.engine import Engine, KVArena, KVManager
from tiny_inkling.model.inkling2 import Inkling2ForCausalLM
from tiny_inkling.weights.loader import load_inkling2_weights

def _load_prompts(args: argparse.Namespace, model_dir: Path):
  if args.prompt_ids:
    return None, [[int(x) for x in s.split(",") if x.strip()] for s in args.prompt_ids]
  try:
    from tokenizers import Tokenizer  # type: ignore[import-not-found]
    if not args.raw: from jinja2.sandbox import ImmutableSandboxedEnvironment  # type: ignore[import-not-found]
  except ImportError:
    print("install `tiny-inkling[tokenizer]` or pass --prompt-ids", file=sys.stderr)
    sys.exit(2)
  tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
  prompts = args.prompt or ["Explain in one sentence why the sky is blue."]
  if args.raw: return tok, [tok.encode(s).ids for s in prompts]
  src = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
  src = src.replace("{%- generation -%}", "{%- if true -%}").replace("{%- endgeneration -%}", "{%- endif -%}")  # transformers-only tag
  tmpl = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(src)
  return tok, [tok.encode(tmpl.render(messages=[{"role": "user", "content": s}]), add_special_tokens=False).ids for s in prompts]

def main() -> None:
  p = argparse.ArgumentParser(description="tiny-inkling CLI")
  p.add_argument("--model-dir", required=True)
  p.add_argument("--prompt", action="append", default=None)
  p.add_argument("--prompt-ids", action="append", default=None)
  p.add_argument("--raw", action="store_true")
  p.add_argument("--max-new-tokens", type=int, default=64)
  p.add_argument("--kv-dtype", choices=["fp8", "bf16", "f32"], default="fp8")
  p.add_argument("--max-context", type=int, default=4096)
  p.add_argument("--block-size", type=int, default=64)
  p.add_argument("--max-slots", type=int, default=8)
  p.add_argument("--num-blocks", type=int, default=None)
  p.add_argument("--slices-per-step", type=int, default=1)
  p.add_argument("--chunk-sizes", default="128,512")
  p.add_argument("--moe-token-chunk", type=int, default=8)
  p.add_argument("--ignore-eos", action="store_true")
  p.add_argument("--device", default=None)
  args = p.parse_args()

  dev = args.device or Device.DEFAULT
  kv_dtype = {"fp8": dtypes.fp8e4m3, "bf16": dtypes.bfloat16, "f32": dtypes.float32}[args.kv_dtype]
  chunk_sizes = tuple(int(x) for x in args.chunk_sizes.split(",") if x.strip())
  model_dir = Path(args.model_dir)
  cfg = Inkling2Config.from_json(model_dir)

  t0 = time.perf_counter()
  model = Inkling2ForCausalLM(cfg.text_config, dtype=dtypes.bfloat16, device=dev, moe_token_chunk=args.moe_token_chunk)
  stats = load_inkling2_weights(model, model_dir, device=dev, compute_dtype=dtypes.bfloat16)
  print(f"loaded {stats['loaded_tensors']} tensors in {time.perf_counter() - t0:.2f}s (device={dev})")

  tokenizer, prompts = _load_prompts(args, model_dir)
  max_blocks = max(1, math.ceil(args.max_context / args.block_size))
  num_blocks = args.num_blocks if args.num_blocks is not None else (2 + args.max_slots * max_blocks)
  arena = KVArena(
    cfg.text_config,
    max_slots=args.max_slots,
    num_blocks=num_blocks,
    max_blocks_per_slot=max_blocks,
    block_size=args.block_size,
    kv_dtype=kv_dtype,
    device=dev,
  )
  mgr = KVManager(arena)
  eng = Engine(
    model,
    arena,
    mgr,
    slices_per_step=args.slices_per_step,
    chunk_sizes=chunk_sizes,
    stop_on_eos=not args.ignore_eos,
  )
  print(f"kv arena: {arena.vram_bytes()['total_bytes'] / 1e6:.1f} MB (slots={args.max_slots}, blocks={num_blocks}, kv={args.kv_dtype})")

  t_start = time.perf_counter()
  rids = [eng.submit(ids, max_new_tokens=args.max_new_tokens) for ids in prompts]
  t_first: dict[int, float] = {}
  t_last: dict[int, float] = {}
  while eng.has_work():
    emitted = eng.step()
    if emitted:
      now = time.perf_counter()
      for rid in emitted:
        if rid not in t_first: t_first[rid] = now
        t_last[rid] = now
  wall_s = time.perf_counter() - t_start

  total_out = 0
  for i, rid in enumerate(rids):
    out_ids = eng.pop(rid)
    n = len(out_ids)
    total_out += n
    ttft_ms = (t_first[rid] - t_start) * 1000.0 if rid in t_first else 0.0
    dec_s = max(1e-6, t_last[rid] - t_first[rid]) if rid in t_first and n > 1 else 0.0
    tpot_ms = (dec_s / (n - 1)) * 1000.0 if n > 1 else 0.0
    tok_s = (n - 1) / dec_s if n > 1 else 0.0
    print(f"[req {i}] in={len(prompts[i])} out={n} TTFT={ttft_ms:.1f}ms TPOT={tpot_ms:.2f}ms ({tok_s:.2f} tok/s)")
    print(tokenizer.decode(out_ids) if tokenizer is not None else out_ids)
  if len(rids) > 1:
    print(f"[agg] {len(rids)} reqs, {total_out} tok in {wall_s:.2f}s ({total_out / max(1e-6, wall_s):.2f} tok/s)")

if __name__ == "__main__":
  main()
