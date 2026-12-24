#!/usr/bin/env python3
from __future__ import annotations

import argparse, asyncio, datetime as dt, json, math, os, shlex, signal, ssl, statistics, subprocess, sys, time, urllib.parse
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"
_WORDS = (
  "quantum", "matrix", "vector", "tensor", "kernel", "memory", "bandwidth", "latency",
  "router", "expert", "layer", "window", "cache", "stream", "buffer", "signal",
  "compute", "shader", "dispatch", "pipeline", "schedule", "packet", "stride", "offset",
  "register", "thread", "warp", "block", "grid", "tile", "scale", "norm",
)

@dataclass
class RequestResult:
  request_id: int
  ok: bool
  error: str = ""
  http_status: int = 0
  ttft_s: float = 0.0
  total_s: float = 0.0
  itl_s: list[float] = field(default_factory=list)
  prompt_tokens: int = 0
  completion_tokens: int = 0
  output_text: str = ""
  reasoning_text: str = ""

@dataclass
class ScenarioSummary:
  backend: str
  model: str
  endpoint: str
  concurrency: int
  target_input_len: int
  target_output_len: int
  num_prompts: int
  succeeded: int
  failed: int
  wall_time_s: float
  avg_prompt_tokens: float
  avg_completion_tokens: float
  ttft_mean_ms: float
  ttft_p50_ms: float
  ttft_p95_ms: float
  ttft_p99_ms: float
  tpot_mean_ms: float
  tpot_p50_ms: float
  tpot_p95_ms: float
  tpot_p99_ms: float
  itl_mean_ms: float
  itl_p50_ms: float
  itl_p95_ms: float
  itl_p99_ms: float
  per_req_decode_tok_s: float
  agg_output_tok_s: float
  agg_prompt_tok_s: float
  peak_vram_mib: float
  avg_gpu_util_pct: float

def percentile(vals: list[float], p: float) -> float:
  if not vals: return 0.0
  s = sorted(vals)
  k = (len(s) - 1) * (p / 100.0)
  f, c = math.floor(k), math.ceil(k)
  return s[int(k)] if f == c else s[f] * (c - k) + s[c] * (k - f)

def build_prompt(target_tokens: int, req_idx: int, shared_prefix: int = 0, bust_cache: bool = True) -> str:
  parts, rem = [], max(16, target_tokens)
  if shared_prefix > 0:
    n = min(shared_prefix, max(0, rem - 16))
    if n > 0:
      parts += ["Shared context:", " ".join(_WORDS[i % len(_WORDS)] for i in range(n))]
      rem -= n
  if bust_cache:
    parts.append(f"[bench-{req_idx:05d}-{(req_idx * 2654435761) & 0xFFFFFFFF:08x}]")
    rem = max(8, rem - 8)
  shift = (req_idx * 17) % len(_WORDS)
  parts.append(" ".join(_WORDS[(i + shift) % len(_WORDS)] for i in range(max(1, rem - 16))))
  parts.append("Task: Write a detailed technical analysis of GPU roofline modeling for looped MoE transformers.")
  return "\n".join(parts)

async def _read_chunked(reader: asyncio.StreamReader):
  buf = bytearray()
  while True:
    sz_line = await reader.readline()
    if not sz_line: break
    sz_str = sz_line.strip().split(b";", 1)[0]
    if not sz_str: continue
    sz = int(sz_str, 16)
    if sz == 0:
      while (tr := await reader.readline()) and tr not in (b"\r\n", b"\n"): pass
      break
    buf.extend(await reader.readexactly(sz))
    await reader.readexactly(2)
    while (nl := buf.find(b"\n")) != -1:
      yield bytes(buf[: nl + 1]).decode("utf-8", errors="replace")
      del buf[: nl + 1]
  if buf: yield bytes(buf).decode("utf-8", errors="replace")

async def _read_plain(reader: asyncio.StreamReader, cl: int | None):
  if cl is None:
    while line := await reader.readline(): yield line.decode("utf-8", errors="replace")
    return
  rem, buf = cl, bytearray()
  while rem > 0 and (chunk := await reader.read(min(65536, rem))):
    rem -= len(chunk)
    buf.extend(chunk)
    while (nl := buf.find(b"\n")) != -1:
      yield bytes(buf[: nl + 1]).decode("utf-8", errors="replace")
      del buf[: nl + 1]
  if buf: yield bytes(buf).decode("utf-8", errors="replace")

async def _open_http(url: str, timeout: float):
  u = urllib.parse.urlparse(url)
  use_ssl = u.scheme == "https"
  host, port = u.hostname or "127.0.0.1", u.port or (443 if use_ssl else 80)
  path = (u.path or "/") + (f"?{u.query}" if u.query else "")
  reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port, ssl=ssl.create_default_context() if use_ssl else None), timeout=timeout)
  return host, port, path, reader, writer

async def _read_headers(reader: asyncio.StreamReader, timeout: float) -> tuple[int, dict[str, str]]:
  line = await asyncio.wait_for(reader.readline(), timeout=timeout)
  if not line: return 0, {}
  parts = line.decode("latin1").split(" ", 2)
  status, hdrs = int(parts[1]) if len(parts) >= 2 else 0, {}
  while (h := await asyncio.wait_for(reader.readline(), timeout=timeout)) and h not in (b"\r\n", b"\n"):
    if b":" in h:
      k, v = h.decode("latin1").split(":", 1)
      hdrs[k.strip().lower()] = v.strip()
  return status, hdrs

async def http_get_json(url: str, timeout: float = 5.0) -> tuple[int, Any]:
  host, port, path, reader, writer = await _open_http(url, timeout)
  try:
    writer.write(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\n\r\n".encode())
    await writer.drain()
    status, hdrs = await _read_headers(reader, timeout)
    it = _read_chunked(reader) if "chunked" in hdrs.get("transfer-encoding", "").lower() else _read_plain(reader, int(hdrs["content-length"]) if "content-length" in hdrs else None)
    body = "".join([l async for l in it]).strip()
    try: return status, json.loads(body) if body else None
    except json.JSONDecodeError: return status, body
  finally:
    writer.close()
    try: await writer.wait_closed()
    except Exception: pass

async def stream_request(req_id: int, base_url: str, endpoint: str, payload: dict[str, Any], api_key: str | None = None, timeout: float = 600.0, capture: bool = False) -> RequestResult:
  url = base_url.rstrip("/") + ("/v1/chat/completions" if endpoint == "chat" else "/v1/completions")
  body = json.dumps(payload).encode("utf-8")
  t0, first_t, last_t = time.perf_counter(), None, None
  itls, chunks, p_toks, c_toks, out_p, rsn_p = [], 0, 0, 0, [], []
  try:
    host, port, path, reader, writer = await _open_http(url, min(30.0, timeout))
  except Exception as e:
    return RequestResult(req_id, False, error=f"connect error: {e}")
  try:
    hdrs = {"Host": f"{host}:{port}", "Content-Type": "application/json", "Accept": "text/event-stream", "Content-Length": str(len(body)), "Connection": "close"}
    if api_key: hdrs["Authorization"] = f"Bearer {api_key}"
    writer.write(f"POST {path} HTTP/1.1\r\n{''.join(f'{k}: {v}\r\n' for k, v in hdrs.items())}\r\n".encode() + body)
    await writer.drain()
    status, rh = await _read_headers(reader, timeout)
    it = _read_chunked(reader) if "chunked" in rh.get("transfer-encoding", "").lower() else _read_plain(reader, int(rh["content-length"]) if "content-length" in rh else None)
    if status != 200:
      err = "".join([l async for l in it])[:400]
      return RequestResult(req_id, False, http_status=status, error=f"HTTP {status}: {err}")
    async for raw in it:
      line = raw.strip()
      if not line.startswith("data:"): continue
      data = line[5:].strip()
      if data == "[DONE]": break
      try: ev = json.loads(data)
      except json.JSONDecodeError: continue
      if isinstance(u := ev.get("usage"), dict):
        if u.get("prompt_tokens"): p_toks = int(u["prompt_tokens"])
        if u.get("completion_tokens"): c_toks = int(u["completion_tokens"])
      if not (choices := ev.get("choices")): continue
      ch = choices[0]
      delta = ch.get("delta") or {} if endpoint == "chat" else {}
      txt = (delta.get("content") or "") if endpoint == "chat" else (ch.get("text") or "")
      rsn = (delta.get("reasoning_content") or delta.get("reasoning") or "") if endpoint == "chat" else ""
      if txt or rsn:
        now = time.perf_counter()
        if first_t is None: first_t = now
        else: itls.append(now - last_t)  # type: ignore[operator]
        last_t, chunks = now, chunks + 1
        if capture:
          if txt: out_p.append(txt)
          if rsn: rsn_p.append(rsn)
    t_end = time.perf_counter()
    if first_t is None: return RequestResult(req_id, False, http_status=status, error="zero tokens")
    return RequestResult(req_id, True, http_status=status, ttft_s=first_t - t0, total_s=t_end - t0, itl_s=itls, prompt_tokens=p_toks, completion_tokens=c_toks or chunks, output_text="".join(out_p), reasoning_text="".join(rsn_p))
  except Exception as e:
    return RequestResult(req_id, False, error=f"stream error: {e}")
  finally:
    writer.close()
    try: await writer.wait_closed()
    except Exception: pass

class NvidiaSmiMonitor:
  def __init__(self, interval_s: float = 0.25):
    self.interval_s, self._task, self._stop = interval_s, None, asyncio.Event()
    self.vram: list[float] = []
    self.util: list[float] = []

  async def _poll(self) -> None:
    while not self._stop.is_set():
      try:
        proc = await asyncio.create_subprocess_exec("nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        if proc.returncode == 0 and out:
          m, u = [x.strip() for x in out.decode("utf-8", errors="ignore").strip().splitlines()[0].split(",")[:2]]
          self.vram.append(float(m))
          self.util.append(float(u))
      except Exception:
        return
      try: await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
      except asyncio.TimeoutError: pass

  def start(self) -> None:
    self._stop.clear(); self.vram.clear(); self.util.clear()
    self._task = asyncio.create_task(self._poll())

  async def stop(self) -> tuple[float, float]:
    self._stop.set()
    if self._task is not None:
      try: await self._task
      except Exception: pass
    return (max(self.vram) if self.vram else 0.0), (statistics.mean(self.util) if self.util else 0.0)

def build_server_command(backend: str, args: argparse.Namespace, port: int) -> list[str]:
  if backend == "vllm":
    cmd = ["vllm", "serve", args.model, "--host", "127.0.0.1", "--port", str(port), "--tensor-parallel-size", str(args.tp), "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", str(args.gpu_memory_utilization), "--reasoning-parser", "inkling"]
    return cmd + (shlex.split(args.vllm_extra_args) if args.vllm_extra_args else [])
  if backend == "sglang":
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", args.model, "--served-model-name", args.model, "--host", "127.0.0.1", "--port", str(port), "--tp", str(args.tp), "--context-length", str(args.max_model_len), "--mem-fraction-static", str(args.gpu_memory_utilization), "--dtype", "bfloat16"]
    return cmd + (shlex.split(args.sglang_extra_args) if args.sglang_extra_args else [])
  raise ValueError(f"Unsupported backend: {backend}")

async def wait_for_server(base_url: str, proc: subprocess.Popen | None, timeout_s: float) -> str:
  deadline, last_err = time.perf_counter() + timeout_s, ""
  while time.perf_counter() < deadline:
    if proc is not None and proc.poll() is not None: raise RuntimeError(f"Server exited early ({proc.returncode})")
    try:
      status, data = await http_get_json(f"{base_url.rstrip('/')}/v1/models", timeout=3.0)
      if status == 200 and isinstance(data, dict) and data.get("data"): return str(data["data"][0]["id"])
    except Exception as e:
      last_err = str(e)
    await asyncio.sleep(1.5)
  raise TimeoutError(f"Server at {base_url} not ready within {timeout_s}s ({last_err})")

def stop_server(proc: subprocess.Popen) -> None:
  if proc.poll() is not None: return
  try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
  except Exception: proc.terminate()
  try: proc.wait(timeout=20)
  except subprocess.TimeoutExpired:
    try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception: proc.kill()
    proc.wait(timeout=5)

async def run_scenario(backend: str, base_url: str, model: str, endpoint: str, conc: int, in_len: int, out_len: int, n_prompts: int, args: argparse.Namespace, offset: int, capture: bool = False) -> tuple[ScenarioSummary, list[RequestResult]]:
  sem, mon = asyncio.Semaphore(conc), NvidiaSmiMonitor()

  async def _worker(i: int) -> RequestResult:
    prompt = build_prompt(in_len, offset + i, args.shared_prefix_len, not args.allow_prefix_cache)
    payload: dict[str, Any] = {"model": model, "max_tokens": out_len, "temperature": args.temperature, "seed": args.seed, "stream": True, "stream_options": {"include_usage": True}}
    if args.ignore_eos: payload["ignore_eos"] = True
    payload["messages" if endpoint == "chat" else "prompt"] = ([{"role": "user", "content": prompt}] if endpoint == "chat" else prompt)
    async with sem:
      return await stream_request(i, base_url, endpoint, payload, args.api_key, args.timeout, capture)

  mon.start()
  t0 = time.perf_counter()
  results = await asyncio.gather(*(_worker(i) for i in range(n_prompts)))
  wall = time.perf_counter() - t0
  peak_vram, avg_util = await mon.stop()

  ok = [r for r in results if r.ok]
  ttfts = [r.ttft_s * 1000.0 for r in ok]
  tpots = [((r.total_s - r.ttft_s) / max(1, r.completion_tokens - 1)) * 1000.0 for r in ok if r.completion_tokens > 1]
  itls = [x * 1000.0 for r in ok for x in r.itl_s]
  tot_out, tot_in = sum(r.completion_tokens for r in ok), sum(r.prompt_tokens for r in ok)
  speeds = [(r.completion_tokens - 1) / max(1e-6, r.total_s - r.ttft_s) for r in ok if r.completion_tokens > 1]

  return ScenarioSummary(
    backend, model, endpoint, conc, in_len, out_len, n_prompts, len(ok), len(results) - len(ok), round(wall, 4),
    round(tot_in / len(ok), 1) if ok else float(in_len), round(tot_out / len(ok), 1) if ok else 0.0,
    round(statistics.mean(ttfts), 2) if ttfts else 0.0, round(percentile(ttfts, 50), 2), round(percentile(ttfts, 95), 2), round(percentile(ttfts, 99), 2),
    round(statistics.mean(tpots), 3) if tpots else 0.0, round(percentile(tpots, 50), 3), round(percentile(tpots, 95), 3), round(percentile(tpots, 99), 3),
    round(statistics.mean(itls), 3) if itls else 0.0, round(percentile(itls, 50), 3), round(percentile(itls, 95), 3), round(percentile(itls, 99), 3),
    round(statistics.mean(speeds), 2) if speeds else 0.0, round(tot_out / max(1e-6, wall), 2), round(tot_in / max(1e-6, wall), 2),
    round(peak_vram, 1), round(avg_util, 1),
  ), results

def print_table(summaries: list[ScenarioSummary]) -> None:
  hdr = ["Backend", "Conc", "InTok", "OutTok", "TTFT p50(ms)", "TPOT p50(ms)", "Stream tok/s", "Agg tok/s", "VRAM(MiB)", "OK/Tot"]
  rows = [[s.backend, str(s.concurrency), f"{s.avg_prompt_tokens:.0f}", f"{s.avg_completion_tokens:.0f}", f"{s.ttft_p50_ms:.1f}", f"{s.tpot_p50_ms:.2f}", f"{s.per_req_decode_tok_s:.1f}", f"{s.agg_output_tok_s:.1f}", f"{s.peak_vram_mib:.0f}" if s.peak_vram_mib else "-", f"{s.succeeded}/{s.num_prompts}"] for s in summaries]
  w = [max(len(hdr[i]), *(len(r[i]) for r in rows)) for i in range(len(hdr))]
  fmt = " | ".join(f"{{:<{x}}}" if i == 0 else f"{{:>{x}}}" for i, x in enumerate(w))
  print("\n" + fmt.format(*hdr))
  print("-+-".join("-" * x for x in w))
  for r in rows: print(fmt.format(*r))
  print()

def compare_reports(paths: list[str]) -> None:
  reps = [(Path(p).name, json.loads(Path(p).read_text(encoding="utf-8"))) for p in paths]
  if len(reps) < 2: sys.exit("Need at least 2 reports to compare.")
  base_name, base_data = reps[0]
  base_map = {(s["concurrency"], s["target_input_len"], s["target_output_len"]): s for s in base_data.get("summaries", [])}
  print(f"\nBaseline: {base_name} ({base_data.get('backend', '?')})")
  for cname, cdata in reps[1:]:
    print(f"\nComparison: {cname} ({cdata.get('backend', '?')}) vs Baseline")
    print(f"{'Conc':>4} | {'InLen':>6} | {'OutLen':>6} | {'Base tok/s':>10} | {'Cand tok/s':>10} | {'Agg Speedup':>11} | {'TTFT Ratio':>10} | {'TPOT Ratio':>10}")
    print("-" * 86)
    for s in cdata.get("summaries", []):
      k = (s["concurrency"], s["target_input_len"], s["target_output_len"])
      if not (b := base_map.get(k)): continue
      print(f"{k[0]:>4} | {k[1]:>6} | {k[2]:>6} | {b['agg_output_tok_s']:>10.1f} | {s['agg_output_tok_s']:>10.1f} | {s['agg_output_tok_s']/max(1e-6, b['agg_output_tok_s']):>10.2f}x | {b['ttft_p50_ms']/max(1e-6, s['ttft_p50_ms']):>9.2f}x | {b['tpot_p50_ms']/max(1e-6, s['tpot_p50_ms']):>9.2f}x")
  print()

async def run_backend_suite(backend: str, base_url: str, args: argparse.Namespace, proc: subprocess.Popen | None = None) -> Path:
  print(f"[{backend}] Waiting for {base_url} ...")
  detected = await wait_for_server(base_url, proc, args.startup_timeout)
  model = args.served_model_name or detected
  print(f"[{backend}] Ready: {model}")
  if args.warmup > 0:
    await run_scenario(backend, base_url, model, args.endpoint, 1, min(256, args.input_lens[0]), 32, args.warmup, args, 900000)

  summaries, saved, req_i = [], [], 1
  for in_len in args.input_lens:
    for out_len in args.output_lens:
      for conc in args.concurrencies:
        n = max(conc, args.num_prompts)
        cap = args.save_outputs and conc == 1 and in_len == args.input_lens[0]
        s, raw = await run_scenario(backend, base_url, model, args.endpoint, conc, in_len, out_len, n, args, req_i, cap)
        req_i += n
        summaries.append(s)
        for r in raw:
          if not r.ok: print(f"  [!] req {r.request_id} failed: {r.error}", file=sys.stderr)
        if cap:
          saved += [{"request_id": r.request_id, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens, "reasoning_text": r.reasoning_text, "output_text": r.output_text} for r in raw[:3] if r.ok]

  print_table(summaries)
  out_dir = Path(args.output_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
  out_path = out_dir / f"{backend}_{ts}.json"
  rep: dict[str, Any] = {"timestamp": ts, "backend": backend, "model": model, "base_url": base_url, "summaries": [asdict(s) for s in summaries]}
  if saved: rep["sample_outputs"] = saved
  out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
  print(f"[{backend}] Saved -> {out_path}")
  return out_path

def parse_args() -> argparse.Namespace:
  ints = lambda s: [int(x) for x in s.split(",") if x.strip()]
  p = argparse.ArgumentParser(description="Inkling-2-Mini benchmark suite")
  p.add_argument("--backend", choices=["vllm", "sglang", "tiny-inkling", "both"], default="vllm")
  p.add_argument("--base-url", default=None)
  p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
  p.add_argument("--model", default=DEFAULT_MODEL)
  p.add_argument("--served-model-name", default=None)
  p.add_argument("--endpoint", choices=["completions", "chat"], default="chat")
  p.add_argument("--input-lens", type=ints, default=[512, 4096])
  p.add_argument("--output-lens", type=ints, default=[256])
  p.add_argument("--concurrencies", type=ints, default=[1, 4])
  p.add_argument("--num-prompts", type=int, default=4)
  p.add_argument("--warmup", type=int, default=2)
  p.add_argument("--temperature", type=float, default=0.0)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--ignore-eos", action=argparse.BooleanOptionalAction, default=True)
  p.add_argument("--allow-prefix-cache", action="store_true")
  p.add_argument("--shared-prefix-len", type=int, default=0)
  p.add_argument("--timeout", type=float, default=600.0)
  p.add_argument("--save-outputs", action="store_true")
  p.add_argument("--output-dir", default=str(DEFAULT_RESULTS_DIR))
  p.add_argument("--launch", action="store_true")
  p.add_argument("--port", type=int, default=None)
  p.add_argument("--tp", type=int, default=1)
  p.add_argument("--max-model-len", type=int, default=32768)
  p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
  p.add_argument("--vllm-extra-args", default="")
  p.add_argument("--sglang-extra-args", default="")
  p.add_argument("--startup-timeout", type=float, default=600.0)
  p.add_argument("--compare", nargs="+", metavar="REPORT_JSON")
  return p.parse_args()

async def async_main() -> None:
  args = parse_args()
  if args.compare: return compare_reports(args.compare)
  if not args.launch:
    if args.backend == "both": sys.exit("--backend both requires --launch")
    ports = {"vllm": 8000, "sglang": 30000, "tiny-inkling": 8080}
    await run_backend_suite(args.backend, args.base_url or f"http://127.0.0.1:{ports[args.backend]}", args)
    return

  backends = ["vllm", "sglang"] if args.backend == "both" else [args.backend]
  if "tiny-inkling" in backends: sys.exit("--launch only manages vllm / sglang")
  reports = []
  for i, b in enumerate(backends):
    port = args.port if (args.port and len(backends) == 1) else (8000 if b == "vllm" else 30000)
    cmd = build_server_command(b, args, port)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{b}_server.log"
    print(f"\n[{b}] Launching ({log_path}): {' '.join(shlex.quote(c) for c in cmd)}")
    with open(log_path, "wb") as lf:
      proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
      try: reports.append(str(await run_backend_suite(b, f"http://127.0.0.1:{port}", args, proc)))
      finally:
        stop_server(proc)
        if i + 1 < len(backends): await asyncio.sleep(3.0)
  if len(reports) >= 2: compare_reports(reports)

def main() -> None:
  try: asyncio.run(async_main())
  except KeyboardInterrupt: sys.exit(130)

if __name__ == "__main__":
  main()
