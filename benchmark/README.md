# `benchmark/` — Inkling-2-Mini Baseline & Speedup Harness

Zero-dependency (Python 3.10+ stdlib only) streaming SSE benchmark suite for measuring **vLLM**, **SGLang**, and **`tiny-inkling`** apples-to-apples on local GPUs (e.g., RTX 4090).

## What It Measures
* **TTFT** (Time To First Token — counts the first `reasoning_content` *or* `content` token so reasoning blocks are measured accurately)
* **TPOT** (Time Per Output Token) & **ITL** (Inter-Token Latency) — mean, p50, p95, p99
* **Per-stream decode speed** (`tok/s`) & **Aggregate throughput** (`tok/s`) across concurrencies
* **Peak GPU VRAM (MiB)** & **Avg GPU Utilization (%)** via `nvidia-smi`
* **Optional Golden Outputs** (`--save-outputs`) at `temperature=0.0` for numerical parity checks against `tiny-inkling`

## Quick Start

### 1. Run against an already-running server
Start either server in another terminal:
```bash
# Terminal 1 (vLLM baseline on 4090)
./benchmark/launch_vllm.sh

# Or SGLang:
./benchmark/launch_sglang.sh
```

Then benchmark it:
```bash
# vLLM (default http://127.0.0.1:8000)
python3 benchmark/bench.py \
  --backend vllm \
  --input-lens 512,4096,16384 \
  --output-lens 256 \
  --concurrencies 1,4,8 \
  --num-prompts 8 \
  --save-outputs

# SGLang (default http://127.0.0.1:30000)
python3 benchmark/bench.py \
  --backend sglang \
  --input-lens 512,4096,16384 \
  --output-lens 256 \
  --concurrencies 1,4,8 \
  --num-prompts 8 \
  --save-outputs
```

### 2. Managed end-to-end run (auto-launch & compare vLLM vs SGLang)
```bash
python3 benchmark/bench.py \
  --backend both \
  --launch \
  --max-model-len 32768 \
  --input-lens 512,4096 \
  --output-lens 256 \
  --concurrencies 1,4
```

### 3. Test Prefix-Caching Workloads (APC / RadixAttention)
By default, `bench.py` salts each prompt to prevent prefix cache hits during cold-prefill testing. To benchmark shared system-prompt reuse:
```bash
python3 benchmark/bench.py \
  --backend sglang \
  --input-lens 4096 \
  --shared-prefix-len 3500 \
  --concurrencies 1,4
```

### 4. Compare Saved Reports (Track the ≥1.5× Target)
```bash
python3 benchmark/bench.py --compare \
  benchmark/results/vllm_*.json \
  benchmark/results/sglang_*.json
```
