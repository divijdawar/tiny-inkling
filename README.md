# `tiny-inkling`

High-performance inference serving framework for **Thinking Machines' `Inkling-2-Mini`** in `tinygrad`, targeting local GPUs (primary target: **RTX 4090, 24 GB GDDR6X**) with **≥1.5×** speedup over vLLM and SGLang.

## Architecture Highlights (Phase 1 Implemented)
- **Exact Looped MoE Backbone ([tiny_inkling/model/inkling2.py](tiny_inkling/model/inkling2.py)):**
  - 24 physical layers → **48 logical layer visits** (Prelude `0..5`, Core `6..17` × 3 passes, Coda `18..23`)
  - Block Attention Residuals (`Block AttnRes`) + Cross-Pass Message Residuals (`message_input`) & Gated Message Passing (`controllers.{attn,k,v,mlp}`)
  - 5:1 Hybrid Attention: Sliding-Window (`W=1024`) with static `short_conv` + Full Attention with dynamic `short_conv` and logarithmic scaling
  - Hidden-state conditioned Relative Position Bias (`d_rel=16`, `rel_extent=1024`), L2 norm clipping, unweighted V RMSNorm, per-token attention sinks, and gated output projection
  - 128-expert top-8 Sparse MoE with FP32 sigmoid + bias routing, `SiTU-GLU` (`mlp_gate_softcap=4.0`, `mlp_up_softcap=25.0`), and unpadded softcapped `lm_head` (`200058` rows, `beta=30.0`)
- **Zero-Copy Quantized Weights ([tiny_inkling/weights/](tiny_inkling/weights/)):**
  - Streams `thinkingmachines/Inkling-2-Mini` `.safetensors` directly to device, keeping layers `0..19` experts in **NVFP4** and layers `20..23` experts in **MXFP8** (on-the-fly top-k gather & dequant, never expanding all 128 experts to BF16)
- **Static-Arena KV Cache & Host Manager ([tiny_inkling/engine/kv_arena.py](tiny_inkling/engine/kv_arena.py), [tiny_inkling/engine/kv_manager.py](tiny_inkling/engine/kv_manager.py)):**
  - 40 SWA shared-cursor rings (`W=1024`, zero unrolling, age-indexed relative bias) + dedicated staging slot with ring-rotating join
  - 8 full-attention paged pools (`block_size=64`, dummy block 0, custom UOp scatter kernel, symbolic `n_blocks` reads) in fixed-scale FP8 (`×16` K, `×32` V) or BF16/FP32
  - 48 × 4 FP32 `short_conv` state buffers + host block allocator, 64-token radix prefix tree, host-RAM LRU 3-point snapshots, and preemption
- **Benchmark Suite ([benchmark/](benchmark/)):**
  - Zero-dependency streaming SSE harness for vLLM, SGLang, and `tiny-inkling`

## Setup & Tests

```bash
uv venv .venv
uv pip install -e ".[dev]"

# Run Phase 1 unit & parity test suite (works locally on CPU/Metal without a 4090)
DEV=CPU .venv/bin/pytest -v

# Run Phase 1 reference inference against a local Inkling-2-Mini checkpoint
DEV=CUDA .venv/bin/tiny-inkling --model-dir /path/to/Inkling-2-Mini --kv-dtype fp8 --prompt "Explain looped transformers."
```
