# ORLM — Pure Zig + CUDA LLM Inference Engine

From-scratch (`0 -> 1`) high-performance inference framework written in **Zig 0.14.1 + custom Volta (`sm_70`) CUDA kernels**, synthesizing architectural strengths from **vLLM** (PagedAttention, FP8 KV), **SGLang** (HiCache pinned-RAM offload, hybrid SSM radix/checkpointing), **llama.cpp** (zero-overhead native runtime, MTP speculative decoding), and **OpenCoder** (`cache_salt` / `prompt_cache_key` isolated sessions).

Targeting **`Qwen/Qwen3.8-27B-FP8`** (official FP8 Block-128 Safetensors + GGUF support) on **Tesla V100-SXM2-32GB**.

## Key Architecture Highlights

1. **Volta-Tuned FP8 Block-128x128 Kernels (`cuda/fp8_kernels.cu`)**
   - **SMEM-X + 512B SMEM-LUT (`1/128`-scaled overflow-immune FP16) + Native `__hfma2`** multi-row (`M=1..4`) GEMV and fused `Gate + Up + SwiGLU` kernel: achieves **670–982 GB/s** (`M=1`) and **515–711 GB/s** (`M=4` MTP verify) on V100 HBM2.
   - **Double-Buffered Async FP8->FP16 Dequant + `cuBLAS` FP16 Tensor Core GEMMs** (`MAX_PREFILL_CHUNK = 1024`) overlapping dequant and compute across dedicated CUDA streams.
2. **FP8 E4M3FN Paged KV Cache + Tensor Core FlashAttention + 6-Warp FlashDecoding-GQA-MTP (`cuda/attention.cu`)**
   - Strictly FP8 E4M3FN paged KV (`BLOCK_SIZE = 16`, per-head-token FP16 scales) fitting **158,224+ tokens** of KV alongside the 24.34 GB official 27B FP8 weights on a single 32 GB V100 (zero-copy Host-RAM mmap `embed_tokens` frees 2.37 GiB VRAM).
   - **Prefill**: Tiled Volta FP16 Tensor Core FlashAttention (`cublasGemmStridedBatchedEx`, `TK = 1024`, vectorized `uint4` FP8 KV unpack + `float4`/`half2` online softmax).
   - **Decode / MTP Verify**: 6-warp (`1 warp/GQA head`), page-coalesced shared-memory KV reuse achieving **24x KV reuse** across all 6 GQA heads × 4 MTP verify tokens.
3. **Chunkwise Parallel WY Gated DeltaNet on Volta Tensor Cores (`cuda/deltanet.cu`)**
   - Solves `T = (I + A)^-1` in parallel and executes inter/intra-chunk updates on Volta FP16 Tensor Cores (whereas `llama.cpp` disables chunked MMA DeltaNet on `sm_70`), plus fused decode with exact `rs_replay` rollback for MTP speculative decoding.
4. **OpenCoder `cache_salt` 3-Tier Isolated Session Engine (`GPU VRAM -> Pinned Host RAM -> NVMe Disk`, `src/salt_cache.zig`)**
   - Accepts `cache_salt` (`/v1/chat/completions`, top-level or `extra_body`), `prompt_cache_key` (`/v1/responses`), and `X-Cache-Salt` HTTP header.
   - Single-stream per instance: strictly 1 session active on GPU at a time (`158,224+` tokens FP8 KV > 128K), with configurable per-node session cap (`--max-contexts 10` default, LRU purge beyond cap).
   - Automatic 3-tier spillover: idle GPU session evicts via coalesced async CUDA DMA -> **Pinned Host RAM (`--host-ram-gb 28`)** -> **NVMe Disk (`--spill-dir /opt/orlm/spill/gpu<N>`)** when Host RAM fills up, and streams directly back from Disk -> GPU on warm return.
   - **Hybrid DeltaNet Multi-Turn Checkpoints**: saves recurrent+conv checkpoints at the last `<|im_end|>` boundary so multi-turn chats achieve **99.6%+ prefix cache reuse** across both Host-RAM and NVMe-Disk evictions even when `<think>...</think>` blocks are stripped between turns.
5. **MTP Speculative Decoding (`draft_n = 3`) for Both Greedy & Sampling (`src/model.zig`, `src/sampler.zig`)**
   - Exact greedy verification and mathematically lossless speculative rejection sampling for `temperature > 0`.

## Verified Benchmarks on `node03` (3× Tesla V100-32GB)

### Single-GPU: Official `Qwen/Qwen3.8-27B-FP8` vs `llama-server` (`Qwen3.8-27B-UD-Q4_K_M.gguf`)

| Workload | `llama-server` Q4_K_M (4-bit, 15.3 GB) | **ORLM Official FP8 (8-bit, 24.3 GB)** | Speedup |
|---|---:|---:|---:|
| Golden Prompt (`"The capital of France is"`) Decode | 37.83 tok/s | **60.74 tok/s** | **1.61×** |
| Short (`10 → 256` tok) Decode | 41.71 tok/s | **52.78 tok/s** | **1.27×** |
| 4K Context (`4096 → 128`) Prefill | 741.6 tok/s | **1,108.9 tok/s** | **1.50×** |
| 4K Context (`4096 → 128`) Decode | 47.26 tok/s | **55.49–61.81 tok/s** | **1.17–1.31×** |
| 32K Context (`32768 → 128`) Prefill | 625.6 tok/s | **927.6 tok/s** | **1.48×** |
| 32K Context (`32768 → 128`) Decode | 51.14 tok/s | **48.72 tok/s** (full FP8!) | ~0.95× (1.59× bigger weights) |
| Sampling (`temp=0.6`, speculative) Decode | — | **44.18 tok/s** | lossless MTP |

### 3-GPU Concurrent Aggregate Throughput (`node03` ports `9001`, `9002`, `9003`)

- **Aggregate 4K Prefill**: **3,171.2 tok/s** (`1,099.7 + 1,040.0 + 1,031.5 tok/s`)
- **Aggregate 4K Decode**: **176.0 tok/s** (`56.63 + 57.59 + 61.81 tok/s`)
- **Cluster Capacity**: **475,440 GPU FP8 KV tokens** + **72 GiB Pinned System Memory Eviction Pool**

### OpenCoder `cache_salt` GPU ↔ Host RAM Eviction (8,363-token Multi-Turn Chat)

- **Turn 1 Cold**: `8,363` tokens prefilled in `8,192.8 ms` (`1,020.8 tok/s`), `526` GPU KV pages.
- **Salt B Arrives**: Evicts Salt A (`450.5 MB` = 48-layer DeltaNet RS + 17-layer FP8 KV) GPU→Host in **`137.1 ms`** (`3.28 GB/s` = 94% of `node03` PCIe Gen3 x4 peak); GPU KV drops to `4` pages.
- **Turn 2 Salt A Returns** (with `<think>` stripped): Restores from Host RAM in **`192.2 ms`**, hits **`8,355 / 8,384` cached tokens (99.65%)**, prefills only `29` new tokens (`597.1 ms`, **13.7× faster prefill**), with exact context recall.

## Build, Deploy & Usage

```bash
# Deploy 3 independent systemd instances (GPU 0/1/2 -> ports 9001/9002/9003, 28 GiB Host RAM, max 10 contexts/node, NVMe spill)
./scripts/deploy_node03.sh root@node03 /opt/models/Qwen3.8-27B-FP8 28 10 /opt/orlm/spill

# Run full HTTP/SSE + cache_salt eviction + 3-GPU aggregate verification suite
ssh root@node03 'python3 /opt/orlm/scripts/bench_e2e.py'
```

### HTTP Endpoints (`:9001`, `:9002`, `:9003`)
- `POST /v1/chat/completions` (streaming SSE + `reasoning_content` split + `cache_salt` + `tools`)
- `POST /v1/responses` (`prompt_cache_key`)
- `POST /v1/completions` & `POST /completion`
- `POST /tokenize`, `GET /v1/models`, `GET /health`, `GET /contexts`, `GET /metrics`
