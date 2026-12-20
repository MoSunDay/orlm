# ORLM — Pure Zig + CUDA LLM Inference Engine

From-scratch (`0 -> 1`) high-performance inference framework written in **Zig 0.14.1 + custom Volta (`sm_70`) CUDA kernels**, synthesizing architectural strengths from **vLLM** (PagedAttention, FP8 KV, Continuous Batching), **SGLang** (HiCache pinned-RAM offload, hybrid SSM checkpoints, canonical 1-token-delayed MTP), **llama.cpp** (zero-overhead native runtime), and **OpenCoder** (`cache_salt` / `prompt_cache_key` isolated sessions).

Supports both **`Qwen/Qwen4-35B-A3B-FP8`** (2-GPU **Tensor + MoE-TP Parallelism `--parallel tp`** or 1..4 GPU PP `--parallel pp`, Hyper-Connections v2, PLE, QSA sparse attention, 256-expert FP8 MoE v2, Volta TC `wmma m8n32k16`, Global Context Review + MTP-8) and **`Qwen/Qwen3.8-27B-FP8`** (official FP8 Block-128 Safetensors + GGUF) on **Tesla V100-SXM2-32GB**.

---

## Key Architecture Highlights

1. **Qwen4-35B-A3B-FP8 Full Native Architecture & Multi-GPU PP (`cuda/qwen4/`, `cuda/attention/`)**
   - **Hyper-Connections (HC)**: Fused decode `orlm_hc_down_silu_inject`, `orlm_hc_up_gate_reduce`, and `orlm_hc_combine_grouped_rmsnorm` with zero intermediate `u_logits` HBM2 traffic.
   - **PLE (Per-Layer N-gram Embedding)**: 128-shard zero-copy Host-RAM mmap FP8 LUT gather with background pre-faulting + fused BF16 `key/value` GEMV and dilated Conv1D state commit/rollback.
   - **QSA (Qwen Sparse Attention)**: 4-token compressed-K indexer + exact 3-pass GPU radix Top-512 selection (`~25 µs` at 128K) + sparse FP8 paged FlashDecoding maintaining O(1) decode latency (`228+ tok/s` at 32K context).
   - **256-Expert FP8 Block-128 MoE**: Templated zero-stack-frame GPU expert deduplication (`MAX_CNT=5/6`) + fused router/shared-gate and gated-add shared expert kernels.
   - **Multi-GPU Pipeline Parallelism (`--gpus 0,1`)**: Automatic layer balancing across 1..4 GPUs with PHB-safe event-synced pinned bounce P2P handoff.
2. **Volta-Tuned FP8 Block-128 & BF16 Kernels + Lossless Draft-Only INT4-G32 Head (`cuda/fp8/`)**
   - **SMEM-X + 512B SMEM-LUT (`1/128`-scaled overflow-immune FP16) + Native `__hfma2`** multi-row (`M=1..6`) GEMVs, fused `multi3`/`multi4` projections, and fused `Gate + Up + SwiGLU` achieving **670–982 GB/s** on V100 HBM2.
   - **Lossless Draft-Only INT4-G32 LM-Head + Fused Argmax** (`344 µs` / `830.8 GB/s`) paired with GPU-resident BF16 `mtp_token_embd` for zero-sync autoregressive MTP drafting while keeping exact FP8/BF16 target verification.
   - **Double-Buffered Async Dequant + `cuBLAS` FP16 Tensor Core GEMMs** (`MAX_PREFILL_CHUNK = 1024`) overlapping dequant and compute across dedicated CUDA streams.
3. **Adaptive MTP Speculative Decoding (`src/sampling/adaptive_mtp.zig`, `draft = 1..5`)**
   - Canonical 1-token-delayed MTP alignment with exact greedy verification and mathematically lossless speculative rejection sampling (`temperature > 0`).
   - Online scale-invariant geometric-survival MLE controller (`--adaptive-mtp`, default ON) dynamically tunes draft length (`2..max_draft`) by maximizing expected `E[tok(p, d)] / cost(d)` with hysteresis — boosting low-acceptance prose by **+28.5% to +43.3%** while staying pinned at `5` on high-acceptance code/QSA workloads.
4. **CUDA Graph Capture & Startup Pre-Warming (`--cuda-graph`, default ON)**
   - Device-parameterized `pos_dev` / `kv_len_dev` / `n_replay_dev` / `force_sparse` kernels across Attention, GDN, QSA, and speculative state commit (`cuda/attention/`, `cuda/deltanet/`).
   - Captures per-stage `trunk_graphs`, `commit_graphs`, `mtp_draft_graphs`, and `mtp_extend_graphs`, cutting per-step kernel launches from **~797 → 6 CUDA Graph launches (-99.1%)**.
   - Startup `warmupGraphs()` pre-captures all fixed-topology graphs with zero GPU execution (**76 graphs in 168 ms** on Qwen4, **11 graphs in 42 ms** on Qwen3.8), eliminating cold-capture jitter on request #0.
5. **Iteration-Level Continuous Batching (`--max-batch 4`, `src/server/`)**
   - Native batched decode kernels (`orlm_gdn_conv1d_silu_batched`, `orlm_gdn_decode_fused_batched`, `orlm_qk_norm_rope_fp8_kv_write_batched`, `orlm_fp8_paged_attn_decode_batched`) sharing **1.0× weight HBM2 bandwidth** across `B = 2..6` concurrent sequences.
   - Contiguous multi-slot `RecurrentSlot` & `QsaCompressedKPool` with pinned-slot protection, concurrent multi-`cache_salt` GPU residency, and automatic same-salt serialization.
   - Dedicated GPU scheduler thread with zero-regression Slot-0 **CUDA Graph + Adaptive MTP** fast path at `batch == 1` and non-blocking async SSE streaming at `batch >= 1`.
6. **OpenCoder `cache_salt` 3-Tier Session Offload + Prometheus Observability (`src/cache/salt/`, `src/server/metrics.zig`, `scripts/orlm_patrol.py`)**
   - Automatic `GPU VRAM → Pinned Host RAM → NVMe Disk` spillover with Hybrid DeltaNet/PLE multi-turn checkpoints (**99.6%+ prefix reuse** even with `<think>` stripped).
   - Native lock-free Prometheus `text/plain; version=0.0.4` `/metrics` endpoint (`orlm_ttft_seconds` histogram, decode tok/s EMA, MTP acceptance/draft length, KV & `cache_salt` stats) and 6-gate automated HTTP patrol script (`scripts/orlm_patrol.py`).
7. **Multi-Model System-RAM Residency, Fast Parallel DMA Swap & Cross-Model `salt_context` Sessions (`src/model/host_*.zig`, `src/model/fast_load.zig`, `src/cache/salt/session.zig`, `src/server/model_pool.zig`)**
   - Repeatable `-m <spec>` (e.g. `-m q4=/opt/models/Qwen4-35B-A3B-FP8@gpus=0,1 -m q38=/opt/models/Qwen3.8-27B-FP8@gpus=0,1`) pre-bakes all quantization (`FP8 lm_head`, `INT4-G32` MTP head), F32 norm transforms, and 256-expert MoE stacking **once** into contiguous anonymous `mmap` (`MADV_HUGEPAGE`) Host-RAM slabs and drops raw file page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` to prevent 2× RAM duplication.
   - Persistent `GpuContextPool` + double-buffered pinned H2D streaming (`orlm_cuda_h2d_staged`, `2 × 32 MiB`/GPU) saturates PCIe bandwidth across all stages in parallel and relocates weight pointers in `< 0.1 ms` with zero CUDA context teardown.
   - Automatic GPU-partition scheduler (`computeGpuPartitions`): models on disjoint GPUs stay co-resident and run in parallel; models sharing GPUs perform starvation-free drain + RAM→GPU fast swap while preserving all GPU-resident `salt_context` caches in a global `SharedSaltStore`.
   - Unified cross-model `SaltSession` (`cache_salt` / `prompt_cache_key` / `session_id`): records cross-model conversation history and model switch trajectory (`switches`, `last_model`), isolates per-model FP8-KV / Recurrent / QSA caches across swaps (`A → B → A` prefix reuse), supports `continue_session: true` incremental continuation, sticky `"model": "auto"` routing, and `GET/DELETE /sessions/<salt>`.

8. **2-GPU Tensor + MoE-TP Parallelism (`--parallel tp`), Volta TC Microkernels & Zero-Bubble MTP-8 (`cuda/core/tp_allreduce*.cu*`, `cuda/fp8/`, `src/model/tp_*.zig`)**
   - **CUDA-Graph-Safe 2-GPU AllReduce (`tp_allreduce.cu`)**: Auto-selects `DIRECT_P2P` (1000× CRC probed) / `ZERO_COPY_HOST` / `EVENT_BOUNCE`, with Volta `sm_70` coherent `st.global.wt` + `__threadfence_system()` + `ld.global.cv`, 128-bit `uint4` FP16 & FP8-E4M3 transport (`8.54 µs` 4KB / `10.90 µs` 24KB), and 32B/row Vocab-Parallel Argmax + Think-Probe reduction (`8.80 µs` graph p50).
   - **Volta `sm_70` Tensor Core & Microkernel Suite**: `wmma m8n32k16` FP8/BF16 multi-row decode GEMV (`fp8_wmma_gemv.cu`), selective `--fp8-dense=safe`, 2-bucket MoE FP8 decode v2 (`moe_decode_v2*.cu`) with 2-stream fork-join DAG + fused `atomicAdd`, Split-K=32 WMMA Hyper-Connections v2 (`hyper_conn_v2.cu`), `float4`-coalesced GDN decode with per-context `ctx->d_sync_counters`, and 3-tier dynamic Paged/QSA attention.
   - **Fused Trunk LM-Head + Online-EMA MTP-8 + Zero-Bubble Pipeline**: Single-pass fused BF16/FP8 `lm_head` + Argmax/Probe (`lm_head_fused.cu`), INT4-G32/FP8/BF16 MTP draft head (`--mtp-draft-quant`), `MAX_MTP_DRAFT=8` (`M=1..9`) online EMA latency-calibrated adaptive controller, GPU-resident embeddings, async split-PLE overlap, single contiguous pinned D2H, Batched CUDA Graphs (`tp_batch.zig`), and TP=2 Global Context Review (`global_loop.zig`) with fused `Q+Indexer` and zero-copy `h40`.
9. **Native 4K (`3840×2160`) & 1080p (`1920×1080`) Multimodal Vision Engine (`src/vision/`, `cuda/vision/`)**
   - **Qwen3.8 / Qwen4 27-Layer ViT (`sm_70` CUDA)**: Full native loader for all 333 BF16 `model.visual.*` tensors (converted on-load to Volta FP16 + F32 norms/biases, ~923 MiB on GPU-0, opt-out via `--no-vision`), 3D PatchEmbed + 2D bilinear `pos_embed[48×48]` + 2D Vision RoPE (`head_dim=72, rot_dim=36`), **`sm_70` WMMA O(N) Online-Softmax FlashAttention** (`48,896 B` SMEM, 0 N×N allocation — prevents 34.1 GB OOM at 4K `N=32,640` patches), `gelu_pytorch_tanh` MLP, and `2×2` Spatial PatchMerger.
   - **Dynamic-Resolution `smart_resize` + 3D M-RoPE**: Native PNG/JPEG/BMP/PPM decoding (`src/vision/{png_decode,image_decode,resize}.zig`) with aspect-ratio-preserving `32px`-aligned dynamic resolution (`1080p -> 1920×1088 = 2,040` tokens; `4K -> 3840×2176 = 8,160` tokens; OpenAI `detail=low|auto|high|original`), 3D interleaved M-RoPE (`mrope_3d.cu`, `[24,20,20]` sections), and scalar `mrope_delta` offset so decode keeps full CUDA Graph + MTP speed.
   - **Zero-Corruption Multimodal `cache_salt` & Host-RAM `VisionEmbedCache`**: Content-hash (`mm_hash[32]`) LRU cache (`--mm-cache-mb`, default `1024 MiB`) skips decode/resize/ViT on Turn-2+ hits; `SaltContext` tracks `CachedVisionSpan {start_pos, len, mm_hash}` and truncates cleanly on same-resolution different-image swaps (persisted across GPU ↔ Host ↔ Disk tiers). HTTP body limit raised to **128 MiB** for multi-image 4K payloads.
---

## Repository Structure

Organized into high-cohesion domain modules with **all source files strictly `<= 800` lines** (and all new modules `<= 400` lines), **pure data structs + top-level free functions** (Zig 0.14 data-oriented design, zero `class` / zero struct methods), and clean C ABI (`122` `orlm_*` symbols across `orlm_cuda.h` + `orlm_tp_cuda.h` in `liborlm_cuda.a`):

```text
orlm/
├── build.zig
├── cuda/                        # Custom Volta sm_70 CUDA kernel library (liborlm_cuda.a)
│   ├── Makefile                 # Parallel per-domain compilation
│   ├── orlm_cuda.h              # Core public C ABI header
│   ├── orlm_tp_cuda.h           # Decoupled TP=2, TC GEMV, MoE v2, Fused LM-Head & Batched C ABI header
│   ├── orlm_cuda_internal.cuh   # Internal CUDA runtime context (+ per-ctx d_sync_counters)
│   ├── core/                    # runtime.cu, ops.cu, tp_allreduce.cu, tp_allreduce_kernels.cuh
│   ├── quant/                   # quant_tables.cuh, dequant.cu, gemv_dot.cuh, gemv.cu
│   ├── fp8/                     # fp8_common.cuh, fp8_gemv.cu, bf16_gemv.cu, fp8_wmma_gemv.cu, lm_head_fused.cu, int4_lm_head.cu, int4_gemv.cu
│   ├── attention/               # kv_common.cuh, kv_write.cu, paged_decode.cu, flash_prefill.cu, qsa_index.cu, qsa_attn.cu
│   ├── deltanet/                # deltanet_internal.cuh, decode.cu, prefill_chunked.cu
│   ├── vision/                  # vision_common.cuh, patch_embed.cu, vit_flash_attn.cu, vit_blocks.cu, mrope_3d.cu
│   └── qwen4/                   # qwen4_common.cuh, hyper_conn.cu, hyper_conn_v2.cu, ple.cu, moe_router.cu,
│                                # moe_decode.cu, moe_decode_v2.cu, moe_decode_v2_cm.cu, moe_prefill.cu, shared_expert.cu, loop_gate.cu
├── src/                         # Zig 0.14 pure-data structs + free-function modules
│   ├── main.zig                 # CLI entrypoint (serve / verify / bench / tp-bench / dump-hidden / vision-dump)
│   ├── tests.zig, tp_tests.zig  # CPU-only & TP unit test suites
│   ├── ffi/                     # cuda.zig, vision_cuda.zig (typed FFI over orlm_cuda.h + orlm_tp_cuda.h + orlm_vision_cuda.h)
│   ├── vision/                  # config, resize, png_decode, image_decode, openai_mm, mrope, mm_cache, loader, vit_forward, encoder, root
│   ├── format/                  # gguf.zig, safetensors.zig
│   ├── text/                    # tokenizer.zig, chat_template.zig
│   ├── sampling/                # sampler.zig, adaptive_mtp.zig, loop_trigger.zig, think_suppress.zig
│   ├── cache/                   # kv_pool.zig, qsa_pool.zig, recurrent_slot.zig
│   │   └── salt/                # root, arena, session, transcript, types, host_tier, disk_tier, manager
│   ├── model/                   # root, types, stage_plan, tp_plan, tp_comm, tp_forward, tp_mtp, tp_batch,
│   │                            # loader_tp_st, loader_safetensors, loader_gguf, init_runtime, cuda_graphs, ops,
│   │                            # hyper_conn, attention, moe, trunk, trunk_exec, mtp, mtp_step, mtp_verify, global_loop,
│   │                            # generate, batch_attn, batch_forward, batch_seq, host_* / fast_load / uploader
│   └── server/                  # root, batch_policy, http, metrics, model_pool, scheduler, admin_handlers, handlers
└── scripts/                     # deploy_node03.sh, run_2x_v100_matrix.sh, bench_perf_250.py, verify_tp_parity.py,
                                 # audit_repo_rules.py, orlm_patrol.py, test_multimodel_salt.py, bench_e2e.py
```

---

## Verified Performance Report (`node03`, 3× Tesla V100-SXM2-32GB)

### 1. `Qwen/Qwen4-35B-A3B-FP8` (2× Tesla V100-32GB PP, Lossless BF16 Dense + FP8 MoE)

Production deployment (`:9001`, `--gpus 0,1 --mtp-draft 5 --max-batch 4`): **312,000 tokens** FP8 KV (`19,500` pages), `17.54 GB` (GPU 0) + `18.37 GB` (GPU 1) weights, `11.09 / 9.95 GB` free VRAM headroom, `76` pre-warmed CUDA Graphs (`168–200 ms`).

#### Single-Stream Throughput (`batch = 1`, Lossless BF16 Dense)

| Workload | Mode | Prefill | Decode | Notes |
|---|---|---:|---:|---|
| 4K QSA Context (`4096 → 128` tok) | `--cuda-graph --mtp-draft 5` (warm) | **1,661.6 tok/s** (`2,465 ms`) | **237.35 tok/s** (`539.3 ms`) | 100% bit-exact vs eager (`580/580`); `--fp8-dense`: `237.34 tok/s` |
| 32K QSA Context (`32768 → 128` tok) | `--cuda-graph --mtp-draft 5` | **1,617.8 tok/s** (`20.25 s`) | **228.47 tok/s** (`560.2 ms`) | Constant O(1) QSA decode across 32K context |
| 5.8K QSA NIAH (`5,831` tok, `orlm_patrol.py`) | Production `:9001` | **1,107.7 tok/s** | **200.8 tok/s** | `10/10` draft accept, exact needle recall |
| ChatML Quicksort (`256` tok, code) | V5 Lossless BF16 MTP-5 | — | **172.62–201.18 tok/s** | 100% char-exact vs `--no-mtp` (`97.16 tok/s`) |
| 8K `cache_salt` Evict / Restore (`157.5 MB`, 2 GPUs) | GPU ↔ Pinned Host RAM | **1,670 tok/s** cold (`4,906 ms`) | — | Evict **`25.8 ms`**, Restore **`38.1 ms`** (`8,207` cached tok, `11` new tok in `70.4 ms`) |

#### Optimization A/B Breakdown (Qwen4-35B-A3B-FP8 on 2× V100)

| Optimization | Workload | Baseline | Optimized | Gain |
|---|---|---:|---:|---:|
| **Adaptive MTP** (`draft 2..5` vs fixed `5`) | Chinese reasoning (`160` tok) | 84.74 tok/s | **121.40 tok/s** (`avg_draft=3.19`) | **+43.3%** |
| **Adaptive MTP** (`draft 2..5` vs fixed `5`) | Short English prose (`256` tok, warm) | 101.88 tok/s | **130.92 tok/s** (`avg_draft=3.44`) | **+28.5%** |
| **CUDA Graph** (`-99.1%` kernel launches) | ChatML Quicksort (`256` tok, Fixed MTP-5) | 157.79 tok/s | **165.19 tok/s** (warm) | **+4.7%** |
| **CUDA Graph** (`-99.1%` kernel launches) | ChatML Quicksort (`256` tok, Adaptive MTP-5) | 166.11 tok/s | **172.62 tok/s** (warm) | **+3.9%** |
| **Continuous Batching** (`--max-batch 4`) | Dedicated 4-prompt bench (`512` tok, `conc=4`) | 137.9 tok/s (`3.71 s`) | **209.1 tok/s** (`2.45 s`) | **+51.6% (1.52×)** |
| **Continuous Batching** (`--max-batch 4`) | Patrol `STRESS conc=4` (`512` tok) | 120.9 tok/s (`p95=4,228 ms`) | **187.0 tok/s** (`p95=2,733 ms`) | **+54.7% agg / -35.4% p95** |
| **Continuous Batching** (overflow queue) | `conc=6 → max_batch=4` (`384` tok) | — | **161.8 tok/s** (`2.37 s`) | Dynamic retire & admit |

---

### 2. `Qwen/Qwen3.8-27B-FP8` (Single Tesla V100-32GB)

Production deployment (`:9003`, GPU 2, `--mtp-draft 3 --max-batch 4`): **145,008 tokens** FP8 KV (`9,063` pages; `158,464` tokens at `max_batch=1`), `24.34 GB` weights, `11` pre-warmed CUDA Graphs (`42–54 ms`).

#### Single-GPU vs `llama-server` (`Qwen3.8-27B-UD-Q4_K_M.gguf`)

| Workload | `llama-server` Q4_K_M (4-bit, 15.3 GB) | **ORLM Official FP8 (8-bit, 24.3 GB)** | Speedup |
|---|---:|---:|---:|
| Golden Prompt (`"The capital of France is"`) Decode | 37.83 tok/s | **60.74 tok/s** | **1.61×** |
| Short (`10 → 256` tok) Decode | 41.71 tok/s | **52.78–63.20 tok/s** | **1.27–1.52×** |
| 4K Context (`4096 → 128`) Prefill | 741.6 tok/s | **1,108.9 tok/s** | **1.50×** |
| 4K Context (`4096 → 128`) Decode | 47.26 tok/s | **55.49–61.81 tok/s** | **1.17–1.31×** |
| 5.8K NIAH (`5,820` tok, `orlm_patrol.py`) | — | **1,015.6 tok/s** prefill / **74.4 tok/s** decode | `9/9` draft accept |
| 32K Context (`32768 → 128`) Prefill | 625.6 tok/s | **927.6 tok/s** | **1.48×** |
| 32K Context (`32768 → 128`) Decode | 51.14 tok/s | **48.72 tok/s** (full FP8) | ~0.95× (1.59× bigger weights) |
| Sampling (`temp=0.6`, speculative) Decode | — | **44.18 tok/s** | Lossless MTP |

#### Continuous Batching (`--max-batch 4`) on Single V100 (`:9003`)

| Benchmark (`512` tok total) | Serialized (`batch=1` MTP-3) | **Continuous Batching (`max_batch=4`)** | Gain / Verification |
|---|---:|---:|---|
| Dedicated 4-prompt bench (`conc=4`) | 65.5 tok/s (`7.81 s`) | **78.8 tok/s** (`6.50 s`) | **+20.3% (1.20×)**, **4/4 100% bit-exact** |
| Patrol `STRESS conc=4` | 61.6 tok/s (`8.32 s`, `p95=8,315 ms`) | **77.2 tok/s** (`6.64 s`, `p95=6,634 ms`) | **+25.3% agg / -20.2% p95** |

#### 3-GPU Qwen3.8 Cluster Baseline & 8.3K `cache_salt` Eviction

- **3-GPU Independent Qwen3.8 Aggregate (`ports 9001/9002/9003`)**: **3,171.2 tok/s** 4K Prefill, **176.0 tok/s** 4K Decode, **475,440 GPU FP8 KV tokens** + **72 GiB** Pinned Host RAM pool.
- **OpenCoder `cache_salt` 8,363-token Multi-Turn Chat**:
  - Turn 1 Cold: `8,363` tok prefilled in `8,192.8 ms` (`1,020.8 tok/s`, `526` KV pages).
  - Salt B Arrives: Evicts Salt A (`450.5 MB` = 48-layer DeltaNet RS + 17-layer FP8 KV) GPU→Host in **`137.1 ms`** (`3.28 GB/s` = 94% PCIe Gen3 x4 peak).
  - Turn 2 Salt A Returns (`<think>` stripped): Restores in **`192.2 ms`**, hits **`8,355 / 8,384` cached tokens (99.65%)**, prefills only `29` new tokens (`597.1 ms`, **13.7× faster prefill**).

---

### 3. Production 12-Gate Automated Patrol (`scripts/orlm_patrol.py --concurrency 4`)

Both live services on `node03` (`:9001` Qwen4-35B-A3B 2-GPU PP & `:9003` Qwen3.8-27B 1-GPU) pass **12/12** checks:
- **`:9001` (`Qwen4-35B-A3B-FP8`)**: `HEALTH` (1.8 ms, `max_ctx=312000`) · `ACCURACY+SSE` (`strawberry='3'`, 96 tok SSE `110.4 tok/s`) · `5.8K QSA-NIAH` (`200.8 tok/s`, `10/10` draft) · `SALT-HIT` (`259/280` cached) · `STRESS conc=4` (`187.0 tok/s` agg, `p95=2733 ms`) · `METRICS` (`0.9 ms`).
- **`:9003` (`Qwen3.8-27B-FP8`)**: `HEALTH` (0.8 ms, `max_ctx=145008`) · `ACCURACY+SSE` (`strawberry='3'`, 96 tok SSE `65.2 tok/s`) · `5.8K NIAH` (`74.4 tok/s`, `9/9` draft) · `SALT-HIT` (`216/244` cached) · `STRESS conc=4` (`77.2 tok/s` agg, `p95=6634 ms`) · `METRICS` (`0.9 ms`).


### 4. Modular Refactor A/B Regression & Performance Report (`node03`, Zero Performance Regression)

Verified on identical GPUs & CLI flags comparing the modularized Zig+CUDA build against the pre-refactor monolith:

- **Bit-Exact Determinism**: **6/6** greedy outputs across `/v1/completions` (64 tok), `/v1/chat/completions` (256 tok code), and `/v1/responses` match **100% character-for-character** on both `Qwen4-35B-A3B-FP8` and `Qwen3.8-27B-FP8`, with **identical MTP draft/accept counts** (`45/77`, `189/295`, `10/10`, `42/60`, `184/211`, `9/9`).
- **GGUF + `cuda/quant/` Regression**: `orlm verify -m Qwen3.8-27B-UD-Q4_K_M.gguf --gpu 2` passed (`11` CUDA Graphs pre-warmed in `51 ms`, decode **`52.18 tok/s`**, MTP `20/29`).
- **3-Tier `cache_salt` Eviction & Warm Restore**:
  - `Qwen3.8-27B-FP8` (1-GPU): GPU→Host evict + warm restore in **`116.8 ms`**, `1,621` cached tokens hit, exact recall.
  - `Qwen4-35B-A3B-FP8` (2-GPU PP): GPU→Host evict + warm restore in **`27.3 ms`**, `2,913` cached tokens hit, exact recall.
- **Unit Tests & ABI**: `9/9` unit tests pass (`-Dcpu_only=true` & CUDA-linked), `zig fmt --check` clean, `87/87` CUDA C ABI symbols identical.

#### `Qwen4-35B-A3B-FP8` (2× V100-32GB PP, `--mtp-draft 5 --max-batch 4`)

| Workload | Baseline (Monolith) | **Refactored (Modular)** | Delta |
|---|---:|---:|---:|
| Golden 64 tok Decode (`draft=45/77`) | 169.40 tok/s | **173.82 tok/s** | **+2.61%** |
| Red-Black Tree 256 tok Decode (`draft=189/295`, `avg_d=4.54`) | 143.86 tok/s | **146.99 tok/s** | **+2.18%** |
| 5.8K QSA-NIAH Prefill (`5,831` tok) | 1,123.53 tok/s | **1,117.66 tok/s** | -0.52% (noise) |
| 5.8K QSA-NIAH Decode (`draft=10/10`) | 208.79 tok/s | **212.48 tok/s** | **+1.77%** |
| SSE Quicksort 96 tok Wall Latency | 853.9 ms | **862.3 ms** | +0.98% (noise) |
| Patrol Stress `conc=4` Aggregate (`512` tok) | 173.95 tok/s | **175.93 tok/s** | **+1.14%** |
| Patrol Stress `conc=4` p95 Latency | 2,937.8 ms | **2,904.7 ms** | **-1.13%** |
| Peak MTP-5 Reference (HTTP, same hardware) | **202.87 tok/s** (Quicksort 256, `199/262`) · **228.89 tok/s** (4K Fox, `104/109`) · **261.94 tok/s** (100% repeat, `105/105`) | — | acceptance-dependent peak |

#### `Qwen3.8-27B-FP8` (Single GPU 2, 24.34 GB FP8, `--mtp-draft 3 --max-batch 4`)

| Workload | Baseline (Monolith) | **Refactored (Modular)** | Delta |
|---|---:|---:|---:|
| Golden 64 tok Decode (`draft=42/60`) | 63.45 tok/s | **62.99 tok/s** | -0.72% (noise) |
| Red-Black Tree 256 tok Decode (`draft=184/211`, `avg_d=2.97`) | 73.31 tok/s | **73.46 tok/s** | **+0.20%** |
| 5.8K NIAH Prefill (`5,820` tok) | 1,028.79 tok/s | **1,027.09 tok/s** | -0.17% (noise) |
| 5.8K NIAH Decode (`draft=9/9`) | 74.73 tok/s | **74.53 tok/s** | -0.27% (noise) |
| SSE Quicksort 96 tok Wall Latency | 1,502.1 ms | **1,467.6 ms** | **-2.30%** |
| Patrol Stress `conc=4` Aggregate (`512` tok) | 78.14 tok/s | **78.66 tok/s** | **+0.67%** |
| Patrol Stress `conc=4` p95 Latency | 6,551.3 ms | **6,503.1 ms** | **-0.74%** |
| Peak MTP-3 Reference (HTTP, same hardware) | **76.53 tok/s** (Quicksort 256, `81/87`) · **80.70 tok/s** (100% repeat, `95/95`) | — | HBM2-bound ceiling |

---

### 5. TP=2 + Volta TC + MoE v2 + MTP-8 + Batched CUDA Graph + Global Context Review Report (`perf250`)

All 15 implementation & single-GPU verification milestones (Initiatives `01–05`, commits `23d75fe..f2b7e66`) are verified on **`node03` GPU 2 (`Tesla PG503-216`, `sm_70`, 32 GB)** using real FP8 models (`Qwen3.8-27B-FP8`, 24.3 GB) and miniature Qwen4-MoE-FP8 (`V=248,320`, GDN + QSA + 16 FP8 experts + MTP + Global Loop).

| Verified Subsystem (GPU 2 `sm_70`) | Metric / Gate | Verified Silicon Result |
|---|---|---|
| **TP=2 AllReduce & Vocab-Probe (`tp-bench`, 5000 iters)** | 24 KB FP16 CRC · 4 KB / 24 KB / 48 KB Graph p50 · Vocab-Probe M=6 | **`5000/5000` 0 bit errors** · **`8.54 µs` / `10.90 µs` / `13.15 µs`** · **`6/6` exact (`8.80 µs`)**, `0` timeouts |
| **TP=2 Parity & 10K-Step Soak (`Qwen3.8-27B-FP8`, `--gpus 0,0 --parallel tp`)** | Golden-64 · Quicksort-256 · 5.8K NIAH · `cache_salt` · 10K Soak | **100% exact (`1.00`)** on all 3 parity prompts · `3,857` tok restored · **`10,048` tok / 49 reqs / `0` errors** |
| **Volta TC WMMA + Fused LM-Head + MTP-8 + Zero-Bubble Pipeline (`Qwen3.8-27B-FP8` GPU 2)** | Quicksort-256 · 4K Context · `r2_sample_20` · `No-MTP` | **`94.17 tok/s`** Quicksort-256 (vs `76.53` baseline, **+23.0%**) · **`76.07 tok/s`** 4K · **`68.50 tok/s`** R2-20 · **`32.96 tok/s`** M=1 |
| **TP=2 Continuous Batching + Batched CUDA Graph (`Qwen3.8-27B-FP8`, `conc=4`, `--no-mtp`)** | PP `conc=4` · TP=2 `conc=4` Graph vs Eager · `orlm_patrol.py` | PP **`84.86 tok/s`** (`2.84×` over `c=1`) · TP=2 **`77.96 tok/s`** (**+5.7%** vs eager `73.77`, p95 `-5.4%`) · **6/6 PASS**, `4/4` bit-exact |
| **TP=2 Global Context Review + Fused `Q+Indexer` + Zero-Copy `h40` (`mini_qwen4`, `[2..4)`)** | Gate 1 Short Dense · Gate 2 Long-2100 QSA · Gate 3 Identity `KL=0` · Gate 4 Active MTP-3 | Gate 1 **`cos=0.999979, KL=5.98e-5, top5 exact`** · Gate 2 **`cos=0.999834, nan=0`** · Gate 3 **`KL=0.00` & 97/97B bit-exact** · Gate 4 **PP==TP=2 107/107B bit-exact** |

> **2× Tesla V100-SXM2-32GB Live Matrix Status (TODO `6.1`)**: Because GPUs 0 & 1 on `node03` are occupied by an external `k3as-d` service (`port 9001`), live 2× V100 `Qwen4-35B-A3B-FP8` `250+ tok/s` benchmark numbers are intentionally not extrapolated here. Once GPUs 0 & 1 are idle (`< 256 MiB`), run `./scripts/run_2x_v100_matrix.sh` to execute the full Config A (lossless BF16 TP=2) & Config B (`--fp8-dense=safe` TP=2) matrix, `verify_tp_parity.py` 10K soak, and GPU-2 regressions.

---

## Build, Deploy & Usage

### Build & Unit Tests

```bash
# Local CPU unit tests (tokenizer, chat_template, sampler, adaptive_mtp, arena, stage_plan, metrics, batch_policy)
zig build test -Dcpu_only=true

# Full Volta sm_70 CUDA + ReleaseFast build (on GPU host)
make -C cuda -j8
zig build -Doptimize=ReleaseFast
```

### Serve Examples

```bash
# Qwen4-35B-A3B-FP8 on 2x V100-32GB (TP=2, Volta TC + MoE v2, MTP-8, Adaptive EMA, Batched CUDA Graphs)
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen4-35B-A3B-FP8 \
  --gpus 0,1 --parallel tp --tp-allreduce auto \
  --host 0.0.0.0 --port 9001 --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 8 --mtp-draft-quant=int4 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/qwen4

# Optional: TP=2 AllReduce microbenchmark & full-repo compliance audit
./zig-out/bin/orlm tp-bench --gpus 0,1 --iters 5000
python3 scripts/audit_repo_rules.py --run-tests
DRY_RUN=1 ./scripts/deploy_node03.sh root@node03

# Qwen3.8-27B-FP8 on single V100-32GB (GPU 2)
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen3.8-27B-FP8 \
  --gpu 2 --host 0.0.0.0 --port 9003 \
  --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 3 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/gpu2

# Multi-Model System-RAM Residency + Fast GPU Swap + Cross-Model salt_context Sessions
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen4-35B-A3B-FP8 \
  -m /opt/models/Qwen3.8-27B-FP8 \
  -m /opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --gpus 0,1 --host 0.0.0.0 --port 9001 \
  --host-ram-gb 16 --max-contexts 16 --spill-dir /opt/orlm/spill/multi

# Hybrid per-model GPU affinity (Qwen4 resident on GPUs 0,1; Qwen3.8 FP8 & GGUF fast-swapping on GPU 2)
./zig-out/bin/orlm serve \
  -m qwen4=/opt/models/Qwen4-35B-A3B-FP8@gpus=0,1,mtp=5 \
  -m qwen38=/opt/models/Qwen3.8-27B-FP8@gpu=2,mtp=3 \
  -m qwen38-q4=/opt/models/Qwen3.8-27B-UD-Q4_K_M.gguf@gpu=2 \
  --host 0.0.0.0 --port 9001 --host-ram-gb 16

# Run 12-gate automated HTTP patrol & concurrency stress test
python3 scripts/orlm_patrol.py --endpoints http://127.0.0.1:9001,http://127.0.0.1:9003 --concurrency 4

# Run multi-model swap + cross-model salt_context E2E verification
python3 scripts/test_multimodel_salt.py --base http://127.0.0.1:9001 --model-a Qwen4-35B-A3B-FP8 --model-b Qwen3.8-27B-FP8
```

### Key CLI Flags
- `-m <spec>` (repeatable in `serve`): Model path or `[alias=]path[@gpus=0,1;mtp=5;no-mtp;fp8_dense;bf16_dense]`. Multiple `-m` flags enable Host-RAM pre-baking and fast GPU swapping.
- `--default-model <id>`, `--lazy-gpu`, `--keep-in-ram`, `--pin-model-weights`: Control startup default GPU model, deferred GPU materialization, single-model Host-RAM caching, and pinned Host weight slabs.
- `--gpu <id>` / `--gpus <id0,id1,...>`: Single-GPU or multi-GPU device list (`1..4` GPUs).
- `--parallel tp|pp` (default `pp` for compatibility; `tp` recommended for 2× V100 Qwen4): Select 2-GPU Tensor+MoE-TP parallelism or pipeline parallelism.
- `--tp-allreduce auto|zerocopy|p2p|event` (default `auto`): Select 2-GPU AllReduce transport (`auto` probes 1000× Direct P2P CRC and falls back cleanly to Zero-Copy Host).
- `--mtp-draft <1..8>` / `--no-mtp`: Configure speculative draft depth up to `M=9` (`d=8`) or disable MTP.
- `--mtp-draft-quant=int4|fp8|bf16` (default `int4`): Precision of draft-only MTP head (`int4` INT4-G32 or `fp8`/`bf16`).
- `--adaptive-mtp` (default) / `--fixed-mtp`: Enable/disable online EMA latency-calibrated adaptive draft-length controller.
- `--cuda-graph` (default) / `--no-cuda-graph`: Enable/disable paired TP=2 / PP Trunk, MTP, Global Loop & Batched CUDA Graphs.
- `--max-batch <1..6>` (default `4`): Max concurrent sequences for iteration-level continuous batching.
- `--bf16-dense` / `--fp8-dense=off|safe|all`, `--bf16-lm-head`: Precision controls (`--fp8-dense=safe` keeps GDN/QSA sensitive projections in lossless BF16 while accelerating MoE/FFN/HC via FP8 TC).
- `--global-loop-weights <path>`, `--think-suppress`, `--loop-probe-dryrun`, `--loop-force-all`: TP=2 / PP Global Context Review & Think Suppressor controls.
- `--profile`, `--profile-json <path>`, `--deterministic-moe`: Per-operator microsecond profiling & deterministic verification modes.
- `--host-ram-gb <N>`, `--max-contexts <N>`, `--spill-dir <path>`: Shared cross-model 3-tier `cache_salt` offload controls.
- `--no-vision`, `--mm-cache-mb <N>`: Disable loading `model.visual.*` weights (`--no-vision` for zero extra VRAM on pure-text deployments) or configure the Host-RAM `VisionEmbedCache` LRU capacity in MiB (default `1024`).
- `orlm vision-dump -m <dir> --image <path> --out <bin> [--gpu <id>]`: Run the 27-layer ViT encoder on a single image and dump raw FP32 merged embeddings for PyTorch numerical parity verification (`scripts/verify_vision_parity.py`).

### HTTP Endpoints (`:9001`, `:9003`)
- `POST /v1/chat/completions` (non-streaming & async SSE streaming + `reasoning_content` split + `cache_salt` / `session_id` + `continue_session` + `"model": "auto"` sticky routing + `tools`)
- `POST /v1/responses` (`prompt_cache_key`, `previous_response_id` cross-model continuation)
- `POST /v1/completions` & `POST /completion`
- `GET /v1/models`, `POST /v1/models/load`, `POST /v1/models/unload` (explicit RAM ↔ GPU swap control)
- `GET /sessions`, `GET /sessions/<salt>`, `DELETE /sessions/<salt>` (cross-model session history, per-model cache residency, model switch trajectory)
- `POST /tokenize`, `GET /health`, `GET /contexts`, `GET /metrics` (Prometheus `0.0.4`, including multi-model residency & switch gauges)
