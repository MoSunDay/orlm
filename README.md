# ORLM — Pure Zig + CUDA LLM Inference Engine

From-scratch (`0 -> 1`) high-performance inference framework written in **Zig 0.14.1 + custom Volta (`sm_70`) CUDA kernels**, synthesizing architectural strengths from **vLLM** (PagedAttention, FP8 KV, Continuous Batching), **SGLang** (HiCache pinned-RAM offload, hybrid SSM checkpoints, canonical 1-token-delayed MTP), **llama.cpp** (zero-overhead native runtime), and **OpenCoder** (`cache_salt` / `prompt_cache_key` isolated sessions).

Supports both **`Qwen/Qwen4-35B-A3B-FP8`** (1..4 GPU pipeline parallelism, Hyper-Connections, PLE, QSA sparse attention, 256-expert FP8 MoE + MTP-5) and **`Qwen/Qwen3.8-27B-FP8`** (official FP8 Block-128 Safetensors + GGUF) on **Tesla V100-SXM2-32GB**.

---

## Key Architecture Highlights

1. **Qwen4-35B-A3B-FP8 Full Native Architecture & Multi-GPU PP (`cuda/qwen4_kernels.cu`, `cuda/qsa.cu`)**
   - **Hyper-Connections (HC)**: Fused decode `orlm_hc_down_silu_inject`, `orlm_hc_up_gate_reduce`, and `orlm_hc_combine_grouped_rmsnorm` with zero intermediate `u_logits` HBM2 traffic.
   - **PLE (Per-Layer N-gram Embedding)**: 128-shard zero-copy Host-RAM mmap FP8 LUT gather with background pre-faulting + fused BF16 `key/value` GEMV and dilated Conv1D state commit/rollback.
   - **QSA (Qwen Sparse Attention)**: 4-token compressed-K indexer + exact 3-pass GPU radix Top-512 selection (`~25 µs` at 128K) + sparse FP8 paged FlashDecoding maintaining O(1) decode latency (`228+ tok/s` at 32K context).
   - **256-Expert FP8 Block-128 MoE**: Templated zero-stack-frame GPU expert deduplication (`MAX_CNT=5/6`) + fused router/shared-gate and gated-add shared expert kernels.
   - **Multi-GPU Pipeline Parallelism (`--gpus 0,1`)**: Automatic layer balancing across 1..4 GPUs with PHB-safe event-synced pinned bounce P2P handoff.
2. **Volta-Tuned FP8 Block-128 & BF16 Kernels + Lossless Draft-Only INT4-G32 Head (`cuda/fp8_kernels.cu`)**
   - **SMEM-X + 512B SMEM-LUT (`1/128`-scaled overflow-immune FP16) + Native `__hfma2`** multi-row (`M=1..6`) GEMVs, fused `multi3`/`multi4` projections, and fused `Gate + Up + SwiGLU` achieving **670–982 GB/s** on V100 HBM2.
   - **Lossless Draft-Only INT4-G32 LM-Head + Fused Argmax** (`344 µs` / `830.8 GB/s`) paired with GPU-resident BF16 `mtp_token_embd` for zero-sync autoregressive MTP drafting while keeping exact FP8/BF16 target verification.
   - **Double-Buffered Async Dequant + `cuBLAS` FP16 Tensor Core GEMMs** (`MAX_PREFILL_CHUNK = 1024`) overlapping dequant and compute across dedicated CUDA streams.
3. **Adaptive MTP Speculative Decoding (`src/adaptive_mtp.zig`, `draft = 1..5`)**
   - Canonical 1-token-delayed MTP alignment with exact greedy verification and mathematically lossless speculative rejection sampling (`temperature > 0`).
   - Online scale-invariant geometric-survival MLE controller (`--adaptive-mtp`, default ON) dynamically tunes draft length (`2..max_draft`) by maximizing expected `E[tok(p, d)] / cost(d)` with hysteresis — boosting low-acceptance prose by **+28.5% to +43.3%** while staying pinned at `5` on high-acceptance code/QSA workloads.
4. **CUDA Graph Capture & Startup Pre-Warming (`--cuda-graph`, default ON)**
   - Device-parameterized `pos_dev` / `kv_len_dev` / `n_replay_dev` / `force_sparse` kernels across Attention, GDN, QSA, and speculative state commit (`cuda/attention.cu`, `cuda/deltanet.cu`, `cuda/qsa.cu`).
   - Captures per-stage `trunk_graphs`, `commit_graphs`, `mtp_draft_graphs`, and `mtp_extend_graphs`, cutting per-step kernel launches from **~797 → 6 CUDA Graph launches (-99.1%)**.
   - Startup `warmupGraphs()` pre-captures all fixed-topology graphs with zero GPU execution (**76 graphs in 168 ms** on Qwen4, **11 graphs in 42 ms** on Qwen3.8), eliminating cold-capture jitter on request #0.
5. **Iteration-Level Continuous Batching (`--max-batch 4`, `src/server.zig`, `src/batch_policy.zig`)**
   - Native batched decode kernels (`orlm_gdn_conv1d_silu_batched`, `orlm_gdn_decode_fused_batched`, `orlm_qk_norm_rope_fp8_kv_write_batched`, `orlm_fp8_paged_attn_decode_batched`) sharing **1.0× weight HBM2 bandwidth** across `B = 2..6` concurrent sequences.
   - Contiguous multi-slot `RecurrentSlot` & `QsaCompressedKPool` with pinned-slot protection, concurrent multi-`cache_salt` GPU residency, and automatic same-salt serialization.
   - Dedicated GPU scheduler thread with zero-regression Slot-0 **CUDA Graph + Adaptive MTP** fast path at `batch == 1` and non-blocking async SSE streaming at `batch >= 1`.
6. **OpenCoder `cache_salt` 3-Tier Session Offload + Prometheus Observability (`src/salt_cache.zig`, `src/metrics.zig`, `scripts/orlm_patrol.py`)**
   - Automatic `GPU VRAM → Pinned Host RAM → NVMe Disk` spillover with Hybrid DeltaNet/PLE multi-turn checkpoints (**99.6%+ prefix reuse** even with `<think>` stripped).
   - Native lock-free Prometheus `text/plain; version=0.0.4` `/metrics` endpoint (`orlm_ttft_seconds` histogram, decode tok/s EMA, MTP acceptance/draft length, KV & `cache_salt` stats) and 6-gate automated HTTP patrol script (`scripts/orlm_patrol.py`).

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

---

## Build, Deploy & Usage

### Build & Unit Tests

```bash
# Local CPU unit tests (tokenizer, chat_template, metrics, adaptive_mtp, batch_policy)
zig build test -Dcpu_only=true

# Full Volta sm_70 CUDA + ReleaseFast build (on GPU host)
make -C cuda -j8
zig build -Doptimize=ReleaseFast
```

### Serve Examples

```bash
# Qwen4-35B-A3B-FP8 on 2x V100-32GB (PP, MTP-5, Adaptive MTP, CUDA Graphs, Continuous Batching)
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen4-35B-A3B-FP8 \
  --gpus 0,1 --host 0.0.0.0 --port 9001 \
  --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 5 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/qwen4

# Qwen3.8-27B-FP8 on single V100-32GB (GPU 2)
./zig-out/bin/orlm serve \
  -m /opt/models/Qwen3.8-27B-FP8 \
  --gpu 2 --host 0.0.0.0 --port 9003 \
  --host-ram-gb 28 --max-contexts 10 \
  --mtp-draft 3 --adaptive-mtp --cuda-graph --max-batch 4 \
  --spill-dir /opt/orlm/spill/gpu2

# Run 12-gate automated HTTP patrol & concurrency stress test
python3 scripts/orlm_patrol.py --endpoints http://127.0.0.1:9001,http://127.0.0.1:9003 --concurrency 4
```

### Key CLI Flags
- `--gpu <id>` / `--gpus <id0,id1,...>`: Single-GPU or multi-GPU pipeline parallelism (`1..4` GPUs).
- `--mtp-draft <1..5>` / `--no-mtp`: Configure speculative draft depth or disable MTP.
- `--adaptive-mtp` (default) / `--fixed-mtp`: Enable/disable online acceptance-rate draft-length adaptation.
- `--cuda-graph` (default) / `--no-cuda-graph`: Enable/disable CUDA Graph capture + startup pre-warming.
- `--max-batch <1..6>` (default `4`): Max concurrent sequences for iteration-level continuous batching.
- `--bf16-dense` (default) / `--fp8-dense`, `--bf16-lm-head`: Precision controls for Qwen4 dense projections and `lm_head`.
- `--host-ram-gb <N>`, `--max-contexts <N>`, `--spill-dir <path>`: 3-tier `cache_salt` offload controls.

### HTTP Endpoints (`:9001`, `:9003`)
- `POST /v1/chat/completions` (non-streaming & async SSE streaming + `reasoning_content` split + `cache_salt` + `tools`)
- `POST /v1/responses` (`prompt_cache_key`)
- `POST /v1/completions` & `POST /completion`
- `POST /tokenize`, `GET /v1/models`, `GET /health`, `GET /contexts`, `GET /metrics` (Prometheus `0.0.4`)
