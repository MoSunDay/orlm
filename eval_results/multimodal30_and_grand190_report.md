# Initiative 08 多模态端到端实测与全项目 190 题终结报告（28/28 TODO 100% 收口）

> [!IMPORTANT]
> **全项目 190 题总览（`eval_r2_100` 100 题 + `eval_hard_90_v2` 90 题 [Math-30 + Agentic-30 + Multimodal-30]）**
> - **190 题总通过率**：`Qwen3.8-27B-FP8` 原生基线 **`66.32% (126/190)`** -> Round 4 Full **`76.84% (146/190)`**（**`+10.53 pp`，净增 `+20` 道高难解题**）。
> - **全新 90 题全模态硬核套件（`eval_hard_90_v2.jsonl`）**：**`53.33% (48/90) -> 68.89% (62/90)`（`+15.56 pp`，+14 题净翻盘）**：
>   - **Math-30**：`33.33% (10/30) -> 63.33% (19/30)`（**`+30.00 pp`**，0 退化）
>   - **Agentic-30**：`53.33% (16/30) -> 66.67% (20/30)`（**`+13.34 pp`**，0 退化）
>   - **Multimodal-30**：`73.33% (22/30) -> 76.67% (23/30)`（**`+3.34 pp`**，**`-24.5%` 总 Token，`-23.5%` 耗时，`-93.6%` Rep6**）
> - **真正零 Token 折损（全 190 题反向净省）**：总输出 Token **`1,196,074 -> 1,057,760`（`-11.6%` / `-138,314 t`）**，思考 Token **`-22.4%`（`-261,374 t`）**，总端到端耗时 **`-8.9%`（`-2,122.5 s`）**，`Unclosed <think>` **`36/190 -> 0/190`（`-100%`）**，`Rep6` 循环 **`40,765 -> 6,228`（`-84.7%`）**。

---

## 1. TODO 8.1：原生 ViT 数值对齐与多模态 Clean-KV 关键修复

### 1.1 ORLM `vision-dump` ↔ PyTorch FP32 `Qwen3VLVisionModel` 对齐（PASS）
ORLM 原生视觉引擎（[src/vision/](file:///home/m/orlm/src/vision/root.zig) 11 个纯函数模块 + [cuda/vision/](file:///home/m/orlm/cuda/vision/vit_blocks.cu) 5 个 CUDA 核文件，单文件均 `≤ 358` 行）在 `Qwen3.8-27B-FP8` 上完整加载全部 **`333/333` `model.visual.*` 张量**（`depth=27, dim=1152, heads=16, out=5120, FP16 slab=879.6 MiB, mm-cache=512MB`）。以 PyTorch FP32 `Qwen3VLVisionModel` (`strict=True`, `missing=[]`, `unexpected=[]`) 为真值参考，在真实多模态难题图像上实测：

| 图像样本 | 格式 | 输出维度 / Grid | ORLM 编码耗时 | Cosine 相似度 | Mean Abs Diff | 相对误差 | NaN/Inf |
|---|---|---|---:|---:|---:|---:|---:|
| `mm90_mathvista_00.png` | PNG | `(77, 5120)` / `[1,14,22]` | `84.70 ms` | **`0.999933`** | `0.002013` | `0.26%` | `0` |
| `mm90_mmmu_stem_00.jpg` | JPEG | `(128, 5120)` / `[1,16,32]` | `190.55 ms` | **`0.999987`** | `0.001400` | `0.23%` | `0` |

### 1.2 OpenAI `image_url` 端到端与 Vision LRU Cache 验收
- **PNG 冷编码（`:9001`）**：`vis_n=77, enc_ms=112.49 ms, misses=1`，准确读出几何图中菱形对角线标注 `2x / x`。
- **PNG 热缓存命中（`:9001`）**：**`vis_n=77, enc_ms=0.0 ms, hits=1`**，生成结果与冷编码逐字一致。
- **JPEG 冷编码（`:9002`）**：`vis_n=128, enc_ms=231.42 ms, misses=1`，精准读出坐标系曲线 `f₁(x) = x e⁻ˣ` 与极值点 `x = 1`。

### 1.3 关键修复：Clean-KV 全局换路分支与裁判多模态图像透传
审查发现原 [handlers.zig](file:///home/m/orlm/src/server/handlers.zig) -> [global_review_pass.zig](file:///home/m/orlm/src/server/global_review_pass.zig) -> [global_branch_judge.zig](file:///home/m/orlm/src/server/global_branch_judge.zig) 链路中，Clean-KV 独立换路分支与裁判未透传 `images_list.items`（导致多模态困难题触发换路时丢失视觉嵌入）。现已全链路透传 `images: []const vision_mod.ImageInput` 并汇总 `vision_encode_ms / vision_cache_hits`：
- 实测在 Multimodal-30 R4 Full 中，**`vision_cache_hits` 由基线 `1` 增至 `11`**（平均 ViT 耗时 `1437.6 ms -> 1451.6 ms` 几乎零新增），2 道基线 16K 死循环多模态翻盘题均在 Clean-KV 二次换路中零耗时复用图像特征并成功解题。

---

## 2. TODO 8.2：Multimodal-30 三卡端到端实测对比

部署配置：`node03` 全部 3 卡独立 `Qwen3.8-27B-FP8` 副本（`GPU 0 :9001`, `GPU 1 :9002`, `GPU 2 :9003`，每卡 `80.7K–82.2K` FP8 KV，3 并发即每卡 `c=1` 同协议对比）。

| 子集 / 指标 | N | Native Baseline | Round 4 Full | 变化 (Delta) |
|---|---:|---:|---:|---:|
| `MMMU-Pro-Vision` | 6 | `50.00%` (3/6), Uncl=2 | **`66.67%` (4/6), Uncl=0** | **`+16.67 pp`**（`AvgTot -55.7%`, `Rep6 -98.7%`） |
| `MMMU-STEM-Hard` | 6 | `83.33%` (5/6), Uncl=1 | **`83.33%` (5/6), Uncl=0** | `0.00 pp`（`AvgTot -11.1%`, `Rep6 -91.0%`） |
| `MathVista-Hard` | 8 | `87.50%` (7/8), Uncl=0 | **`87.50%` (7/8), Uncl=0** | `0.00 pp` |
| `OlympiadBench-MM-Math` | 6 | `83.33%` (5/6), Uncl=1 | **`83.33%` (5/6), Uncl=0** | `0.00 pp`（`AvgTot -7.8%`, `Rep6 -98.6%`） |
| `OlympiadBench-MM-Phys` | 4 | `50.00%` (2/4), Uncl=2 | **`50.00%` (2/4), Uncl=0** | `0.00 pp`（`AvgTot -28.5%`, `Rep6 -70.4%`） |
| **Multimodal-30 总计** | **30** | **`73.33%` (22/30)** | **`76.67%` (23/30)** | **`+3.34 pp`**（+2 翻盘 / -1 退化） |
| `Unclosed <think>` | 30 | `6 / 30` (20.0%) | **`0 / 30` (0.0%)** | **`-100%`** |
| `Avg Think Tokens` | 30 | `4,649.8 t` | **`3,192.0 t`** | **`-31.4%` (`-43,735 t`)** |
| `Avg Total Tokens` | 30 | `4,844.4 t` | **`3,656.0 t`** | **`-24.5%` (`-35,652 t`)** |
| `总端到端耗时 (Sum Wall)` | 30 | `5,408.2 s` (30m30s) | **`4,138.3 s` (24m18s)** | **`-23.5%` (`-1,269.9 s`)** |
| `Rep6 重复 6-gram` | 30 | `27,738` | **`1,769`** | **`-93.6%`** |
| `解码速度 (tok/s)` | 30 | `27.32 tok/s` | **`27.10 tok/s` (`99.2%`)** | 稀疏触发 `8.1%`，近零折损 |
| `视觉特征与缓存` | 30 | `700.8 tok / 1437.6 ms / hits=1` | **`700.8 tok / 1451.6 ms / hits=11`** | Clean-KV 换路零编码延迟 |

> [!NOTE]
> **Multimodal-30 翻盘/退化明细与架构观察**
> - **成功翻盘（2 题）**：`mm90_mmmupro_vis_02` (`16384t Uncl -> 11747t PASS`, `stall_early_pivot`, `cache_hits=1`)、`mm90_obphys_01` (`16384t Uncl -> 9535t PASS`, `stall_early_pivot`, `cache_hits=1`)。
> - **唯一退化（1 题）**：`mm90_obphys_03` (`11085t -> 6559t`, `ngram_loop_break`, `cache_hits=1`)。
> - **多模态解码速度观察**：多模态 M-RoPE 路径在 Baseline (`27.32 tok/s`) 与 R4 Full (`27.10 tok/s`) 下均回落至非 MTP 单步解码，R4 仅带来 `0.8%` 极微差异；未来如为多模态 M-RoPE 开放 MTP-8 投机解码，单卡图文推理速度仍有 ~2.4× 额外加速空间。

---

## 3. 全项目 190 题总账与真三卡 R4 Full 满载吞吐

### 3.1 190 题全量战果汇总（Qwen3.8-27B-FP8 原生基线 vs R4 Full）

| 评测套件 | N | 基线通过率 | R4 Full 通过率 | 提升 | `Uncl` 变化 | 平均总 Token 变化 | 端到端耗时变化 | `Rep6` 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval_r2_100` (Easy-50) | 50 | `96.00%` (48) | **`98.00%` (49)** | **`+2.00 pp`** | `0 -> 0` | `836.4 t` | — | `-78%` |
| `eval_r2_100` (Hard-50) | 50 | `60.00%` (30) | **`70.00%` (35)** | **`+10.00 pp`** | `12 -> 0` | `-8.4%` (100q) | `-4.8%` (100q) | `-55.3%` (100q) |
| `eval_hard_90_v2` (Math-30) | 30 | `33.33%` (10) | **`63.33%` (19)** | **`+30.00 pp`** | `14 -> 0` | `-10.9%` (60q) | `-4.4%` (60q) | `-75.1%` (60q) |
| `eval_hard_90_v2` (Agentic-30) | 30 | `53.33%` (16) | **`66.67%` (20)** | **`+13.34 pp`** | `4 -> 0` | 同上 | 同上 | 同上 |
| `eval_hard_90_v2` (Multimodal-30) | 30 | `73.33%` (22) | **`76.67%` (23)** | **`+3.34 pp`** | `6 -> 0` | **`-24.5%`** | **`-23.5%`** | **`-93.6%`** |
| **Hard-90 合计** | **90** | **`53.33%` (48/90)** | **`68.89%` (62/90)** | **`+15.56 pp`** | **`24 -> 0`** | **`-13.7%`** | **`-11.1%`** | **`-89.9%`** |
| **GRAND TOTAL (190 题)** | **190** | **`66.32%` (126/190)** | **`76.84%` (146/190)** | **`+10.53 pp`** | **`36 -> 0`** | **`-11.6%` (`-138,314 t`)** | **`-8.9%` (`-2,122.5 s`)** | **`-84.7%`** |

### 3.2 真 3 卡 DP=3 R4 Full 满载吞吐实测（[r4_qwen38_3gpu_r4full_throughput.json](file:///home/m/orlm/eval_results/r4_qwen38_3gpu_r4full_throughput.json)）

| 挡位 | 并发 | R4 Full 实测聚合 (`tok/s`) | R4 Full 单请求 / 稳态速率 | 基线对照 | 3 卡 GPU 利用率 (Avg / Peak) |
|---|---:|---:|---:|---:|---|
| `wave_c1` (`max_tokens=512`) | `c=1` | **`61.38`** | `64.03 /req` | `60.71` (`101.1%`) | `G0: 98% (pk 100%)` |
| `wave_c3` (`1/GPU`, MTP-8) | `c=3` | `141.74` (含 Clean-KV 尾差) | **`68.35 /req` (稳态 `205.1`)** | `66.22 /req` (`103.2%`) | `G0:91% G1:98% G2:36% (all pk 100%)` |
| `wave_c12` (`4/GPU`, `--max-batch 4`) | `c=12` | **`228.04`** | **`23.18 /req` (稳态 `278.2`)** | `267.27` (`25.09 /req`) | `G0:96% G1:99% G2:78% (all pk 100%)` |
| 原生 `--max-batch 6` 峰值 | `c=18` | **`345.63`** | `21.60 /req` | — | `G0:94% G1:96% G2:96% (all pk 100%)` |

---

## 4. 最终合规审计与 `node03` 生产服务恢复

- **Initiative 08 改动文件审计（100% PASS）**：
  - [global_branch_judge.zig](file:///home/m/orlm/src/server/global_branch_judge.zig) (`384L ≤ 400L`)、[global_review_pass.zig](file:///home/m/orlm/src/server/global_review_pass.zig) (`227L ≤ 800L`)、[handlers.zig](file:///home/m/orlm/src/server/handlers.zig) (`781L ≤ 800L`)、[eval_public_bench.py](file:///home/m/orlm/scripts/eval_public_bench.py) (`523L ≤ 800L`, `0 class`)；全部 16 个 `src/vision/` 与 `cuda/vision/` 文件均 `≤ 358L`；`0` 敏感信息；`zig fmt --check` 与 `zig build test -Dcpu_only=true` 全通过。
- **双端原始结果文件**：
  - [eval_multimodal_30_qwen38_baseline.jsonl](file:///home/m/orlm/eval_results/eval_multimodal_30_qwen38_baseline.jsonl) / [eval_multimodal_30_qwen38_r4_full.jsonl](file:///home/m/orlm/eval_results/eval_multimodal_30_qwen38_r4_full.jsonl)
  - [r4_qwen38_3gpu_r4full_throughput.json](file:///home/m/orlm/eval_results/r4_qwen38_3gpu_r4full_throughput.json)
- **服务状态**：所有临时评测进程已释放并按原计划恢复 `k3as-agent.service` 正常运行；如需将生产永久切换为 **3 卡独立 `Qwen3.8-27B-FP8` R4 Full**，随时可直接用已编译的 `/root/orlm/zig-out/bin/orlm` + `/root/orlm/weights/qwen38_27b_global_loop48_64_r4_grpo.safetensors` 拉起。
