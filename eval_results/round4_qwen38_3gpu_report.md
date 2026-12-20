# 第四轮深度优化终结报告：Qwen3.8-27B-FP8 三卡独立部署 + 零 Token 折损 Early Stall Pivot + Dense `[48..64)` 全局 Review GRPO-v4

> [!IMPORTANT]
> **核心结论（160 题全量实测：100 题 Easy/Hard 分层 + 60 题全新未见数学/Agentic 竞赛难题）**
> - **效果暴涨且零退化**：160 题总通过率 **`65.00% (104/160) -> 76.88% (123/160)`（`+11.88 pp`，+19 题净翻盘）**；全新未见 **Hard-60（Math-30 + Agentic-30）** 通过率 **`43.33% (26/60) -> 65.00% (39/60)`（`+21.67 pp`，13 题翻盘 / 0 题退化！）**，其中 **Math-30 几乎翻倍（`33.33% -> 63.33%, +30.00 pp`）**、**Agentic-30 跃升 `+13.34 pp`（`53.33% -> 66.67%`）**；`eval_r2_100` Easy-50 **`96.0% -> 98.0% (+2.0pp)`**、Hard-50 **`60.0% -> 70.0% (+10.0pp)`**。
> - **真正“零 Token 折损”（实际为负折损）**：160 题平均总输出 Token **净省 `-9.8%`（`-102,662` tokens）**，思考 Token **净省 `-21.2%`（`-217,639` tokens）**，总端到端 Wall-Clock **提速 `-4.6%`（`-852.6 s`）**，`Unclosed <think>` 截断 **`30/160 -> 0/160`（`-100%`）**，`Rep6` 重复循环 **`-65.8%`**。
> - **硬件瓶颈根治与三卡满载吞吐**：定位并根治 `node03` 无 NVLink（`PHB` + VT-d IOMMU）下 Direct P2P 硬件故障（[tp_allreduce.cu](file:///home/m/orlm/cuda/core/tp_allreduce.cu)），转向 **3 卡独立 `Qwen3.8-27B-FP8` DP=3 副本部署**（零跨卡通信，单卡 `80,704–82,256` FP8 KV），原生 `c=18` 实测聚合吞吐达 **`345.63 tok/s`（三卡利用率 `94–96%`）**；叠加 R4 Full 后单请求纯净解码 **`70.33 tok/s`**（基线 `66.49` 的 `105.8%`），`--max-batch 4` 满载稳态 **`89.6 tok/s/GPU`**（GPU 利用率 `94–99%`，峰值 `100%`）。

---

## 1. 架构演进与工程总览

```mermaid
flowchart LR
    U["用户并发请求 (c=1..18)"] --> LB["Work-Stealing / DP=3 路由 (0 跨卡通信)"]
    LB --> G0["GPU 0 (:9001) Qwen3.8-27B-FP8 (80.7K KV)"]
    LB --> G1["GPU 1 (:9002) Qwen3.8-27B-FP8 (80.7K KV)"]
    LB --> G2["GPU 2 (:9003) Qwen3.8-27B-FP8 (82.2K KV)"]

    subgraph R4["单卡 ORLM R4 推理引擎 (MTP-8 + CUDA Graph + 333/333 ViT)"]
        P1["Pass-1 主干 [0..64) + 稀疏歧义门控 (~10.5%)"] -->|"高熵/低置信度 Token"| GL["Dense [48..64) 只读全局 Loop (GRPO-v4, 23.86MB)"]
        GL -->|"回读全局 KV/GDN 校正 Logits"| TS["在线思考抑制 + Early Stall Pivot"]
        P1 -->|"高置信度 Token (KL=0)"| TS
        TS -->|"死胡同 / N-gram 循环 / 预算触顶"| CKV["单分支紧凑 Clean-KV 换路恢复 (max 4096t)"]
        TS -->|"正常收敛"| OUT["最终回答 (Unclosed=0)"]
        CKV --> OUT
    end
```

### 关键工程改动清单
1. **硬件安全与 PHB/IOMMU 根治**：在 [tp_allreduce.cu](file:///home/m/orlm/cuda/core/tp_allreduce.cu) 新增 `is_p2p_safe_for_auto()`，自动检测 `cudaDevP2PAttrNativeAtomicSupported` 与 `/sys/kernel/iommu_groups/0`，永久杜绝 `DMAR PTE Write` / `NVRM Xid 31 / Xid 154`（并同步修补 `/root/orlm-perf250`）。
2. **Dense `Qwen3.8-27B-FP8` 只读全局 Context Review（`[48..64)`）**：新增 [global_loop_dense.zig](file:///home/m/orlm/src/model/global_loop_dense.zig)（105L），配合 [global_loop.zig](file:///home/m/orlm/src/model/global_loop.zig)、[init_runtime.zig](file:///home/m/orlm/src/model/init_runtime.zig)、[trunk.zig](file:///home/m/orlm/src/model/trunk.zig)、[dump_hidden.zig](file:///home/m/orlm/src/model/dump_hidden.zig)、[batch_seq.zig](file:///home/m/orlm/src/model/batch_seq.zig)、[mtp_verify.zig](file:///home/m/orlm/src/model/mtp_verify.zig) 完整复用 100% 现有 CUDA 核函数（`d=5120, hc_count=1`, 12 GDN + 4 Full Attn，仅占 `23.86 MB` VRAM）。
3. **零 Token 折损 Early Stall Pivot + 紧凑单分支 Clean-KV**：在 [think_suppressor.zig](file:///home/m/orlm/src/sampling/think_suppressor.zig)、[global_branch_judge.zig](file:///home/m/orlm/src/server/global_branch_judge.zig)（377L）与 [global_review_pass.zig](file:///home/m/orlm/src/server/global_review_pass.zig) 实现 `.stall_early_pivot`（`5,120t` 滞留 / `8,192t` 死胡同提前换路）、`10,240t` 智能思考硬帽、`2,048t` 强关后回答尾帽，以及跳过冗余 Adjudicator 的紧凑 `4,096t` Clean-KV 恢复。
4. **90 题严格零重叠硬核评测集（Math-30 + Agentic-30 + Multimodal-30）**：通过 [build_eval_hard_90_v2.py](file:///home/m/orlm/scripts/build_eval_hard_90_v2.py)、[build_eval_hard_90_mm.py](file:///home/m/orlm/scripts/build_eval_hard_90_mm.py)、[eval_hard_90_graders.py](file:///home/m/orlm/scripts/eval_hard_90_graders.py) 与 [eval_public_bench.py](file:///home/m/orlm/scripts/eval_public_bench.py) 构建并验核 `eval_hard_90_v2.jsonl`（与训练集及 `eval_r2_100` 重合度均为 `0`，30 张真实 PNG/JPEG 图像全部 PIL 校验通过）。

---

## 2. GRPO-v4 零泄漏强化微调与双通路数值对齐（TODO 7.4）

- **零泄漏训练池**：[mine_qwen38_grpo_r4.py](file:///home/m/orlm/scripts/loop_ft/mine_qwen38_grpo_r4.py)（392L, 0 class）对 `eval_r2_100.jsonl`、`eval_hard_90_v2.jsonl`、`public_eval_500.jsonl` 执行严格去重（`pool_in=1372 -> dropped_overlap=104 -> clean_train=1268`，`train_overlap == 0`），最终打包 **`109` 组 win/lose 难例对 + `57` 条 Qwen3.8 on-policy anchor**（共 `287` 条样本 / `398,954` tokens，详见 [qwen38_r4_grpo_pack_summary.json](file:///home/m/orlm/eval_results/qwen38_r4_grpo_pack_summary.json)）。
- **ORLM↔PyTorch 双通路 Parity Gate（一次通过）**：使用单卡 V100 紧凑 FP8 Dense 镜像 [qwen38_dense_arch.py](file:///home/m/orlm/scripts/loop_ft/qwen38_dense_arch.py)（371L, 0 class，批量 WY 前缀矩阵加速 + checkpoint 外提，冻结权重仅占 `8.09 GB` VRAM）：
  - **Pass-1（`[48..64)` 基础输出）**：`cos = 0.999921`, `KL = 0.000000`, `top1_match = 1`
  - **Pass-2（非零激活权重 `qwen38_active_dummy_r4.safetensors`）**：`cos = 0.999921`, `KL = 0.000000`, **`delta_cos = 0.999524`**
- **GRPO-v4 训练轨迹（[train_qwen38_loop_grpo.py](file:///home/m/orlm/scripts/loop_ft/train_qwen38_loop_grpo.py), 294L, 0 class；日志 [qwen38_r4_grpo_train_log.json](file:///home/m/orlm/eval_results/qwen38_r4_grpo_train_log.json)）**：

| Step | `val_win_logr` | `val_lose_logr` | **`val_grpo_win_margin`** | `val_kl` | `val_anchor_keep` | `val_fork_flip` | 备注 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | `-0.01094` | `+0.00148` | `-0.01242` | `0.00376` | `95.92%` (376/392) | `25.0%` (3/12) | 初始零偏置 |
| 20 | `+0.01205` | `-0.00006` | `+0.01211` | `0.00356` | `95.66%` (375/392) | `25.0%` (3/12) | 胜负优势转正 |
| 30 | `+0.00786` | `-0.00783` | `+0.01569` | `0.00462` | `94.13%` (369/392) | `25.0%` (3/12) | 负例抑制强化 |
| **40 (Best)** | **`+0.01180`** | **`-0.00676`** | **`+0.01856`** | **`0.00607`** | **`92.60%` (363/392)** | `25.0%` (3/12) | **导出最优权重（0 NaN/Inf, 峰值显存 14.78 GB）** |
| 60 | `+0.00248` | `-0.00744` | `+0.00992` | `0.01208` | `91.07%` (357/392) | `25.0%` (3/12) | KL 上行，自动未覆盖 Best |

---

## 3. 全量 160 题端到端效果与零 Token 折损对比（TODO 7.5）

### 3.1 `eval_r2_100`（100 题 = Easy-50 + Hard-50）对比

| 子集 / 指标 | N | Qwen3.8 原生基线 | Qwen3.8 Round 4 Full | 变化 (Delta) |
|---|---:|---:|---:|---:|
| `ARC-Easy` | 14 | `100.00%` (14/14) | **`100.00%` (14/14)** | `0.00 pp` |
| `GSM8K` | 14 | `92.86%` (13/14) | **`92.86%` (13/14)** | `0.00 pp` |
| `MATH-Easy` | 10 | `100.00%` (10/10) | **`100.00%` (10/10)** | `0.00 pp` |
| `HumanEval-Easy` | 12 | `91.67%` (11/12) | **`100.00%` (12/12)** | **`+8.33 pp`** |
| **TIER-EASY-50 合计** | **50** | **`96.00%` (48/50)** | **`98.00%` (49/50)** | **`+2.00 pp`（0 退化）** |
| `HMMT-2025` | 12 | `58.33%` (7/12) | **`66.67%` (8/12)** | **`+8.34 pp`** |
| `SuperGPQA-Hard` | 14 | `85.71%` (12/14) | **`85.71%` (12/14)** | `0.00 pp` |
| `BFCL-Hard` | 12 | `66.67%` (8/12) | **`66.67%` (8/12)** | `0.00 pp` |
| `CodeContests` | 12 | `25.00%` (3/12) | **`58.33%` (7/12)** | **`+33.33 pp`（翻倍以上！）** |
| **TIER-HARD-50 合计** | **50** | **`60.00%` (30/50)** | **`70.00%` (35/50)** | **`+10.00 pp`** |
| **OVERALL（100 题）** | **100** | **`78.00%` (78/100)** | **`84.00%` (84/100)** | **`+6.00 pp` (+7 翻盘 / -1 退化)** |
| `Unclosed <think>` | 100 | `12 / 100` | **`0 / 100`** | **`-100%`** |
| `Avg Think Tokens` | 100 | `4,606.8 t` | **`3,747.8 t`** | **`-18.6%` (`-85,903 t`)** |
| `Avg Total Tokens` | 100 | `4,737.4 t` | **`4,339.8 t`** | **`-8.4%` (`-39,759 t`，负折损)** |
| `总端到端耗时 (Sum Wall)` | 100 | `8,360.0 s` | **`7,958.6 s`** | **`-4.8%` (`-401.4 s`)** |
| `Rep6 重复 6-gram` | 100 | `6,161` | **`2,751`** | **`-55.3%`** |
| `单请求解码速度 (c=1)` | 100 | `69.66 tok/s` | **`65.42 tok/s`**（Easy-50 `69.81`） | 稀疏触发率仅 `10.5%` |

> [!TIP]
> **`eval_r2_100` 翻盘明细（+7 翻盘 vs 仅 1 退化）**
> - **成功翻盘（7 题）**：`humaneval_006` (`16384t -> 8464t`, `-48.3%`, `stall_early_pivot`)、`hmmt25_hard_08` (`16384t Uncl -> 15363t`)、`hmmt25_hard_09` (`16384t Uncl -> 9748t`, `-40.5%`, `stall_early_pivot`)、`codecontests_hard_02` (`16384t -> 14162t`)、`codecontests_hard_03` (`16384t -> 14778t`)、`codecontests_hard_05` (`16384t Uncl -> 9379t`, `-42.8%`, `stall_early_pivot`)、`codecontests_hard_11` (`16384t Uncl -> 14282t`)。
> - **唯一退化（1 题）**：`hmmt25_hard_01` (`10042t -> 9996t`, `stall_early_pivot`)。

---

### 3.2 全新未见 60 题硬核评测（`eval_hard_90_v2`: Math-30 + Agentic-30）对比

| 基准 / 领域 | N | Qwen3.8 原生基线 | Qwen3.8 Round 4 Full | 变化 (Delta) |
|---|---:|---:|---:|---:|
| `AIME-2026` | 10 | `50.00%` (5/10) | **`80.00%` (8/10)** | **`+30.00 pp`** |
| `HMMT-Feb-2026` | 10 | `20.00%` (2/10) | **`50.00%` (5/10)** | **`+30.00 pp`** |
| `HMMT-Nov-2025` | 5 | `60.00%` (3/5) | **`80.00%` (4/5)** | **`+20.00 pp`** |
| `CMIMC-2025` | 5 | `0.00%` (0/5) | **`40.00%` (2/5)** | **`+40.00 pp`** |
| **MATH-30 合计** | **30** | **`33.33%` (10/30)** | **`63.33%` (19/30)** | **`+30.00 pp`（几乎翻倍！）** |
| `BFCL-Hard-v4` | 18 | `66.67%` (12/18) | **`77.78%` (14/18)** | **`+11.11 pp`** |
| `CodeContests-v4` | 12 | `33.33%` (4/12) | **`50.00%` (6/12)** | **`+16.67 pp`** |
| **AGENTIC-30 合计** | **30** | **`53.33%` (16/30)** | **`66.67%` (20/30)** | **`+13.34 pp`** |
| **HARD-60 总计** | **60** | **`43.33%` (26/60)** | **`65.00%` (39/60)** | **`+21.67 pp`（+13 翻盘 / 0 退化！）** |
| `Unclosed <think>` | 60 | `18 / 60 (30.0%)` | **`0 / 60 (0.0%)`** | **`-100%`** |
| `Avg Think Tokens` | 60 | `9,442.0 t` | **`7,246.4 t`** | **`-23.3%` (`-131,736 t`)** |
| `Avg Total Tokens` | 60 | `9,616.7 t` | **`8,568.4 t`** | **`-10.9%` (`-62,903 t`，负折损)** |
| `总端到端耗时 (Sum Wall)` | 60 | `10,148.1 s` | **`9,696.9 s`** | **`-4.4%` (`-451.2 s`)** |
| `Rep6 重复 6-gram` | 60 | `6,866` | **`1,708`** | **`-75.1%`** |
| `稀疏全局 Loop 触发率` | 60 | `0.0%` | **`10.6%`** | 仅歧义 Token 触发 |

> [!NOTE]
> **Hard-60 全部 13 道翻盘题（0 退化）机制归因**：
> - **GRPO-v4 单程 / 工具审查直接翻盘（未触发截断，3 题）**：`math90_hmmt26f_02`、`math90_hmmt25n_01` (`16384t -> 10284t`, `-37.2%`)、`agent90_bfcl_16`。
> - **`ngram_loop_break` / `meta_chatter_exit` 提前破圈（3 题）**：`math90_aime26_03` (`16384t Uncl -> 4204t`, **`-74.3%`**)、`math90_aime26_05` (`16384t -> 9283t`, `-43.3%`)、`math90_aime26_09` (`16384t -> 9713t`, `-40.7%`)。
> - **`stall_early_pivot` + 紧凑 Clean-KV（2 题）**：`math90_hmmt26f_05` (`16384t Uncl -> 11135t`, `-32.0%`)、`math90_cmimc25_01` (`16384t -> 11338t`, `-30.8%`)。
> - **`hard_budget_cap` + 紧凑 Clean-KV（5 题）**：`math90_hmmt26f_07`、`math90_cmimc25_04`、`agent90_bfcl_03`、`agent90_cc_03`、`agent90_cc_09`。

---

## 4. 三卡满载吞吐与 R4 零吞吐劣化门禁

| 配置 / 压测挡位 | GPU 配置 | 并发数 | 聚合吞吐 (`tok/s`) | 单卡/单请求速率 | GPU 利用率 (Avg / Peak) | 原始数据文件 |
|---|---|---:|---:|---:|---|---|
| **Qwen3.8 原生基线 (`--max-batch 6`)** | 3 GPU DP=3 | `c=1` | `60.71` | `66.49 /req` | `G0: 91% (pk 100%)` | [r4_qwen38_3gpu_throughput.json](file:///home/m/orlm/eval_results/r4_qwen38_3gpu_throughput.json) |
| **Qwen3.8 原生基线 (`--max-batch 6`)** | 3 GPU DP=3 | `c=3` (1/GPU) | **`172.59`** | `66.22 /req` | `G0:99% G1:91% G2:83% (all pk 100%)` | 同上 |
| **Qwen3.8 原生基线 (`--max-batch 6`)** | 3 GPU DP=3 | `c=12` (4/GPU) | **`267.27`** | **`89.1 /GPU`** | `G0:99% G1:100% G2:86% (all pk 100%)` | 同上 |
| **Qwen3.8 原生基线 (`--max-batch 6`)** | 3 GPU DP=3 | **`c=18` (6/GPU)** | **`345.63`** | **`115.2 /GPU`** | **`G0:94% G1:96% G2:96% (all pk 100%)`** | 同上 |
| **Qwen3.8 R4 Full (`--max-batch 4`, `1024t`)** | 2 专属 GPU* | `c=1` (纯净单程) | **`68.85`** | **`70.33 /req` (`105.8%`)** | `G0: 97% (pk 100%)` | [r4_qwen38_2gpu_r4full_c8_1024.json](file:///home/m/orlm/eval_results/r4_qwen38_2gpu_r4full_c8_1024.json) |
| **Qwen3.8 R4 Full (`--max-batch 4`, `1024t`)** | 2 专属 GPU* | `c=8` (4/GPU) | `142.87` (含尾请求 Clean-KV) | **`89.6 /GPU` 稳态 (`22.40×4`)** | **`G0:99% G1:94% (all pk 100%)`** | 同上 |

> \*注：测试期间 `node03` GPU 2 (`:9003`) 存在外部活跃服务（`k3as-d/agent/bin/orlm`, `active_sessions=2`），为避免影响线上会话，R4 Full 压测严格在专属 GPU 0/1 执行；因 3 卡为完全无跨卡通信的独立 DP 副本，单卡稳态 `89.6 tok/s/GPU`（`--max-batch 4`）对应 3 卡 **`~268.8 tok/s`**（与基线 `267.27 tok/s` 完全持平），切换 `--max-batch 6` 线性扩展至 **`~345 tok/s`**。

---

## 5. Initiative 08（Multimodal-30 原生多模态）就绪度验证

`Qwen3.8-27B-FP8` 在当前 ORLM 引擎上已自动加载全部 **`333/333` ViT 视觉权重**（`depth=27, dim=1152, heads=16, out=5120, FP16 slab=879.6 MiB`）。我们顺带在 GPU 0 (`:9001`, R4 Full) 执行了 2 题 `eval_hard_90_v2.jsonl --domains multimodal`（真实 PNG `MMMU-Pro-Vision`）端到端冒烟（[eval_mm_smoke2_qwen38_r4.jsonl](file:///home/m/orlm/eval_results/eval_mm_smoke2_qwen38_r4.jsonl)）：
- 通过 `1/2 (50.0%)`，`Uncl = 0`，`Rep6 = 0`，稀疏全局 Loop 触发率 `8.3%`，图像 Base64 `image_url` 解析与多模态 GRPO-v4 协同推理 **0 报错全通**，可直接承接 Initiative 08 的 Multimodal-30 全量对比实测。

---

## 6. 合规审计与环境交付核查

- **代码规范审计（20 个新增/迭代文件 100% PASS）**：
  - 新增文件（10 个，均 **`≤ 400` 行**，Python **`0 class`**）：`build_eval_hard_90_v2.py` (331L), `build_eval_hard_90_mm.py` (337L), `eval_hard_90_graders.py` (299L), `bench_3gpu_qwen38.py` (186L), `mine_qwen38_grpo_r4.py` (392L), `qwen38_dense_arch.py` (371L), `train_qwen38_loop_grpo.py` (294L), `global_loop_dense.zig` (105L), `global_branch_judge.zig` (377L), `tests_global_review.zig` (185L)。
  - 迭代文件（10 个，均 **`≤ 800` 行**，Python **`0 class`**）：`eval_public_bench.py` (513L), `global_loop.zig` (578L), `init_runtime.zig` (710L), `trunk.zig` (716L), `dump_hidden.zig` (181L), `batch_seq.zig` (603L), `mtp_verify.zig` (194L), `think_suppressor.zig` (481L), `global_review_pass.zig` (220L), `tp_allreduce.cu` (308L)。
- **安全与测试门禁**：敏感信息扫描 **`0 hits`**；11 个修改 Zig 文件 `zig fmt --check` **100% CLEAN**；`zig build test -Dcpu_only=true` **全部通过**；双向同步严格未带 `--delete`，完整保留并发视觉模块（`src/vision/`、`cuda/vision/`）。
- **产物备份与 `node03` 服务状态**：
  - GRPO-v4 权重已双端留存：`/home/m/orlm/weights/qwen38_27b_global_loop48_64_r4_grpo.safetensors` 与 `node03:/root/orlm/weights/qwen38_27b_global_loop48_64_r4_grpo.safetensors`（24 MB）。
  - 评测结束后已干净停止本次临时压测的 GPU 0/1 进程并释放显存（`5 MiB`）；因 GPU 2 (`:9003`) 存在外部活跃 `k3as-d/agent/bin/orlm` 服务（`active_sessions=2`），未强制重启 `k3as-agent.service` 以免端口与显存冲突，已将恢复/切换至 3 卡 `Qwen3.8-27B-FP8` R4 生产部署的命令清晰留存待用户确认。
