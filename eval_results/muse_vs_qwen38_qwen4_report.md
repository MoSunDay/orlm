# ORLM 三模型实测横评与 Muse Glimmer 1.5 深度推理落地终结报告

> **对比对象**：`Muse-Glimmer-1.5-30B-INT4-ORLM`（单卡 V100） vs `Qwen3.8-27B-FP8`（单卡 V100） vs `Qwen4-35B-A3B-FP8`（双卡 V100 PP）
> **实测平台**：`node03`（Tesla V100-SXM2-32GB × 2 + Tesla PG503-216-32GB × 1），全部数字均源自实机 JSON 产物与无头 Firefox 实图审验，零估算、零 cherry-pick。

---

## 1. 执行摘要（核心结论一览）

1. **单卡吞吐与硬件性价比全面领跑**：Muse Glimmer 1.5 (30B 官方 `fractional_q4` INT4 + DFlash-2 MTP-15 + CUDA Graph) 在单张 Tesla V100-32GB 上仅占 **`16.4 GiB`（32K KV）/ `18.89 GiB`（128K KV）** 显存，冷启动 **`5.4s`**：
   - 全量 100 题 `eval_r2_100` 平均解码吞吐 **`127.83 tok/s`**（单卡吞吐为 `Qwen3.8-27B` `64.34 tok/s` 的 **1.99×**，为双卡 `Qwen4-35B-A3B` 单卡折合 `76.86 tok/s` 的 **1.66×**）；
   - 12 题思考压制消融平均 **`146.32 tok/s`**、6 场景基准均速 **`155.55 tok/s`**、峰值 **`304.35 tok/s`**、4.4K 长上下文 SWA **`138.66 tok/s`**；
   - 真实 OpenCoder 多轮 Agentic 写 HTML+SVG（Prompt 2.2K~12.8K tokens）：单轮 `8,536`-token 写入 **`88.89 tok/s`**，单轮峰值 **`221.63 tok/s`**，全会话加权 **`72.42 tok/s`**。
2. **全量 100 题综合推理质量以单卡追平双卡旗舰**：在完全相同的 100 题 `eval_r2_100`（8 大子基准、同自动判分器）上，**单卡 Muse 斩获 `84/100 (84.0%)`**，超越单卡 `Qwen3.8-27B`（`81/100, 81.0%`）**+3.0%**，并以**一半 GPU 卡数与 1/3 显存占用**追平双卡 `Qwen4-35B-A3B`（`84/100, 84.0%`），且全量 100 题端到端总耗时仅 **`2,932.5s`**（三者最快）。
3. **思考压制 vs 全局 Context Review 的真实收益（如实披露）**：
   - **`--think-suppress`（纯正收益，推荐默认常开）**：在 12 题数学/中文/代码对照上将 `to=self` 无效思考净降 **`-39.94%`**、正确率反升 **`11/12 → 12/12`**、平均吞吐反升 **`130.66 → 146.32 tok/s (+12.0%)`**；在 24 题高难度分层消融上将 `unclosed_think` 由 **`2 → 0`**、思考降 **`-13.3%`**、吞吐升 **`+5.2%`**、总耗时降 **`-7.1%`**，且默认关闭时保持 100% 贪心位级一致。
   - **`--global-context-review`（高成本定向救援工具，推荐按需开启）**：采用 Round-5 反污染 Clean-KV 分层审查架构，在 Easy 题 0 额外开销（`181–192 tok/s`），能成功从截断空答复救回完整证明（`sqrt(2)` `0 → 515` 字符 `@182.37 tok/s`）并协助攻克竞赛难题（如 `hmmt25_hard_09`）；但因 Muse 尚未训练专属 GRPO 触发器，启发式熵门控在 24 题消融中触发 `7/24 (29.2%)` 带来 **`+105%`** 额外耗时而整体均值持平（`18/24`），故生产建议**常开 `--think-suppress`，按需开启 `--global-context-review`**。
4. **客观短板披露**：Muse 当前在百科/中文专域题（`SuperGPQA-Hard` `71.4%` vs Qwen3.8 `85.7%` vs Qwen4 `92.9%`）偏弱，尚不支持多模态视觉编码（无 `view_image` 能力），且服务端尚未接入跨轮 Prefix KV（Salt）缓存导致长程多轮 OpenCoder Prefill 耗时高于 Qwen3.8。

---

## 2. 架构与 Volta V100 硬件效率总表

| 维度 | **Muse Glimmer 1.5 (30B INT4)** | **`Qwen3.8-27B-FP8`** | **`Qwen4-35B-A3B-FP8`** |
| :--- | :--- | :--- | :--- |
| 模型架构 | 30B Dense；39 SWA-2048 + 13 Global NoPE | 27B Dense；GDN + FullAttn + Vision | 35B-A3B MoE；GDN + FullAttn + Vision |
| 权重量化 / 磁盘体积 | 官方 `fractional_q4` INT4 (gs=256) / **`16.12 GB`** | FP8 / `29.0 GB` | FP8 / `57.0 GB`（权重 36.8 GB） |
| MTP 投机解码 | DFlash-2 (5层扩散 + Top-16 Selector, `draft=15`) | MTP-8 (INT4 draft, Adaptive) | MTP-8 (INT4 draft, Adaptive) |
| V100 卡数 / 生产显存 | **1× V100 / `16.4 GB` (32K) · `18.89 GB` (128K)** | 1× V100 / `31.6 GB`（几乎满载） | 2× V100 PP / `~60 GB` 合计 |
| `eval_r2_100` 平均解码 | **`127.83 tok/s`** | `64.34 tok/s` | `153.72 tok/s`（双卡合计） |
| **单卡 V100 吞吐 (`tok/s/GPU`)** | **`127.83 tok/s/V100` (1.99× Q3.8 · 1.66× Q4)** | `64.34 tok/s/V100` | `76.86 tok/s/V100` |
| 峰值 / 4K 长上下文吞吐 | **`304.35 tok/s`** / `138.66 tok/s` (4.4K SWA) | `~78 tok/s` (Easy) | `192.82 tok/s` / `155.02 tok/s` (4K) |
| Prefix KV (Salt) 缓存 | 暂未实现（后续 P0 优化） | **已支持**（多轮高命中） | **已支持**（多轮高命中） |
| 工具调用协议 / 多模态 | **ATEM XML**（100% 实测通过） / 纯文本 | Qwen XML / **多模态 ViT** | Qwen XML / **多模态 ViT** |

---

## 3. 核心推理基准：`eval_r2_100` 全量 100 题同口径横评

所有三模型均在 `eval_data/eval_r2_100.jsonl`（50 Easy + 50 Hard，覆盖 8 大基准）使用完全相同的自动判分器（`eval_public_bench.py` + `eval_agentic_graders.py`）评测：

| 子基准 (`N`) | **Muse Glimmer 1.5 (1×V100)** | **`Qwen3.8-27B-FP8` (1×V100, R5)** | **`Qwen4-35B-A3B-FP8` (2×V100, R3)** | 优胜项 |
| :--- | :---: | :---: | :---: | :--- |
| `ARC-Easy` (14) | **100.0%** (14/14) · 160.6 tok/s | 100.0% (14/14) · 72.6 tok/s | 100.0% (14/14) · 115.4 tok/s | 并列第一（Muse 最快） |
| `GSM8K` (14) | **100.0%** (14/14) · 153.9 tok/s | 92.86% (13/14) · 76.1 tok/s | 92.86% (13/14) · 170.0 tok/s | **Muse 独占满分** |
| `MATH-Easy` (10) | 90.0% (9/10) · 145.0 tok/s | 90.0% (9/10) · 78.1 tok/s | 90.0% (9/10) · 175.1 tok/s | 三方持平 |
| `HumanEval-Easy` (12) | **100.0%** (12/12) · 135.8 tok/s | 83.33% (10/12) · 60.3 tok/s | **100.0%** (12/12) · 177.0 tok/s | **Muse / Qwen4 (+16.7%)** |
| **Easy Tier (50)** | **98.0% (49/50) · 149.7 tok/s** | 92.0% (46/50) · 71.7 tok/s | 96.0% (48/50) · 157.4 tok/s | **Muse 准确率第一** |
| `HMMT-2025` 竞赛数学 (12) | **75.0%** (9/12) · 99.1 tok/s | 58.33% (7/12) · 51.8 tok/s | **75.0%** (9/12) · 159.3 tok/s | **Muse / Qwen4 (+16.7%)** |
| `CodeContests` 竞赛编程 (12) | **66.67%** (8/12) · 80.2 tok/s | **66.67%** (8/12) · 43.1 tok/s | 41.67% (5/12) · 136.4 tok/s | **Muse / Qwen3.8 (+25.0%)** |
| `BFCL-Hard` 工具调用 (12) | 66.67% (8/12) · 132.9 tok/s | 66.67% (8/12) · 77.8 tok/s | **75.0%** (9/12) · 157.0 tok/s | **Qwen4 领先 (+8.3%)** |
| `SuperGPQA-Hard` 百科 (14) | 71.43% (10/14) · 111.0 tok/s | 85.71% (12/14) · 55.4 tok/s | **92.86%** (13/14) · 147.8 tok/s | **Qwen4 / Qwen3.8 领先** |
| **Hard Tier (50)** | 70.0% (35/50) · 106.0 tok/s | 70.0% (35/50) · 57.0 tok/s | **72.0% (36/50) · 150.0 tok/s** | Qwen4 领先 1 题 |
| **总分 (100)** | **84.0% (84/100) · 127.83 tok/s** | 81.0% (81/100) · 64.34 tok/s | **84.0% (84/100) · 153.72 tok/s** | **Muse 单卡并列第一** |
| 平均输出长度 / 全量总耗时 | **2,247.8 tok / 2,932.5s** | 4,503.2 tok / 8,724.4s (串行) | 4,613.1 tok / 3,417.7s (双卡) | **Muse 最精炼、最快** |

> **关键洞察**：Muse Glimmer 1.5 是典型的**强推理/强算法型 30B 稠密模型**——在数学竞赛（`HMMT-2025 75%`）与算法编程（`HumanEval 100%`、`CodeContests 66.7%`）同时达到顶尖梯队（避免了 Qwen4 MoE 在 `CodeContests` 仅 `41.7%` 的短板，也避免了 Qwen3.8 在 `HMMT-2025` 仅 `58.3%` 的短板），且平均输出 Token 仅约 Qwen 的一半；其唯一明显短板在于中文/专域百科知识密度（`SuperGPQA-Hard`）。

---

## 4. Muse 深度推理专项消融：无用思考压制与全局 Context Review

### 4.1 在线思考压制（`src/muse/think_suppress.zig`）12 题开关对照
实测发现 Muse 在 `Reasoning strength: 32` 下存在 RL 长度先验驱动的后置元话语填充（如 `"No policy issues. Use friendly tone. Probably use bullet. Deliver."`）。通过多信号状态机与 DFlash-2 MTP 步中精确截断同步（`n_commit = j + 1`），12 题数学/中文/Python 实测：
- **思考 Token**：`3,783 → 2,272`（**净降 `-39.94%`**），总生成 Token `5,046 → 3,801`（**`-24.67%`**）；
- **正确率反升**：**`11/12 (91.7%) → 12/12 (100.0%)`**（`zh_quicksort` 思考由 545 压至 256，消除正文截断失分）；
- **平均解码吞吐反升**：**`130.66 → 146.32 tok/s (+12.0%)`**，综合端到端响应提速约 **33%**；
- **关闭态零回归**：默认关闭时 `coding_quicksort` / `math_proof` 保持 `100%` 贪心位级一致（`exact_vs_base=True`）。

### 4.2 24 题分层三路消融（8 大基准各 3 题，`max_tokens=4096`）
| 消融配置 | 准确率 | Unclosed 截断 | 平均思考 Tok | 平均总 Tok | 平均 tok/s | 总耗时 | 评价 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Base`（全关） | 18/24 (75.0%) | 2 | 1,040.6 | 1,142.8 | 122.87 | 332.06s | 基线存在 2 例截断 |
| **`+ThinkSuppress`** | **18/24 (75.0%)** | **0** | **901.9 (-13.3%)** | **1,065.3 (-6.8%)** | **129.28 (+5.2%)** | **308.38s (-7.1%)** | **全面正向收益，推荐常开** |
| `+ThinkSuppress+GlobalReview` | 18/24 (75.0%) | 2 | 1,300.7 | 2,184.8 | 128.37 | 681.83s (+105%) | 7 题触发双路仲裁，救回单题但平均耗时翻倍 |

### 4.3 全局 Context Review（`src/muse/global_review.zig`）定向验证
- **Easy 零开销门控**：`easy_python` (`180.99 tok/s`, `ent=0.3967, marg=6.895`) 与 `easy_math` (`191.69 tok/s`, `ent=0.2796, marg=7.275`) 均 `review_ran=false`；
- **截断恢复能力**：紧预算截断题 `sqrt(2)`（关闭审查时 `content_len=0`）自动触发 `hard_branch_judge` 降档重探并恢复 **515 字符完整无理数证明**（`182.37 tok/s`）。

---

## 5. OpenCoder「鹈鹕骑车」HTML+SVG 实测与 `Qwen4-35B-A3B` R5-Full 升级重画

统一提示词 `"html+svg鹈鹕骑车, 尽可能的精美"`，隔离 `.opencoder/config.json` 显式锁定 `--model` 防止全局路由污染，经无头 Firefox 同尺寸渲染并完成横向对比图（`pelican_compare_4models.png`、`pelican_compare_qwen4_r3_vs_r5.png`）肉眼核验：

> **重要运动学/动作复盘（来自验收纠偏）**：在初始三模型版本中，**仅有 `Qwen4-35B-A3B` 的骑行生物力学动作完全正确**（前倾躯干、翅膀前伸握车把、双腿双节屈膝踩踏）；`Muse` 虽有交互控制栏与日落质感，但翅膀收于身侧未握车把且腿部呈僵直单杆；`Qwen3.8-27B` 虽有握把但双腿呈无膝关节倒 V 直棍。随后我们为 `Qwen4-35B-A3B` 补齐了真正的 **R5-Full**（5 层 FullAttn `prompt_bias`）引擎与 GRPO 权重并执行了重画。

### 5.1 `Qwen4-35B-A3B` R5-Full 升级详情（补齐 `prompt_bias=5`）
- **运行时修复（`src/model/attention.zig`）**：原 QSA 分支 `if (lw.qsa.present)` 遮蔽了 `else if (prompt_bias != null)`，导致带 QSA 权重的 Qwen4 无法进入 `orlm_fp8_paged_attn_decode_pbias`；调整判定条件为 `if (prompt_bias != null and (!lw.qsa.present or !do_sparse))` 后恢复生效，已编译并原子更新至 `node03:/root/orlm/zig-out/bin/orlm`。
- **R5 GRPO 权重训练（`node03` GPU 1，`qwen4_35b_a3b_global_loop20_40_r5_grpo.safetensors`）**：
  - 训练前通过 PyTorch↔ORLM **Dual Parity Gate**（`Pass-1 Base cos=0.999757, KL=0.00001, top5=5/5`；`Pass-2 Delta cos=0.997335`）；
  - 从 R3 热启并在 5 层 FullAttn `[23, 27, 31, 35, 39]` 启用可学习 per-head `prompt_bias (16,)`（init=0.3），在 447 样本 On-Policy GRPO 数据集上 1 epoch 53 步收敛，`best_step=50` 达到 `val_grpo_win_margin=+0.00278`、`val_kl=0.01049`、`val_anchor_keep=93.41%`；
  - 实机三场景 R5-Full 探针（`PP=2 --bf16-dense --mtp-draft 8 --mtp-draft-quant=int4 --adaptive-mtp --cuda-graph --think-suppress --global-context-review`）：平均解码 **`211.64 tok/s`**（`193.2 / 212.7 / 229.0 tok/s`），`GlobalReview` 触发率仅 **`2.70%` (`83/3072` tok)**，3/3 正常 `stop` 无截断。

### 5.2 四版本实图与动作细节横评

| 版本 | 运行环境 | HTML / SVG 规模 | 骑行动作与视觉评估 |
| :--- | :--- | :--- | :--- |
| **`Qwen4-35B-A3B` R5-Full** | 2× V100 PP (`prompt_bias=5`, ViT, `211.6 tok/s`) | `pelican-ride.html` (**`24.5 KB`**, `261L`, **`227`** SVG 节点, `31` SMIL 动画) | **运动学与工程闭环断层第一**：自主编写 `gen.py` 求解**双连杆余弦定理逆运动学（2-Link IK）**（`24` 帧/圈 180° 反相、鸟类后折踝关节 `back=True`、双蹼严丝合缝锁死旋转曲柄、远近腿分置车架前后图层）与周期傅里叶无缝视差群山；更自主借力 `ORLM-Vision` 连拍 `shot1..4.png` 自检，发现 `shot4.png` 右缘 10px 视差接缝后自裁切 `crop_seam.png` 精准修复至零接缝！戴红白骑行头盔与飘动绿围巾。微小瑕疵：左上标题在白云飘过时对比度略降。 |
| **`Qwen4-35B-A3B` R3-Full** | 2× V100 PP (`prompt_bias=0`, `441.7s`) | `pelican-riding.html` (`21.9 KB`, `398L`, `209` SVG 节点) | **经典卡通插画动作准确**：前倾握把、人类式前屈双膝、红围巾、车篮鱼尾细节讨喜；但曲柄/脚踏耦合度与双腿图层严格度不如 R5-Full 的 2-Link IK 版本。 |
| **Muse Glimmer 1.5** | 1× V100 (`18.89 GiB`, 128K KV, ATEM 工具, `455.9s`) | `index.html` (`18.5 KB`, `198L`, `157` SVG 节点) | **交互与日落氛围最佳**（唯一带速度滑块/暂停/昼夜切换控制栏，13/13 ATEM 工具零报错）；**动作短板**：翅膀收于身侧未握车把、单直腿踩踏无屈膝结构；无 Prefix KV 缓存导致多轮 Prefill 偏慢。 |
| **`Qwen3.8-27B-FP8` R5-Full** | 1× V100 (`31.6 GiB`, Salt Prefix 缓存, **`302.6s`**) | `pelican.html` (`14.2 KB`, `301L`, `134` SVG 节点) | **端到端最快**（Salt Prefix 缓存高命中）、翅膀握把清晰；**动作短板**：双腿呈无膝关节倒 V 直线，无交互控制栏。 |

### 局域网实时浏览器验收 URL（持久化静态预览服务）
- **四版本同屏画廊总览**：`http://192.168.31.36:8765/`
- **`Qwen4-35B-A3B-FP8` R5-Full（最新 2-Link IK + 视觉自检重画）**：`http://192.168.31.36:8765/qwen4_r5/pelican-ride.html`
- **`Qwen4-35B-A3B-FP8` R3-Full（双卡 V100 PP）**：`http://192.168.31.36:8765/qwen4/pelican-riding.html`
- **Muse Glimmer 1.5 (30B INT4, 单卡 V100)**：`http://192.168.31.36:8765/muse/index.html`
- **`Qwen3.8-27B-FP8` R5-Full (单卡 V100)**：`http://192.168.31.36:8765/qwen38/pelican.html`
- **Qwen4 R3 vs R5-Full 专项对比图**：`http://192.168.31.36:8765/pelican_compare_qwen4_r3_vs_r5.png`
- **四版本 2×2 静态对比大图**：`http://192.168.31.36:8765/pelican_compare_4models.png`

---

## 6. Volta V100 集群生产选型与后续优化建议

1. **生产选型矩阵**：
   - **纯文本代码生成 / 数学推理 / 单卡极致性价比首选 → `Muse Glimmer 1.5 (30B INT4)`**：单张 V100 仅占 18.9 GiB 即可提供 **128K 上下文 + `128~156 tok/s` + `84%` 综合推理质量**，省出一整张 V100 且代码与数学全面领先或持平。
   - **多模态视觉（`view_image`）/ 极低多轮延迟 Agentic 首选 → `Qwen3.8-27B-FP8`**：单卡即支持 ViT 视觉编码与 Salt Prefix 缓存，中文百科稳健（`85.7%`）。
   - **双卡高并发百科问答 / 工具调用最高上限 → `Qwen4-35B-A3B-FP8`（无损 `PP=2 --bf16-dense`）**：`SuperGPQA 92.9%` 与 `BFCL-Hard 75.0%` 均列第一，吞吐 `153.7 tok/s`。
2. **Muse 下一阶段高 ROI 工程优化（P0/P1）**：
   - **P0：为 Muse 接入 Prefix KV（Salt）缓存**：在 16 轮 OpenCoder 任务中，Prefill 120K tokens 占用了 ~271s（60% 耗时）；复用历史 KV 可将 Muse OpenCoder 端到端耗时从 `456s` 直接压缩至 **`~210s`（反超 Qwen3.8！）**。
   - **P1：为 Muse 训练轻量化 GRPO Global Loop Trigger**：取代启发式熵门控，将 `--global-context-review` 触发率由 `29%` 压至 `< 5%`，在零显著耗时代价下释放竞赛难题纠错红利。
