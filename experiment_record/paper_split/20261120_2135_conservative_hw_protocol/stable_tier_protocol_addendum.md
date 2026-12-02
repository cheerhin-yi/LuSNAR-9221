# 稳妥档协议补记（本机审计，2026-11-20）

时区：Asia/Shanghai。本文件是对已有 `official_split_compare/results/paper_protocol.md` 的**补记**，不改写、不覆盖旧协议或 SIR 报告。本次只做只读审计与落盘，**不开训、不做新的 3/5/7 评测、不改训练源码、不 git checkout/push、不触比赛权重/提交包/交大月影**。

硬件门控见同目录 `hw_check_conservative.md`：**NO-GO**。在线下检查/修复确认之前，不得启动任何训练。

## 1. 已有数字与必须披露的历史（不得混用口径）

已有评测产物（此前已计算，本次未重新推理）：

- 主模型：`work_dirs/train_ROW_BLV_20k_paper_split`，配方 `M_ROW_BLV` = SegFormer-B2 + V_B1C + ROW + BLV。官方测试场景 Moon_3/5/7 上：
  - **官方合并（pooled）mIoU = 93.48%**（0.9348120444883496）
  - 各类 IoU：月壤 99.32%，岩石 88.42%，撞击坑 84.39%，山体 95.47%，天空 99.81%
  - **场景平均（scene-mean）mIoU = 93.83%**（0.938323118117019）
  - 来源：`official_split_compare/results/official_pooled_from_cm.json` 与 `.md`
- 文献 Table V SegFormer：mIoU 89.96%，岩石 81.69%，撞击坑 80.37%，山体 89.16%（月壤/天空原文 >99）。**这不是同管线复现对照**。不得把 93.48−89.96 写成方法涨点。
- 旧协议曾把场景平均当作主指标；稳妥档主指标是官方合并 pooled，与 89.96 并列报告，同时保留场景平均以免混用。不改写旧文，只在此更正口径。

测试集已经暴露，必须在文中披露，不得写成“干净、只测一次”：

- 上述 20k 主模型已在 Moon_3/5/7 上完整评测。
- 四个 SIR 微调（SIL 0.1/0.2 × seed 101/102）也已在同一测试集上评完，且全部为负结果（撞击坑 IoU 下降；最好的仍低于 20k 基线）。记录见 `results/paper_sir_report.md` 与 README。SIR **不再重跑**，其测试数字**不得**用来挑选下一方法。

## 2. 方法名称（按真实实现，不锁定创新）

定义来自 `tools/portable/_lusnar_common.py` 的 `recipe_flags` / `RowHeightAttn` / `blv_perturb_logits`，以及已完成 20k 日志中的 flags：

- **ROW** = RowHeightAttn（HANet 风格的行高注意力，加在 decoder logits 上）。不是其他模块。
- **BLV** = Balanced Logit Variation（训练期 logits 扰动，已完成 run 为 sigma=0.5）。**不是边界损失**。边界损失在代码里是单独的 `M_ABL`（ABL-lite），本次对照不涉及。
- **V_B1C** = 在 B1 之上再加 crater RCS/ACW boost。而 B1 = A1 + ACW，A1 = RCS + mosaic + copy-paste（cc_paste）。因此 V_B1C 实际开启：RCS、mosaic、cc_paste、ACW、crater_boost。已完成 `M_ROW_BLV` 日志确认这些 flags 为 True，row_attn/blv 为 True。
- **不能把 V_B1C 或 M_ROW_BLV 称为字面官方 SegFormer 复现。**

创新点不预先锁定。后续若增加难类修正或其他假设，只能用训练内部验证来选择，不能用已经暴露的 3/5/7 成绩来选。

## 3. 官方划分与内部 holdout 选择

官方 paper 划分：train Moon_1/2/4/6/8/9，test Moon_3/5/7。比赛划分与论文线隔离。`lists/val_scene5.txt` 不得再当验证集使用（文件当前几乎为空，仅一个换行；且 Scene5/Moon_5 就是官方测试场景）。现有 `lists/train_scenes.txt` 共 8551 对，无重复、无 3/5/7 泄漏，不覆盖该文件。

CPU 只读标签普查（lusnar 环境，未 import torch / 未用 GPU；只读 label PNG，1024×1024，mode P；全部列表内文件存在且图-标配对；无 255/其它 id；约 25s，数据在 NVMe 而非根盘 HDD）。完整 JSON：`raw/train_scene_class_presence.json`。类别 id：0 月壤，1 岩石，2 撞击坑，3 山体，4 天空。

| 场景 | 图像数 | 含岩石/撞击坑/山体的图像数 | 岩石像素 | 撞击坑像素 | 山体像素 | 可否作 val |
|---|---:|---|---:|---:|---:|---|
| Moon_1 | 1094 | 0 / 1094 / 1094 | **0** | 56,662,999 | 64,504,303 | **否（完全没有岩石）** |
| Moon_2 | 1597 | 728 / 1597 / 1575 | 17,330,406 | 30,692,028 | 52,041,900 | 可以（候选，更大 val） |
| Moon_4 | 1320 | 1089 / 1320 / 566 | 18,902,881 | 29,376,699 | 11,369,205 | 可以，但山体图像覆盖较少（566/1320） |
| Moon_6 | 1102 | 979 / 1102 / 1102 | 20,659,931 | 15,231,162 | 46,160,622 | **选用** |
| Moon_8 | 1351 | 1176 / 1351 / 1351 | 28,732,139 | 21,002,123 | 49,701,256 | 可以，但非预先倾向的 mid 候选 |
| Moon_9 | 2087 | 888 / 2087 / 1412 | 29,241,631 | **97,128,887** | 78,094,856 | **不留出**（硬撞击坑最多，保留在 dev train） |

**选用 Moon_6 作为唯一训练内部 holdout 场景。** 依据：属于预先列出的合理候选（Moon_6 / Moon_2）；是完整场景；岩石、撞击坑、山体均存在，且撞击坑/山体出现在全部 1102 张、岩石出现在 979/1102 张；不占用量最大的 Moon_9 撞击坑样本；规模中等偏小，dev train 仍保留 7449 张（Moon_1/2/4/8/9）。Moon_2 作为已记录的备选（val 更大、撞击坑像素更多，但岩石只在 728/1597 张中出现）；本次冻结为 Moon_6，不两边来回选。

建议列表（仅作为本目录审计产物，**尚未安装**到 `official_split_compare/lists/`）：

- `proposed_lists/dev_train_minus_moon6.txt`（7449）
- `proposed_lists/dev_val_moon6.txt`（1102）

## 4. 必须区分的两个训练阶段

1. **Development（现在要做、但硬件 NO-GO 故未启动）**：所有臂、所有种子使用同一划分——dev train = 1/2/4/8/9，val = 完整 Moon_6。归一化统计、ACW 频率、RCS 权重、mosaic/copy-paste 捐赠库都只能来自 dev train，不能用 Moon_6 或 3/5/7。用 Moon_6 的 **pooled** 各类 IoU / mIoU 做模型选择与早停。保存 last 与 val-best，但 **3/5/7 在对照集冻结前不再评**。
2. **Final full-train（配方与选择规则冻结之后）**：在全部六个官方训练场景 1/2/4/6/8/9 上，用预先写明的迭代预算和检查点规则重训最终对照臂。不能再用已从 holdout 上选过的最佳迭代去“再看一眼测试集”做选择。最终检查点规则必须预先规定（固定迭代或与 dev 无关的规则）。

已完成的 20k `M_ROW_BLV` 是在 **无内部 val、且随后已评测试** 的条件下得到的，不能当作干净的同管线基线，也不能用它来决定下一模块。

## 5. 对照设计（预算对照，3 seeds）

建议 development 矩阵，种子 42/43/44（先跑通 seed 42 的路径，再补种子；种子是 run-level 重复，不是把每张图当独立实验单位）：

| 臂 | 含义 | 真实代码配方 |
|---|---|---|
| A | 标准 SegFormer-B2 参考配方（无 V_B1C 包装） | `--recipe A0`（无 RCS/mosaic/cc_paste/ACW/ROW/BLV） |
| B | **同管线基线** | `--recipe V_B1C`（无 ROW、无 BLV） |
| C | 仅 ROW | `--recipe M_ROW` |
| D | 仅 BLV | `--recipe M_BLV` |
| E | ROW+BLV | `--recipe M_ROW_BLV` |

B/C/D/E 是在同一 V_B1C 管线上的 2×2 模块设计，用来估计 ROW、BLV 的单独与联合效应。A 相对 B 估计的是训练包装（RCS/mosaic/copy-paste/ACW/crater boost）而不是新结构。若以后要对包装内组件分别下结论，需要再拆对照，本次不锁。

B–E 的目标训练设定（来自已完成 paper-split 的真实日志，不是本次放行）：crop 512，20k iters，AdamW 恒定 lr 6e-5，bf16，batch 48/GPU × 2 卡 DDP，预训练 `pretrained/mit_b2_20220624-66e8bf70.pth`，world_size=2。已完成 run 的实际 **workers=12**（supervisor 默认 12；`train_paper_split.sh` 里默认 18，**高于**已完成 run，以后不得用 18）。根盘是 HDD、swap 仅 8 GiB，不增加 worker 去打满硬件；若有疑虑用 8。峰值显存记录约 36797 MiB/卡量级。禁止静默改单卡，禁止 PYTORCH_CUDA_ALLOC_CONF。

臂 A 在代码里已有 `A0`，但仍不能自动称为“官方论文复现”：还需对照官方/MMSeg 的 scheduler、增强、优化器分组等。在核对之前，只称“本仓库标准参考配方”。若 A 与 B 的优化器/日程并不相同，不得把 A-vs-E 的差异全部写成 ROW/BLV 的贡献。

主推理：单尺度，无 TTA/后处理（除非另开、且只在内部 val 上调）。Cost、TTA、更强骨干属于后续单独预算，不替代上述模块消融，也不能用测试集调。

## 6. 现有实现限制（只提出方案，本次不改代码）

审计文件：`official_split_compare/scripts/train_paper_split.sh`、`tools/portable/lusnar_row_blv_ddp.py`（argparse 约第 344 行）、`tools/portable/_lusnar_common.py`（`recipe_flags`、`TRAIN_SCENES`、`VAL_SCENE`、`build_split_lists`）。

未改代码之前，**不能安全地按稳妥档启动 holdout 训练**，即使硬件以后放行也不行。具体问题：

1. `lusnar_row_blv_ddp.py` 的 `--recipe` 仅允许 `A0, A1, B1, C1, M_ROW_BLV`。`recipe_flags()` 已定义 `V_B1C` / `M_ROW` / `M_BLV`，但 CLI 不能传。建议（不执行）：把 choices 扩展为至少 `A0, A1, B1, V_B1C, M_ROW, M_BLV, M_ROW_BLV`。默认仍是 B1，调用时必须显式传目标配方。
2. 默认 `TRAIN_SCENES = (1, 3, 6, 7, 8)`，默认 `VAL_SCENE = 5`。这是比赛默认，包含官方测试 3/5/7。论文线每次都必须显式传入训练场景；开启验证时绝不能落到默认 5。
3. 没有 `--val-scenes` / `--val-list`。只要不带 `--no-val`，就会用 `VAL_SCENE=5`。`build_split_lists()` **会直接覆盖** `list-dir` 下的 `train_scenes.txt` 和 `val_scene5.txt`。因此不得把未来 holdout 运行的 `--list-dir` 指到现有 `official_split_compare/lists/`，否则会毁掉已完成 8551 对清单。
4. 已有 `data/smoke/`（rarity + CC bank）是在全部官方 train（含 Moon_6）上建的。`maybe_prepare_smoke_assets()` 若发现文件已存在就会**原样复用**，从而把 holdout/潜在 val 样本泄漏进 RCS 与 copy-paste。`lists/full_crater_weights.json` 同样覆盖全部 8551 对。应用**新的 list-dir 与新的 smoke 目录**，只从 dev train（1/2/4/8/9）重建；不要覆盖现有 smoke 与 weights。
5. 新 `work_dirs` 必须用新名字（例如 `train_V_B1C_20k_paper_holdout_moon6_s42`），不得占用或覆盖 `train_ROW_BLV_20k_paper_split` 与 `paper_ft_sir*`。
6. 需要一段新的、只写隔离目录的包装脚本（本次不写进仓库也可先作为补丁方案）：显式 recipe、显式 `--train-scenes 1,2,4,8,9`、新的 val 场景参数、新 list-dir、新 smoke/work/log 路径、workers≤12、2 卡 DDP、禁止单卡回退。在这些改动落地并经只读复查之前，不要开训。

## 7. 评测与报告纪律

- Development 主指标：Moon_6 全场景合并混淆矩阵的各类 IoU 及其均值。Moon_6 五类都在，无缺类问题。同时可报图像级摘要，但不替代 pooled。
- 三个种子报告均值与样本标准差，以及相对同管线基线 B 的成对差值。测试场景只有三个，不能把相关帧当作独立场景来制造过窄置信区间。
- 冻结对照集、推理配置和最终检查点规则之后，如需再评 3/5/7，必须同时披露此前已经评过的历史。禁止用测试集做选择或调 TTA/阈值。
- 比赛提交线保持不动。

## 8. 本次已落盘 / 明确待办

已落盘（本目录）：硬件检查、本补记、类别普查 JSON、建议 dev 列表、raw 日志摘录。旧协议与 SIR 报告保留。盒子备份见 `/workspace/official_split_compare/`。

待办（均未做）：

1. 线下硬件检查与修复确认；在此之前保持 NO-GO，不开训。
2. 按第 6 节做最小代码/包装改动（仅在用户授权改代码之后），并用新目录装 dev 列表与 smoke，不覆盖历史 lists。
3. 硬件与代码都就绪后，先启动同管线基线 B（V_B1C，无 ROW/BLV，seed 42，Moon_6 holdout），确认双卡在跑且无新 Xid，再补 2×2 与多种子及最终全训练复训。
4. 在对照冻结前，不对任何新权重评测 Moon_3/5/7。
