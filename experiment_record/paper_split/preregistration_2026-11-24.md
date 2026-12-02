# 论文线预注册（冻结于 2026-11-24，看到 fold-2 / 多种子结果之前）

> 目的：在补实验开始前写定「评什么、怎么判、怎么披露」，避免结果出来后按结果挑配置。
> 本文件一旦冻结，只允许追加“执行记录”，不允许修改判定规则。任何规则变更必须新开文件并说明原因。
> 项目根：`/mnt/data/LuSNAR_Seg`；论文线根：`official_split_compare/`。

## 1. 冻结时间与状态

- 冻结时间：2026-11-24 11:30（Asia/Shanghai）。
- 此时已存在的结果（不得假装未见）：
  - 官方划分 ROW+BLV seed42 首次运行：pooled 93.48 / scene-mean 93.83（Moon_3/5/7）。
  - dev holdout Moon_6（fold 1）seed42：B 91.44 / C 92.08 / D 91.73 / E 91.62。
  - SIR 微调 4 组：全部低于基线（负结果）。
  - stock 20k 首轮训练存在标签调色板缺陷，已作废并重训（见 §7）。
- 尚未产生的结果：fold 1 的 seed 43/44；fold 2（Moon_8）的任何结果；官方归因阶梯的任何新配置。

## 2. 主要指标与口径

| 项目 | 规定 |
|---|---|
| 官方划分主指标 | **pooled mIoU**（Moon_3/5/7 混淆矩阵合并后逐类 IoU 再平均） |
| 官方划分次指标 | scene-mean mIoU（主办方场景口径），必须同时报告 |
| dev 指标 | holdout 场景 **pooled mIoU**（主），逐类 IoU 与混淆矩阵必须落盘 |
| 推理协议 | 单尺度滑窗，scale 1.0，crop 512，stride 256，逐像素 logit 平均后 argmax |
| 不使用的协议 | C0 等权 TTA、I1a 逐类尺度权重（只在需要时作参考披露，不参与选择） |
| 标签对齐 | 官方 RGB 调色板 → `COLOR_TO_ID`；MMSeg 侧必须先把 palette 索引转成官方 id |
| 报告精度 | 百分数保留 2 位小数；差值保留 2 位小数并注明符号 |

## 3. 第二 holdout fold（冻结选择）

- **holdout = Moon_8**（在看任何 fold-2 结果之前选定）。
- dev train = Moon_1/2/4/6/9，共 **7200 对**。
- holdout = Moon_8，共 **1351 张**（官方训练清单中的全部 Moon_8 图像）。
- 选择理由：Moon_6 只有 4 个物理坑；Moon_8 有 4 个坑（含一个浅坑），规模 1351，且不占用坑最多的 Moon_9。
- fold-1 定义保持不变：train Moon_1/2/4/8/9（7449），holdout Moon_6（1102）。
- 两个 fold 的划分互斥性检查：fold-1 与 fold-2 的 holdout 不同，训练集均不含 Moon_3/5/7。

## 4. dev 补种子计划（P0）

| 臂 | 配方 | fold 1 (Moon_6) | fold 2 (Moon_8) |
|---|---|---|---|
| B | V_B1C | seed 42 ✓ / 43 / 44 | seed 42 / 43 / 44 |
| C | M_ROW | seed 42 ✓ / 43 / 44 | seed 42 / 43 / 44 |
| D | M_BLV | seed 42 ✓（仅披露） | 不跑（BLV 去留由 C/E 决定） |
| E | M_ROW_BLV | seed 42 ✓；43/44 仅在 BLV 保留时跑 | 同左 |

- 训练配置：batch 24/卡 ×2，workers 12，20k iter，lr 6e-5，bf16，crop 512，无验证集。
- 所有 run 使用 `matrix_supervisor_cui.sh`（fold 1）或 `matrix_supervisor_v6.sh HOLDOUT=8`（fold 2）。
- 每个 run 完成后自动按 §2 评测对应 holdout；不得用 Moon_3/5/7 选模。

## 5. 决策规则（冻结）

记同一 fold、同一种子下的 pooled mIoU 为 B、C、E；跨种子集合为 {42,43,44}。

1. **ROW 进入方法（核心模块）** 当且仅当同时满足：
   - fold 1 与 fold 2 上，三种子均值 `mean(C) − mean(B) ≥ +0.5 pt`；
   - 两个 fold 上撞击坑 IoU 增益均 `≥ +1.5 pt`（三种子均值）；
   - 两 fold 合并的 `mean(C−B) > std(C−B)`（配对差值，样本为种子×fold）。
   若不满足：ROW 不作为核心主张，论文改写为“训练配方 + 系统分析”，ROW 作为探索性结果披露。
2. **BLV 保留** 当且仅当：三种子下 `mean(E−C) > 0` 且 `mean(E−C) > std(E−C)`（fold 1；fold 2 可选）。
   否则 BLV 移出方法，作为负结果/消融披露（不再出现在主表配置名中）。
3. **主表配置**：
   - ROW 通过 → 主方法 = B + ROW（若 BLV 也通过则 = B + ROW + BLV）；
   - ROW 未通过 → 主方法 = B（V_B1C），并明确写出“ROW 未获多种子支持”。
4. **首次运行数字（93.48/93.83）** 只作为“first run”披露，不得作为最终方法的主表数字。
5. **不做的事**：不因 fold-2 结果更换 fold；不因结果调整 lr/batch/iter；不在评测后改配方。
6. 多重比较说明：本预注册只检验 3 个预设对比（C−B、E−C、fold 一致性），
   不做其它事后子群比较；任何额外的探索性分析必须标注为 exploratory。

## 6. 官方划分归因阶梯（P0，冻结清单）

在同一配置（官方 6 场景训练、20k iter、b48/w6 或资源受限时 b24/w12 并注明）下，按下列清单各评一次：

| 配置 | 定义 | 回答的问题 | 状态 |
|---|---|---|---|
| stock | 原生 MMSeg SegFormer-B2，无包装/模块 | 文献口径同管线基线 | 重训中（标签修复后） |
| A0 | 自研 portable 管线，无 V_B1C/ROW/BLV | 管线差异 | 待跑 |
| B | V_B1C | 包装效应（A0→B） | 待跑（3 种子） |
| C | V_B1C + ROW | ROW 效应（B→C） | 待跑（3 种子） |
| E | V_B1C + ROW + BLV | 已有 seed42；BLV 保留才补 43/44 | 部分已有 |

- 评测清单一旦开始执行不得增删；评完不改方法。
- 归因阶梯的种子数：B/C 各 3 个；若算力不足，最少 2 个并明确标注“2 seeds”。
- 所有配置的权重路径、iter、评测 JSON 哈希写入执行记录。

## 7. 测试集暴露披露（必须写进论文附录）

截至冻结时，Moon_3/5/7 已被以下配置评测过：

1. 官方 ROW+BLV 20k seed42（首次运行，2026-11-20）；
2. SIR 微调 4 组（2026-11-21/22，全部为负结果）；
3. （待执行）stock、A0、B、C、E 的归因阶梯。

- 论文必须写明：测试集并非“只评一次”；上述所有配置的结果均已披露或以负结果形式披露。
- 不得声称“测试集从未参与任何选择”；应写明选择只发生在 dev holdout（Moon_6/Moon_8）。
- E 的选择早于消融这一时间线必须单独披露。

## 8. 运行完整性与数据安全

- 每个 run 记录：run name、arm、seed、fold、batch、workers、起止时间、最终 iter、exit code、
  是否中断/续训及续训起点。续训 run 在表中标 `†`。
- GPU1 历史 Xid 79：出现掉卡/重启时该 run 作废重跑，不用部分结果补齐。
- 最终 checkpoint、评测 JSON、混淆矩阵额外备份到非 NTFS 位置（`/mnt/data` dirty 标志未清）。
- 评测脚本与配置的哈希记录在执行记录中，保证可复现。

## 9. 执行记录（只追加）

| 时间 | 事件 | 结果/路径 |
|---|---|---|
| 2026-11-24 11:06 | stock 重训启动（标签修复后，b24/w6） | `stock_repro/logs/segformer_b2_stock_20k_20261124_110608.log` |
| 2026-11-24 11:30 | 本预注册冻结 | 本文件 |
| 2026-11-24 11:35 | fold-2 列表生成（7200 对，train Moon_1/2/4/6/9） | `dev_holdout/lists_fold2/` |
| 2026-11-24 11:35 | 通用 holdout 评测/监督脚本落地 | `dev_holdout/scripts/eval_holdout.py`, `matrix_supervisor_v6.sh` |
| 2026-11-24 11:45 | 修订 #1：为执行 BLV 多种子规则，fold-1 D/E 补 seed 43/44；阶梯与机制分析排队 | `preregistration_2026-11-24_amendment1.md` |
| 2026-11-24 11:50 | remainder 队列启动（等主流水线结束后自动接力） | `scripts/remainder_queue.sh`, `logs/remainder_queue_*.log` |
| 2026-11-24 11:52 | remainder 增加机制汇总与阶梯汇总（自动生成 md/json） | `scripts/merge_mechanism.py`, `scripts/summarize_ladder.py` |

## 10. 变更控制

- 冻结后唯一允许的编辑是 §9 执行记录（追加行）。
- 如需偏离（例如第二 fold 作废、指标改口径），必须新建 `preregistration_<date>_amendment.md`，
  写明原因、发生时间、当时已见结果，并在论文中披露。