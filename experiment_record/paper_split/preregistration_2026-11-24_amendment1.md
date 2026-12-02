# 预注册修订 #1（2026-11-24，未看到任何新结果之前）

> 母文件：`official_split_compare/results/preregistration_2026-11-24.md`（2026-11-24 11:30 冻结）。
> 本修订只补充“为执行既定判定规则所必需的 run”，**不修改任何判定阈值或主指标**。
> 撰写时已见结果仍只有：官方 first run、fold-1 seed42 四臂、SIR 负结果；未见 fold-1 43/44、fold-2 任何结果。

## 1. 修订原因

母文件 §5.2 要求「BLV 保留 = E−C 在**多种子**下 mean > 0 且 mean > std」，
但 §4 又写「E 的 43/44 仅在 BLV 保留时跑」。这两条互相依赖：
若只有 E seed42，则 E−C 只有单种子，无法执行 §5.2。为消除该循环依赖：

- **E（M_ROW_BLV）在 fold-1（Moon_6）无条件补 seed 43/44**；
- 这样 E−C 有 3 个配对种子，§5.2 可按原样执行。

同时为了让论文消融表 D 行具备 ± 种子方差（而非 n=1）：

- **D（M_BLV）在 fold-1 补 seed 43/44**；
- D 仍只作描述性消融，不参与任何方法判定。

## 2. 修订后的 dev run 清单

| fold | 臂 | seed 42 | seed 43 | seed 44 | 用途 |
|---|---|---|---|---|---|
| Moon_6 | B (V_B1C) | ✓ | 队列中 | 队列中 | ROW 判定 |
| Moon_6 | C (M_ROW) | ✓ | 队列中 | 队列中 | ROW 判定 / 主方法候选 |
| Moon_6 | D (M_BLV) | ✓ | **新增** | **新增** | 描述性消融 |
| Moon_6 | E (M_ROW_BLV) | ✓ | **新增** | **新增** | BLV 判定 |
| Moon_8 | B | 队列中 | 队列中 | 队列中 | ROW 判定 |
| Moon_8 | C | 队列中 | 队列中 | 队列中 | ROW 判定 |
| Moon_8 | D/E | 不跑 | 不跑 | 不跑 | 仅当 BLV 被保留时另行补（见 §4） |

- 新增 4 个 run，均为 b24/w12，20k，配置与既有四臂完全一致。
- 执行顺序：现有流水线（stock → fold-1 B/C 43/44 → fold-2 B/C 42/43/44）完成之后，
  先跑 fold-1 D 43/44、E 43/44，再进入官方阶梯。

## 3. 官方归因阶梯（不变）

母文件 §6 的清单与顺序不变：A0 s42 → B s42/43/44 → C s42/43/44（b48/w6）。
- B/C 的官方 3 种子同时充当最终方法的主结果（若 ROW 通过，主方法 = C）。
- E 的官方 s42 已有（first run `train_ROW_BLV_20k_paper_split`，b48）。
- 若 BLV 被规则保留：补 E 官方 seed 43/44，并按 §4 补 fold-2 E。

## 4. BLV 被保留时的追加（条件执行）

仅当 `summarize_seeds.py` 判定 `BLV_kept = True` 时：

- fold-2（Moon_8）补 E seeds 42/43/44；
- 官方划分补 E seeds 43/44。

若判定为 False（预期），不跑上述 run，BLV 作为负结果披露。

## 5. 机制分析（P1，插入阶梯之前）

在 dev run 全部结束后、官方阶梯开始前，用 fold-1 B/C seed42 与 fold-2 B/C seed42 四份权重，
对各自 holdout 场景运行 `analyze_rowbands.py`（行带 / 逐坑实例 / 竖直平移）。
该分析只解释既有结果，不参与任何选择；结果写入 `dev_holdout/results/mechanism/`。

## 6. 执行记录（只追加）

| 时间 | 事件 |
|---|---|
| 2026-11-24 11:45 | 本修订冻结；新增 fold-1 D/E seeds 43/44、机制分析与阶梯的排队脚本 |
