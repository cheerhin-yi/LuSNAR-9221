# 论文线实验记录

整理日期：2026-12-02（Asia/Shanghai）。

这里只保留分数、协议、配置、脚本、失败案例和训练日志。数据集、标签图、权重（`*.pth`）和逐帧预测 memmap（`protocol_study/preds/*.dat`，约 18 GB）仍在本机，没有放进这个目录，也不进 git。

官方划分：训练 Moon_1/2/4/6/8/9（8551），测试 Moon_3/5/7（4455）。测试集已经看过（尺度、TTA、SIR），不能写成未见测试集。dev_moon6 是开发划分，不是官方六场景训练。Fold-2（留出 Moon_8）仍被 `dev_holdout/scripts/matrix_supervisor_v6.sh` 拦住。

## 主要分数（pooled mIoU）

| 记录 | 分数 | 位置 |
| --- | --- | --- |
| 标准参考实现，MMSeg，seed 42，原生 slide | 0.897279 | `stock/results/` |
| 去掉光度扰动 R1，seed 42 / 43 / 44 | 0.914564 / 0.917441 / 0.913710 | `protocol_study/results/r1_*`、`r4_*` |
| R2：R1 再去掉 drop_path 和 dropout | 0.902725 | `protocol_study/results/r2_*` |
| 便携 S_BASE 三种子 | 0.934504 / 0.934023 / 0.936472，均值约 0.9350 | `core_clean/results/summary_three_seed_20261128.json` |
| 同协议 ROW / BLV / ROW+BLV 三种子均值 | 0.9241 / 0.9311 / 0.9222 | `core_clean/results/` |
| 旧完整流程（wrapper+ROW+BLV，batch 更大） | pooled 0.9348，场景均值约 0.9383 | `paper_split/paper_split_eval/summary.json` |
| 便携 poly LR / head lr×10 / 便携光度扰动 | 0.926989 / 0.934083 / 0.921531 | `gap_train/results/` |
| R3 通道：BGR 评测 / 改用 RGB slide | 0.923061 / 0.932095 | `protocol_study/results/official_F_rgb_norm_*`、`F_rgb_norm__*` |
| B5、全局 batch 16，三种子均值 | 约 0.9297 | `strong_b5/results/` |

R1 相对 0.8973 的增益小于 0.02，所以按预注册跑了 R2。保留的标准侧配方是 R1。R1 三种子均值约 0.915，仍比便携 S_BASE 低约两个点。预注册要求停在这里，不再加因子。高出 0.8973 的部分来自整套便携训练设定，不是 ROW/BLV。

## 目录

- `core_clean/`：干净 S_BASE 与模块三种子。`backup_20261126/` 是当时的训练脚本副本。
- `stock/`：标准参考实现的配置、实际生效的 `effective_config/config.py`、评测脚本和 0.8973 结果。
- `protocol_study/`：预注册、P0 笔记、R1–R4 与 R3 结果、生效配置。`pred_meta/` 只是逐帧预测的校验元数据，预测体没有复制。
- `gap_infer/`：推理交叉评测、block bootstrap、失败案例图。
- `gap_train/`：便携侧单因子训练。
- `strong_b5/`：更大骨干、较小 batch 的对照。
- `dev_holdout/`：Moon_6 开发实验。正的 ROW 只出现在这一条旧设定上。
- `paper_split/`：2026-11-20 官方划分上的旧完整流程、SIR 微调和启动脚本。
- `audit/`：2026-11-25 审计文字。R4 seed 44（0.913710）写在 `protocol_study/results/r4_stock_nophoto_s44/`，审计原文停在 seed 43 之前。
- `lists/`：官方划分和开发划分的图像路径，不是图像本身。
- `run_logs/`：对应训练和评测日志。

比赛交付权重和 `交大月影/` 没有改，也没有放进这个目录。
