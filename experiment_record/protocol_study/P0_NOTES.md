# P0 记录

时间：2026-11-30 15:06 Asia/Shanghai。只记录，不剔除任何种子。

## 1. 便携光度权重

权重 `gap_train/work_dirs/train_S_BASE_20k_fphotometric_s42_b24/last.pth`，iter 20000，配方 S_BASE，factor photometric。评测 `official_F_photometric_s42_20261130_121345.json`。

合并 mIoU 0.9215311326645503。对照便携 S_BASE 种子 42 的 0.9345041290，低 0.01297。逐类：月壤 0.9931，岩石 0.8568（BASE 0.8871），撞击坑 0.8333（BASE 0.8395），山体 0.9262（BASE 0.9545），天空 0.9982。

这是便携光度函数加到便携 BASE 上，不是 stock 去掉 MMSeg PhotoMetricDistortion。

## 2. drop_path、dropout、头归一化

| 字段 | stock 实际配置 | 便携 S_BASE |
|---|---|---|
| drop_path_rate | 0.1，写在 stock 配置里 | 0.1，来自 MMSeg ADE20K MiT-B0 基配置，B2 配置没有改写 |
| decode dropout_ratio | 0.1 | 0.1，同一基配置 |
| 主干归一化 | MixVisionTransformer 默认 LayerNorm | 同一默认 LayerNorm |
| 解码头归一化 | 配置未传 norm_cfg，BaseDecodeHead 默认 None | 基配置是 SyncBN，便携构建时改成 BN |

drop_path 和 dropout 不是两档之间的差异。解码头归一化是差异，预注册不单开这一项训练。

## 3. ROW 种子 43 日志

文件 `core_clean/logs/train_S_ROW_20k_core_s43_b24.log`。退出码 0。2026-11-27 09:22:02 开始，12:34:02 训练结束，随后评测合并 mIoU 0.910595。

401 条损失记录。第 1 步 1.569，第 20000 步 0.006216。没有损失超过前一条 3 倍且高于 0.05 的尖峰，没有 NaN。日志里没有 Xid、Traceback、Killed、out of memory。仅有的 CUDA/NCCL 文字是启动时的 device_id 警告，与其他种子同类。本次启动的内核日志里没有新的 Xid。种子保留。
