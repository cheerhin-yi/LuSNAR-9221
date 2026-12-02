# 干净四臂核心实验

- 时间起点：2026-11-26 Asia/Shanghai
- 模型：便携 SegFormer-B2，预训练 `pretrained/mit_b2_20220624-66e8bf70.pth`
- 训练：Moon_1/2/4/6/8/9，8551 对，无验证，20k，最后一次迭代
- 评测：Moon_3/5/7 只在训练结束后评一次。单尺度滑窗 512/256，保存混淆矩阵。不用测试集选 checkpoint、种子或超参。
- 四臂：S_BASE、S_ROW、S_BLV、S_ROW_BLV。关闭 RCS、mosaic、copy-paste、ACW、crater boost 和 Dice。
- 种子：42、43、44。batch 24/GPU，workers 6/rank，AdamW lr 6e-5，bf16。
- 这不是 MMSeg stock 的 89.73%，也不是 V_B1C 的 M_* 配方。
- 旧配方的 Dice 和增强没有改。改动备份在 `backup_20261126/`。
