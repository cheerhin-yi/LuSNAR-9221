# Stock MMSeg 严格复现执行方案（2026-11-21 夜间只读探查）

> 状态：方案已定，**未执行安装/训练**。按用户纪律（与消融矩阵互斥、不造成资源冲突），
> 执行窗口为白天矩阵训练暂停时段（08:00–22:00），本文件记录探查结论与精确步骤。

## 1. 探查结论（只读，2026-11-21 22:2x）

| 检查项 | 结果 |
|---|---|
| lusnar 环境 | torch 2.7.1+cu128；mmcv-lite 2.1.0（无 `_ext`）；stock 入口 import 失败 |
| lusnar_bb 环境 | torch 2.7.1+cu128；mmcv 2.1.0 **实测同样无 `_ext`**（`from mmcv.ops import nms` 失败） |
| occworldmodel / genq-train | 版本不匹配，不可用 |
| 系统 CUDA toolkit | **无 nvcc**（/usr/local/cuda*/bin/nvcc 不存在）→ 本机源码编译 mmcv 不可行 |
| 磁盘 | 根盘 14T 可用；数据盘 997G 可用 |
| GPU 驱动 | 595.99.02（兼容 cu118 运行时） |

结论：本机没有任何可用的 mmcv 编译扩展，也不能现场编译。**必须新建隔离环境，使用
官方预编译轮子**（torch 2.0.1+cu118 + mmcv 2.1.0 cu118/torch2.0 轮子），不得改动
lusnar 环境（消融矩阵与比赛线都依赖它）。

## 2. 执行步骤（预计 40–60 分钟，白天窗口）

```bash
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897
conda create -n lusnar_stock python=3.10 -y
/ home/cui/miniconda3/envs/lusnar_stock/bin/pip install \
  torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
  --index-url https://download.pytorch.org/whl/cu118
/home/cui/miniconda3/envs/lusnar_stock/bin/pip install \
  mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html
/home/cui/miniconda3/envs/lusnar_stock/bin/pip install \
  mmengine==0.10.7 mmsegmentation==1.2.2 opencv-python-headless==4.9.0.80
```

验证（必须全部通过才允许开训）：

```bash
/home/cui/miniconda3/envs/lusnar_stock/bin/python -c "
import torch, mmcv; from mmcv.ops import nms; from mmseg.utils import register_all_modules
register_all_modules(); print('stock env OK', torch.__version__, mmcv.__version__)"
```

## 3. 训练配置（源自 `planned_reference_spec_NOT_RUNNABLE.json`，保守修订）

| 项 | 值 |
|---|---|
| 模型 | 纯 stock SegFormer-B2（MiT-B2 + SegFormerHead，单阶段） |
| 划分 | 论文划分：train Moon_1/2/4/6/8/9（8551 对）；test Moon_3/5/7（只评一次） |
| crop / batch / workers | 512 / **24 每卡 / 6**（2026-11-23 实测修正：b48/w6 试运行 15 分钟产不出 50 iter——6 worker 数据供给约 26 张/s，喂不满 96 张/iter 需求，GPU 空转等数据；b24/w6 即矩阵已验证的 1.2s/iter。48 档需 workers≥12，pin 27G 被禁止） |
| 首次启动 | 先 2000-iter 试运行实测速度/显存/内存，达标（显存 ~36.5G、白天 available ≥20G）后继续全量 |
| 迭代 / lr / wd | 20000 / 6e-5 / 0.01（AdamW，head_lr_mult 10） |
| 日程 | LinearLR 0→1500（start_factor 1e-6）+ PolyLR 1500→20000 |
| 精度 | fp16（stock amp）；`--deterministic` 开 |
| 预训练 | `pretrained/mit_b2_20220624-66e8bf70.pth`（SHA256 已在 spec 记录） |
| 检查点 | 固定迭代（iter 20000 的 last），**不按测试集选** |
| 数据增强 | stock 8 尺度 resize + 随机裁剪 + 翻转 + 光度；raise_zero_label=False |

> **配置决策（2026-11-22）**：消融四臂按 batch 24/w12 跑完（臂间可比性优先）；四臂完成后
> 所有新训练（含本 stock 复现）统一切 batch 48 / workers 6——训练效果与 48/12 完全相同
> （workers 不影响数学），主机 pin 内存却只有其一半，白天夜间均可安全运行。

## 4. 与消融矩阵的互斥规则

- 消融矩阵：夜间 22:00–08:00 双卡；stock 复现：白天窗口双卡；**二者永不同时启动**。
- 启动前仍执行四重门禁（夜间/内存/PSI/编译/其他训练/GPU 占用）。
- 训练脚本新写：`official_split_compare/stock_repro/train_stock_b2.sh`，产出只写
  `official_split_compare/stock_repro/{lists,work_dirs,logs,results}`。

## 5. 预期产出

- `work_dirs/segformer_b2_stock_20k/iter_20000.pth`（+ 训练日志、loss 曲线）
- Moon_3/5/7 单尺度评测（复用 eval 协议，一次性）→ 与文献 89.96 对照的“同管线内
  best-effort 复现”基线
- 论文表格新增“stock reference”一行；披露本机复现非严格 89.96（环境差异记录在案）

> AI生成