# -*- coding: utf-8 -*-
"""R1: the effective stock recipe with PhotoMetricDistortion removed.

Everything else matches the run that scored 0.897279: batch is overridden to 24
at launch, AMP dynamic fp16, head lr x10, norm decay_mult 0, Resize 1024,
RandomCrop 512 cat_max_ratio 0.75, flip 0.5. Do not edit the original stock config.
"""
# ---------------------------------------------------------------- paths
data_root = '/mnt/data/LuSNAR_Seg/official_split_compare/data/train'
pair_list = '/mnt/data/LuSNAR_Seg/official_split_compare/stock_repro/lists/train_scenes_idx.txt'
pretrain = '/mnt/data/LuSNAR_Seg/pretrained/mit_b2_20220624-66e8bf70.pth'
work_dir = '/mnt/data/LuSNAR_Seg/official_split_compare/protocol_study/work_dirs/r1_stock_nophoto_s42'

# ---------------------------------------------------------------- model
crop_size = (512, 512)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(
        type='MixVisionTransformer',
        init_cfg=dict(type='Pretrained', checkpoint=pretrain),
        embed_dims=64,
        num_heads=[1, 2, 5, 8],
        num_layers=[3, 4, 6, 3],
        drop_path_rate=0.1),
    decode_head=dict(
        type='SegformerHead',
        in_channels=[64, 128, 320, 512],
        in_index=[0, 1, 2, 3],
        channels=768,
        dropout_ratio=0.1,
        num_classes=5,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# ---------------------------------------------------------------- pipeline
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=False),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackSegInputs'),
]

# ---------------------------------------------------------------- data
train_dataloader = dict(
    batch_size=24,
    num_workers=6,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        type='LuSNARStockDataset',
        pair_list=pair_list,
        data_root=None,
        img_suffix='.png',
        seg_map_suffix='.png',
        reduce_zero_label=False,
        pipeline=train_pipeline))

# ---------------------------------------------------------------- schedule
train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=None)
val_cfg = None
test_cfg = None
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1500),
    dict(type='PolyLR', power=1.0, by_epoch=False, begin=1500, end=20000,
         eta_min=0.0),
]
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=6e-5, weight_decay=0.01, betas=(0.9, 0.999)),
    paramwise_cfg=dict(custom_keys={
        'backbone': dict(lr_mult=1.0),
        'decode_head': dict(lr_mult=10.0),
        'norm': dict(decay_mult=0.0)}),
    clip_grad=None)
auto_scale_lr = dict(enable=False, base_batch_size=16)

# ---------------------------------------------------------------- runtime
default_scope = 'mmseg'
custom_imports = dict(imports=['lusnar_stock_dataset'], allow_failed_imports=False)
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=False)
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=1000, max_keep_ckpts=3),
    sampler_seed=dict(type='DistSamplerSeedHook'))
randomness = dict(seed=42, deterministic=False, diff_rank_seed=True)
