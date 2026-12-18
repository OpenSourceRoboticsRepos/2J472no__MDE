# Reduced replication of the paper's decoder pre-training ablation (Table 1,
# "xNet-I-22k"): ImageNet-22k ConvNeXt-T encoder x ImageNet-22k ConvNeXt-T
# decoder, trained on the 795 official NYU-Depth-v2 labeled training images
# and evaluated on the 654 official test images (single RTX 3080 Laptop).
_base_ = [
    '../../configs/_base_/datasets/nyu.py',
    '../../configs/_base_/default_runtime.py',
]
custom_imports = dict(imports=['xnet_convnext'], allow_failed_imports=False)

model = dict(
    type='DepthEncoderDecoder',
    backbone=dict(type='EmptyE'),
    decode_head=dict(
        type='ConvXConvI',
        in_channels=0,
        channels=96,
        scale_up=True,
        min_depth=1e-3,
        max_depth=10.0,
        encoder_name='convnext_tiny.fb_in22k',
        decoder_name='convnext_tiny.fb_in22k',
        encoder_pretrained=True,
        decoder_pretrained=True,
        encoder_drop_path_rate=0.1,
        encoder_channels=(96, 192, 384, 768),
        decoder_channels=(96, 192, 384, 768),
        loss_decode=dict(type='SigLoss', valid_mask=True, loss_weight=1.0)),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

find_unused_parameters = True
data_root = '/data/nyu_official'
data = dict(
    samples_per_gpu=8, workers_per_gpu=6,
    train=dict(data_root=data_root, split='official_train.txt'),
    val=dict(data_root=data_root, split='official_test.txt'),
    test=dict(data_root=data_root, split='official_test.txt'))

optimizer = dict(type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
optimizer_config = dict()
max_iters = 4000
lr_config = dict(policy='poly', warmup='linear', warmup_iters=200,
                 warmup_ratio=1e-6, power=1.0, min_lr=0.0, by_epoch=False)
runner = dict(type='IterBasedRunner', max_iters=max_iters)
checkpoint_config = dict(by_epoch=False, max_keep_ckpts=1, interval=max_iters)
evaluation = dict(by_epoch=False, interval=1000, pre_eval=True,
                  rule='less', save_best='abs_rel',
                  greater_keys=('a1', 'a2', 'a3'), less_keys=('abs_rel', 'rmse'))
log_config = dict(_delete_=True, interval=50,
                  hooks=[dict(type='TextLoggerHook', by_epoch=False)])
