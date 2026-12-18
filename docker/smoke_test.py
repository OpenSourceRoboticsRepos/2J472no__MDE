"""Smoke test: build xNet heads from the repository code and run one training
step on random tensors (no downloads, random weights). Prints a RESULT line."""
import os
import sys

import mmcv
import numpy as np
import torch

from depth.models import build_depther
import xnet_convnext  # noqa: F401  (registers ConvXConvI)

HERE = os.path.dirname(os.path.abspath(__file__))


def check(cfg_path, head_overrides):
    cfg = mmcv.Config.fromfile(cfg_path)
    cfg.model.decode_head.update(head_overrides)
    model = build_depther(cfg.model).cuda().train()
    img = torch.randn(2, 3, 416, 544, device='cuda')
    gt = torch.rand(2, 1, 416, 544, device='cuda') * 9 + 0.5
    metas = [dict(img_shape=(416, 544, 3), ori_shape=(416, 544, 3),
                  pad_shape=(416, 544, 3), flip=False,
                  img_norm_cfg={k: np.array(v) if k != "to_rgb" else v
                                for k, v in cfg.img_norm_cfg.items()})] * 2
    losses = model.forward_train(img, metas, gt)
    loss = sum(v for k, v in losses.items() if 'loss' in k)
    loss.backward()
    model.eval()
    with torch.no_grad():
        out = model.decode_head.forward(img[:1], metas[:1])
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'[demo] {cfg.model.decode_head.type}: {n:.1f} M params, '
          f'loss={loss.item():.3f}, output {tuple(out.shape)}')
    return torch.isfinite(loss).item() and out.shape[1] == 1


def main():
    if not torch.cuda.is_available():
        print('[demo] RESULT: FAIL (no CUDA device; run with --gpus all)')
        return 1
    cfg = os.path.join(HERE, 'configs', 'xnet_i_convnext_t_nyu795_22k.py')
    ok = check(cfg, dict(encoder_pretrained=False, decoder_pretrained=False))
    ok &= check(cfg, dict(type='SwinXConv', encoder_pretrained=False,
                          decoder_pretrained=False,
                          encoder_name='swin_tiny_patch4_window7_224',
                          img_size=(416, 544),
                          encoder_channels=(96, 192, 384, 768)))
    print(f'[demo] RESULT: {"PASS" if ok else "FAIL"}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
