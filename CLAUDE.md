# CLAUDE.md

## What this is

Monocular depth estimation (MDE) code by Chao Ning et al., written in MMSegmentation 0.x style
(mmcv-full 1.7, `depth/` package with registries for backbones, heads, datasets). It hosts
several papers: Trap Attention (CVPR 2023), LR²Depth (IROS 2025), ×Net (ICRA 2026, "Is
Pre-training Applicable to the Decoder for Dense Prediction?") and MD2E (CVPR 2026).

×Net uses an ImageNet-pretrained classification backbone (ConvNeXt) as the *decoder*: encoder
features are reshaped (RS module) and multiplied with the decoder stem output (×Net) or with the
RGB image (×Net-I), then the four ConvNeXt stages are fused by PFP into a depth map.

## Layout

- `depth/models/decode_heads/xnet.py`: ×Net heads (`SwinXConv`, `SwinXConvI`, `DINOxConv`,
  `DINOxConvI`). The model is `DepthEncoderDecoder` with the `EmptyE` backbone; the whole
  network lives in the decode head (`m1` = encoder, `m2` = pretrained decoder from timm).
- `configs/XNet/`: paper configs (Swin-L or DINOv2-L encoders, ConvNeXt-B decoders, 8 GPUs,
  80k iterations). `configs/_base_/datasets/nyu.py`: NYU-Depth-v2 (BTS layout, `./nyu`).
- `tools/train.py`, `tools/test.py`; `splits/`: NYU and KITTI split files.
- Only LR²Depth checkpoints are released (Google Drive); there are no ×Net checkpoints.

## Build and run (Docker)

```bash
docker build -t osrr/2j472no__mde:demo .
docker run --rm --gpus all --shm-size=8g osrr/2j472no__mde:demo      # smoke test -> [demo] RESULT: PASS
# Decoder pre-training ablation (paper Table 1, xNet-I-0 vs xNet-I-22k), reduced:
docker run --rm --gpus all --shm-size=8g -e HF_HOME=/data/hf_cache -v <data>:/data \
    osrr/2j472no__mde:demo bash docker/run_ablation.sh all
```

`<data>` must contain `nyu_depth_v2_labeled.mat` and `splits.mat` from
http://horatio.cs.nyu.edu/mit/silberman/ (2.8 GB, public).

## Docker files (replication additions)

- `Dockerfile`: pytorch 2.0.0 / CUDA 11.7 runtime, mmcv-full 1.7.2 wheel (1.7.1 has no
  torch 2.0 wheel), mmsegmentation 0.30, timm 0.9.10, imgaug, huggingface_hub.
- `docker/xnet_convnext.py`: `ConvXConvI` head (ConvNeXt encoder; BCHW instead of Swin's BHWC),
  matching the paper's ablation setting (ConvNeXt-T encoder × ConvNeXt-T decoder).
- `docker/configs/xnet_i_convnext_t_nyu795_{22k,0}.py`: 795-image, 4000-iteration, batch-8
  configs, with the decoder ImageNet-22k-pretrained or randomly initialised.
- `docker/extract_nyu_labeled.py`: builds the official 795/654 split from the labeled `.mat`.
- `docker/run_ablation.sh`, `docker/compare.py`: train both variants, compare Abs Rel.
- `docker/smoke_test.py`: builds two heads, one training step on random data.
- `docker/results/`: logs of the replication runs.

## Upstream quirks

- `tools/train.py` reads `RANK` from the environment: run it under `torchrun ... --launcher pytorch`.
- `tools/train.py --load-from` defaults to `configs/LRDepth/1P_S_NYU.py` (a config, not a
  checkpoint): pass `--load-from ""`.
- `tools/dist_train.sh` passes the config positionally, but `train.py` expects `--config`.
- `requirements.txt` lacks `imgaug` (imported by `depth/datasets/pipelines/transforms.py`).
