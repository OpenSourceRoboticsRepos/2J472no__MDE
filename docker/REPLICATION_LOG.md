---
venue: ICRA
year: 2026
repo: 2J472no__MDE
url: https://github.com/2J472no/MDE
commit: bf6b5e2
paper: Is Pre-training Applicable to the Decoder for Dense Prediction?
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/xnet_convnext.py, docker/configs/, docker/smoke_test.py, docker/extract_nyu_labeled.py, docker/run_ablation.sh, docker/compare.py, docker/results/
base_image: pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime
gpu_required: "yes"
data: downloaded NYU-Depth-v2 official labeled set (nyu_depth_v2_labeled.mat + splits.mat, 2.8 GB) plus timm ImageNet-22k ConvNeXt-T weights (~0.2 GB)
demo: "reduced Table 1 ablation: xNet-I (ConvNeXt-T encoder x ConvNeXt-T decoder) trained on the 795 official NYU train images for 4000 iterations with an ImageNet-22k pretrained vs randomly initialised decoder, evaluated on the 654 test images"
run_command: docker build -t osrr/2j472no__mde:demo . && docker run --rm --gpus all --shm-size=8g -e HF_HOME=/data/hf_cache -v <data>:/data osrr/2j472no__mde:demo bash docker/run_ablation.sh all
result: partial
result_detail: "NYU 654 test: pretrained decoder Abs Rel 0.1364 / d1 0.834 vs random decoder 0.1479 / 0.810, a 7.79% Abs Rel reduction (paper 7.69%, 0.104 -> 0.096); absolute errors far above the paper's (795-image 4k-iteration schedule); no xNet checkpoint released, paper-scale Swin-L/DINOv2-L training not run"
fixes: mmcv-full 1.7.1 has no torch 2.0/cu117 wheel, use 1.7.2; add missing imgaug, huggingface_hub, safetensors; run train.py under torchrun --launcher pytorch (reads RANK); pass --load-from "" (default points to a .py config); dist_train.sh passes config positionally but train.py needs --config; ConvNeXt-encoder xNet-I head added for the paper's ablation setting
image_size: 7.4 GB
build_minutes: 6
work_minutes: 230
date: "2026-12-18"
---

## Summary

The repository bundles the authors' depth papers in one MMSegmentation-style codebase. For the
ICRA 2026 ×Net paper it ships the heads (`depth/models/decode_heads/xnet.py`) and six configs
(`configs/XNet`: Swin-L or DINOv2-L encoder × ConvNeXt-B decoder, 8 GPUs, 80k iterations). No
×Net checkpoint has been released (the README's Checkpoint section only links LR²Depth weights, and
"×Net code release" is still an open TODO item), so evaluation alone could not answer the claim.

The paper's central claim is that an ImageNet-pretrained classification network can be used as the
*decoder* and that its pre-training helps (Table 1, second group: ×Net-I with ConvNeXt-T encoder and
ConvNeXt-T decoder, NYU Abs Rel 0.104 with a random decoder vs 0.096 with an ImageNet-22k decoder,
a 7.69% reduction). I reproduced that ablation at reduced scale on one RTX 3080 Laptop (16 GB). Both
variants were trained with the repository's `SwinXConvI` head logic and a small ConvNeXt-encoder
subclass, on the 795 official NYU-Depth-v2 labeled training images for 4000 iterations at batch 8,
and evaluated on the 654 official test images. Each run took about 1.5 h, about 3 GPU-hours in total.
The pretrained decoder lowered Abs Rel by **7.79%** (0.1479 → 0.1364), close to the paper's 7.69%.
It improved δ<1.25 by 2.5 points and RMSE by 6.3%, and it was better at every evaluation point
(1k–4k iterations). The absolute errors are much higher than the paper's (0.136 vs 0.096) because
of the small training set and short schedule, and the paper's main state-of-the-art table
(Swin-L/DINOv2-L, 0.086 Abs Rel) was not attempted. The result is therefore `partial`.

## Repository

- `depth/`: mmseg-0.x-style package (datasets, pipelines, `DepthEncoderDecoder`, heads, SigLoss).
- ×Net heads: `SwinXConv(I)`, `DINOxConv(I)`. Encoder `m1` and decoder `m2` are timm models. RS
  modules (`ReOrderBHWC/BLC`: RMSNorm, two linear layers and PixelShuffle) map encoder features to
  the decoder stem (×Net) or to a 3-channel map multiplied with the RGB image (×Net-I). PFP fuses
  the four ConvNeXt stages, and a sigmoid depth head scales the output to 10 m.
- Configs use AdamW with layer-wise lr decay, a poly schedule, 80k iterations, batch 2/GPU × 8 GPUs,
  crop 416×544, and evaluation at 480×640 with flip and the Eigen crop.
- Train/test scripts: `tools/train.py`, `tools/test.py`. No Dockerfile, no tests.

## Steps

1. Read the README, the ×Net head and the configs, and checked the paper (arXiv 2503.07637). No
   ×Net weights exist, and the paper configs (Swin-L or DINOv2-L, 8 GPUs, 80k iterations on the
   24k-image BTS NYU set, whose training data is only on Google Drive at ~30 GB) are far beyond
   ~3 GPU-hours on one laptop GPU. I chose the paper's own small ablation (Table 1: ConvNeXt-T ×
   ConvNeXt-T, ×Net-I-0 vs ×Net-I-22k) at reduced scale on the official NYU labeled split (public,
   2.8 GB from horatio.cs.nyu.edu).
2. Dockerfile on `pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime` (torch 2.0.0 as in
   requirements.txt). The first build failed:
   `pip install mmcv-full==1.7.1 -f .../cu117/torch2.0.0/index.html` → `legacy-install-failure`
   (no 1.7.1 wheel for torch 2.0; the source build fails). The OpenMMLab index only has
   `mmcv_full-1.7.2` for torch 2.0/cu117, so I used 1.7.2 (a bug-fix release with the same API).
3. Added `docker/xnet_convnext.py`: `ConvXConvI(SwinXConvI)`, which only changes the encoder output
   layout (timm ConvNeXt returns BCHW, Swin BHWC). Loaded via `custom_imports` in
   `docker/configs/xnet_i_convnext_t_nyu795_22k.py` (encoder and decoder `convnext_tiny.fb_in22k`,
   channels 96–768) and `_0.py` (`decoder_pretrained=False`).
4. Smoke test (`docker/smoke_test.py`, default CMD): `log_images` needs `img_norm_cfg` with numpy
   arrays in the metas. After fixing that, it ran one training step with ConvXConvI and the repo's
   SwinXConv (Swin-T), both with random weights: `[demo] RESULT: PASS`.
5. `docker/extract_nyu_labeled.py` extracted 795 train / 654 test images (from `splits.mat`) in the
   BTS layout (`<sceneType>/rgb_XXXXX.jpg`, `sync_depth_XXXXX.png` in mm, border zeroed). The 654
   test images are the official test set. 124 of the repo's `splits/nyu_test.txt` file names differ
   from my 1-based labeled-index names (the BTS numbering rule is not documented), so I used my own
   list file for the same 654 images.
6. Training errors, fixed without touching tracked files:
   - `ModuleNotFoundError: No module named 'imgaug'` (missing from requirements.txt): installed it.
   - `KeyError: 'RANK'`: `tools/train.py` always reads `RANK`, so I ran it under
     `torchrun --nproc_per_node=1 ... --launcher pytorch`. `tools/dist_train.sh` itself cannot work:
     it passes the config positionally, but `train.py` only accepts `--config`.
   - `Hugging Face hub model specified but package not installed`: installed huggingface_hub and
     safetensors.
   - `_pickle.UnpicklingError: invalid load key, '_'`: `--load-from` defaults to
     `configs/LRDepth/1P_S_NYU.py`, so I passed `--load-from ""`.
7. Speed and memory test: 150 iterations at batch 8, 416×544 crops, 1.02 s/iteration, 14.4 GB
   peak; evaluation of the 654 images took ~65 s. Schedule: 4000 iterations (~40 epochs of 795
   images), 200 warm-up iterations, AdamW lr 1e-4 with poly decay and the same uniform lr for both
   variants (no layer decay, so the random decoder is not starved). Seed 0, evaluation every 1000
   iterations.
8. Ran both variants in one detached container (`docker/run_ablation.sh all`): 05:10–08:08 UTC,
   exit code 0.

## Result

```
Iter(val) 22k:    1k 0.1517  2k 0.1522  3k 0.1360  4k 0.1364   (Abs Rel)
Iter(val) random: 1k 0.1741  2k 0.1699  3k 0.1478  4k 0.1479
[ablation] xNet-I-  0: iter 4000 a1=0.8095 abs_rel=0.1479 rmse=0.4970
[ablation] xNet-I-22k: iter 4000 a1=0.8340 abs_rel=0.1364 rmse=0.4658
[ablation] Abs Rel reduction from 22k decoder pre-training: 7.79% (paper: 7.69%)
[demo] RESULT: PASS (pre-trained decoder better than random decoder)
```

| NYU test (654) | δ<1.25 | Abs Rel | RMSE |
|---|---|---|---|
| paper ×Net-I-0 (full NYU, paper schedule) | 0.899 | 0.104 | - |
| paper ×Net-I-22k | 0.912 | 0.096 | - |
| this run ×Net-I-0 (795 images, 4k iterations) | 0.810 | 0.1479 | 0.497 |
| this run ×Net-I-22k | 0.834 | 0.1364 | 0.466 |

The direction and the relative size of the decoder pre-training gain match the paper. The absolute
numbers do not, because of the reduced data and schedule. Full logs: `docker/results/`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/2J472no__MDE.git
cd 2J472no__MDE
docker build -t osrr/2j472no__mde:demo .
docker run --rm --gpus all --shm-size=8g osrr/2j472no__mde:demo        # smoke test, [demo] RESULT: PASS
mkdir -p <data> && cd <data>
curl -LO https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
curl -LO https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat
cd -
docker run --rm --gpus all --shm-size=8g --memory=20g -e HF_HOME=/data/hf_cache \
    -v <data>:/data osrr/2j472no__mde:demo bash docker/run_ablation.sh all   # ~3 h on a 16 GB GPU
```

Batch 8 needs ~14.4 GB of VRAM; lower `data.samples_per_gpu` on smaller GPUs.

## Limitations / notes

- Reduced scale: 795 official labeled training images instead of the 24k-image BTS set, 4000
  iterations at batch 8 on one GPU instead of 8 GPUs, uniform lr instead of layer-wise decay, one
  seed. The relative gain (7.79% vs 7.69%) agrees well, but with a single seed its precision is
  unknown, and the absolute errors (0.136–0.148) are far from the paper's (0.096–0.104).
- The ConvNeXt-T encoder head (`ConvXConvI`) is my 5-line subclass: the repository only has Swin
  and DINOv2 encoders, while the paper's ablation uses ConvNeXt-T. The paper's ×Net-I-1k row and the
  ADE20k segmentation numbers were not run.
- Not attempted: the main results (Swin-L × ConvNeXt-B or DINOv2-L × ConvNeXtV2-B, 80k iterations
  × 8 GPUs, KITTI/DDAD/ADE20k/Cityscapes), which are out of reach for one 16 GB laptop GPU in a few
  hours. No ×Net checkpoint is public.
- The test split's file naming differs from the repo's `splits/nyu_test.txt` for 124 of 654 images.
  The images are the same official 654, and the ground truth is the labeled `depths` field (×1000,
  border zeroed), as in the BTS extraction.
- Upstream issues worth a PR: `tools/train.py` requires `RANK` and has `--load-from` defaulting to
  a config file; `tools/dist_train.sh` passes the config positionally; `imgaug` is missing from
  requirements.txt; mmcv-full 1.7.1 has no torch 2.0 wheel.
- No CPU path for training in practice (the smoke test requires CUDA).
