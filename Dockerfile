# Replication image for xNet ("Is Pre-training Applicable to the Decoder for
# Dense Prediction?", ICRA 2026) in the MDE repository (mmcv/mmseg style).
#
# Build:
#   docker build -t osrr/2j472no__mde:demo .
# Smoke test (default CMD: builds the xNet heads, one forward/backward on GPU):
#   docker run --rm --gpus all --shm-size=8g osrr/2j472no__mde:demo
# Reduced decoder pre-training ablation on the official NYU-Depth-v2 labeled
# split (795 train / 654 test), see docker/run_ablation.sh:
#   docker run --rm --gpus all --shm-size=8g -v <data>:/data osrr/2j472no__mde:demo \
#     bash docker/run_ablation.sh
FROM pytorch/pytorch:2.0.0-cuda11.7-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# requirements.txt pins mmcv-full==1.7.1, but OpenMMLab only publishes a
# prebuilt torch 2.0 / CUDA 11.7 wheel for 1.7.2 (1.7.1 would build from source
# and fails); 1.7.2 is a bug-fix release with the same API.
RUN pip install mmcv-full==1.7.2 numpy==1.26.1 opencv-python==4.8.1.78 \
        -f https://download.openmmlab.com/mmcv/dist/cu117/torch2.0.0/index.html && \
    pip install mmsegmentation==0.30.0 timm==0.9.10 numpy==1.26.1 \
        prettytable==3.9.0 matplotlib==3.8.2 \
        scipy==1.11.4 h5py==3.10.0 imgaug==0.4.0 scikit-image==0.22.0 \
        imageio==2.33.1 shapely==2.0.2 huggingface-hub==0.19.4 safetensors==0.4.0 future==0.18.3 tensorboard==2.15.1 yapf==0.40.1

WORKDIR /workspace/MDE
COPY . /workspace/MDE
ENV PYTHONPATH=/workspace/MDE:/workspace/MDE/docker \
    HF_HOME=/workspace/hf_cache

RUN useradd -m -u 1000 runner && mkdir -p /workspace/hf_cache && \
    chown -R runner /workspace
USER runner
CMD ["python", "docker/smoke_test.py"]
