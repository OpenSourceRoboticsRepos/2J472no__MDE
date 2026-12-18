#!/usr/bin/env bash
# Reduced replication of the xNet decoder pre-training ablation (paper Table 1,
# xNet-I-0 vs xNet-I-22k, ConvNeXt-T encoder x ConvNeXt-T decoder) on the
# official NYU-Depth-v2 labeled split. Expects in /data (or $DATA_DIR):
#   nyu_depth_v2_labeled.mat and splits.mat from
#   http://horatio.cs.nyu.edu/mit/silberman/  (2.8 GB, public)
# Usage: bash docker/run_ablation.sh [22k|0|all]   (default: all)
# Outputs go to $WORK_DIR (default: $DATA_DIR/work_dirs).
set -euo pipefail
DATA_DIR=${DATA_DIR:-/data}
WORK_DIR=${WORK_DIR:-$DATA_DIR/work_dirs}
WHICH=${1:-all}
cd "$(dirname "$0")/.."

if [ ! -f "$DATA_DIR/nyu_official/official_test.txt" ]; then
    python docker/extract_nyu_labeled.py "$DATA_DIR/nyu_depth_v2_labeled.mat" \
        "$DATA_DIR/splits.mat" "$DATA_DIR/nyu_official" splits/nyu_test.txt
fi

run() {
    # tools/train.py reads RANK from the env, so it must run under a launcher;
    # tools/dist_train.sh passes the config positionally but train.py wants --config;
    # --load-from defaults to a .py config file upstream, so blank it.
    torchrun --nproc_per_node=1 --master_port=29571 tools/train.py \
        --config "docker/configs/xnet_i_convnext_t_nyu795_$1.py" --launcher pytorch \
        --work-dir "$WORK_DIR/xnet_i_$1" --seed 0 --load-from "" \
        --options "data_root=$DATA_DIR/nyu_official" \
        "data.train.data_root=$DATA_DIR/nyu_official" \
        "data.val.data_root=$DATA_DIR/nyu_official" \
        "data.test.data_root=$DATA_DIR/nyu_official"
}
case "$WHICH" in
    22k) run 22k ;;
    0) run 0 ;;
    all) run 22k && run 0 ;;
    *) echo "unknown variant $WHICH"; exit 2 ;;
esac
python docker/compare.py "$WORK_DIR"
