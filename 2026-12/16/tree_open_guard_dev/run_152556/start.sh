#!/usr/bin/env bash
set -euo pipefail
export OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../../../.."
export BASE="$PWD/2026-12/14/native_condition_joint_retest"
export SIGMADESIGN_ROOT="$(realpath ../sigmadesign_v4)"
export SIGMADOCK_CHECKPOINT=/data2/zhouwanyao/dock_artifacts_20261022/checkpoints/sigmadock_1/checkpoint/sample_checkpoint_0.ckpt
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/code:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
mkdir -p "$OUT"/{logs,checks,tmp,inputs,labels}
if [[ ! -d "$SIGMADOCK_CACHE" ]];then cp -a "$BASE/igso_cache" "$SIGMADOCK_CACHE";fi
export PYTHONUNBUFFERED=1
export PREV="$PWD/experiments/2026-12/15/connection_correction_next/run_132319"
export HIST="$PWD/experiments/2026-12/16/tree_dp_template_refresh/run_234134"
export CUDA_VISIBLE_DEVICES=""
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "$1" == gpu ]];then
 shift
 export CUDA_VISIBLE_DEVICES=GPU-97064dc3-a6e1-49aa-a982-c64211930d9f
 [[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" == "$CUDA_VISIBLE_DEVICES" ]]
 exec 9>"$OUT/tmp/single.lock"; flock -n 9
fi
exec "$P" -B "$OUT/code/$1.py" "${@:2}"
