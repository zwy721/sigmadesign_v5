#!/usr/bin/env bash
set -euo pipefail
export OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../../../.."
export BASE="$PWD/2026-12/14/native_condition_joint_retest"
export SIGMADESIGN_ROOT="$(realpath ../sigmadesign_v4)"
export SIGMADOCK_CHECKPOINT="${SIGMADOCK_CHECKPOINT:?Set local EMA checkpoint}"
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/code:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
mkdir -p "$OUT"/{logs,checks,tmp,inputs,labels}
if [[ ! -d "$SIGMADOCK_CACHE" ]];then cp -a "$BASE/igso_cache" "$SIGMADOCK_CACHE";fi
export PYTHONUNBUFFERED=1
export PREV="$PWD/experiments/2026-12/15/connection_correction_next/run_132319"
mkdir -p "$OUT"/{samples,shards,structures,prior}
case "$1" in
  analyze|export|endpoints)
    export CUDA_VISIBLE_DEVICES=""
    exec "$P" -B "$OUT/code/report.py" "$1";;
  freeze|engineering|run|resume|reference)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
    [[ "$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)" = "$CUDA_VISIBLE_DEVICES" ]]
    exec 9>"$OUT/tmp/gpu.lock"
    flock -n 9 || exit 8
    exec > >(tee -a "$OUT/logs/$1.log") 2>&1
    if [[ "$1" == freeze ]]; then exec "$P" -B "$OUT/code/freeze.py"; fi
    exec "$P" -B "$OUT/code/runner.py" "$1";;
  *) exit 2;;
esac
