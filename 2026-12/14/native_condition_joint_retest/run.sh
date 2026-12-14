#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OUT="$PWD/2026-12/14/native_condition_joint_retest"
export SIGMADESIGN_ROOT="$(realpath ../sigmadesign_v4)"
export SIGMADOCK_CHECKPOINT="${SIGMADOCK_CHECKPOINT:?set SIGMADOCK_CHECKPOINT to the frozen SigmaDock EMA checkpoint}"
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
case "${1:-}" in
  freeze|cpu-check|report|verify) export CUDA_VISIBLE_DEVICES="" ;;
  probe|accept|bench|run|resume)
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
    [[ "$CUDA_VISIBLE_DEVICES" == "${SIGMADESIGN_GPU7_UUID:?provide approved GPU 7 UUID}" ]] || exit 7 ;;
  *) echo "usage: run.sh freeze|cpu-check|probe|accept|bench|run|resume|report|verify" >&2;exit 2 ;;
esac
exec 9>"$OUT/tmp/lock"
flock -n 9 || exit 8
printf '%s bash 2026-12/14/native_condition_joint_retest/run.sh %s\n' "$(date -Is)" "$1" >> "$OUT/logs/commands.log"
case "$1" in
 probe) "$P" -B "$OUT/scripts/device.py" ;;
 freeze) "$P" -B "$OUT/scripts/freeze.py" ;;
 cpu-check|accept) "$P" -B "$OUT/scripts/accept.py" "$1" ;;
 bench|run|resume) "$P" -B "$OUT/scripts/schedule.py" "$1" ;;
 report|verify) "$P" -B "$OUT/scripts/report.py" "$1" ;;
esac
