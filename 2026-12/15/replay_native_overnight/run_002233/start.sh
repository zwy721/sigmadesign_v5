#!/usr/bin/env bash
set -euo pipefail
export OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../../../.."
export BASE="$PWD/2026-12/14/native_condition_joint_retest"
export SIGMADESIGN_ROOT="$(realpath ../sigmadesign_v4)"
export SIGMADOCK_CHECKPOINT="${SIGMADOCK_CHECKPOINT:?Set SIGMADOCK_CHECKPOINT to the local SigmaDock EMA checkpoint}"
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/code:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
mkdir -p "$OUT"/{logs,checks,tmp,inputs,labels}
if [[ ! -d "$SIGMADOCK_CACHE" ]];then cp -a "$BASE/igso_cache" "$SIGMADOCK_CACHE";fi
export PYTHONUNBUFFERED=1
case "$1" in
 probe|regress|collect|run|resume|test_step|diagnose)
 export CUDA_DEVICE_ORDER=PCI_BUS_ID
 CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
 [[ $CUDA_VISIBLE_DEVICES == GPU-* ]]
 export CUDA_VISIBLE_DEVICES
 exec 9>"$OUT/tmp/gpu.lock"
 if [[ $1 == run ]]; then
   # Wait only for our own acquisition lock. No second process touches CUDA while sampling.
   flock -w 5200 9 || exit 8
 else
   flock -n 9 || exit 8
 fi ;;
 freeze|prepare|report|check|chemistry) export CUDA_VISIBLE_DEVICES="" ;;
 *) exit 2;;
esac
printf '%s %s %s\n' "$(date -Is)" "$$" "$1" >> "$OUT/logs/commands.log"
exec > >(tee -a "$OUT/logs/$1.log") 2>&1
case "$1" in
 probe) exec "$P" -B "$BASE/scripts/device.py";;
 freeze|prepare) exec "$P" -B "$OUT/code/data.py" "$1";;
 collect) exec "$P" -B "$OUT/code/engine.py";;
 regress) exec "$P" -B "$OUT/code/roll.py" "$1";;
 diagnose|chemistry) exec "$P" -B "$OUT/code/evidence.py" "$1";;
 run|resume|test_step) exec "$P" -B "$OUT/code/night.py" "$1";;
 check|report) exec "$P" -B "$OUT/code/summary.py" "$1";;
esac
