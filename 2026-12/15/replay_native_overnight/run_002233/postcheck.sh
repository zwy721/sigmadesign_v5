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
export CUDA_VISIBLE_DEVICES=""
test -f "$OUT/TEST_RESULTS.json"
for name in training_check control verify_evaluation final_evidence; do
  "$P" -B "$OUT/code/$name.py"
done
bash "$OUT/start.sh" chemistry
bash "$OUT/start.sh" report
