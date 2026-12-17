#!/usr/bin/env bash
set -euo pipefail
export ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/../../../../.."
export OUT=$ROOT/$1; shift
export MIRROR=$PWD/experiments/2026-12/16/template_mirror_bugfix/run_205327
export OFF=$PWD/experiments/2026-12/16/c0_unseen_official_promotion/run_160847
export HOLD=$PWD/experiments/2026-12/16/fresh_holdout_tree_rewind/run_131425
export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1
export BASE=$PWD/2026-12/14/native_condition_joint_retest
export PREV=$OFF; if [[ $OUT == "$ROOT/holdout" ]];then export PREV=$HOLD; fi
export HIST=$PWD/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export ARCHIVE=$PWD/experiments/2026-12/16/dual_force_repulsion_probe/run_174455
export SIGMADESIGN_LIBRARY=$PWD/standalone/assets/r7.2-port-repaired
export SIGMADOCK_CHECKPOINT="${SIGMADOCK_CHECKPOINT:?Set the path to the SigmaDock EMA checkpoint}"
export SIGMADOCK_CACHE=$ROOT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$ROOT/tmp/mpl TMPDIR=$ROOT/tmp XDG_CACHE_HOME=$ROOT/tmp
export SIGMADESIGN_ROOT=$(realpath ../sigmadesign_v4)
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$ROOT/patch:$ROOT/code:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "$1" == gpu ]]; then
 shift
 export CUDA_VISIBLE_DEVICES=0
 nvidia-smi -i 0 --query-gpu=index,name,uuid,pci.bus_id,memory.used,utilization.gpu --format=csv | tee "$OUT/checks/gpu0_before.csv"
 grep -q '^0, NVIDIA A100-SXM4-80GB, GPU-97064dc3-a6e1-49aa-a982-c64211930d9f,' "$OUT/checks/gpu0_before.csv"
 exec 9>"$ROOT/tmp/lock"; flock -n 9
fi
exec "$HOME/anaconda3/envs/sigmadock/bin/python" -u -B "$ROOT/code/$1.py" "${@:2}"
