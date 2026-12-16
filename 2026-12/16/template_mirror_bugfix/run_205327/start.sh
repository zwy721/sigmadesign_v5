#!/usr/bin/env bash
set -euo pipefail
export OUT="$(cd "$(dirname "$0")" && pwd)"
cd "$OUT/../../../../.."
export BASE=$PWD/2026-12/14/native_condition_joint_retest
export PREV=$PWD/experiments/2026-12/15/connection_correction_next/run_132319
export HIST=$PWD/experiments/2026-12/16/tree_dp_template_refresh/run_234134
export ARCHIVE=$PWD/experiments/2026-12/16/dual_force_repulsion_probe/run_174455
export SIGMADESIGN_LIBRARY=$PWD/standalone/assets/r7.2-port-repaired
export SIGMADOCK_CHECKPOINT=${ASSET_ROOT}/dock_artifacts_20261022/checkpoints/sigmadock_1/checkpoint/sample_checkpoint_0.ckpt
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export SIGMADESIGN_ROOT=$(realpath ../sigmadesign_v4)
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/code:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
export CUDA_VISIBLE_DEVICES="" CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "$1" == gpu ]]; then
 shift
 export CUDA_VISIBLE_DEVICES=0
 nvidia-smi -i 0 --query-gpu=index,name,uuid,pci.bus_id,memory.used,utilization.gpu --format=csv | tee "$OUT/checks/gpu0_before.csv"
 grep -q '^0, NVIDIA A100-SXM4-80GB, GPU-97064dc3-a6e1-49aa-a982-c64211930d9f,' "$OUT/checks/gpu0_before.csv"
 exec 9>"$OUT/tmp/lock"; flock -n 9
fi
exec "$HOME/anaconda3/envs/sigmadock/bin/python" -u -B "$OUT/code/$1.py" "${@:2}"
