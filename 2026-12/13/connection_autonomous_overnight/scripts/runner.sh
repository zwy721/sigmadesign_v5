#!/bin/bash
set -eu
cd ${PROJECT_ROOT}
scripts=experiments/2026-12/13/connection_autonomous_overnight/scripts
prior=experiments/2026-12/12
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR=/tmp/sigmadesign5-mpl PYTHONHASHSEED=0 TZ=Asia/Shanghai
export PYTHONPATH="experiments/2026-12/13/connection_training_route/scripts:experiments/2026-12/13/template_shared_gradient_ablation/scripts:experiments/2026-12/13/shared_connector_joint/scripts:experiments/2026-12/13/edge_score_calibration/scripts:experiments/2026-12/13/overnight_edge_training/scripts:$prior/post_training_audit/scripts:$prior/template_lookback_cd/scripts:$prior/template_only_soft_3000/scripts:.:../sigmadesign_v4/upstream/SigmaDock/src:../sigmadesign_v4"
out=runs/connection_autonomous_overnight_20261213_235704
python=${HOME}/anaconda3/envs/sigmadock/bin/python
exec 9>"$out/.lock"
flock -n 9 || exit 73
echo "$(date -Is) bash $scripts/runner.sh $*" >> "$out/COMMANDS.txt"
exec "$python" -B -u "$scripts/supervisor.py" >> "$out/progress.log" 2>&1
