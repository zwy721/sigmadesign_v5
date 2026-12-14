#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export BASE="$PWD/2026-12/14/native_condition_joint_retest"
export OUT="$PWD/2026-12/14/template_only_native_ablation"
export SIGMADESIGN_ROOT="$(realpath ../sigmadesign_v4)"
export SIGMADOCK_CHECKPOINT=${ARTIFACT_ROOT}/dock_artifacts_20261022/checkpoints/sigmadock_1/checkpoint/sample_checkpoint_0.ckpt
export SIGMADOCK_CACHE=$OUT/igso_cache PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=$OUT/tmp/mpl TMPDIR=$OUT/tmp XDG_CACHE_HOME=$OUT/tmp
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$OUT/scripts:$BASE/scripts:$PWD/experiments/2026-12/14/independent_system_audit:$PWD:$SIGMADESIGN_ROOT/upstream/SigmaDock/src:$SIGMADESIGN_ROOT:$PWD/experiments/2026-12/13/edge_score_calibration/scripts"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
mkdir -p "$OUT"/{logs,checks,tmp,shards,examples}
if [[ ! -d "$SIGMADOCK_CACHE" ]]; then cp -a "$BASE/igso_cache" "$SIGMADOCK_CACHE"; fi
case "${1:-}" in
 freeze|cpu-check|report|verify) export CUDA_VISIBLE_DEVICES="" ;;
 probe|check|run|resume)
   export CUDA_DEVICE_ORDER=PCI_BUS_ID
   CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"
   export CUDA_VISIBLE_DEVICES
   [[ "$CUDA_VISIBLE_DEVICES" == "$("$P" -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["allocation"]["uuid"])' "$BASE/ENVIRONMENT.json")" ]] || exit 7 ;;
 *) echo "usage: run.sh freeze|probe|cpu-check|check|run|resume|report|verify" >&2;exit 2 ;;
esac
exec 9>"$OUT/tmp/lock"
flock -n 9 || exit 8
printf '%s bash 2026-12/14/template_only_native_ablation/run.sh %s\n' "$(date -Is)" "$1" >> "$OUT/logs/commands.log"
exec > >(tee -a "$OUT/logs/$1.log") 2>&1
export PYTHONUNBUFFERED=1
function freeze_inputs() { "$P" -B "$OUT/scripts/freeze_ablation.py"; }
case "$1" in
 probe) "$P" -B "$BASE/scripts/device.py" ;;
 freeze) freeze_inputs ;;
 check|cpu-check) freeze_inputs; "$P" -B "$OUT/scripts/check_ablation.py" "$1" ;;
 run|resume)
   freeze_inputs
   if [[ ! -s "$OUT/INTERFACE_CHECK.json" ]]; then "$P" -B "$OUT/scripts/check_ablation.py" check; fi
   "$P" -B "$OUT/scripts/schedule.py" "$1"
   export CUDA_VISIBLE_DEVICES=""
   "$P" -B "$OUT/scripts/results.py" report ;;
 report|verify) "$P" -B "$OUT/scripts/results.py" "$1" ;;
esac
