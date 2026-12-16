#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec >> logs/session.log 2>&1
date -Is
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
nvidia-smi -i 0 --query-gpu=index,name,uuid,memory.used,memory.total,mig.mode.current --format=csv
nvidia-smi -i 0 --query-compute-apps=pid,used_memory --format=csv
test ! -e STOP.json
bash start.sh gpu runner
