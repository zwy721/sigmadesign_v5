#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec >>logs/session.log 2>&1
date -Is
nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi -i 0 --query-gpu=uuid,name,memory.used,memory.total,mig.mode.current --format=csv
if ! test -f checks/engineering.json; then bash start.sh gpu runner engineering; fi
bash start.sh gpu runner run
