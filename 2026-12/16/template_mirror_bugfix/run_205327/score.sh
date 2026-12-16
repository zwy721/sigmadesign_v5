#!/usr/bin/env bash
set -eu
O="$(cd "$(dirname "$0")" && pwd)"
for panel in first32 next96;do
 while [[ ! -e "$O/shards/${panel}_R_M2_W2.csv" ]];do
  if [[ -e "$O/STOP.json" ]];then exit 1;fi
  sleep 15
 done
 bash "$O/start.sh" replay "$panel" > "$O/logs/replay_$panel.log" 2>&1
done
bash "$O/start.sh" statistics_run > "$O/logs/stats.log" 2>&1
