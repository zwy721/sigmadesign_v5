#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
for name in "$@"; do
 while ! test -s "$here/$name/checks/closure.csv";do
  if test -f "$here/$name/STOP.json" || grep -q Traceback "$here/logs/new_$name.log" "$here/logs/closure_$name.log" 2>/dev/null;then exit 1;fi
  sleep 5
 done
 bash "$here/start.sh" . summarize "$name" > "$here/logs/stats_$name.log" 2>&1
 bash "$here/start.sh" . check_tables "$name" > "$here/logs/independent_$name.log" 2>&1
done
