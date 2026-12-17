#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
for name in "$@"; do
 while ! test -f "$here/$name/checks/full_complete.json";do
  if test -f "$here/$name/STOP.json";then exit 1;fi
  sleep 10
 done
 bash "$here/start.sh" "$name" rescore new > "$here/logs/new_$name.log" 2>&1
 bash "$here/start.sh" "$name" closure > "$here/logs/closure_$name.log" 2>&1
done
