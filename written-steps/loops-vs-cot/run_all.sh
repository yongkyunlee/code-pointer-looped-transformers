#!/bin/zsh
# Order used for the scored run. One model per process.
set -e
cd "$(dirname "$0")"
PY=~/.venvs/loop-mac/bin/python
for stage in side t2 t3; do
  for m in ouro llama4 regular; do
    $PY run.py $m $stage 2>&1 | grep -v -i "warn\|Loading checkpoint" || true
  done
done
echo ALL DONE
