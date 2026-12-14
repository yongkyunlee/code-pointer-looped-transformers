#!/bin/zsh
# Overnight order: fast models first so their results exist early.
PY=~/.venvs/loop-mac/bin/python
cd "$(dirname "$0")"
for m in llama32 ouro regular huginn; do $PY homing.py gate $m || echo "GATE ERROR $m"; done
for m in llama4 llama32 ouro regular huginn; do $PY homing.py measure $m || echo "MEASURE ERROR $m"; done
echo ALL DONE
