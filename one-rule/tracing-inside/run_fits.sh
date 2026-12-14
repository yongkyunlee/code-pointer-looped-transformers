#!/bin/zsh
# Eight fits, four at a time.
cd "$(dirname "$0")"
PY=~/.venvs/loop-mac/bin/python
jobs_list=(
 "17 16384 looped" "17 16384 regular" "29 16384 looped" "29 16384 regular"
 "17 262144 looped" "17 262144 regular" "29 262144 looped" "29 262144 regular")
mkdir -p logs
running=0
for j in "${jobs_list[@]}"; do
  set -- ${=j}
  $PY train.py $1 $2 $3 > logs/$1-$2-$3.log 2>&1 &
  running=$((running+1))
  if (( running == 4 )); then wait; running=0; fi
done
wait
echo all done
