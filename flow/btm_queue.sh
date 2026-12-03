#!/bin/bash
# Job runner of the Beckmann-transport experiment on the GPU machine (flow/BTM.md). Run in ~/tracking-flow:
#     nohup setsid flow/btm_queue.sh > btm_queue.out 2>&1 &
# Reads btm_jobs.txt, one job per line, again after every job (lines can be appended while it runs); a line "end" stops
# it. One GPU job at a time, started only when 7 GB of the shared card are free; memory capped (6 GB training, 3 GB
# evaluation, 2 GB proposals). The tracker runs (CPU) follow in the background, one at a time, at low priority.
#   train NAME ARGS...        python -m flow.train_btm ARGS --run flow/runs/NAME        (log: flow/runs/NAME.log)
#   ctl OUT SOLVERS...        python -m flow.evaluate_btm controlled --arrays --out flow/runs/btm_eval/OUT.json SOLVERS
#   prop NAME SET ARGS...     python -m flow.propose --eval flow/data/eval_NAME ARGS on the scenes of flow/data/SET,
#                             then trk_hint_eval (judge/) -> flow/data/eval_NAME/hints.csv
cd ~/tracking-flow
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=~/tracking-flow; DATA=$R/flow/data; TOOL=$R/judge/tracker/build/trk_hint_eval; PY=.venv/bin/python
JOBS=${1:-btm_jobs.txt}
freegpu() { until [ "$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | awk -F, '{print ($2 - $1 > 7000)}')" = 1 ]; do sleep 120; done; }
train() { name=$1; shift
  [ -f flow/runs/$name/done ] && return
  rm -rf flow/runs/$name; freegpu
  FLOW_GPU_GB=6 $PY -m flow.train_btm "$@" --run flow/runs/$name > flow/runs/$name.log 2>&1 && touch flow/runs/$name/done
}
ctl() { out=$1; shift; mkdir -p flow/runs/btm_eval; freegpu
  FLOW_GPU_GB=3 $PY -m flow.evaluate_btm controlled --arrays --out flow/runs/btm_eval/$out.json "$@" >> flow/runs/btm_eval/$out.log 2>&1
}
prop() { name=$1; set_=$2; shift 2; D=$DATA/eval_$name
  [ -f $D/judged ] && return
  mkdir -p $D && for f in scenes.bin meta.npz baseline.csv; do ln -sf ../$set_/$f $D/$f; done
  if [ ! -f $D/done ]; then
    freegpu
    FLOW_GPU_GB=2 $PY -m flow.propose --eval flow/data/eval_$name --device cuda "$@" > $D/propose.log 2>&1 && touch $D/done
  fi
  [ -f $D/done ] || { echo "$name FAILED" >> btm_queue.log; return; }
  ( flock 9; cd $R/judge/tracker && nice $TOOL --scenes $D/scenes.bin --hints $D/hints.bin --baseline 0 --out $D/hints.csv > /dev/null 2>&1 && touch $D/judged ) 9> $R/btm_judge.lock &
}
i=0
while true; do
  line=$(sed -n "$((i + 1))p" $JOBS)
  [ -z "$line" ] && { sleep 60; continue; }
  [ "$line" = end ] && break
  echo "$(date '+%m-%d %H:%M') start: $line" >> btm_queue.log
  eval "$line"
  echo "$(date '+%m-%d %H:%M') done:  $line" >> btm_queue.log
  i=$((i + 1))
done
wait
echo "$(date '+%m-%d %H:%M') queue ended" >> btm_queue.log
