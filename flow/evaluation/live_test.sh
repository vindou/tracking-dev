#!/bin/bash
# Live test of the path flow -> hint buffer -> tracker on the Jetson, without cameras: trk_scenes shows scenes of the
# evaluation set in the pair buffer (0.7 s empty, then the scene for 2 s), the tracker runs as in the demo, and
# the inference process proposes while the tracker searches. Runs over the same scenes ("arms"):
#   hints     with the inference process trk_flow (flow/deploy/, C++)
#   hintspy   with flow/deploy/live.py (the Python version of the same process)
#   nohints   the tracker alone
#   flow/evaluation/live_test.sh [STEP=8] [COUNT=0 (all)] [ARMS="hints nohints"] [ENGINES=p2rf3 (a folder of ~/flow_probe)]
#                     [TRACKER="" (configuration changes, e.g. "icp.correspondence_search=bounded hints.threads=4")]
#                     [FLOW="" (further options of trk_flow)] [SCENES="" (further options of trk_scenes, e.g. "--again 2")]
# Needs: tracker/tools/sync_to_jetson.sh, flow/deploy/build_jetson.sh, the engines in ~/flow_probe/frozen, scenes.bin in
# ~/flow_probe/frozen/trt_eval.
# Results: flow/runs/live/{scenes,poses}_<arm>.csv, tracker_<arm>.log, flow_<arm>.log; table: python -m flow.evaluation.live_eval
set -e
cd "$(dirname "$0")/../.."
STEP=${1:-8}; COUNT=${2:-0}; ARMS=${3:-"hints nohints"}; ENGINES=${4:-p2rf3}; TRACKER=${5:-}; FLOW=${6:-}; SCENES=${7:-}
scp -q flow/deploy/live.py flow/deploy/trt_run.py jetson:flow_probe/frozen/
ssh jetson "STEP=$STEP COUNT=$COUNT ARMS='$ARMS' ENGINES=$ENGINES TRACKER='$TRACKER' FLOWOPT='$FLOW' SCENEOPT='$SCENES' bash -s" <<'REMOTE'
D=~/flow_probe/frozen/live; mkdir -p $D
cd ~/tracker
CFG=config/tracker.json
if [ -n "$TRACKER" ]; then      # a copy of the configuration with the changes, next to the original (relative paths)
  CFG=config/live_test.json
  python3 - $TRACKER <<'P'
import json, sys
c = json.load(open("config/tracker.json"))
for kv in sys.argv[1:]:
    k, v = kv.split("=")
    d = c
    for part in k.split(".")[:-1]:
        d = d.setdefault(part, {})
    d[k.split(".")[-1]] = int(v) if v.lstrip("-").isdigit() else v
json.dump(c, open("config/live_test.json", "w"), indent=1)
P
fi
for arm in $ARMS; do
  opt=""; [ $arm = nohints ] && opt="--no-hints"
  build/trk_tracker --config $CFG $opt --final-json $D/tracker_$arm.json > $D/tracker_$arm.log 2>&1 &
  TRK=$!
  build/trk_posedump --out $D/poses_$arm.csv --wait 30 > $D/posedump_$arm.log 2>&1 &
  DUMP=$!
  FLOW=""
  if [ $arm != nohints ]; then
    if [ $arm = hintspy ]; then ( cd ~/flow_probe/frozen && exec python3 -u live.py --tracker ~/tracker --engines ~/flow_probe/$ENGINES ) > $D/flow_$arm.log 2>&1 &
    else ~/flow_live/build/trk_flow --config ~/tracker/$CFG --engines ~/flow_probe/$ENGINES $FLOWOPT > $D/flow_$arm.log 2>&1 &
    fi
    FLOW=$!
    for i in $(seq 60); do grep -q "hint buffer" $D/flow_$arm.log && break; sleep 1; done
  fi
  build/trk_scenes --scenes ~/flow_probe/frozen/trt_eval/scenes.bin --log $D/scenes_$arm.csv --step $STEP --count $COUNT --hold 2.0 --blank 0.7 $SCENEOPT | tail -1
  sleep 0.5
  [ -n "$FLOW" ] && kill -INT $FLOW
  kill -INT $TRK; wait $TRK 2>/dev/null
  kill -INT $DUMP 2>/dev/null; wait $DUMP 2>/dev/null
  [ -n "$FLOW" ] && wait $FLOW 2>/dev/null
  echo "$arm: $(grep -c . $D/poses_$arm.csv) pose rows; $(grep 'hints: records' $D/tracker_$arm.log)"
done
REMOTE
mkdir -p flow/runs/live
rsync -a jetson:flow_probe/frozen/live/ flow/runs/live/
