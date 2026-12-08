#!/usr/bin/env bash
# The ICP benchmark of DESIGN.md section 15 on the Jetson, in one command (Mac):
#   tracker/tools/bench_icp_jetson.sh [BASE_REF=c0b0972] [STEP=2] [SEARCH_STEP=32] [REPEAT=3]
# Copies tracker/ to ~/tracker_bench on the Jetson (the demo copy ~/tracker is not touched) and the tracker of the git
# commit BASE_REF (the code before the options) to ~/tracker_bench_base, builds both, runs the unit tests of the new
# build, then tools/icp_bench_run.sh, and prints the tables of tools/icp_bench_table.py. The files are copied to
# flow/runs/icpopt/jetson/. Needs on the Jetson: scenes.bin and cpp_hints.bin of the evaluation set
# (flow/evaluation/live_test.sh puts them into ~/flow_probe/frozen/trt_eval), ~/models, ~/capture. Nothing else should run on the Jetson meanwhile.
# About 50 minutes with the defaults.
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE=${1:-c0b0972}; STEP=${2:-2}; SSTEP=${3:-32}; REP=${4:-3}
# Where it runs and what it reads, from the environment:
#   TRK_BENCH_HOST  ssh name of the machine (jetson)
#   TRK_BENCH_DATA  folder there with scenes.bin and cpp_hints.bin (~/flow_probe/frozen/trt_eval)
#   TRK_BENCH_OUT   folder here for the result files (flow/runs/icpopt/jetson; not tracked: put the table of
#                   tools/icp_bench_table.py into flow/archive/results/icpopt/ if the run is to be kept)
HOST=${TRK_BENCH_HOST:-jetson}; DATA=${TRK_BENCH_DATA:-'~/flow_probe/frozen/trt_eval'}; OUT=${TRK_BENCH_OUT:-flow/runs/icpopt/jetson}
ssh "$HOST" "test -f $DATA/scenes.bin -a -f $DATA/cpp_hints.bin" || {
    echo "$HOST: $DATA/scenes.bin or cpp_hints.bin is missing (flow/evaluation/live_test.sh makes them)" >&2; exit 1; }
git cat-file -e "$BASE^{commit}" || { echo "no commit $BASE here for the comparison build" >&2; exit 1; }
rsync -rlp --delete --exclude 'build*' --exclude 'logs' --exclude '/bench*' tracker/ "$HOST":tracker_bench/
git archive "$BASE" tracker | ssh "$HOST" 'rm -rf ~/tracker_bench_base && mkdir -p ~/tracker_bench_base && tar -x --strip-components=1 -C ~/tracker_bench_base'
ssh "$HOST" "STEP=$STEP SSTEP=$SSTEP REP=$REP S=$DATA bash -s" <<'REMOTE'
set -e
build() { find $1 -path '*/build*' -prune -o -type f -exec touch {} +
          cmake -S $1 -B $1/$2 -DCMAKE_BUILD_TYPE=Release -DCAPTURE_DIR=$HOME/capture > /dev/null
          make -C $1/$2 -j5 "${@:3}" 2>&1 | grep -E 'error|warning:' | grep -v 'Clock skew' || true; }
build ~/tracker_bench_base build-base trk_hint_eval
build ~/tracker_bench build-new trk_hint_eval trk_track_bench trk_tests
cd ~/tracker_bench
build-new/trk_tests > tests_new.log 2>&1 && tail -1 tests_new.log || { echo "TESTS FAILED"; grep -E 'FAIL' tests_new.log | head; }
rm -rf bench_icp
tools/icp_bench_run.sh build-new bench_icp $S/scenes.bin $S/cpp_hints.bin ~/tracker_bench_base/build-base $STEP $SSTEP $REP > bench_icp.log
python3 tools/icp_bench_table.py bench_icp
REMOTE
mkdir -p "$OUT"
rsync -a "$HOST":tracker_bench/bench_icp/ "$OUT"/
