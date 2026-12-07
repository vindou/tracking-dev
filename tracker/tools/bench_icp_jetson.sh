#!/usr/bin/env bash
# The ICP benchmark of DESIGN.md section 15 on the Jetson, in one command (Mac):
#   tracker/tools/bench_icp_jetson.sh [BASE_REF=c0b0972] [STEP=2] [SEARCH_STEP=32] [REPEAT=3]
# Copies tracker/ to ~/tracker_bench on the Jetson (the demo copy ~/tracker is not touched) and the tracker of the git
# commit BASE_REF (the code before the options) to ~/tracker_bench_base, builds both, runs the unit tests of the new
# build, then tools/icp_bench_run.sh, and prints the tables of tools/icp_bench_table.py. The files are copied to
# flow/runs/icpopt/jetson/. Needs on the Jetson: ~/flow_probe/frozen/trt_eval/scenes.bin and cpp_hints.bin
# (flow/evaluation/live_test.sh puts them there), ~/models, ~/capture. Nothing else should run on the Jetson meanwhile.
# About 50 minutes with the defaults.
set -euo pipefail
cd "$(dirname "$0")/../.."
BASE=${1:-c0b0972}; STEP=${2:-2}; SSTEP=${3:-32}; REP=${4:-3}
rsync -rlp --delete --exclude 'build*' --exclude 'logs' --exclude '/bench*' tracker/ jetson:tracker_bench/
git archive "$BASE" tracker | ssh jetson 'rm -rf ~/tracker_bench_base && mkdir -p ~/tracker_bench_base && tar -x --strip-components=1 -C ~/tracker_bench_base'
ssh jetson "STEP=$STEP SSTEP=$SSTEP REP=$REP bash -s" <<'REMOTE'
set -e
build() { find $1 -path '*/build*' -prune -o -type f -exec touch {} +
          cmake -S $1 -B $1/$2 -DCMAKE_BUILD_TYPE=Release -DCAPTURE_DIR=$HOME/capture > /dev/null
          make -C $1/$2 -j5 "${@:3}" 2>&1 | grep -E 'error|warning:' | grep -v 'Clock skew' || true; }
build ~/tracker_bench_base build-base trk_hint_eval
build ~/tracker_bench build-new trk_hint_eval trk_track_bench trk_tests
cd ~/tracker_bench
build-new/trk_tests > tests_new.log 2>&1 && tail -1 tests_new.log || { echo "TESTS FAILED"; grep -E 'FAIL' tests_new.log | head; }
S=~/flow_probe/frozen/trt_eval
rm -rf bench_icp
tools/icp_bench_run.sh build-new bench_icp $S/scenes.bin $S/cpp_hints.bin ~/tracker_bench_base/build-base $STEP $SSTEP $REP > bench_icp.log
python3 tools/icp_bench_table.py bench_icp
REMOTE
mkdir -p flow/runs/icpopt/jetson
rsync -a jetson:tracker_bench/bench_icp/ flow/runs/icpopt/jetson/
