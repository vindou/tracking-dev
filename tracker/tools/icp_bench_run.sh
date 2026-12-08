#!/usr/bin/env bash
# The ICP benchmark of DESIGN.md section 15, on the machine that holds the builds (run from tracker/):
#   tools/icp_bench_run.sh BUILD OUT_DIR SCENES HINTS [BASE_BUILD] [STEP=2] [SEARCH_STEP=32] [REPEAT=3] [SEARCH_REPEAT=1]
# BUILD: a build of this source (trk_hint_eval, trk_track_bench). BASE_BUILD ("" for none): trk_hint_eval of the source
# before the options, for the comparison with the code as it was. Three measurements per variant:
#   hints   the cycle that tries the hypotheses of a scene (every STEP-th scene of the evaluation set)
#   search  one search round without time slicing (config/bench_noslice.json; every SEARCH_STEP-th scene)
#   track   the track state on synthetic sequences (trk_track_bench)
# Each is repeated REPEAT times (a search round takes seconds: SEARCH_REPEAT); tools/icp_bench_table.py takes the fastest
# repeat and makes the tables. ONLY=regex in the environment: only the variants whose name matches.
set -euo pipefail
B=$1; O=$2; SC=$3; HI=$4; BASE=${5:-}; STEP=${6:-2}; SSTEP=${7:-32}; REP=${8:-3}; SREP=${9:-1}
mkdir -p "$O"
hints() {   # NAME BIN [options]
    local n=$1 bin=$2; shift 2
    [[ -z "${ONLY:-}" || "$n" =~ $ONLY ]] || return 0
    for r in $(seq 1 "$REP"); do
        "$bin" --scenes "$SC" --hints "$HI" --baseline 0 --max-cycles 1 --step "$STEP" --out "$O/${n}_hints.csv" \
               --cycles "$O/${n}_hints_cycles_$r.csv" "$@" > "$O/${n}_hints_$r.log"
    done
    echo "hints  $n"
}
search() {
    local n=$1 bin=$2; shift 2
    [[ -z "${ONLY:-}" || "$n" =~ $ONLY ]] || return 0
    for r in $(seq 1 "$SREP"); do
        "$bin" --scenes "$SC" --config config/bench_noslice.json --max-cycles 1 --step "$SSTEP" --out "$O/${n}_search.csv" \
               --cycles "$O/${n}_search_cycles_$r.csv" "$@" > "$O/${n}_search_$r.log"
    done
    echo "search $n"
}
track() {
    local n=$1; shift
    [[ -z "${ONLY:-}" || "$n" =~ $ONLY ]] || return 0
    for r in $(seq 1 "$REP"); do
        "$B/trk_track_bench" --out "$O/${n}_track.csv" "$@" > "$O/${n}_track_$r.log"
    done
    echo "track  $n"
}
H=$B/trk_hint_eval
if [ -n "$BASE" ]; then
    hints before_kdtree "$BASE/trk_hint_eval" --corr kdtree
    hints before_table_exact "$BASE/trk_hint_eval" --corr table_exact
    search before_kdtree "$BASE/trk_hint_eval" --corr kdtree
    search before_table_exact "$BASE/trk_hint_eval" --corr table_exact
fi
# Every variant names its search: the configuration file may have options switched on, and a variant is what its
# arguments say (--corr or --opt make the tools start from all options off).
# one option at a time on the KD-tree (the port) and on the exact table, then combined
hints kdtree $H --corr kdtree
hints kdtree+reuse $H --corr kdtree --opt reuse
hints kdtree+lowlevel $H --corr kdtree --opt lowlevel
hints kdtree+simd $H --corr kdtree --opt simd
hints kdtree+fastpath $H --corr kdtree --opt fastpath
hints kdtree+index $H --corr kdtree --opt index
hints bounded $H --corr bounded
hints table $H --corr table_exact
hints table+reuse $H --corr table_exact --opt reuse
hints table+lowlevel $H --corr table_exact --opt lowlevel
hints table+simd $H --corr table_exact --opt simd
hints table+fastpath $H --corr table_exact --opt fastpath
hints table+index $H --corr table_exact --opt index
hints table+exact_options $H --corr table_exact --opt reuse,lowlevel,index
hints table+all $H --corr table_exact --opt reuse,lowlevel,index,fastpath
hints table+exact_simd $H --corr table_exact --opt reuse,simd,index
hints table+all_simd $H --corr table_exact --opt reuse,simd,index,fastpath
hints table+simd+coords $H --corr table_exact --opt simd,coords
hints table+exact_simd+coords $H --corr table_exact --opt reuse,simd,index,coords
# hint trials in rank order (the first passing one is accepted): one after another, on 4 threads, with the early end
hints first $H --corr table_exact --opt first
hints first+threads4 $H --corr table_exact --opt first --hint-threads 4
hints first+threads4+earlystop $H --corr table_exact --opt first,earlystop --hint-threads 4
hints threads4 $H --corr table_exact --hint-threads 4
search kdtree $H --corr kdtree
search kdtree+index $H --corr kdtree --opt index
search kdtree+reuse $H --corr kdtree --opt reuse
search kdtree+lowlevel $H --corr kdtree --opt lowlevel
search table $H --corr table_exact
search table+index $H --corr table_exact --opt index
search table+exact_options $H --corr table_exact --opt reuse,lowlevel,index
search table+simd $H --corr table_exact --opt simd
search table+exact_simd $H --corr table_exact --opt reuse,simd,index
search table+simd+coords $H --corr table_exact --opt simd,coords
track kdtree --corr kdtree
track kdtree+reuse --corr kdtree --opt reuse
track kdtree+lowlevel --corr kdtree --opt lowlevel
track kdtree+simd --corr kdtree --opt simd
track kdtree+schedule --corr kdtree --opt schedule
track table --corr table_exact
track table+reuse --corr table_exact --opt reuse
track table+lowlevel --corr table_exact --opt lowlevel
track table+simd --corr table_exact --opt simd
track table+schedule --corr table_exact --opt schedule
track table+exact_options --corr table_exact --opt reuse,lowlevel
track table+all --corr table_exact --opt reuse,lowlevel,schedule
track table+exact_simd --corr table_exact --opt reuse,simd
track table+all_simd --corr table_exact --opt reuse,simd,schedule
track table+simd+coords --corr table_exact --opt simd,coords
track table+exact_simd+coords --corr table_exact --opt reuse,simd,coords
