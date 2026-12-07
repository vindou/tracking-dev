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
    hints before_kdtree "$BASE/trk_hint_eval"
    hints before_table_exact "$BASE/trk_hint_eval" --corr table_exact
    search before_kdtree "$BASE/trk_hint_eval"
    search before_table_exact "$BASE/trk_hint_eval" --corr table_exact
fi
# one option at a time on the KD-tree (the port) and on the exact table, then combined
hints kdtree $H
hints kdtree+reuse $H --opt reuse
hints kdtree+cache $H --opt cache
hints kdtree+lowlevel $H --opt lowlevel
hints kdtree+simd $H --opt simd
hints kdtree+fastpath $H --opt fastpath
hints kdtree+anderson $H --opt anderson
hints kdtree+index $H --opt index
hints bounded $H --corr bounded
hints bounded+cache $H --corr bounded --opt cache
hints table $H --corr table_exact
hints table+reuse $H --corr table_exact --opt reuse
hints table+cache $H --corr table_exact --opt cache
hints table+lowlevel $H --corr table_exact --opt lowlevel
hints table+simd $H --corr table_exact --opt simd
hints table+fastpath $H --corr table_exact --opt fastpath
hints table+anderson $H --corr table_exact --opt anderson
hints table+index $H --corr table_exact --opt index
hints table+exact_options $H --corr table_exact --opt reuse,lowlevel,index
hints table+all $H --corr table_exact --opt reuse,lowlevel,index,fastpath
hints table+exact_simd $H --corr table_exact --opt reuse,simd,index
hints table+all_simd $H --corr table_exact --opt reuse,simd,index,fastpath
# data layout experiments on top of simd
hints table+simd+coords $H --corr table_exact --opt simd,coords
hints table+simd+gather $H --corr table_exact --opt simd,gather
hints table+simd+sort $H --corr table_exact --opt simd,sort
hints table+simd+layout $H --corr table_exact --opt simd,coords,gather,sort
hints table+exact_layout $H --corr table_exact --opt reuse,simd,index,coords,gather,sort
hints table+all_layout $H --corr table_exact --opt reuse,simd,index,fastpath,coords,gather,sort
hints table+exact_simd+coords $H --corr table_exact --opt reuse,simd,index,coords
hints table+exact_simd+coords+gather $H --corr table_exact --opt reuse,simd,index,coords,gather
# hint trials in rank order (the first passing one is accepted): one after another, on 4 threads, with the early end
hints first $H --corr table_exact --opt first
hints first+threads4 $H --corr table_exact --opt first --hint-threads 4
hints first+threads4+earlystop $H --corr table_exact --opt first,earlystop --hint-threads 4
hints threads4 $H --corr table_exact --hint-threads 4
search kdtree $H
search kdtree+index $H --opt index
search kdtree+reuse $H --opt reuse
search kdtree+cache $H --opt cache
search kdtree+lowlevel $H --opt lowlevel
search table $H --corr table_exact
search table+index $H --corr table_exact --opt index
search table+exact_options $H --corr table_exact --opt reuse,lowlevel,index
search table+simd $H --corr table_exact --opt simd
search table+exact_simd $H --corr table_exact --opt reuse,simd,index
search table+simd+coords $H --corr table_exact --opt simd,coords
search table+simd+layout $H --corr table_exact --opt simd,coords,gather,sort
search table+exact_layout $H --corr table_exact --opt reuse,simd,index,coords,gather,sort
track kdtree
track kdtree+reuse --opt reuse
track kdtree+cache --opt cache
track kdtree+lowlevel --opt lowlevel
track kdtree+simd --opt simd
track kdtree+schedule --opt schedule
track kdtree+anderson --opt anderson
track table --corr table_exact
track table+reuse --corr table_exact --opt reuse
track table+cache --corr table_exact --opt cache
track table+lowlevel --corr table_exact --opt lowlevel
track table+simd --corr table_exact --opt simd
track table+schedule --corr table_exact --opt schedule
track table+exact_options --corr table_exact --opt reuse,lowlevel
track table+all --corr table_exact --opt reuse,lowlevel,schedule
track table+exact_simd --corr table_exact --opt reuse,simd
track table+all_simd --corr table_exact --opt reuse,simd,schedule
track table+simd+coords --corr table_exact --opt simd,coords
track table+simd+gather --corr table_exact --opt simd,gather
track table+simd+sort --corr table_exact --opt simd,sort
track table+simd+layout --corr table_exact --opt simd,coords,gather,sort
track table+exact_layout --corr table_exact --opt reuse,simd,coords,gather,sort
track table+all_layout --corr table_exact --opt reuse,simd,schedule,coords,gather,sort
track table+exact_simd+coords --corr table_exact --opt reuse,simd,coords
track table+exact_simd+coords+gather --corr table_exact --opt reuse,simd,coords,gather
