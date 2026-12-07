#!/usr/bin/env python3
"""Tables of the ICP benchmark (tools/icp_bench_run.sh).   icp_bench_table.py DIR

Per variant NAME the folder holds, for the repeats r = 1, 2, ...:
  NAME_hints_r.log / NAME_search_r.log / NAME_track_r.log   the counters of the kernel ("KERNEL kind=..."), "TRACK ..."
  NAME_hints_cycles_r.csv / NAME_search_cycles_r.csv         one line per cycle
  NAME_hints.csv / NAME_search.csv / NAME_track.csv          the results (last repeat)
Times are those of the fastest repeat. Verdicts: correct = within 10 mm and 10 degrees of the true pose. A variant is
compared with the first variant of its table that has the same kind of result (the reference): "identical" means the
same verdict and the same pose (to 1e-6) in every scene. Needs only the Python standard library."""
import csv
import glob
import os
import statistics as st
import sys

HINTS = ["before_kdtree", "kdtree", "kdtree+reuse", "kdtree+cache", "kdtree+lowlevel", "kdtree+simd", "kdtree+index", "kdtree+fastpath",
         "kdtree+anderson", "bounded", "bounded+cache", "before_table_exact", "table", "table+reuse", "table+cache",
         "table+lowlevel", "table+simd", "table+index", "table+fastpath", "table+anderson", "table+exact_options", "table+all",
         "table+exact_simd", "table+all_simd", "table+simd+coords", "table+simd+gather", "table+simd+sort", "table+simd+layout", "table+exact_layout", "table+all_layout", "table+exact_simd+coords", "table+exact_simd+coords+gather"]
ORDER = ["first", "first+threads4", "first+threads4+earlystop", "threads4"]
SEARCH = ["before_kdtree", "kdtree", "kdtree+index", "kdtree+reuse", "kdtree+cache", "kdtree+lowlevel", "before_table_exact",
          "table", "table+index", "table+exact_options", "table+simd", "table+exact_simd", "table+simd+coords", "table+simd+layout", "table+exact_layout"]
TRACK = ["kdtree", "kdtree+reuse", "kdtree+cache", "kdtree+lowlevel", "kdtree+simd", "kdtree+schedule", "kdtree+anderson", "table",
         "table+reuse", "table+cache", "table+lowlevel", "table+simd", "table+schedule", "table+exact_options", "table+all",
         "table+exact_simd", "table+all_simd", "table+simd+coords", "table+simd+gather", "table+simd+sort", "table+simd+layout", "table+exact_layout", "table+all_layout", "table+exact_simd+coords", "table+exact_simd+coords+gather"]


def fields(line):
    return {k: v for k, v in (t.split("=", 1) for t in line.split()[1:])}


def logs(d, name, what, kind):
    """The counters of each repeat: the KERNEL line of the kind (or the TRACK line)."""
    out = []
    for f in sorted(glob.glob(f"{d}/{name}_{what}_[0-9]*.log")):
        for line in open(f):
            if line.startswith("KERNEL") and f"kind={kind}" in line or kind == "TRACK" and line.startswith("TRACK"):
                out.append(fields(line))
    return out


def best(runs, key="us_per_call"):
    return min(runs, key=lambda r: float(r[key])) if runs else None


def cycles(d, name, what, pick):
    """Median over the cycles pick() keeps, the fastest repeat."""
    med = []
    for f in sorted(glob.glob(f"{d}/{name}_{what}_cycles_[0-9]*.csv")):
        v = [float(c["solve_ms"]) for c in csv.DictReader(open(f)) if pick(c)]
        if v:
            med.append(st.median(v))
    return min(med) if med else float("nan")


def verdict(r, hints):
    if r["valid"] == "0" or (hints and r["by_hint"] != "1"):
        return "none"
    return "correct" if float(r["err_mm"]) < 10 and float(r["err_deg"]) < 10 else "wrong"


def results(d, name, what):
    f = f"{d}/{name}_{what}.csv"
    if not os.path.exists(f):
        return None
    return {r["scene"]: r for r in csv.DictReader(open(f))}


def compare(rows, ref, hints):
    v = [verdict(r, hints) for r in rows.values()]
    changed = moved = 0
    worst = 0.0
    for k, r in rows.items():
        a = ref[k]
        if verdict(a, hints) != verdict(r, hints):
            changed += 1
        elif verdict(r, hints) != "none":
            dd = max(abs(float(a[c]) - float(r[c])) for c in ("px", "py", "pz", "qw", "qx", "qy", "qz"))
            worst = max(worst, dd)
            moved += dd > 1e-6
    same = "identical" if not changed and not moved else f"verdict changed in {changed}, pose moved in {moved} (largest {worst:.1e})"
    return f"{v.count('correct'):4d} /{v.count('wrong'):3d} /{v.count('none'):4d}", same


def kernel_cols(k, ref):
    us = float(k["us_per_call"])
    q, h = float(k["queries"]), float(k["cache_hits"])
    return (f"{us:8.1f} {ref / us:5.2f}x {float(k['iterations_per_call']):6.2f} {float(k['passes_per_call']):6.2f} "
            f"{float(k['searches_per_call']):7.0f} {100 * h / q if q else 0:5.1f}")


def table(d, title, names, what, kind, pick, hints):
    rows = [(n, best(logs(d, n, what, kind)), results(d, n, what)) for n in names]
    rows = [r for r in rows if r[2] is not None]
    if not rows:
        return
    ref_res = rows[0][2]
    ref_us = next((float(k["us_per_call"]) for n, k, _ in rows if k), float("nan"))
    print(f"\n{title}")
    print(f"  {'variant':26s} {'us/ICP':>8s} {'':6s} {'iter':>6s} {'passes':>6s} {'search':>7s} {'kept%':>5s}   {'solve ms':>8s}   "
          f"correct/wrong/none   against {rows[0][0]}")
    for n, k, res in rows:
        kc = kernel_cols(k, ref_us) if k else " " * 44
        vc, same = compare(res, ref_res, hints)
        print(f"  {n:26s} {kc}   {cycles(d, n, what, pick):8.3f}   {vc}      {same}")


def track(d):
    rows = [(n, best(logs(d, n, "track", "track")), best(logs(d, n, "track", "TRACK"), "solve_ms_median")) for n in TRACK]
    rows = [r for r in rows if r[1]]
    if not rows:
        return
    ref_us = float(rows[0][1]["us_per_call"])
    print("\ntrack state on synthetic sequences: the ICP of every cycle")
    print(f"  {'variant':26s} {'us/ICP':>8s} {'':6s} {'iter':>6s} {'passes':>6s} {'search':>7s} {'kept%':>5s}   solve ms median / 99 %   "
          f"valid / cycles, not in track   error mm, deg (median / 99 %)")
    for n, k, t in rows:
        print(f"  {n:26s} {kernel_cols(k, ref_us)}   {float(t['solve_ms_median']):7.3f} /{float(t['solve_ms_p99']):7.3f}        "
              f"{t['valid']} / {t['cycles']}, {t['not_track']:>3s}          {float(t['err_mm_median']):.3f} / {float(t['err_mm_p99']):.3f}, "
              f"{float(t['err_deg_median']):.3f} / {float(t['err_deg_p99']):.3f}")


def main():
    d = sys.argv[1]
    by_hint = lambda c: c["by_hint"] == "1" and c["valid"] == "1"   # noqa: E731
    print("us/ICP: time in the ICP call; iter, passes, search: iterations, correspondence passes and nearest-neighbour searches per "
          "call; kept%: share of the queries answered without a search (cache); solve ms: median of the solver stage of a cycle")
    table(d, "hint trials (the cycle that tries the hypotheses of a scene; solve ms over the cycles accepted from a hypothesis)", HINTS,
          "hints", "hint", by_hint, True)
    table(d, "hint trials in rank order, and on 4 threads (us/ICP is per call on its own thread)", ORDER, "hints", "hint", by_hint, True)
    table(d, "one search round without time slicing (solve ms: the whole round)", SEARCH, "search", "search", lambda c: True, False)
    track(d)
    k = best(logs(d, "table", "hints", "hint"))
    if k:
        print(f"\nexact table: {float(k['table_mb']):.1f} MB, cells of {float(k['table_cell_mm']):.2f} mm, {float(k['table_first']):.1f} "
              f"points per list, {100 * float(k['table_tree_share']):.2f} % of the cells answered by the tree")


if __name__ == "__main__":
    main()
