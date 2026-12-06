"""Figures of the Beckmann-transport experiment (flow/BTM.md), from the files the runs wrote.

    python -m flow.btm_plots [--runs flow/runs] [--out flow/btm_figs]

Reads flow/runs/btm_toy/atoms5.json, flow/runs/<run>/log.jsonl, flow/runs/btm_eval/controlled.json with its .npz files
and flow/runs/btm_eval/pipeline_*.json; a figure whose inputs are missing is skipped."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# categorical slots in fixed order (validated palette of the charting guide), text in neutral inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight"})


def log(run):
    p = Path(run) / "log.jsonl"
    return [json.loads(l) for l in open(p)] if p.exists() else None


def fig_toy(runs, out):
    p = runs / "btm_toy/atoms5.json"
    if not p.exists():
        return
    r = json.load(open(p))
    w = np.array(r["weights"])
    rows = [("target", w), ("flow, linear", r["runs"]["afm_linear"]["tau6"]["share"]), ("flow, quadratic", r["runs"]["afm_quad"]["tau6"]["share"]),
            ("map x 1", r["runs"]["btm"]["T1"]["share"]), ("map x 3", r["runs"]["btm"]["T3"]["share"]), ("regression", r["runs"]["reg"]["T1"]["share"])]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), gridspec_kw={"width_ratios": [1.5, 1]})
    x, bw = np.arange(len(w)), 0.13
    for i, (name, s) in enumerate(rows):
        ax[0].bar(x + (i - 2.5) * bw, s, bw * 0.86, color="#9c9c9c" if i == 0 else C[i - 1], label=name)
    ax[0].set_xticks(x, [f"atom {i + 1}" for i in x])
    ax[0].set_ylabel("share of source samples")
    ax[0].legend(ncol=3, fontsize=8, loc="upper right")
    ax[0].grid(axis="x", visible=False)
    names = [("flow, linear", "afm_linear", "tau6"), ("flow, quadratic", "afm_quad", "tau6"), ("map x 1", "btm", "T1"), ("map x 3", "btm", "T3"), ("regression", "reg", "T1")]
    d = [r["runs"][k][s]["dist_mean"] for _, k, s in names]
    ax[1].barh(range(len(d)), d, 0.6, color=C[:len(d)])
    ax[1].set_yticks(range(len(d)), [n for n, _, _ in names])
    ax[1].invert_yaxis()
    ax[1].set_xscale("log")
    ax[1].set_xlabel("mean distance to the nearest atom (metric units)")
    ax[1].grid(axis="y", visible=False)
    fig.savefig(out / "toy_allocation.png")
    plt.close(fig)


def fig_convergence(runs, out, names):
    have = [(lab, log(runs / n)) for lab, n in names if log(runs / n)]
    if not have:
        return
    fig, ax = plt.subplots(1, 4, figsize=(13, 3))
    for i, (lab, L) in enumerate(have):
        s = [r["step"] for r in L]
        key = "transport" if "transport" in L[0] else "reg" if "reg" in L[0] else "afm"
        ax[0].plot(s, [r[key] for r in L], color=C[i], label=f"{lab}: {key}", linewidth=1.2)
        if "boundary" in L[0]:
            ax[1].plot(s, [r["boundary"] for r in L], color=C[i], label=f"{lab}: boundary", linewidth=1.2)
            ax[1].plot(s, [r["dF_rms"] for r in L], color=C[i], linestyle=":", label=f"{lab}: |dF| rms", linewidth=1.2)
        ax[2].plot(s, [r["grad_norm"] for r in L], color=C[i], label=lab, linewidth=1.0)
        v = [(r["step"], r.get("local1_hit_refined", r.get("local8_hit_refined"))) for r in L if "local1_hit_refined" in r or "local8_hit_refined" in r]
        ax[3].plot(*zip(*v), color=C[i], marker="o", markersize=4, label=lab)
    for a, t, logy in zip(ax, ("training loss", "boundary term, derivative size", "gradient norm before clipping", "held-out hit rate after refinement (local starts)"), (1, 1, 1, 0)):
        a.set_title(t, fontsize=9, loc="left")
        a.set_xlabel("step")
        if logy:
            a.set_yscale("log")
        a.legend(fontsize=7)
    fig.savefig(out / "convergence.png")
    plt.close(fig)


def fig_start_to_end(runs, out, solvers):
    """Median rotation error after the solve against the rotation error of the start, before and after refinement."""
    base = runs / "btm_eval"
    have = [(lab, np.load(base / f"controlled_{k}.npz")) for lab, k in solvers if (base / f"controlled_{k}.npz").exists()]
    if not have:
        return
    edges = np.array([0, 15, 30, 45, 60, 75, 90, 120, 150, 180.01])
    mid = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(2, 3, figsize=(12, 6), sharex="col")
    for col, (starts, title) in enumerate((("local", "local starts"), ("haar", "uniform rotations"), ("deploy", "starts of the inference"))):
        for i, (lab, A) in enumerate(have):
            r0, er, fr, fp = (A[f"{starts}_{k}"].ravel() for k in ("r0", "er", "fr", "fp"))
            med = [np.median(er[(r0 >= lo) & (r0 < hi)]) if ((r0 >= lo) & (r0 < hi)).sum() > 20 else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
            hit = [np.mean(((fr < 10) & (fp < 10))[(r0 >= lo) & (r0 < hi)]) if ((r0 >= lo) & (r0 < hi)).sum() > 20 else np.nan for lo, hi in zip(edges[:-1], edges[1:])]
            ax[0, col].plot(mid, med, color=C[i], marker="o", markersize=3, label=lab)
            ax[1, col].plot(mid, hit, color=C[i], marker="o", markersize=3, label=lab)
        ax[0, col].plot([0, 180], [0, 180], color="#9c9c9c", linewidth=0.8, linestyle="--")
        ax[0, col].set_title(title, fontsize=9, loc="left")
        ax[0, col].set_yscale("log")
        ax[1, col].set_xlabel("rotation error of the start (degrees)")
    ax[0, 0].set_ylabel("median rotation error after the solve (degrees)")
    ax[1, 0].set_ylabel("within 10 degrees / 10 mm after refinement")
    ax[0, 0].legend(fontsize=7)
    fig.savefig(out / "start_to_end.png")
    plt.close(fig)


def fig_diversity(runs, out, solvers):
    """How many distinct poses the 32 hypotheses of one position end in, and how many of them are right."""
    p = runs / "btm_eval/controlled.json"
    if not p.exists():
        return
    r = json.load(open(p))
    have = [(lab, r[k]) for lab, k in solvers if k in r]
    if not have:
        return
    fig, ax = plt.subplots(1, 3, figsize=(11, 3))
    y = np.arange(len(have))
    for a, key, title in zip(ax, ("groups_mean", "hit_refined", "any_refined"),
                             ("distinct end poses of 32 starts (15 mm / 15 degrees)", "hypotheses within 10 degrees / 10 mm after refinement", "scenes with at least one such hypothesis")):
        v = [h["deploy"][key] for _, h in have]
        a.barh(y, v, 0.6, color=[C[i % 8] for i in range(len(have))])
        for yi, vi in zip(y, v):
            a.text(vi, yi, f" {vi:.2f}" if vi < 2 else f" {vi:.1f}", va="center", fontsize=8, color=INK2)
        a.set_yticks(y, [lab for lab, _ in have] if a is ax[0] else [""] * len(have))
        a.invert_yaxis()
        a.set_title(title, fontsize=9, loc="left")
        a.grid(axis="y", visible=False)
    fig.savefig(out / "diversity.png")
    plt.close(fig)


def fig_accuracy_cost(runs, out, groups):
    """Hit rate after refinement against network evaluations per hypothesis (controlled), one line per model."""
    p = runs / "btm_eval/controlled.json"
    if not p.exists():
        return
    r = json.load(open(p))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for a, starts, title in zip(ax, ("local", "deploy"), ("local starts: hypotheses within 10 degrees / 10 mm after refinement", "starts of the inference: the same")):
        for i, (lab, keys) in enumerate(groups):
            pts = sorted((r[k]["nfe"], r[k][starts]["hit_refined"]) for k in keys if k in r)
            if pts:
                a.plot(*zip(*pts), color=C[i], marker="o", markersize=5, label=lab)
        a.set_xscale("log", base=2)
        a.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
        a.set_xlabel("network evaluations per hypothesis")
        a.set_title(title, fontsize=9, loc="left")
    ax[0].legend(fontsize=7)
    fig.savefig(out / "accuracy_evaluations.png")
    plt.close(fig)


def fig_pipeline(runs, out, rows):
    """Correct poses through the tracker of every run (dots: seeds), per evaluation set."""
    sets = [(s, json.load(open(runs / f"btm_eval/pipeline_{s}.json"))) for s in ("eval2", "eval3") if (runs / f"btm_eval/pipeline_{s}.json").exists()]
    if not sets:
        return
    fig, ax = plt.subplots(1, 2 * len(sets), figsize=(6.5 * len(sets), 0.36 * len(rows) + 1.2), sharey=True)
    ax = np.atleast_1d(ax)
    for j, (s, r) in enumerate(sets):
        for m, (key, title) in enumerate((("correct", f"{s}: correct poses of 1,600"), ("wrong", f"{s}: wrong accepted poses"))):
            a = ax[2 * j + m]
            for i, (lab, pat) in enumerate(rows):
                v = [x[key] for k, x in r.items() if k.replace("eval_", "").rsplit("_s", 1)[0] == pat]
                if v:
                    a.scatter(v, [i] * len(v), s=22, color=C[0] if i == 0 else C[1], zorder=3)
                    a.plot([min(v), max(v)], [i, i], color=C[0] if i == 0 else C[1], linewidth=1.5)
            a.set_yticks(range(len(rows)), [lab for lab, _ in rows])
            a.set_title(title, fontsize=9, loc="left")
            a.grid(axis="y", visible=False)
        ax[2 * j].invert_yaxis()
    fig.savefig(out / "pipeline.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="flow/runs")
    ap.add_argument("--out", default="flow/btm_figs")
    ap.add_argument("--spec", default="flow/btm_figs/spec.json", help="which runs and solvers go into which figure")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.load(open(a.spec))
    fig_toy(runs, out)
    fig_convergence(runs, out, spec["convergence"])
    fig_start_to_end(runs, out, spec["start_to_end"])
    fig_diversity(runs, out, spec["diversity"])
    fig_accuracy_cost(runs, out, spec["accuracy"])
    fig_pipeline(runs, out, spec["pipeline"])
    print(sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
