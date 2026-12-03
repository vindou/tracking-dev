"""Evaluation of the Beckmann-transport experiment (flow/btm.py, flow/BTM.md).

    python -m flow.evaluate_btm controlled --out flow/runs/btm_eval/controlled.json fm:2 fm:1 btm=flow/runs/btm_map/model.pt:1 ...
    python -m flow.evaluate_btm pipeline --ref flow/data/eval_A flow/data/eval_B ... [--json out.json]

controlled   Pose-stage solvers on the held-out scenes of the training data (the first 512), from three kinds of start
             (btm.controlled): errors before and after the refinement, hit rates, best hypothesis, spread of the
             hypotheses, by start rotation error, and the time of one call for 128 hypotheses. A solver is
               fm:N                    the frozen flow-matching model, N Euler steps (the baseline)
               NAME=CHECKPOINT:N[:H]   a checkpoint of flow.train_btm (N applications of the map, or N Euler steps of
                                       size H of the autonomous flow) or of flow.fewstep distill (N steps)
pipeline     Result folders of flow.propose + trk_hint_eval on the same scenes (first = reference): correct / wrong /
             none through the tracker with the paired sign test of flow.compare, by kind of scene, and what
             flow.propose recorded against the truth (share of scenes with a hypothesis within 15 mm / 15 degrees,
             best hypothesis, hypotheses handed to the tracker, network time); with hyp.pkl (flow.propose --dump) also
             what the verifier did with the individual hypotheses."""
import argparse
import copy
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from . import btm, geom, model, train


def make_solver(spec, frozen, table, dev):
    """(pts, cam, q, p) -> q, p, a name, and the network evaluations per hypothesis."""
    if spec.startswith("fm:"):
        n = int(spec[3:])
        return (lambda X, c, q, p: model.generate(frozen, table, X, c, q, p, n, solver="euler")), f"fm euler x {n}", n
    name, rest = spec.split("=")
    part = rest.split(":")
    path, n, h = part[0], int(part[1]), float(part[2]) if len(part) > 2 else 0.0
    ck = torch.load(path, map_location=dev)
    if ck.get("kind") in btm.KINDS:
        net, ck = btm.load_net(path, dev)
        return btm.solver(net, ck, table, n, h)[0], name, n
    student = copy.deepcopy(frozen)
    student.load_state_dict(ck["model"])
    student.eval()
    return (lambda X, c, q, p: model.generate(student, table, X, c, q, p, n, solver="euler")), name, n


@torch.no_grad()
def call_ms(solve, table, d, dev, reps=30):
    """Median time of one call for 128 hypotheses (four point sets of 512, 32 starts each), GPU synchronised."""
    b = btm.batch(d, torch.arange(4), dev)
    rep = torch.arange(4, device=dev).repeat_interleave(32)
    X, c, q, p = b["P"][rep], b["cam"][rep], geom.qrand(128, dev), torch.zeros(128, 3, device=dev)
    ts = []
    for i in range(reps + 5):
        t0 = time.perf_counter()
        solve(X, c, q, p)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts.append(1e3 * (time.perf_counter() - t0))
    return float(np.median(ts[5:]))


def controlled(a):
    dev = torch.device(a.device)
    table = torch.from_numpy(np.load(a.table)).to(dev)
    d = train.load(a.data)
    frozen = model.load(a.model, dev)
    idx = torch.arange(a.val)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out)) if out.exists() else {}
    for spec in a.solvers:
        solve, name, nfe = make_solver(spec, frozen, table, dev)
        key = spec if "=" not in spec else name + ":" + ":".join(spec.split("=")[1].split(":")[1:])      # NAME:N[:H]
        r = {"spec": spec, "nfe": nfe, "ms_128": call_ms(solve, table, d, dev)}
        arrays = {}
        for starts in ("local", "haar", "deploy"):
            r[starts], A = btm.controlled(solve, table, d, idx, dev, starts, frozen=frozen)
            if a.arrays:
                arrays.update({f"{starts}_{k}": v.numpy().astype(np.float32) for k, v in A.items()})
        res[key] = r
        if a.arrays:
            np.savez_compressed(out.with_name(out.stem + "_" + key.replace(":", "_").replace("/", "_") + ".npz"), **arrays)
        print(f"{key:22s} nfe {nfe}  {r['ms_128']:6.1f} ms  " + "  ".join(
            f"{s}: hit {r[s]['hit']:.3f} -> {r[s]['hit_refined']:.3f} any {r[s]['any_refined']:.3f} rot {r[s]['rot_p50']:.1f} pos {r[s]['pos_p50']:.1f}"
            + (f" groups {r[s]['groups_mean']:.1f}" if "groups_mean" in r[s] else "") for s in ("local", "haar", "deploy")), flush=True)
        json.dump(res, open(out, "w"), indent=1)


def folder(ev):
    """Verdicts and diagnostics of a result folder."""
    from .compare import load
    from .propose import MIN_SCORE
    ev = Path(ev)
    cat, v = load(ev)
    fl = np.load(ev / "flow.npz")
    r = {"cat": cat, "verdict": v, "any": fl["n_good"] > 0, "hinted": fl["first_good_rank"] >= 0, "first": fl["first_good_rank"] == 0,
         "n_hints": fl["n_hints"], "groups": fl["n_groups"], "best_mm": fl["best_mm"], "best_deg": fl["best_deg"],
         "center_ok": (fl["center_mm"] >= 0) & (fl["center_mm"] < 20), "ms": 1e3 * fl["t_flow"]}
    if (ev / "hyp.pkl").exists():
        meta = np.load(ev / "meta.npz")
        from .scene import Rig
        cen = Rig().centroid
        acc = np.zeros(4)           # hypotheses, accepted, good, good and accepted
        for h, T in zip(pickle.load(open(ev / "hyp.pkl", "rb")), meta["T"]):
            if "score" not in h or len(h["q"]) == 0:
                continue
            c = T[:3, :3] @ cen + T[:3, 3]
            ep = np.linalg.norm(h["p"] - c, axis=1) * 1000
            er = np.array([geom.rot_angle_deg(Th[:3, :3], T[:3, :3]) for Th in h["T"]])
            good, ok = (ep < 10) & (er < 10), h["score"] >= MIN_SCORE
            acc += [len(ep), ok.sum(), good.sum(), (good & ok).sum()]
        r["hyp"] = {"per_scene": acc[0] / len(cat), "accepted_share": acc[1] / acc[0], "good_share": acc[2] / acc[0],
                    "accepted_that_are_good": acc[3] / max(acc[1], 1), "good_that_are_accepted": acc[3] / max(acc[2], 1)}
    return r


def pipeline(a):
    from .compare import sign_test
    ref = folder(a.ref)
    kinds = list(dict.fromkeys(ref["cat"]))
    out = {}
    for ev in [a.ref] + a.folders:
        r = folder(ev)
        assert r["cat"] == ref["cat"], "different scenes"
        v, rv = np.array(r["verdict"]), np.array(ref["verdict"])
        good = r["best_mm"] >= 0
        s = {"correct": int((v == "correct").sum()), "wrong": int((v == "wrong").sum()), "none": int((v == "none").sum()),
             "gain": int(((rv != "correct") & (v == "correct")).sum()), "loss": int(((rv == "correct") & (v != "correct")).sum()),
             "wrong_fewer": int(((rv == "wrong") & (v != "wrong")).sum()), "wrong_more": int(((rv != "wrong") & (v == "wrong")).sum()),
             "by_kind": {k: [int(((v == x) & (np.array(r["cat"]) == k)).sum()) for x in ("correct", "wrong", "none")] for k in kinds},
             "any_hypothesis": float(r["any"].mean()), "any_in_hints": float(r["hinted"].mean()), "good_first": float(r["first"].mean()),
             "position_ok": float(r["center_ok"].mean()), "hints_mean": float(r["n_hints"].mean()), "no_hint": float((r["n_hints"] == 0).mean()),
             "groups_mean": float(r["groups"].mean()), "best_mm_p50": float(np.median(r["best_mm"][good])), "best_deg_p50": float(np.median(r["best_deg"][good])),
             "ms_p50": float(np.median(r["ms"]))}
        s["p_correct"], s["p_wrong"] = sign_test(s["gain"], s["loss"]), sign_test(s["wrong_fewer"], s["wrong_more"])
        if "hyp" in r:
            s["hyp"] = r["hyp"]
        out[Path(ev).name] = s
        print(f"{Path(ev).name:30s} {s['correct']:4d} / {s['wrong']:3d} / {s['none']:3d}   correct +{s['gain']} -{s['loss']} (p = {s['p_correct']:.3f})  "
              f"wrong -{s['wrong_fewer']} +{s['wrong_more']} (p = {s['p_wrong']:.3f})  any hyp {s['any_hypothesis']:.3f}  in hints {s['any_in_hints']:.3f}  "
              f"hints {s['hints_mean']:.2f}  best {s['best_deg_p50']:.2f} deg {s['best_mm_p50']:.2f} mm  net {s['ms_p50']:.0f} ms"
              + (f"  accepted {s['hyp']['accepted_share']:.3f} of which good {s['hyp']['accepted_that_are_good']:.3f}, good accepted {s['hyp']['good_that_are_accepted']:.3f}" if "hyp" in s else ""))
        print(" " * 31 + "  ".join(f"{k} {'/'.join(map(str, c))}" for k, c in s["by_kind"].items()))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("controlled")
    c.add_argument("solvers", nargs="+")
    c.add_argument("--out", default="flow/runs/btm_eval/controlled.json", help="results are added to this file")
    c.add_argument("--arrays", action="store_true", help="also write the errors of every hypothesis (one .npz per solver, for the figures)")
    c.add_argument("--model", default="flow/runs/flow/model.pt")
    c.add_argument("--data", default="flow/data/train")
    c.add_argument("--table", default="flow/data/table.npy")
    c.add_argument("--val", type=int, default=512)
    c.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p = sub.add_parser("pipeline")
    p.add_argument("folders", nargs="*")
    p.add_argument("--ref", required=True)
    p.add_argument("--json", default="")
    a = ap.parse_args()
    controlled(a) if a.cmd == "controlled" else pipeline(a)


if __name__ == "__main__":
    main()
