"""The engines of the inference process against PyTorch on the same inputs. trk_flow --dump writes, per scene, the
inputs and outputs of every engine (flow/deploy/trk_flow.cpp); this file runs the model on those inputs.

    python -m flow.evaluation.replay --dump FILE --eval flow/data/eval_NAME [--model M] [--act tanh_gelu] [--pose-steps 2]
                          [--stage1-steps 2] [--refine-steps 3]      (the steps of the engines that wrote the dump)

It prints how far the engine outputs are from PyTorch's, stage by stage, and writes <eval>/hints.bin from PyTorch's
outputs on the positions and point sets the inference process used, for the tracker (flow/evaluation/remote_eval.sh with
SKIP_REMOTE=1, or trk_hint_eval). The engine's own hints of the same run and these then differ only in the
arithmetic of the pose stage, the refinement and the verifier (and in --pose-steps, --act, --model, if they are
not those of the engines): the random numbers, the cloud, the seeds and the positions are the same."""
import argparse
import json
import struct

import numpy as np
import torch

from ..core import geom, model, rig as rigmod, verifier as V
from ..reference import propose

K1, NP, CENTERS, ORIENT = propose.K1, model.N_POINTS, propose.CENTERS, propose.ORIENT      # the sizes of the record trk_flow --dump writes
K2 = CENTERS * ORIENT
RECORD = np.dtype([("head", "<i4", 3), ("nreal", "<i4", K1), ("seeds", "<f4", (K1, 3)), ("of", "<f4", K1), ("cen", "<f4", (CENTERS, 3)),
                   ("pts1", "<f4", (K1, NP, 3)), ("cam1", "<f4", (K1, NP)), ("q1", "<f4", (K1, 4)), ("p1", "<f4", (K1, 3)),
                   ("pts2", "<f4", (CENTERS, NP, 3)), ("cam2", "<f4", (CENTERS, NP)), ("qa", "<f4", (K2, 4)), ("pa", "<f4", (K2, 3)),
                   ("qb", "<f4", (K2, 4)), ("pb", "<f4", (K2, 3)), ("logit", "<f4", K2)])


def diff(q, p, q2, p2):
    """Rotation (degrees) and position (mm) between two sets of poses."""
    d = (torch.as_tensor(q) * torch.as_tensor(q2)).sum(-1).abs().clamp(max=1.0)
    return (2 * torch.acos(d)).rad2deg().cpu().numpy(), ((torch.as_tensor(p) - torch.as_tensor(p2)).norm(dim=-1) * 1000).cpu().numpy()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--eval", required=True, help="result folder: hints.bin and replay.json are written here")
    ap.add_argument("--model", default=propose.MODEL)
    ap.add_argument("--act", default="", choices=["", "tanh_gelu"])
    ap.add_argument("--pose-steps", type=int, default=propose.SOLVER_STEPS)
    ap.add_argument("--stage1-steps", type=int, default=propose.STAGE1_STEPS)
    ap.add_argument("--refine-steps", type=int, default=propose.REFINE_STEPS)
    ap.add_argument("--hints", type=int, default=propose.N_HINTS)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    net, ver, table = propose.load(dev, a.model)
    if a.act:
        model.set_activation(net, a.act)
    rig = rigmod.Rig()
    Q0 = torch.from_numpy(propose.orientations(ORIENT)[0].astype(np.float32)).to(dev)
    D = np.memmap(propose.ROOT / a.dump, RECORD, "r")
    to = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    acc = {k: [] for k in ("s1_mm", "s1_of", "flow_deg", "flow_mm", "ref_deg", "ref_mm", "refonly_deg", "refonly_mm", "ref32_deg", "ref32_mm", "score", "scoreonly", "good")}
    flips = flips_only = hyp = same_pos = with_s1 = 0
    blobs, counts = [], []
    for r in D:
        ns, nc = int(r["head"][0]), int(r["head"][1])
        if ns > 0:          # position stage: end positions and object shares against the engine's
            X, c, q = to(r["pts1"][:ns]), to(r["cam1"][:ns]), to(r["q1"][:ns])
            q1, p1 = model.generate(net, table, X, c, q, torch.zeros(ns, 3, device=dev), a.stage1_steps, solver="euler")
            ok = torch.arange(NP, device=dev)[None] < to(r["nreal"][:ns])[:, None]
            seg = model.field(net, table, X, c, q1, p1, 0.0)[1]
            of = (((seg > 0) & ok).float().sum(1) / ok.float().sum(1).clamp_min(1)).cpu().numpy()
            acc["s1_mm"].append(((p1 - to(r["p1"][:ns])).norm(dim=-1) * 1000).cpu().numpy())
            acc["s1_of"].append(np.abs(of - r["of"][:ns]))
            e = p1.cpu().numpy().astype(np.float64) + r["seeds"][:ns]
            cl = []
            for i in np.argsort(-of, kind="stable"):
                for g in cl:
                    if np.linalg.norm(e[i] - e[g[0]]) < propose.CENTER_TOL:
                        g.append(i)
                        break
                else:
                    cl.append([i])
            cl.sort(key=lambda g: -sum(of[j] for j in g))
            cen_t = np.stack([np.average(e[g], axis=0, weights=of[g] + 1e-3) for g in cl[:CENTERS]])
            with_s1 += 1
            same_pos += len(cen_t) == nc and all(np.linalg.norm(cen_t - x, axis=1).min() < 0.005 for x in r["cen"][:nc])
        K = nc * ORIENT
        cen = r["cen"][:nc].astype(np.float64)
        rep = torch.arange(nc, device=dev).repeat_interleave(ORIENT)
        X, c = to(r["pts2"][:nc])[rep], to(r["cam2"][:nc])[rep]
        qa, pa, qb, pb, lg = (to(r[k][:K]) for k in ("qa", "pa", "qb", "pb", "logit"))
        qt, pt = model.generate(net, table, X, c, Q0.repeat(nc, 1), torch.zeros(K, 3, device=dev), a.pose_steps, solver="euler")
        qr, pr = V.icp(table, X, qt, pt, iters=a.refine_steps)
        st = torch.sigmoid(ver(table, X, c, qr, pr))
        se = torch.sigmoid(lg)
        for k, v in zip(("flow_deg", "flow_mm"), diff(qt, pt, qa, pa)):
            acc[k].append(v)
        for k, v in zip(("ref_deg", "ref_mm"), diff(qr, pr, qb, pb)):
            acc[k].append(v)
        for k, v in zip(("refonly_deg", "refonly_mm"), diff(*V.icp(table, X, qa, pa, iters=a.refine_steps), qb, pb)):     # the refinement engine alone
            acc[k].append(v)
        for k, v in zip(("ref32_deg", "ref32_mm"), diff(*V.icp(table, X, qa, pa, iters=a.refine_steps, export=True), qb, pb)):     # against the float32 form of the graph
            acc[k].append(v)
        so = torch.sigmoid(ver(table, X, c, qb, pb))                                                # the verifier engine alone
        acc["score"].append((st - se).abs().cpu().numpy())
        acc["scoreonly"].append((so - se).abs().cpu().numpy())
        acc["good"].append(torch.stack([st >= propose.MIN_SCORE, se >= propose.MIN_SCORE], 1).cpu().numpy())
        flips += int(((st >= propose.MIN_SCORE) != (se >= propose.MIN_SCORE)).sum())
        flips_only += int(((so >= propose.MIN_SCORE) != (se >= propose.MIN_SCORE)).sum())
        hyp += K
        # the hints of PyTorch's outputs (flow.reference.propose)
        q, p, score = qr.cpu().numpy().astype(np.float64), pr.cpu().numpy().astype(np.float64) + cen[rep.cpu().numpy()], st.cpu().numpy()
        R = geom.qmat(torch.from_numpy(q)).numpy()
        T = np.tile(np.eye(4), (K, 1, 1))
        T[:, :3, :3] = R
        T[:, :3, 3] = p - R @ rig.centroid
        sel = propose.hint_order({"groups": propose.group(q, p, -score), "score": score, "min_score": propose.MIN_SCORE}, a.hints)
        counts.append(len(sel))
        blobs.append(np.concatenate([T[sel].reshape(-1), np.zeros(16 * (a.hints - len(sel)))]))
    ev = propose.ROOT / a.eval
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / "hints.bin", "wb") as f:
        f.write(b"TRKHINTS" + struct.pack("<III", 1, len(counts), a.hints))
        for n, b in zip(counts, blobs):
            f.write(struct.pack("<I", n) + b.astype("<f8").tobytes())
    cat = {k: np.concatenate(v) for k, v in acc.items() if v}
    q = lambda k, m=slice(None): [round(float(x), 4) for x in np.percentile(cat[k][m], [50, 90, 99, 100])] if len(cat[k][m]) else []
    both, any_ = cat["good"].all(1), cat["good"].any(1)
    out = {"scenes": len(counts), "hypotheses": hyp, "pose_steps": a.pose_steps, "act": a.act or "as trained", "model": a.model,
           "position_stage_end_mm_p50_p90_p99_max": q("s1_mm"), "object_share_diff_p50_p90_p99_max": q("s1_of"),
           "scenes_with_the_same_positions": [same_pos, with_s1],
           "pose_stage_deg": q("flow_deg"), "pose_stage_mm": q("flow_mm"),
           "after_refinement_deg": q("ref_deg"), "after_refinement_mm": q("ref_mm"),
           "after_refinement_over_2deg_or_2mm": round(float(np.mean((cat["ref_deg"] > 2) | (cat["ref_mm"] > 2))), 4),
           "refinement_engine_alone_deg": q("refonly_deg"), "refinement_engine_alone_mm": q("refonly_mm"),
           "refinement_engine_alone_over_2deg_or_2mm": round(float(np.mean((cat["refonly_deg"] > 2) | (cat["refonly_mm"] > 2))), 4),
           "refinement_engine_against_float32_graph_deg": q("ref32_deg"), "refinement_engine_against_float32_graph_mm": q("ref32_mm"),
           "passing_hypotheses_pytorch_engine_both": [int(cat["good"][:, 0].sum()), int(cat["good"][:, 1].sum()), int(both.sum())],
           "passing_in_both_after_refinement_deg": q("ref_deg", both), "passing_in_both_after_refinement_mm": q("ref_mm", both),
           "passing_in_either_refinement_engine_alone_deg": q("refonly_deg", any_), "passing_in_either_refinement_engine_alone_mm": q("refonly_mm", any_),
           "score_diff": q("score"), "decisions_changed": [flips, hyp],
           "verifier_engine_alone_score_diff": q("scoreonly"), "verifier_engine_alone_decisions_changed": [flips_only, hyp]}
    json.dump(out, open(ev / "replay.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
