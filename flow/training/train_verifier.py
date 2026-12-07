"""Training of the verifier (flow/core/verifier.py).

Negatives and positives come from the pipeline itself (as MegaPose): outputs of the trained flow from the kinds of
start the inference uses, plus perturbed true poses, all refined with icp() and labelled by their error after
refinement.

   python -m flow.training.train_verifier --flow flow/checkpoints/flow.pt --run flow/runs/verifier"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..core import geom, model
from ..core.verifier import OK_DEG, OK_MM, Verifier, errors, icp, model_points
from . import train as T


@torch.no_grad()
def candidates(flow, table, P, cam, q1, p1, per_scene, g=None, flow_steps=4, refine_steps=None):
    """per_scene candidate poses for each scene, refined, with labels. A quarter are perturbed true poses; half are
    flow outputs from a uniformly random rotation at a centre 25 mm (sigma) from the truth, as the second stage of the
    inference; a quarter are flow outputs from the base around the truth. Returns rep [M], q, p, label, and the
    errors before the refinement."""
    B, dev = len(q1), q1.device
    rep = torch.arange(B, device=dev).repeat_interleave(per_scene)
    M = len(rep)
    kind = torch.arange(M, device=dev) % 4                                    # 0: truth + noise, 1, 2: far start, 3: base
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    q_far = geom.qrand(M, dev, g)
    q_base, p_base = model.sample_source(q1[rep], p1[rep], g)
    qs = torch.where((kind == 3)[:, None], q_base, q_far)
    ps = torch.where((kind == 3)[:, None], p_base, p1[rep] + rn(M, 3) * 0.025)
    qf, pf = model.generate(flow, table, P[rep], cam[rep], qs, ps, flow_steps, solver="euler")
    scale = torch.rand(M, 1, device=dev, generator=g)                          # spread of the perturbation: up to 12 deg, 12 mm
    qn = geom.qmul(q1[rep], model.qexp(rn(M, 3) * scale * 0.12))
    pn = p1[rep] + rn(M, 3) * scale * 0.007
    q0 = torch.where((kind == 0)[:, None], qn, qf)
    p0 = torch.where((kind == 0)[:, None], pn, pf)
    er0, ep0 = errors(q0, p0, q1[rep], p1[rep])
    q, p = icp(table, P[rep], q0, p0) if refine_steps is None else icp(table, P[rep], q0, p0, iters=refine_steps)
    er, ep = errors(q, p, q1[rep], p1[rep])
    return rep, q, p, ((er < OK_DEG) & (ep < OK_MM)).float(), (er0, ep0, er, ep)


def auc(score, label):
    order = torch.argsort(score)
    rank = torch.empty_like(order, dtype=torch.float)
    rank[order] = torch.arange(1, len(score) + 1, device=score.device, dtype=torch.float)
    n1, n0 = label.sum(), (1 - label).sum()
    return ((rank[label > 0.5].sum() - n1 * (n1 + 1) / 2) / (n1 * n0).clamp_min(1)).item()


@torch.no_grad()
def validate(net, flow, table, d, dev, per_scene=8, **kw):
    net.eval()
    g = torch.Generator(device=dev).manual_seed(21)
    S, Y, E = [], [], []
    for i in range(0, 512, 32):
        P, cam, _, _, _, _, q1, p1 = T.make_batch(d, torch.arange(i, i + 32), dev, g)
        rep, q, p, y, err = candidates(flow, table, P, cam, q1, p1, per_scene, g, **kw)
        S.append(net(table, P[rep], cam[rep], q, p)), Y.append(y), E.append(torch.stack(err, 1))
    net.train()
    s, y, e = torch.cat(S), torch.cat(Y), torch.cat(E)
    pr = torch.sigmoid(s)
    out = dict(val_auc=auc(s, y), val_pos=y.mean().item(), val_bce=F.binary_cross_entropy_with_logits(s, y).item())
    # what a threshold does: share of the wrong poses rejected and of the right poses kept
    for th in (0.3, 0.5, 0.7):
        out[f"reject_wrong@{th}"] = ((pr < th) & (y < 0.5)).float().sum().item() / max(1.0, (y < 0.5).float().sum().item())
        out[f"keep_right@{th}"] = ((pr >= th) & (y > 0.5)).float().sum().item() / max(1.0, y.sum().item())
    # the hard cases: poses that are wrong although the refinement left a small residual are in here
    out["icp_right_before_wrong"] = (((e[:, 0] >= OK_DEG) | (e[:, 1] >= OK_MM)) & (y > 0.5)).float().mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flow", default="flow/checkpoints/flow.pt", help="the flow model whose outputs are judged")
    ap.add_argument("--run", default="flow/runs/verifier")
    ap.add_argument("--data", default="flow/data/train")
    ap.add_argument("--table", default="flow/checkpoints/table.npy")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=48, help="scenes per step")
    ap.add_argument("--per-scene", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flow-steps", type=int, default=4, help="Euler steps of the flow outputs it is trained on")
    ap.add_argument("--refine-steps", type=int, default=0, help="refinement steps before the label and the score (0: the default of icp)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    kw = dict(flow_steps=a.flow_steps, refine_steps=a.refine_steps or None)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    table = torch.from_numpy(np.load(a.table)).to(dev)
    flow = model.load(a.flow, dev)
    d = T.load(a.data)
    S = len(d["n"])
    net = Verifier(model_points(table)).to(dev)
    print(f"{sum(x.numel() for x in net.parameters()) / 1e6:.2f} M parameters", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    log = open(run / "log.jsonl", "a")
    acc, t0 = np.zeros(3), time.time()
    for step in range(1, a.steps + 1):
        P, cam, _, _, _, _, q1, p1 = T.make_batch(d, torch.randint(512, S, (a.batch,)), dev)
        rep, q, p, y, _ = candidates(flow, table, P, cam, q1, p1, a.per_scene, **kw)
        s = net(table, P[rep], cam[rep], q, p)
        loss = F.binary_cross_entropy_with_logits(s, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()
        acc += [loss.item(), y.mean().item(), 1]
        if step % 100 == 0:
            r = dict(step=step, min=(time.time() - t0) / 60, bce=acc[0] / acc[2], pos=acc[1] / acc[2])
            acc[:] = 0
            if step % a.val_every == 0 or step == a.steps:
                r.update(validate(net, flow, table, d, dev, **kw))
                torch.save({"model": net.state_dict(), "width": 1, "step": step, "config": vars(a)}, run / "model.pt")
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
