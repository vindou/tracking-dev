"""A small transport problem on SO(3) x R^3 with a known answer, for the code of flow/btm.py without the perception
pipeline (flow/BTM.md, "Synthetic problem").

    python -m flow.btm_toy [--atoms 5] [--steps 20000] [--out flow/runs/btm_toy]

Source: rotation exp(N(0, 0.8^2)) of the identity, position N(0, (0.8 L)^2); independent of the target.
Target: `atoms` poses with the weights 0.30, 0.30, 0.15, 0.15, 0.10 (the paper's two-dimensional example; one atom:
weight 1), so codimension 6. A small network (pose embedding -> 6 body-frame numbers) is trained four ways with the
functions the perception model uses: autonomous flow matching with the linear and with the quadratic (self-stopping)
schedule, the direct map (stop-gradient objective), and supervised regression of the same map.
Reported for 20,000 source samples: the share that ends at each atom (nearest atom), its mean absolute error against
the weights, the distance to the nearest atom, and how often the map and the flow send a sample to the same atom.
What to expect if the paper's Euclidean statements carry over: flow and map allocate the weights; the regression
sends everything to one mean pose (far from every atom when there are several)."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from . import btm, geom, model

WEIGHTS = (0.30, 0.30, 0.15, 0.15, 0.10)


class Net(nn.Module):
    def __init__(self, w=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(12, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 6))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, q, p):
        return self.f(btm.embed(q, p))


def problem(n_atoms, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n_atoms, 3, generator=g)
    qa = geom.qexp(v / v.norm(dim=-1, keepdim=True) * (0.8 + 0.8 * torch.rand(n_atoms, 1, generator=g)))
    u = torch.randn(n_atoms, 3, generator=g)
    pa = u / u.norm(dim=-1, keepdim=True) * btm.L * (0.6 + 0.8 * torch.rand(n_atoms, 1, generator=g))
    w = torch.tensor(WEIGHTS[:n_atoms])
    return qa.to(dev), pa.to(dev), (w / w.sum()).to(dev)


def source(n, dev, g=None):
    return (model.qexp(torch.randn(n, 3, device=dev, generator=g) * 0.8), torch.randn(n, 3, device=dev, generator=g) * 0.8 * btm.L)


def nearest(q, p, qa, pa):
    """Index of and geodesic distance to the nearest atom."""
    d = btm.dist2(btm.embed(q, p)[:, None], btm.embed(qa, pa)[None]).sqrt()
    return d.argmin(1), d.min(1).values


def train(kind, sched, qa, pa, w, a, dev, lam=1.0):
    torch.manual_seed(a.seed)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lrs = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    hist, t0 = [], time.time()
    for step in range(1, a.steps + 1):
        q0, p0 = source(a.batch, dev)
        j = torch.multinomial(w, a.batch, replacement=True)
        q1, p1 = qa[j], pa[j]
        qs, ps, xi = btm.interpolant(q0, p0, q1, p1, torch.rand(a.batch, device=dev), sched)
        if kind == "afm":
            loss, st = btm.afm_loss(net, qs, ps, xi)
        elif kind == "btm":
            loss, st = btm.btm_loss(net, qs, ps, xi, q1, p1, a.eta, lam)
        else:
            loss, st = btm.reg_loss(net, qs, ps, q1, p1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        lrs.step()
        if step % 500 == 0:
            hist.append({"step": step, **st})
    return net.eval(), hist, time.time() - t0


@torch.no_grad()
def allocation(q, p, qa, pa, w):
    j, d = nearest(q, p, qa, pa)
    share = torch.bincount(j, minlength=len(w)).float() / len(j)
    return {"share": [round(x, 4) for x in share.tolist()], "mae": (share - w).abs().mean().item(),
            "dist_mean": d.mean().item(), "dist_p90": d.quantile(0.9).item(), "within_0.1": (d < 0.1).float().mean().item()}, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms", type=int, default=5)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=20000, help="source samples of the evaluation")
    ap.add_argument("--out", default="flow/runs/btm_toy")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    qa, pa, w = problem(a.atoms, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device=dev).manual_seed(123)
    q0, p0 = source(a.n, dev, g)
    res = {"weights": w.tolist(), "config": vars(a), "runs": {}}
    res["runs"]["source"] = allocation(q0, p0, qa, pa, w)[0]
    assign = {}
    for name, kind, sched in (("afm_linear", "afm", "linear"), ("afm_quad", "afm", "quad"), ("btm", "btm", "linear"),
                              ("btm_quad", "btm", "quad"), ("reg", "reg", "linear")):
        net, hist, sec = train(kind, sched, qa, pa, w, a, dev, a.lam)
        r = {"train_s": sec, "history": hist}
        if kind == "afm":
            # Euler steps of 0.02 up to tau = 6; the state every unit of tau
            q, p = q0, p0
            for tau in range(1, 7):
                q, p = btm.iterate(net, q, p, 50, 0.02)
                r[f"tau{tau}"], assign[name] = allocation(q, p, qa, pa, w)
            for n, h in ((1, 1.0), (2, 0.5), (4, 0.25), (8, 0.25), (16, 0.25)):
                r[f"euler{n}x{h}"] = allocation(*btm.iterate(net, q0, p0, n, h), qa, pa, w)[0]
        else:
            q, p, done = q0, p0, 0
            for n in (1, 2, 3, 5):
                q, p, done = *btm.iterate(net, q, p, n - done), n
                r[f"T{n}"], j = allocation(q, p, qa, pa, w)
                if n == 1:
                    assign[name] = j
        res["runs"][name] = r
        show = {k: v for k, v in r.items() if k in ("tau6", "euler4x0.25", "T1", "T3")}
        print(name, f"{sec:.0f} s", json.dumps({k: {m: (round(x, 4) if isinstance(x, float) else x) for m, x in v.items()} for k, v in show.items()}), flush=True)
    for m in ("btm", "btm_quad", "reg"):
        for f in ("afm_linear", "afm_quad"):
            res["runs"][m][f"same_atom_as_{f}"] = (assign[m] == assign[f]).float().mean().item()
    res["runs"]["afm_quad"]["same_atom_as_afm_linear"] = (assign["afm_quad"] == assign["afm_linear"]).float().mean().item()
    print("same atom:", {k: {m: round(x, 4) for m, x in v.items() if m.startswith("same")} for k, v in res["runs"].items() if k != "source"})
    json.dump(res, open(out / f"atoms{a.atoms}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
