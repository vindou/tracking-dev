"""The synthetic transport problem of flow/btm_toy.py (atoms with known weights on SO(3) x R^3) for the MeanFlow line
(flow/rmf.py, flow/RMF.md).

    python -m flow.rmf_toy [--atoms 5] [--steps 10000] [--only fm,end,...]

A small network (pose embedding, s, d -> 6 body-frame numbers) is trained as
  fm         time-dependent flow matching (intervals without length): the flow whose one-step version the others are.
             Integrated with 200 Euler steps it is the reference; its end poses are what a one-step model should hit.
  end        MeanFlow, intervals up to the data, the paper's form with the connection term
  end_none   the same without the connection term (the paper's practical rule)
  end_map    the condition on the step instead of on the average velocity
  pair       any interval (the paper's sampling of two times), the paper's form with the connection term
  pair_pc    the same with gradient projection between the two terms (the paper's RMF-MT)
  pair_map   any interval, the condition on the step
For 20,000 source samples and 1, 2 and 4 steps: the share ending at each atom against the weights, the distance to the
nearest atom, how often a sample ends at the atom the reference flow takes it to, and the distance to that end pose."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from . import btm, rmf
from .btm_toy import allocation, problem, source

RUNS = {"fm": ("fm", "pt", "exact", False), "end": ("end", "pt", "exact", False), "end_none": ("end", "pt", "none", False),
        "end_map": ("end", "map", "exact", False), "pair": ("pair", "pt", "exact", False), "pair_pc": ("pair", "pt", "exact", True),
        "pair_map": ("pair", "map", "exact", False)}


class Net(nn.Module):
    def __init__(self, w=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(14, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, 6))
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, q, p, s, d):
        return self.f(torch.cat([btm.embed(q, p), s[:, None], d[:, None]], -1))


def train(times, form, cov, pc, qa, pa, w, a, dev):
    torch.manual_seed(a.seed)
    net = Net().to(dev)
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=1e-3)
    lrs = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    hist, t0, acc = [], time.time(), {}
    for step in range(1, a.steps + 1):
        q0, p0 = source(a.batch, dev)
        j = torch.multinomial(w, a.batch, replacement=True)
        if times == "fm":
            s = torch.rand(a.batch, device=dev)
            d = torch.zeros_like(s)
        else:
            s, d = rmf.sample_times(a.batch, dev, times, a.r_eq_t, a.p_end)
        qs, ps, xi = btm.interpolant(q0, p0, qa[j], pa[j], s)
        vel = net if times != "end" else (lambda q, p, s_, d_: net(q, p, s_, 1 - s_))        # "end": the network does not see d
        l1, l2, st = rmf.rmf_loss(vel, qs, ps, xi, s, d, cov, form, (qa[j], pa[j]))
        opt.zero_grad(set_to_none=True)
        if pc:
            st["grad_cos"] = rmf.pcgrad(params, l1, l2)
        else:
            (l1 + l2).backward()
        st["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, 2.0).item()
        opt.step()
        lrs.step()
        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v / 500
        if step % 500 == 0:
            hist.append({"step": step, **acc})
            acc = {}
    net.eval()
    return (net if times != "end" else (lambda q, p, s_, d_: net(q, p, s_, 1 - s_))), hist, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--atoms", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--r-eq-t", type=float, default=0.25)
    ap.add_argument("--p-end", type=float, default=0.25)
    ap.add_argument("--only", default=",".join(RUNS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default="flow/runs/rmf_toy")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    qa, pa, w = problem(a.atoms, dev)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"atoms{a.atoms}.json"
    res = json.load(open(path)) if path.exists() else {"weights": w.tolist(), "config": vars(a), "runs": {}}
    q0, p0 = source(a.n, dev, torch.Generator(device=dev).manual_seed(123))
    ref = None
    for name in a.only.split(","):
        times, form, cov, pc = RUNS[name]
        vel, hist, sec = train(times, form, cov, pc, qa, pa, w, a, dev)
        r = {"train_s": sec, "history": hist}
        with torch.no_grad():
            if name == "fm":
                ref = rmf.steps(lambda q, p, s, d: vel(q, p, s, torch.zeros_like(s)), q0, p0, 200)
                r["euler200"], ref_atom = allocation(*ref, qa, pa, w)
                torch.save({"q": ref[0], "p": ref[1], "atom": ref_atom}, out / f"atoms{a.atoms}_ref.pt")
                grid = (1, 2, 4, 8)
                run = lambda n: rmf.steps(lambda q, p, s, d: vel(q, p, s, torch.zeros_like(s)), q0, p0, n)
            else:
                grid, run = (1, 2, 4), (lambda n: rmf.steps(vel, q0, p0, n))
                if ref is None and (out / f"atoms{a.atoms}_ref.pt").exists():
                    t = torch.load(out / f"atoms{a.atoms}_ref.pt")
                    ref, ref_atom = (t["q"], t["p"]), t["atom"]
            for n in grid:
                q, p = run(n)
                m, atom = allocation(q, p, qa, pa, w)
                if ref is not None:
                    m["same_atom_as_flow"] = (atom == ref_atom).float().mean().item()
                    m["dist_to_flow_end"] = btm.dist2(btm.embed(q, p), btm.embed(*ref)).sqrt().mean().item()
                r[f"steps{n}"] = m
        res["runs"][name] = r
        show = {k: {m: (round(x, 4) if isinstance(x, float) else x) for m, x in v.items()} for k, v in r.items() if k.startswith(("steps", "euler"))}
        print(name, f"{sec:.0f} s", json.dumps(show), flush=True)
        json.dump(res, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
