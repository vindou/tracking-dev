"""Training of the Beckmann-transport experiments for the pose stage (flow/btm.py, flow/BTM.md), on the shards and the
table of flow.train. Same network, optimiser, schedule and number of steps as flow.train by default.

    python -m flow.train_btm afm --run flow/runs/btm_afm                 # autonomous flow matching (drift b)
    python -m flow.train_btm btm --run flow/runs/btm_map                 # direct map, stop-gradient objective
    python -m flow.train_btm reg --run flow/runs/btm_reg                 # the same map by supervised regression
    python -m flow.train_btm rmf --run flow/runs/rmf_end                 # Riemannian MeanFlow (flow/rmf.py, flow/RMF.md)
    python -m flow.propose --eval ... --pose-run flow/runs/btm_map/model.pt --solver-steps 1

afm   | b(I_s) - I_s' |^2 at a uniform s, no time input.
btm   the stop-gradient objective (btm.btm_loss): transport term at I_s, boundary term at the data pose.
reg   | E(T(z)) - E(z1) |^2; --reg-inputs interp: z = I_s, the inputs the map sees in btm; source: z = the start.
rmf   the MeanFlow objective (rmf.rmf_loss) for the average velocity over [s, s + d]; --times end: d = 1 - s, the
      unchanged network; pair: any interval, the network with d as a second input (rmf.PairNet).
The data pose z1 is the exact true pose unless --target-noise (then the pose with the small noise of flow.train, as
the end of the interpolant and in the boundary and regression targets)."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import btm, model, rmf, train


def validate(net, a, table, d, idx, dev, frozen):
    """Held-out scenes, from local starts and from the starts of the inference: 1 and 2 applications of the map, or
    Euler 4 x 0.25 and 8 x 0.25 of the autonomous flow."""
    net.eval()
    ck = {"kind": a.kind, "config": vars(a)}
    r = {}
    for starts in ("local",) + (("deploy",) if frozen is not None else ()):
        for steps, h in (((4, 0.25), (8, 0.25)) if a.kind == "afm" else ((1, 0), (2, 0))):
            m, _ = btm.controlled(btm.solver(net, ck, table, steps, h)[0], table, d, idx, dev, starts, frozen=frozen, n=a.points)
            for k in ("hit", "hit_refined", "any_refined", "rot_p50", "pos_p50"):
                r[f"{starts}{steps}_{k}"] = m[k]
            if "groups_mean" in m:
                r[f"{starts}{steps}_groups"] = m["groups_mean"]
    net.train()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=btm.KINDS, help="training formulation")
    ap.add_argument("--run", required=True, help="output folder (model.pt, log.jsonl)")
    ap.add_argument("--data", default="flow/data/train")
    ap.add_argument("--table", default="flow/data/table.npy")
    ap.add_argument("--lam", type=float, default=1.0, help="btm: weight of the boundary term")
    ap.add_argument("--eta", type=float, default=1.0, help="btm: scale of the transport update in the stopped target")
    ap.add_argument("--schedule", default="linear", help="interpolant: linear, quad, piecewise:c (btm.schedule)")
    ap.add_argument("--source", default="existing", help="existing, haar, or mix:global,local,deploy (btm.sample_source)")
    ap.add_argument("--target-noise", action="store_true", help="the data pose is the true pose with the small noise of flow.train")
    ap.add_argument("--init", default="zero", choices=["zero", "fm", "fm-zero"], help="network at the start (btm.init_net)")
    ap.add_argument("--fm-model", default="flow/runs/flow/model.pt", help="flow-matching checkpoint: --init fm, and the position stage of deployment-like starts")
    ap.add_argument("--t-const", type=float, default=1.0, help="the value the time input of the network is held at")
    ap.add_argument("--reg-inputs", default="interp", choices=["interp", "source"])
    ap.add_argument("--form", default="extrinsic", choices=["extrinsic", "intrinsic"], help="btm: transport term in R^12 or as geodesic distance")
    ap.add_argument("--jvp", default="jvp", choices=["jvp", "fd"], help="btm: directional derivative by forward mode or by central difference")
    ap.add_argument("--adaptive-p", type=float, default=0.0, help="btm, rmf; not the base objectives: adaptive weight exponent")
    ap.add_argument("--anchor", default="", help="btm, not the base objective: 's_min,weight' of the anchor term")
    ap.add_argument("--times", default="end", choices=["end", "pair"], help="rmf: intervals up to the data only, or any interval (second time input)")
    ap.add_argument("--cov", default="exact", choices=["exact", "none"], help="rmf: covariant derivative with the connection term of the body frame, or without (the paper's rule)")
    ap.add_argument("--rmf-form", default="pt", choices=["pt", "map"], help="rmf: the paper's average-velocity target, or the condition on the step (rmf.rmf_loss)")
    ap.add_argument("--pcgrad", action="store_true", help="rmf, form pt: gradient projection between the two terms (the paper's RMF-MT)")
    ap.add_argument("--r-eq-t", type=float, default=0.25, help="rmf, pair: share of intervals without length")
    ap.add_argument("--p-end", type=float, default=0.25, help="rmf, pair: share of intervals that end at the data")
    ap.add_argument("--fm-only", action="store_true", help="rmf, control, not MeanFlow: every interval without length, i.e. plain flow matching "
                    "on the same code path (with --times end: the deployed network and Euler steps at inference)")
    ap.add_argument("--end-anchor", type=float, default=0.0, help="rmf, not MeanFlow: weight of the supervised term on intervals that end at the data")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--act", default="gelu", choices=list(model.ACTIVATIONS))
    ap.add_argument("--points", type=int, default=model.N_POINTS)
    ap.add_argument("--val", type=int, default=512, help="held-out scenes (the first of the data)")
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    table = torch.from_numpy(np.load(a.table)).to(dev)
    d = train.load(a.data)
    S = len(d["n"])
    val_idx = torch.arange(a.val)
    mix = btm.parse_source(a.source)
    frozen = model.load(a.fm_model, dev) if (mix[2] > 0 or Path(a.fm_model).exists()) else None     # position stage of the deployment-like starts
    pair = a.kind == "rmf" and a.times == "pair"
    net = rmf.make_net(pair, 1, a.act, a.init, a.fm_model, dev).train()
    params = list(net.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
    anchor = [float(v) for v in a.anchor.split(",")] if a.anchor else None
    log = open(run / "log.jsonl", "a")
    json.dump(vars(a), open(run / "config.json", "w"), indent=1)
    acc, n_acc, skipped, t0 = {}, 0, 0, time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, a.steps + 1):
        idx = torch.randint(a.val, S, (a.batch,))
        kind = btm.source_kinds(a.batch, mix, dev)
        b = btm.batch(d, idx, dev, n=a.points, stage1=(kind == 2) if mix[2] > 0 else None, table=table, frozen=frozen)
        q0, p0 = btm.sample_source(kind, b)
        q1, p1 = (b["qn"], b["pn"]) if a.target_noise else (b["q1"], b["p1"])
        s, dlen = rmf.sample_times(a.batch, dev, a.times, a.r_eq_t, a.p_end) if a.kind == "rmf" else (torch.rand(a.batch, device=dev), None)
        if a.kind == "rmf" and a.fm_only:
            dlen = torch.zeros_like(dlen)
        qs, ps, xi = btm.interpolant(q0, p0, q1, p1, s, a.schedule)
        disp = btm.net_disp(net, table, b["P"], b["cam"], a.t_const)
        if a.kind == "afm":
            loss, st = btm.afm_loss(disp, qs, ps, xi)
        elif a.kind == "btm":
            loss, st = btm.btm_loss(disp, qs, ps, xi, q1, p1, a.eta, a.lam, a.jvp, a.form, a.adaptive_p,
                                    (anchor[0], anchor[1], s) if anchor else None)
        elif a.kind == "rmf":
            l1, l2, st = rmf.rmf_loss(rmf.net_vel(net, table, b["P"], b["cam"], pair), qs, ps, xi, s, dlen, a.cov, a.rmf_form, (q1, p1), adaptive_p=a.adaptive_p, end_anchor=a.end_anchor)
            loss = l1 + l2
        else:
            loss, st = btm.reg_loss(disp, *((qs, ps) if a.reg_inputs == "interp" else (q0, p0)), q1, p1)
        if not torch.isfinite(loss):
            skipped += 1
            continue
        opt.zero_grad(set_to_none=True)
        if a.kind == "rmf" and a.pcgrad:
            st["grad_cos"] = rmf.pcgrad(params, l1, l2)
        else:
            loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 2.0)
        if not torch.isfinite(gn):
            skipped += 1
            continue
        opt.step()
        sched.step()
        st.update(loss=loss.item(), grad_norm=gn.item())
        for k, v in st.items():
            acc[k] = acc.get(k, 0.0) + v
        n_acc += 1
        if step % a.log_every == 0:
            r = {"step": step, "min": (time.time() - t0) / 60, "skipped": skipped}
            r.update({k: v / max(n_acc, 1) for k, v in acc.items()})
            acc, n_acc = {}, 0
            if dev.type == "cuda":
                r["gpu_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
            if step % a.val_every == 0 or step == a.steps:
                r.update(validate(net, a, table, d, val_idx, dev, frozen))
                torch.save({"kind": a.kind, "model": net.state_dict(), "width": 1, "step": step, "config": vars(a),
                            "minutes": (time.time() - t0) / 60}, run / "model.pt")
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
            log.write(json.dumps(r) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
