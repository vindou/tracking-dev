"""Experiment: Beckmann transport on SO(3) x R^3 for the pose stage (Lee et al., "Beckmann Transport Models: From
Autonomous Flows to One-Step Maps", arXiv 2608.01692v4). Nothing here is used by the deployed path; flow.propose takes
a checkpoint of flow.train_btm with --pose-run. The mathematics, the results and the limits are in flow/BTM.md.

Conventions (the same as flow/model.py, except the direction of the interpolant):
  state      z = (q, p): unit quaternion (w, x, y, z) of the rotation R of the object in the rig frame, position p of
             the model centroid relative to the seed (m).
  tangent    xi = (w, u) in R^6, body frame: R' = R hat(w), p' = L R u, with L = POS_SCALE = 0.1 m. u has no unit.
  metric     g(xi, xi') = w . w' + u . u'  (= w . w' + p' . p'' / L^2 with the translation in metres).
  Exp, Log   of the PRODUCT manifold: Exp_z(xi) = (R exp(hat(w)), p + L R u): a rotation about a body axis and a
             straight line in R^3 in a direction fixed by R at the base point. This is not the exponential of the
             group SE(3), which couples the two (screw motion).
  embedding  E(R, p) = (vec(R) / sqrt(2), p / L) in R^12. |dE[xi]|^2 = g(xi, xi), and E does not see the sign of q.
  interpolant  from a source pose z0 at s = 0 to a data pose z1 at s = 1 (model.fm_pair runs the other way, from the
             data at t = 0 to the source at t = 1; for the linear schedule the velocity here is minus its target at
             t = 1 - s). I_s = Exp_z0(a(s) Log_z0(z1)); a is the schedule (the paper's 1 - alpha_s), and the velocity
             is the derivative of the interpolant actually used, a'(s) times the transported Log.
  drift      b(z) in the tangent space at z, no time input: the network of flow/model.py with its time input held
             at a constant. Regressed on the interpolant velocity (afm_loss).
  map        T(z) = Exp_z(f(z)): the same six outputs read as a finite displacement. One application costs what one
             Euler step costs and has the same formula (step size 1); the difference is what f is trained to be.
             With the zero-initialised last layer T is the identity."""
import math

import numpy as np
import torch

from . import geom, model

L = model.POS_SCALE
KINDS = ("afm", "btm", "reg", "rmf")       # rmf: the MeanFlow line, flow/rmf.py
POS_JITTER = 0.002       # m: spread of the start position around the seed in deployment-like starts (a density, not a point)


# ---------------- geometry of the product manifold ----------------
def exp_pose(q, p, xi):
    """Exp_z(xi) for xi [.., 6] in body-frame coordinates."""
    q2 = geom.qmul(q, model.qexp(xi[..., :3]))
    return q2 / q2.norm(dim=-1, keepdim=True), p + (geom.qmat(q) @ xi[..., 3:, None]).squeeze(-1) * L


def log_pose(q, p, q1, p1):
    """Log_z(z1) in body-frame coordinates at z (rotation angle in [0, pi]). Not differentiable at z = z1."""
    w = geom.qlog(geom.qmul(geom.qconj(q), q1))
    return torch.cat([w, ((p1 - p)[..., None, :] @ geom.qmat(q)).squeeze(-2) / L], -1)


def embed(q, p):
    """E(R, p) [.., 12]."""
    return torch.cat([geom.qmat(q).flatten(-2) / math.sqrt(2.0), p / L], -1)


def _angle2(y):
    """Squared rotation angle from the squared chord y = |R - R'|_F^2 = 8 sin^2(angle / 2), smooth at y = 0."""
    x2 = (y / 8.0).clamp(0.0, 1.0 - 1e-6)
    small = x2 < 1e-4
    big = 4.0 * torch.asin(torch.sqrt(torch.where(small, torch.ones_like(x2), x2))).pow(2)
    return torch.where(small, 4.0 * (x2 + x2 * x2 / 3.0 + 8.0 * x2.pow(3) / 45.0), big)


def dist2(Fa, Fb):
    """Squared geodesic distance d_g^2 between two poses given by their embeddings."""
    d = (Fa - Fb).pow(2)
    return _angle2(2.0 * d[..., :9].sum(-1)) + d[..., 9:].sum(-1)


def errors(q, p, q1, p1):
    """Rotation error (degrees) and position error (mm)."""
    return geom.qlog(geom.qmul(geom.qconj(q), q1)).norm(dim=-1).rad2deg(), (p - p1).norm(dim=-1) * 1000


# ---------------- interpolant ----------------
def schedule(name, s):
    """a(s) and a'(s): the fraction of the geodesic covered at interpolant time s.
      linear        a = s: constant speed, the drift does not vanish at the target (the paper's gamma = 0).
      quad          a = 1 - (1 - s)^2: the speed falls to zero at s = 1 (self-stopping, gamma = 1).
      piecewise:c   the paper's equation 72: linear up to s = c, quadratic after, C^1."""
    if name == "linear":
        return s, torch.ones_like(s)
    if name == "quad":
        return 1 - (1 - s) ** 2, 2 * (1 - s)
    if name.startswith("piecewise"):
        c = float(name.split(":")[1]) if ":" in name else 0.5
        lin = s <= c
        return (torch.where(lin, 2 * s / (1 + c), 1 - (1 - s) ** 2 / (1 - c * c)),
                torch.where(lin, torch.full_like(s, 2 / (1 + c)), 2 * (1 - s) / (1 - c * c)))
    raise ValueError(name)


def interpolant(q0, p0, q1, p1, s, sched="linear"):
    """The point I_s of the geodesic from the source (q0, p0) to the data (q1, p1) at times s [B], and its velocity
    dI_s/ds in body-frame coordinates at I_s [B, 6]."""
    eta = geom.qlog(geom.qmul(geom.qconj(q0), q1))
    a, ad = (x[:, None] for x in schedule(sched, s))
    qs = geom.qmul(q0, model.qexp(a * eta))
    qs = qs / qs.norm(dim=-1, keepdim=True)
    ps = p0 + a * (p1 - p0)
    u = ((p1 - p0)[:, None] @ geom.qmat(qs)).squeeze(1) / L
    return qs, ps, ad * torch.cat([eta, u], -1)


# ---------------- map, its directional derivative, losses ----------------
def apply_map(disp, q, p):
    """T(z) = Exp_z(disp(z)); disp: (q, p) -> [B, 6]."""
    return exp_pose(q, p, disp(q, p))


def map_jvp(disp, q, p, xi, mode="jvp", fd_eps=1e-3):
    """F(z) = E(T(z)) [B, 12] and its derivative dF_z[xi] along the tangent xi [B, 6] (body frame): the derivative at
    e = 0 of F(q qexp(e w), p + e L R u). The pose enters disp, so the derivative runs through everything disp
    computes from it (for the network: body-frame points, table lookup, features, both pooling stages, head) and
    through Exp and E. mode "jvp": forward-mode automatic differentiation; "fd": central difference of step fd_eps
    (no graph: use it for the stopped target only)."""
    w, v = xi[:, :3], (geom.qmat(q) @ xi[:, 3:, None]).squeeze(-1) * L

    def fn(a, c):
        return embed(*apply_map(disp, geom.qmul(q, model.qexp(a)), p + c))
    zero = torch.zeros_like(w)
    if mode == "jvp":
        return torch.func.jvp(fn, (zero, zero), (w, v))
    F = fn(zero, zero)
    with torch.no_grad():
        dF = (fn(fd_eps * w, fd_eps * v) - fn(-fd_eps * w, -fd_eps * v)) / (2 * fd_eps)
    return F, dF


def body_tangent(F, dF):
    """Body-frame coordinates at the pose with embedding F of the embedded tangent dF (projected on the manifold)."""
    R, dR = F[:, :9].reshape(-1, 3, 3) * math.sqrt(2.0), dF[:, :9].reshape(-1, 3, 3) * math.sqrt(2.0)
    A = R.transpose(1, 2) @ dR
    w = 0.5 * torch.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1)
    return torch.cat([w, (dF[:, None, 9:] @ R).squeeze(1)], -1)


def btm_loss(disp, qs, ps, xi, q1, p1, eta=1.0, lam=1.0, mode="jvp", form="extrinsic", adaptive_p=0.0, anchor=None):
    """The stop-gradient objective of the paper's equation 21 / Algorithm 2 for the map T = Exp(disp), carried to the
    manifold. Per sample:
      transport   | F(I_s) - sg[F(I_s) + eta dF[I_s']] |^2        (form "extrinsic", in R^12)
                  d_g^2( T(I_s), sg[Exp_T(eta dT[I_s'])] )         (form "intrinsic")
      boundary    lam | F(z1) - E(z1) |^2
    The two forms have the same value and the same gradient (the gradient of d_g^2(x, c) in x is -2 Log_x(c)), so
    "intrinsic" is a check of the embedding, not another objective. The whole target is detached, so the gradient of the transport term is -2 eta <dF[I_s'], dF/dtheta>: the value of
    T at I_s is moved towards its value a little further along the interpolant. It is not the gradient of the squared
    residual |dF[I_s']|^2 (that one would differentiate dF). The value of the term is eta^2 |dF[I_s']|^2, which says
    how far the map is from being constant along the paths, not how good it is.
    Options that are NOT part of the base objective (the paper's appendix J.2): adaptive_p > 0 multiplies the transport
    term per sample by sg[1 / (term + 0.01)^p]; anchor = (s_min, weight, s) adds weight | F(I_s) - E(z1) |^2 on the
    samples with s > s_min.
    Returns the loss and a dictionary of detached statistics."""
    F, dF = map_jvp(disp, qs, ps, xi, mode)
    dF = dF.detach()
    if form == "extrinsic":
        tr = (F - (F + eta * dF).detach()).pow(2).sum(-1)
    else:
        with torch.no_grad():
            t = eta * body_tangent(F, dF)
            R = F[:, :9].reshape(-1, 3, 3) * math.sqrt(2.0)
            Rt = R @ geom.qmat(model.qexp(t[:, :3]))
            target = torch.cat([Rt.flatten(-2) / math.sqrt(2.0), F[:, 9:] + (R @ t[:, 3:, None]).squeeze(-1)], -1)
        tr = dist2(F, target)
    Fb = embed(*apply_map(disp, q1, p1))
    E1 = embed(q1, p1)
    bd = (Fb - E1).pow(2).sum(-1)
    wgt = (tr.detach() + 0.01).pow(-adaptive_p) if adaptive_p > 0 else 1.0
    loss = (wgt * tr).mean() + lam * bd.mean()
    st = {"transport": tr.detach().mean().item(), "boundary": bd.detach().mean().item(),
          "dF_rms": dF.pow(2).sum(-1).mean().sqrt().item(), "end_err": (F.detach() - E1).pow(2).sum(-1).mean().sqrt().item()}
    if anchor is not None and anchor[1] > 0:
        m = (anchor[2] > anchor[0]).to(F.dtype)
        an = ((F - E1).pow(2).sum(-1) * m).sum() / m.sum().clamp_min(1)
        loss = loss + anchor[1] * an
        st["anchor"] = an.item()
    return loss, st


def afm_loss(disp, qs, ps, xi):
    """Autonomous flow matching (the paper's equation 5 / Algorithm 1): | b(I_s) - I_s' |_g^2."""
    l = (disp(qs, ps) - xi).pow(2).sum(-1).mean()
    return l, {"afm": l.item()}


def reg_loss(disp, q, p, q1, p1):
    """Supervised regression of the same map: | E(T(z)) - E(z1) |^2 at the given inputs z."""
    l = (embed(*apply_map(disp, q, p)) - embed(q1, p1)).pow(2).sum(-1).mean()
    return l, {"reg": l.item()}


@torch.no_grad()
def iterate(disp, q, p, n, h=1.0, trajectory=False):
    """n applications of z <- Exp_z(h disp(z)): the map applied n times (h = 1), or n Euler steps of size h of the
    autonomous flow dX/dtau = b(X)."""
    traj = [(q, p)]
    for _ in range(n):
        q, p = exp_pose(q, p, h * disp(q, p))
        traj.append((q, p))
    return (q, p, traj) if trajectory else (q, p)


# ---------------- the perception network as drift / displacement ----------------
def net_disp(net, table, pts, cam, t_const=1.0):
    """disp(q, p) of the network of flow/model.py with its time input held at t_const, on the point sets pts, cam."""
    return lambda q, p: model.field(net, table, pts, cam, q, p, t_const)[0]


def init_net(kind, width=1, act="gelu", fm_path=None, dev="cpu"):
    """The network at the start of training.
      zero      fresh weights, last layer zero: the identity map / zero drift.
      fm        the weights of a flow-matching checkpoint with the last layer negated: at the time constant 1 the map
                is one Euler step of that model over the whole interval, the drift its field at the source end
                (the flow-matching field points from the data to the source).
      fm-zero   the weights of the checkpoint with the last layer zero: its features, the identity map."""
    if kind == "zero":
        return model.FlowNet(width, act).to(dev)
    net = model.load(fm_path, dev).train()
    with torch.no_grad():
        for prm in net.head[-1].parameters():
            prm.mul_(-1.0 if kind == "fm" else 0.0)
    return net


def load_net(path, dev):
    ck = torch.load(path, map_location=dev)
    assert ck.get("kind") in KINDS, f"{path} is not a checkpoint of flow.train_btm"
    if ck["config"].get("times") == "pair":
        from . import rmf
        net = rmf.PairNet(ck.get("width", 1), ck["config"].get("act", "gelu")).to(dev)
    else:
        net = model.FlowNet(ck.get("width", 1), ck["config"].get("act", "gelu")).to(dev)
    net.load_state_dict(ck["model"])
    return net.eval(), ck


def solver(net, ck, table, steps, h=0.0):
    """(pts, cam, q, p) -> q, p for a checkpoint: `steps` applications of the map (btm, reg), or `steps` Euler steps of
    size h of the autonomous flow (afm; h = 0: 1 / steps), and its name."""
    if ck["kind"] == "rmf":
        from . import rmf
        return rmf.solver(net, ck, table, steps, h)        # h: where two steps are split (0: in the middle)
    t = ck["config"].get("t_const", 1.0)
    if ck["kind"] == "afm":
        h = h or 1.0 / steps
        return (lambda X, c, q, p: iterate(net_disp(net, table, X, c, t), q, p, steps, h)), f"autonomous flow, Euler {steps} x {h:.3g}"
    return (lambda X, c, q, p: iterate(net_disp(net, table, X, c, t), q, p, steps)), f"{ck['kind']} map x {steps}"


def load_pose(path, table, dev, steps, h=0.0):
    """The pose-stage solve of flow.propose (pose_solve): (pts, cam, q) -> q, p from starts at p = 0, and its name."""
    net, ck = load_net(path, dev)
    f, name = solver(net, ck, table, steps, h)
    return (lambda X, c, q: f(X, c, q, torch.zeros_like(q[:, :3]))), name


# ---------------- training data: scenes, sources ----------------
@torch.no_grad()
def batch(d, idx, dev, g=None, n=model.N_POINTS, stage1=None, table=None, frozen=None):
    """As train.make_batch (a seed within SEED_MAX of the true centroid and the points around it), for the rows of
    the mask stage1 [B] followed by what the inference does: the frozen flow-matching network runs the position stage
    from that seed (random rotation, 2 Euler steps), the end position becomes the seed and the points are selected
    again around it. A row whose end position is farther than SEED_MAX from the truth keeps its first seed (such a
    set need not contain the object; the baseline is not trained there either). Returns a dictionary: P, cam, the true
    pose q1, p1 and the pose with the small noise qn, pn (all relative to the seed), and dep, the rows whose seed is
    an end position of the position stage."""
    pts = d["pts"][idx].to(dev).float()
    flag = d["flag"][idx].to(dev)
    valid = torch.arange(pts.shape[1], device=dev)[None] < d["n"][idx].to(dev)[:, None]
    q1 = d["q"][idx].to(dev)
    B = len(idx)
    rn = lambda *s: torch.randn(*s, device=dev, generator=g)
    u = rn(B, 3)
    seed = u / u.norm(dim=-1, keepdim=True) * torch.rand(B, 1, device=dev, generator=g).pow(1 / 3) * model.SEED_MAX
    c01 = (flag & 1).long()
    P, cam, _, _ = model.select_points(pts - seed[:, None], valid, c01, n=n, generator=g)
    dep = torch.zeros(B, dtype=torch.bool, device=dev)
    if stage1 is not None and stage1.any():
        _, pe = model.generate(frozen, table, P, cam, geom.qrand(B, dev, g), torch.zeros(B, 3, device=dev), 2, solver="euler")
        dep = stage1 & ((seed + pe).norm(dim=-1) < model.SEED_MAX)
        seed = torch.where(dep[:, None], seed + pe, seed)
        P2, cam2, _, _ = model.select_points(pts - seed[:, None], valid, c01, n=n, generator=g)
        P, cam = torch.where(dep[:, None, None], P2, P), torch.where(dep[:, None], cam2, cam)
    p1 = -seed
    return {"P": P, "cam": cam, "q1": q1, "p1": p1, "dep": dep,
            "qn": geom.qmul(q1, model.qexp(rn(B, 3) * model.DEQ_ROT)), "pn": p1 + rn(B, 3) * model.DEQ_POS * L}


def parse_source(spec):
    """"existing" -> (0, 1, 0); "haar" -> (1, 0, 0); "mix:a,b,c" -> shares of global, local and deployment-like starts."""
    if spec == "existing":
        return (0.0, 1.0, 0.0)
    if spec == "haar":
        return (1.0, 0.0, 0.0)
    w = [float(v) for v in spec.split(":")[1].split(",")]
    assert len(w) == 3 and abs(sum(w) - 1) < 1e-6, "mix:global,local,deploy with shares that sum to 1"
    return tuple(w)


def source_kinds(B, mix, dev, g=None):
    """The kind of start of each row: 0 global, 1 local, 2 deployment-like."""
    return torch.multinomial(torch.tensor(mix, device=dev, dtype=torch.float32), B, replacement=True, generator=g)


def sample_source(kind, b, g=None):
    """Start poses for the batch b (of batch()) by kind [B]:
      0 global   uniform (Haar) rotation, position N(true, (SIGMA_POS L)^2 = 40 mm)
      1 local    the source of flow/model.py around the true pose (34 degrees, 40 mm)
      2 deploy   uniform rotation at the seed, which is an end position of the position stage, with a spread of
                 POS_JITTER (rows where that position was not usable are of kind 0)."""
    q1, p1 = b["q1"], b["p1"]
    B, dev = len(q1), q1.device
    ql, pl = model.sample_source(q1, p1, g)
    qh = geom.qrand(B, dev, g)
    jit = torch.randn(B, 3, device=dev, generator=g)
    k = torch.where((kind == 2) & ~b["dep"], torch.zeros_like(kind), kind)
    q0 = torch.where((k == 1)[:, None], ql, qh)
    p0 = torch.where((k == 2)[:, None], jit * POS_JITTER, pl)
    return q0, p0


# ---------------- controlled evaluation on held-out scenes ----------------
ROT_BINS = (0, 30, 60, 90, 135, 180.01)


@torch.no_grad()
def controlled(solve, table, d, idx, dev, starts="local", per_scene=16, frozen=None, refine=3, seed=11, n=model.N_POINTS):
    """Held-out scenes, starts of one kind, through solve (pts, cam, q, p) -> q, p; errors against the TRUE pose
    before and after `refine` point-to-plane steps (verifier.icp, what the pipeline does before the verifier).
      local    per_scene samples of the source of flow/model.py
      haar     per_scene uniform rotations at N(true, 40 mm)
      deploy   the 32 rotations of flow.propose at the end position of the position stage (as batch(); scenes where
               that position is farther than SEED_MAX from the truth are left out and counted)
    hit = within 10 degrees and 10 mm. Per start kind returns hit rates before / after refinement, the share of
    scenes with at least one hit, medians, the best hypothesis per scene, hit rate by start rotation error, and for
    "deploy" the spread of the 32 end poses (groups of 15 mm / 15 degrees, as flow.propose). The truth is used only to
    place the starts of "local" and "haar" (as the trainer's validation) and to measure errors."""
    from . import verifier as V
    g = torch.Generator(device=dev).manual_seed(seed)
    if starts == "deploy":
        from .propose import orientations
        Q0 = torch.from_numpy(orientations(32)[0].astype(np.float32)).to(dev)
        per_scene = 32
    A = {k: [] for k in ("r0", "e0", "er", "ep", "fr", "fp")}
    groups, used = [], 0
    for i in range(0, len(idx), 32):
        ii = idx[i:i + 32]
        b = batch(d, ii, dev, g, n, torch.ones(len(ii), dtype=torch.bool, device=dev) if starts == "deploy" else None, table, frozen)
        keep = b["dep"] if starts == "deploy" else torch.ones(len(ii), dtype=torch.bool, device=dev)
        if not keep.any():
            continue
        b = {k: v[keep] for k, v in b.items()}
        S = len(b["q1"])
        used += S
        rep = torch.arange(S, device=dev).repeat_interleave(per_scene)
        bb = {k: v[rep] for k, v in b.items()}
        if starts == "deploy":
            q0, p0 = Q0.repeat(S, 1), torch.zeros(len(rep), 3, device=dev)
        else:
            q0, p0 = sample_source(torch.full((len(rep),), 1 if starts == "local" else 0, device=dev), bb, g)
        out = [solve(bb["P"][j:j + 256], bb["cam"][j:j + 256], q0[j:j + 256], p0[j:j + 256]) for j in range(0, len(rep), 256)]
        qe, pe = torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])
        qf, pf = V.icp(table, bb["P"], qe, pe, iters=refine)
        for k, v in zip(A, errors(q0, p0, bb["q1"], bb["p1"]) + errors(qe, pe, bb["q1"], bb["p1"]) + errors(qf, pf, bb["q1"], bb["p1"])):
            A[k].append(v.reshape(S, per_scene).cpu())
        if starts == "deploy":
            from .propose import group
            for s in range(S):
                j = slice(s * 32, (s + 1) * 32)
                groups.append(len(group(qe[j].cpu().numpy().astype(np.float64), pe[j].cpu().numpy().astype(np.float64), np.zeros(32))))
    A = {k: torch.cat(v) for k, v in A.items()}
    hit0, hit1 = (A["er"] < 10) & (A["ep"] < 10), (A["fr"] < 10) & (A["fp"] < 10)
    best = (A["fr"] / 10).maximum(A["fp"] / 10).min(1)
    r = {"scenes": used, "hit": hit0.float().mean().item(), "hit_refined": hit1.float().mean().item(),
         "any": hit0.any(1).float().mean().item(), "any_refined": hit1.any(1).float().mean().item(),
         "rot_p50": A["er"].median().item(), "pos_p50": A["ep"].median().item(),
         "rot_refined_p50": A["fr"].median().item(), "pos_refined_p50": A["fp"].median().item(),
         "best_rot_p50": torch.gather(A["fr"], 1, best.indices[:, None]).median().item(),
         "best_pos_p50": torch.gather(A["fp"], 1, best.indices[:, None]).median().item(),
         "start_rot_p50": A["r0"].median().item(), "start_pos_p50": A["e0"].median().item()}
    for lo, hi in zip(ROT_BINS[:-1], ROT_BINS[1:]):
        m = (A["r0"] >= lo) & (A["r0"] < hi)
        if m.any():
            r[f"hit_{lo}_{int(hi)}"], r[f"hit_refined_{lo}_{int(hi)}"] = hit0[m].float().mean().item(), hit1[m].float().mean().item()
            r[f"rot_p50_{lo}_{int(hi)}"] = A["er"][m].median().item()
    if groups:
        r["groups_p50"], r["groups_mean"] = float(np.median(groups)), float(np.mean(groups))
    return r, A
