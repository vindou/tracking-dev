"""Experiment: Riemannian MeanFlow on SO(3) x R^3 for the pose stage (Zhong et al., "Riemannian MeanFlow for One-Step
Generation on Manifolds", arXiv 2603.10718v3), the second line next to the Beckmann-transport one (flow/btm.py). It
uses the geometry, the interpolant, the data and the evaluation of flow/btm.py; the mathematics, the plan and the
results are in flow/RMF.md. Nothing here is used by the deployed path.

Conventions (those of flow/btm.py):
  time       s = 0 is the source, s = 1 the data; the network of flow/model.py gets its own time t = 1 - s.
  average    U(z, s, d) in the tangent space at z (body frame): the average over [s, s + d] of the velocity of the
  velocity   flow line through z at time s, each velocity parallel-transported back along the line to z (the paper's
             equation 5 with the base point at the earlier time). One step: z <- Exp_z(d U(z, s, d)).
  identity   U = v + d D_s U (the paper's equation 6 in this orientation), D_s the covariant derivative along the
             line with the end time s + d fixed. In body-frame coordinates
                 D_s U = d/ds [components of U] + conn(velocity of the line, U),
                 conn((w, .), (a, b)) = (w x a / 2, w x b),
             exactly: w x a / 2 is the Levi-Civita connection of the bi-invariant metric of SO(3) in a left-invariant
             frame, w x b is there because the body frame of the translation turns with the rotation. The paper's
             practical rule leaves the connection term out (its appendix B bounds what is lost in normal
             coordinates); in the body frame the second part is not small, so it is kept here (cov = "exact";
             "none" is the paper's rule, as an ablation).
  two modes  times = "end": the interval always ends at the data (d = 1 - s), so the unchanged network with its one
             time input is enough; times = "pair": any interval, the network gets d as a second input (PairNet)."""
import torch
import torch.nn as nn

from . import btm, geom, model

L = btm.L


class PairNet(model.FlowNet):
    """The network of flow/model.py with the length d of the interval as a second time input: the same sixteen
    frequencies through a small branch (6,400 weights, 0.5 % of the network) added to the embedding of time and seed.
    The branch ends in a layer of zeros, so at the start the network is the one-time network for every d."""

    def __init__(self, w=1, act="gelu"):
        super().__init__(w, act)
        self.cond_d = nn.Sequential(model.mlp([32, 64], act=act), nn.Linear(64, 64))
        nn.init.zeros_(self.cond_d[-1].weight)
        nn.init.zeros_(self.cond_d[-1].bias)

    def forward(self, x, t, seed_b):
        """t [B, 2]: the time of flow/model.py (1 - s) and d."""
        N = x.shape[1]
        te, de = t[:, :1] * self.freq[None], t[:, 1:] * self.freq[None]
        c = self.cond(torch.cat([torch.sin(te), torch.cos(te), seed_b], -1)) + self.cond_d(torch.cat([torch.sin(de), torch.cos(de)], -1))
        f = self.local(x)
        g1 = f.max(dim=1).values
        h = self.mid(torch.cat([f, g1[:, None].expand(-1, N, -1), c[:, None].expand(-1, N, -1)], -1))
        gmax = h.max(dim=1).values
        out = self.head(torch.cat([gmax, h.mean(dim=1), c], -1))
        seg = self.seg(torch.cat([f, self.gseg(gmax)[:, None].expand(-1, N, -1)], -1)).squeeze(-1)
        return out, seg


def make_net(pair, width=1, act="gelu", init="zero", fm_path=None, dev="cpu"):
    """The network at the start. init as btm.init_net: "fm" loads a flow-matching checkpoint and negates its last
    layer, so that U(z, s, d) starts as the velocity of that model towards the data at time s, which is the right
    value at d = 0 for every s."""
    if not pair:
        return btm.init_net(init, width, act, fm_path, dev)
    net = PairNet(width, act).to(dev)
    if init != "zero":
        net.load_state_dict(model.load(fm_path, dev).state_dict(), strict=False)
        with torch.no_grad():
            for prm in net.head[-1].parameters():
                prm.mul_(-1.0 if init == "fm" else 0.0)
    return net


def net_vel(net, table, pts, cam, pair=False):
    """vel(q, p, s, d) -> U [B, 6] of the perception network on the point sets pts, cam (s, d: tensors [B])."""
    def vel(q, p, s, d):
        t = 1.0 - s
        return model.field(net, table, pts, cam, q, p, torch.stack([t, d], -1) if pair else t)[0]
    return vel


# ---------------- the identity and the losses ----------------
def conn(xi, U):
    """The connection term of the body frame: D_s U = dU/ds + conn(xi, U) along a curve of velocity xi."""
    w = xi[:, :3]
    return torch.cat([0.5 * torch.cross(w, U[:, :3], dim=-1), torch.cross(w, U[:, 3:], dim=-1)], -1)


def jump(vel, q, p, s, d):
    """Exp_z(d U(z, s, d)): the step over the interval."""
    return btm.exp_pose(q, p, d[:, None] * vel(q, p, s, d))


def total_derivative(vel, q, p, s, d, xi):
    """U(z, s, d), F = E(Exp_z(d U)) and their derivatives along the path through z of velocity xi (body frame) as
    time runs with the end of the interval fixed (s -> s + e, d -> d - e), by forward-mode differentiation through
    everything vel computes from the pose and the times. dU are the derivatives of the body-frame components."""
    w, v = xi[:, :3], (geom.qmat(q) @ xi[:, 3:, None]).squeeze(-1) * L

    def fn(a, c, e):
        q2, p2 = geom.qmul(q, model.qexp(a)), p + c
        U = vel(q2, p2, s + e, d - e)
        return U, btm.embed(*btm.exp_pose(q2, p2, (d - e)[:, None] * U))
    zero = torch.zeros_like(w)
    (U, F), (dU, dF) = torch.func.jvp(fn, (zero, zero, torch.zeros_like(s)), (w, v, torch.ones_like(s)))
    return U, dU, F, dF


def rmf_loss(vel, qs, ps, xi, s, d, cov="exact", form="pt", z1=None, d_min=1e-3, adaptive_p=0.0, end_anchor=0.0):
    """The MeanFlow objective at the points (qs, ps) of the interpolant with velocity xi, times s and interval d.
      form "pt"    the paper's: | U - sg[xi + d D_s U] |_g^2, written as its two terms (the paper's equation 12)
                       l1 = | U - xi |^2            flow matching, as if the interval had no length
                       l2 = -2 d < U, sg[D_s U] >   the correction for its length
                   (their sum has the gradient of the square; the sign of l2 is that of the base point at the earlier
                   time). cov "exact": D_s U with the connection term; "none": the plain derivative of the components.
      form "map"   the same condition on the step itself: Exp_z(d U(z, s, d)) must not change along a flow line
                   while the end time is fixed, | F - sg[F + dF/ds] |^2 / d in the embedding, which is the transport
                   term of btm.btm_loss for a map that knows the time. In flat space it has the gradient of form
                   "pt"; on SO(3) it asks for the step that lands on the flow line (Log of the flow map / d), which
                   the parallel-transported average is only when the lines are geodesics. Rows with d < d_min use l1.
    adaptive_p > 0 (not in this paper; the weighting of the original MeanFlow, Geng et al. 2025): every sample is
    weighted by sg[1 / (resid + 0.01)^p], which turns the square into a robust loss against large targets.
    end_anchor > 0 (not MeanFlow; a supervised term): on the rows whose interval ends at the data, end_anchor times
    | E(Exp_z(d U)) - E(z1) |^2 is added to l1: the step must land on the data pose of that row. With a target that
    is one pose this is the value the average velocity has at the optimum, given directly instead of bootstrapped.
    Everything in the target is detached. Returns the means of l1 and l2 (form "map": l2 is the map term, l1 only the
    rows without length) and detached statistics: fm = | U - xi |^2, resid = the squared distance to the target,
    corr_rms = the size of the correction d D_s U (or dF/ds), and with z1 = (q1, p1) end_err, the distance in the
    metric between the step and the data pose on the rows whose interval ends at the data."""
    U, dU, F, dF = total_derivative(vel, qs, ps, s, d, xi)
    fm = (U - xi).pow(2).sum(-1)
    if form == "pt":
        DU = dU.detach() + (conn(xi, U.detach()) if cov == "exact" else 0.0)
        l1, l2 = fm, -2.0 * d * (U * DU).sum(-1)
        corr = d[:, None] * DU
        resid = (U.detach() - xi - corr).pow(2).sum(-1)
    else:
        dF = dF.detach()
        tr = (F - (F + dF).detach()).pow(2).sum(-1)
        has = d > d_min
        l1, l2 = torch.where(has, torch.zeros_like(fm), fm), torch.where(has, tr / d.clamp_min(d_min), torch.zeros_like(tr))
        corr, resid = dF, tr.detach()
    if adaptive_p > 0:
        wgt = (resid.detach() + 0.01).pow(-adaptive_p)
        l1, l2 = wgt * l1, wgt * l2
    end = (s + d) > 1 - 1e-6
    anchor = None
    if end_anchor > 0 and z1 is not None:
        anchor = torch.where(end, (F - btm.embed(*z1)).pow(2).sum(-1), torch.zeros_like(fm))
        l1 = l1 + end_anchor * anchor
    st = {"fm": fm.detach().mean().item(), "resid": resid.mean().item(), "corr_rms": corr.pow(2).sum(-1).mean().sqrt().item()}
    if anchor is not None:
        st["anchor"] = anchor.detach().sum().item() / max(int(end.sum()), 1)
    if z1 is not None:
        if end.any():
            st["end_err"] = btm.dist2(F.detach(), btm.embed(*z1))[end].mean().sqrt().item()
    return l1.mean(), l2.mean(), st


def pcgrad(params, l1, l2, eps=1e-12):
    """The paper's equations 15 and 16 for the two terms: where the gradients disagree (negative inner product) each
    loses its component along the other; the sum is written to .grad. Returns the cosine of the two gradients."""
    gs = []
    for l in (l1, l2):
        g = torch.autograd.grad(l, params, retain_graph=True, allow_unused=True)
        gs.append([torch.zeros_like(p) if x is None else x for x, p in zip(g, params)])
    dot = sum((a * b).sum() for a, b in zip(*gs))
    n1, n2 = (sum(a.pow(2).sum() for a in g) for g in gs)
    k1, k2 = (dot / (n2 + eps), dot / (n1 + eps)) if dot < 0 else (0.0, 0.0)
    for p, a, b in zip(params, *gs):
        p.grad = (a - k1 * b) + (b - k2 * a)
    return (dot / (n1.sqrt() * n2.sqrt() + eps)).item()


def sample_times(B, dev, times="end", r_eq_t=0.25, p_end=0.25, g=None):
    """s uniform in [0, 1] and the interval d. "end": d = 1 - s. "pair": with probability r_eq_t no length (plain flow
    matching, the paper's "r = t" share), with probability p_end up to the data, else uniform in [0, 1 - s]."""
    s = torch.rand(B, device=dev, generator=g)
    if times == "end":
        return s, 1 - s
    k, d = torch.rand(B, device=dev, generator=g), (1 - s) * torch.rand(B, device=dev, generator=g)
    return s, torch.where(k < r_eq_t, torch.zeros_like(d), torch.where(k < r_eq_t + p_end, 1 - s, d))


# ---------------- inference ----------------
@torch.no_grad()
def steps(vel, q, p, n, split=0.0):
    """n steps from s = 0 to s = 1: z <- Exp_z(d U(z, s, d)) over equal intervals, or for n = 2 and split > 0 over
    [0, split] and [split, 1]. In the mode "end" the network ignores d and U is the average up to the data, so a step
    covers the first part of what the network sees as remaining."""
    times = [0.0, split, 1.0] if (n == 2 and split > 0) else [k / n for k in range(n + 1)]
    for a, b in zip(times[:-1], times[1:]):
        s = torch.full((q.shape[0],), a, device=q.device, dtype=q.dtype)
        q, p = jump(vel, q, p, s, torch.full_like(s, b - a))
    return q, p


def solver(net, ck, table, n, split=0.0):
    """(pts, cam, q, p) -> q, p of a checkpoint of kind "rmf", and its name. With n = 1 and the mode "end" this is one
    evaluation at the network time 1 and Exp of the output: the graph of a one-step pose stage."""
    pair = ck["config"].get("times") == "pair"
    return (lambda X, c, q, p: steps(net_vel(net, table, X, c, pair), q, p, n, split)), f"mean flow ({ck['config'].get('times')}) x {n}" + (f", split {split:g}" if split else "")
