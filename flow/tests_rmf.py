"""Checks of the MeanFlow experiment (flow/rmf.py; CPU, double precision).   python -m flow.tests_rmf"""
import math
import tempfile
from pathlib import Path

import torch
import torch.nn as nn

from . import btm, geom, model, rmf
from .tests import _diff, _setup
from .tests_btm import _pair

L = model.POS_SCALE


class _Small(nn.Module):
    """A smooth stand-in for the network: (pose embedding, s, d) -> 6."""

    def __init__(self, seed=0, rot=True):
        super().__init__()
        torch.manual_seed(seed)
        self.f = nn.Sequential(nn.Linear(14, 32), nn.Tanh(), nn.Linear(32, 6)).double()
        self.mask = torch.tensor([1.0 if rot else 0.0] * 3 + [1.0] * 3)

    def forward(self, q, p, s, d):
        return self.f(torch.cat([btm.embed(q, p), s[:, None], d[:, None]], -1)) * self.mask


def _points(B=8, seed=3):
    q0, p0, q1, p1 = _pair(B, seed)
    torch.manual_seed(seed)
    s = 0.1 + 0.6 * torch.rand(B)
    return (*btm.interpolant(q0, p0, q1, p1, s), s, q1, p1)


def test_connection_term_is_the_levi_civita_connection():
    """D_s U = dU/ds + conn(xi, U) against the definition on an embedded manifold: the tangential part of the
    derivative of the embedded vector dE[U] along the curve."""
    qs, ps, xi, *_ = _points()
    torch.manual_seed(0)
    A, B0 = torch.randn(6, 12), torch.randn(6)
    field = lambda q, p: btm.embed(q, p) @ A.T + B0              # body-frame components of a vector field

    def embedded(e):
        q, p = btm.exp_pose(qs, ps, e * xi)
        U, R = field(q, p), geom.qmat(q)
        w = U[:, :3]
        hat = torch.zeros(len(q), 3, 3)
        hat[:, 0, 1], hat[:, 0, 2], hat[:, 1, 0], hat[:, 1, 2], hat[:, 2, 0], hat[:, 2, 1] = -w[:, 2], w[:, 1], w[:, 2], -w[:, 0], -w[:, 1], w[:, 0]
        return U, torch.cat([(R @ hat).flatten(-2) / math.sqrt(2.0), (R @ U[:, 3:, None]).squeeze(-1)], -1)
    e = 1e-5
    (Ua, Wa), (Ub, Wb) = embedded(e), embedded(-e)
    U0 = field(qs, ps)
    want = btm.body_tangent(btm.embed(qs, ps), (Wa - Wb) / (2 * e))
    got = (Ua - Ub) / (2 * e) + rmf.conn(xi, U0)
    assert (want - got).abs().max() < 1e-8, (want - got).abs().max()
    assert ((Ua - Ub) / (2 * e) - want).abs().max() > 1e-2          # the plain derivative of the components is another vector


def test_identity_holds_for_the_flow_to_one_pose():
    """Target = one pose z*: the flow lines are the geodesics to z*, the velocity Log_z(z*) / (1 - s) is parallel
    along them, so U = v for every interval. Both forms of the objective have no residual there; without the
    connection term the paper's form has one (the body frame of the translation turns)."""
    qs, ps, xi, s, q1, p1 = _points()
    vel = lambda q, p, s_, d_: btm.log_pose(q, p, q1, p1) / (1 - s_)[:, None]
    assert (vel(qs, ps, s, 1 - s) - xi).abs().max() < 1e-9
    for d in (1 - s, 0.5 * (1 - s)):
        for form in ("pt", "map"):
            _, _, st = rmf.rmf_loss(vel, qs, ps, xi, s, d, "exact", form, (q1, p1))
            assert st["resid"] < 1e-16, (form, st)
        assert rmf.rmf_loss(vel, qs, ps, xi, s, d, "none")[2]["resid"] > 1e-3
    # the step over the whole rest of the interval is the data pose
    qe, pe = rmf.jump(vel, qs, ps, s, 1 - s)
    assert _diff(qe, pe, q1, p1).abs().max() < 1e-9
    assert rmf.rmf_loss(vel, qs, ps, xi, s, 1 - s, z1=(q1, p1))[2]["end_err"] < 1e-8


def test_total_derivative_against_finite_differences():
    """Forward mode through the perception network with two time inputs, along (xi, ds = 1, dd = -1)."""
    net, table, pts, cam, q, p = _setup(B=5)
    pn = rmf.PairNet().double()
    pn.load_state_dict(net.state_dict(), strict=False)
    for prm in pn.cond_d[-1].parameters():
        nn.init.normal_(prm, std=0.3)
    vel = rmf.net_vel(pn, table, pts, cam, pair=True)
    xi, s, d = torch.randn(5, 6) * 0.3, 0.2 + 0.3 * torch.rand(5), 0.1 + 0.3 * torch.rand(5)
    U, dU, F, dF = rmf.total_derivative(vel, q, p, s, d, xi)
    e = 1e-6
    a, b = btm.exp_pose(q, p, e * xi), btm.exp_pose(q, p, -e * xi)
    Ua, Ub = vel(*a, s + e, d - e), vel(*b, s - e, d + e)
    fdU = (Ua - Ub) / (2 * e)
    fdF = (btm.embed(*btm.exp_pose(*a, (d - e)[:, None] * Ua)) - btm.embed(*btm.exp_pose(*b, (d + e)[:, None] * Ub))) / (2 * e)
    assert dU.abs().max() > 1e-2 and (fdU - dU).abs().max() < 2e-5 * dU.abs().max(), (fdU - dU).abs().max()
    assert (fdF - dF).abs().max() < 2e-5 * dF.abs().max(), (fdF - dF).abs().max()
    # the times matter: with them frozen the derivative is another one
    dU0 = rmf.total_derivative(lambda q_, p_, s_, d_: vel(q_, p_, s, d), q, p, s, d, xi)[1]
    assert (dU - dU0).abs().max() > 1e-4


def _grads(loss, net):
    return torch.cat([g.flatten() for g in torch.autograd.grad(loss, list(net.parameters()), retain_graph=True)])


def test_stop_gradient_and_the_two_terms():
    """l1 + l2 has the gradient of | U - sg[xi + d D_s U] |^2, and not that of the residual differentiated through
    the derivative."""
    qs, ps, xi, s, _, _ = _points()
    net, d = _Small(), 1 - s
    l1, l2, st = rmf.rmf_loss(net, qs, ps, xi, s, d)
    U, dU, _, _ = rmf.total_derivative(net, qs, ps, s, d, xi)
    tgt = xi + d[:, None] * (dU + rmf.conn(xi, U))
    g = _grads(l1 + l2, net)
    g_sg = _grads((U - tgt.detach()).pow(2).sum(-1).mean(), net)
    g_full = _grads((U - tgt).pow(2).sum(-1).mean(), net)
    assert (g - g_sg).abs().max() < 1e-12 and (g - g_full).abs().max() > 1e-3
    assert abs(st["resid"] - (U - tgt).pow(2).sum(-1).mean().item()) < 1e-12 and abs(st["fm"] - l1.item()) < 1e-12
    # adaptive weight: per sample sg[1 / (resid + 0.01)^p], no gradient through the weight
    a1, a2, _ = rmf.rmf_loss(net, qs, ps, xi, s, d, adaptive_p=1.0)
    wgt = ((U - tgt).pow(2).sum(-1).detach() + 0.01).pow(-1.0)
    assert (_grads(a1 + a2, net) - _grads((wgt * (U - tgt.detach()).pow(2).sum(-1)).mean(), net)).abs().max() < 1e-12
    # supervised term on the rows that end at the data
    _, _, _, _, q1, p1 = _points()
    dd = torch.where(torch.arange(len(s)) % 2 == 0, 1 - s, 0.5 * (1 - s))
    b1, b2, st = rmf.rmf_loss(net, qs, ps, xi, s, dd, z1=(q1, p1), end_anchor=2.0)
    c1, c2, _ = rmf.rmf_loss(net, qs, ps, xi, s, dd, z1=(q1, p1))
    Fe = btm.embed(*rmf.jump(net, qs, ps, s, dd))
    an = ((Fe - btm.embed(q1, p1)).pow(2).sum(-1) * (torch.arange(len(s)) % 2 == 0)).mean()
    assert abs((b1 - c1 - 2.0 * an).item()) < 1e-12 and abs(b2.item() - c2.item()) < 1e-12 and st["anchor"] > 0
    # no interval: plain flow matching
    l1, l2, _ = rmf.rmf_loss(net, qs, ps, xi, s, torch.zeros_like(s))
    assert l2.abs() < 1e-15


def test_map_form_in_flat_space():
    """Without rotation (no angular velocity of the path, none in the output) the manifold is R^3 and the condition
    on the step has exactly the gradient of the average-velocity form."""
    qs, ps, xi, s, _, _ = _points()
    xi = xi * torch.tensor([0.0] * 3 + [1.0] * 3)
    net, d = _Small(rot=False), 0.7 * (1 - s)
    a = rmf.rmf_loss(net, qs, ps, xi, s, d, form="pt")
    b = rmf.rmf_loss(net, qs, ps, xi, s, d, form="map")
    assert (_grads(a[0] + a[1], net) - _grads(b[0] + b[1], net)).abs().max() < 1e-10
    # with rotation the two are different objectives
    qs, ps, xi, s, _, _ = _points()
    net = _Small()
    a = rmf.rmf_loss(net, qs, ps, xi, s, d, form="pt")
    b = rmf.rmf_loss(net, qs, ps, xi, s, d, form="map")
    assert (_grads(a[0] + a[1], net) - _grads(b[0] + b[1], net)).abs().max() > 1e-4
    # rows without length fall back to flow matching
    z = torch.zeros_like(s)
    a, b = rmf.rmf_loss(net, qs, ps, xi, s, z, form="pt"), rmf.rmf_loss(net, qs, ps, xi, s, z, form="map")
    assert (_grads(a[0] + a[1], net) - _grads(b[0] + b[1], net)).abs().max() < 1e-12


def test_gradient_projection():
    th = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    a, b = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([-1.0, 1.0, 0.0])
    cos = rmf.pcgrad([th], (a * th).sum(), (b * th).sum())
    g = th.grad
    assert abs(cos + 1 / math.sqrt(2)) < 1e-9 and (g @ a) > -1e-9 and (g @ b) > -1e-9
    assert (g - ((a - (a @ b) / (b @ b) * b) + (b - (a @ b) / (a @ a) * a))).abs().max() < 1e-9
    b = torch.tensor([1.0, 1.0, 0.0])
    rmf.pcgrad([th], (a * th).sum(), (b * th).sum())
    assert (th.grad - (a + b)).abs().max() < 1e-12                  # no conflict: the plain sum
    # on a network: parameters one term does not reach are handled, and without conflict it is backward of the sum
    qs, ps, xi, s, _, _ = _points()
    net = _Small()
    l1, l2, _ = rmf.rmf_loss(net, qs, ps, xi, s, 1 - s)
    cos = rmf.pcgrad(list(net.parameters()), l1, l2)
    got = torch.cat([p.grad.flatten() for p in net.parameters()])
    g1, g2 = _grads(l1, net), _grads(l2, net)
    assert abs(cos - (g1 @ g2 / (g1.norm() * g2.norm())).item()) < 1e-9 and (got @ g1) > -1e-9 and (got @ g2) > -1e-9


def test_network_with_two_times():
    """At the start it is the one-time network for every d; it loads a flow-matching checkpoint; --init fm gives the
    velocity of that model towards the data."""
    net, table, pts, cam, q, p = _setup()
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"model": net.float().state_dict(), "width": 1, "config": {}}, Path(tmp) / "fm.pt")
        pn = rmf.make_net(True, init="fm", fm_path=Path(tmp) / "fm.pt").double().eval()
        one = rmf.make_net(False, init="fm", fm_path=Path(tmp) / "fm.pt").double().eval()
    net = net.double()
    extra = sum(x.numel() for x in pn.parameters()) - sum(x.numel() for x in net.parameters())
    assert extra == sum(x.numel() for x in pn.cond_d.parameters()) and extra < 0.01 * sum(x.numel() for x in net.parameters()), extra
    s = torch.rand(len(q))
    want = -model.field(net, table, pts, cam, q, p, 1 - s)[0]
    for d in (torch.zeros_like(s), 1 - s, torch.rand(len(q))):
        assert (rmf.net_vel(pn, table, pts, cam, True)(q, p, s, d) - want).abs().max() < 1e-12
    assert (rmf.net_vel(one, table, pts, cam, False)(q, p, s, 1 - s) - want).abs().max() < 1e-12
    for prm in pn.cond_d[-1].parameters():
        nn.init.normal_(prm, std=0.3)
    v = rmf.net_vel(pn, table, pts, cam, True)
    assert (v(q, p, s, torch.zeros_like(s)) - v(q, p, s, 1 - s)).abs().max() > 1e-4


def test_times():
    g = torch.Generator().manual_seed(0)
    s, d = rmf.sample_times(20000, "cpu", "end", g=g)
    assert (s + d - 1).abs().max() < 1e-12 and s.min() >= 0
    s, d = rmf.sample_times(20000, "cpu", "pair", 0.25, 0.25, g)
    assert d.min() >= 0 and (s + d).max() <= 1 + 1e-12
    assert abs((d == 0).float().mean() - 0.25) < 0.02 and abs(((s + d) > 1 - 1e-9).float().mean() - 0.25) < 0.02


def test_pose_stage_interface():
    """Checkpoints of both modes are read back as the pose_solve of flow.propose. One step in the mode "end" is one
    application of the map of flow/btm.py with the time held at 1: the same graph as a one-step pose stage."""
    torch.set_default_dtype(torch.float32)
    try:
        G = 16
        a = (torch.arange(G) + 0.5) / G * 2 * model.TABLE_HALF - model.TABLE_HALF
        c = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
        table = torch.cat([0.05 * c / c.norm(dim=-1, keepdim=True), c / c.norm(dim=-1, keepdim=True)], -1)
        X, cam, q = torch.randn(7, 64, 3) * 0.06, torch.sign(torch.randn(7, 64)), geom.qrand(7, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            for times, net in (("end", model.FlowNet()), ("pair", rmf.PairNet())):
                for prm in list(net.head[-1].parameters()) + (list(net.cond_d[-1].parameters()) if times == "pair" else []):
                    nn.init.normal_(prm, std=0.05)
                path = Path(tmp) / f"{times}.pt"
                torch.save({"kind": "rmf", "model": net.state_dict(), "width": 1, "config": {"times": times, "act": "gelu"}}, path)
                for n in (1, 2, 3):
                    f, name = btm.load_pose(path, table, torch.device("cpu"), n)
                    qe, pe = f(X, cam, q)
                    assert qe.shape == (7, 4) and pe.shape == (7, 3) and (qe.norm(dim=-1) - 1).abs().max() < 1e-5, name
                    if n == 2:                                    # the split of two steps: 0.5 is the default
                        qh, ph = btm.load_pose(path, table, torch.device("cpu"), 2, 0.5)[0](X, cam, q)
                        qo, po = btm.load_pose(path, table, torch.device("cpu"), 2, 0.3)[0](X, cam, q)
                        assert (qe - qh).abs().max() < 1e-6 and (pe - ph).abs().max() < 1e-6 and (pe - po).abs().max() > 1e-6
                    if times == "end" and n == 1:
                        ref = btm.iterate(btm.net_disp(net.eval(), table, X, cam, 1.0), q, torch.zeros(7, 3), 1)
                        assert (qe - ref[0]).abs().max() < 1e-6 and (pe - ref[1]).abs().max() < 1e-6
    finally:
        torch.set_default_dtype(torch.float64)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
    torch.set_default_dtype(torch.float32)
