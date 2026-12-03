"""Checks of the Beckmann-transport experiment (flow/btm.py; CPU, double precision).   python -m flow.tests_btm

As in flow.tests a small random network stands in for the trained one and the table is that of a sphere. The table is
piecewise trilinear and the pooling takes maxima, so the map has kinks; derivative checks use generic points."""
import math
import tempfile
from pathlib import Path

import torch

from . import btm, geom, model
from .tests import _diff, _setup

L = model.POS_SCALE


def _disp(seed=0, B=4, N=40):
    net, table, pts, cam, q, p = _setup(B, N, seed)
    return net, table, pts, cam, q, p, btm.net_disp(net, table, pts, cam, 1.0)


def _pair(B, seed=1):
    g = torch.Generator().manual_seed(seed)
    q0, q1 = geom.qrand(B, "cpu", g).double(), geom.qrand(B, "cpu", g).double()
    return q0, torch.randn(B, 3, generator=g, dtype=torch.double) * 0.05, q1, torch.randn(B, 3, generator=g, dtype=torch.double) * 0.05


def test_identity_at_initialisation():
    """The zero last layer makes the map the identity and the drift zero. The identity keeps the data pose (boundary
    term zero) but is not constant along the paths: its transport term is |xi|^2."""
    _, table, pts, cam, q, p = _setup()
    net = model.FlowNet().double()
    q2, p2 = btm.apply_map(btm.net_disp(net, table, pts, cam), q, p)
    assert _diff(q, p, q2, p2).abs().max() < 1e-12
    xi = torch.randn(len(q), 6)
    _, st = btm.btm_loss(btm.net_disp(net, table, pts, cam), q, p, xi, q, p)
    assert st["boundary"] < 1e-24 and abs(st["transport"] - xi.pow(2).sum(-1).mean().item()) < 1e-9


def test_outputs_are_poses():
    """Three applications: unit quaternions, orthogonal matrices of determinant 1."""
    *_, q, p, disp = _disp()
    q3, p3 = btm.iterate(disp, q, p, 3)
    R = geom.qmat(q3)
    assert (q3.norm(dim=-1) - 1).abs().max() < 1e-12 and (R @ R.transpose(1, 2) - torch.eye(3)).abs().max() < 1e-12
    assert (torch.linalg.det(R) - 1).abs().max() < 1e-12 and torch.isfinite(p3).all()


def test_quaternion_sign():
    """q and -q are the same rotation: same embedding, same map (as a pose), same loss."""
    *_, q, p, disp = _disp()
    assert (btm.embed(q, p) - btm.embed(-q, p)).abs().max() == 0
    assert (btm.embed(*btm.apply_map(disp, q, p)) - btm.embed(*btm.apply_map(disp, -q, p))).abs().max() < 1e-12
    q0, p0, q1, p1 = _pair(len(q))
    s = torch.rand(len(q))
    for a, b in ((q0, -q1), (-q0, q1)):
        x, y = btm.interpolant(q0, p0, q1, p1, s), btm.interpolant(a, p0, b, p1, s)
        assert (btm.embed(x[0], x[1]) - btm.embed(y[0], y[1])).abs().max() < 1e-9 and (x[2] - y[2]).abs().max() < 1e-9


def test_translation_is_in_the_body_frame():
    """Exp_z((0, u)) moves the position by L R u and leaves the rotation; Log inverts Exp; one application of the map
    is one Euler step of size 1 of the same outputs read as a field (model._step runs with the sign of its h)."""
    net, table, pts, cam, q, p, disp = _disp()
    u = torch.randn(len(q), 3)
    q2, p2 = btm.exp_pose(q, p, torch.cat([torch.zeros_like(u), u], -1))
    assert (q2 - q).abs().max() < 1e-12 and (p2 - p - L * (geom.qmat(q) @ u[..., None]).squeeze(-1)).abs().max() < 1e-12
    xi = torch.randn(len(q), 6) * 0.5
    assert (btm.log_pose(q, p, *btm.exp_pose(q, p, xi)) - xi).abs().max() < 1e-6
    qm, pm = btm.apply_map(disp, q, p)
    qe, pe = model._step(net, table, pts, cam, q, p, 1.0, 1.0, "euler")
    assert _diff(qm, pm, qe, pe).abs().max() < 1e-12


def test_interpolant_runs_from_the_source_to_the_data():
    """Ends, direction, and the reversal against model.fm_pair (data at t = 0, source at t = 1)."""
    q0, p0, q1, p1 = _pair(60)
    one, zero = torch.ones(60), torch.zeros(60)
    for sched in ("linear", "quad", "piecewise:0.5"):
        qa, pa, _ = btm.interpolant(q0, p0, q1, p1, zero, sched)
        qb, pb, vb = btm.interpolant(q0, p0, q1, p1, one, sched)
        assert _diff(q0, p0, qa, pa).abs().max() < 1e-6 and _diff(q1, p1, qb, pb).abs().max() < 1e-6, sched
        if sched != "linear":
            assert vb.abs().max() < 1e-12, "a self-stopping schedule ends with zero velocity"
    s = torch.rand(60) * 0.9
    qs, ps, v = btm.interpolant(q0, p0, q1, p1, s)
    # the velocity points at the data: following it for the remaining time arrives there
    q2, p2 = btm.exp_pose(qs, ps, (1 - s)[:, None] * v)
    assert _diff(q1, p1, q2, p2).abs().max() < 1e-6
    # the distance to the data falls along the interpolant
    assert (btm.log_pose(qs, ps, q1, p1) * v).sum(-1).min() > 0
    qt, pt, target = model.fm_pair(q1, p1, q0, p0, 1 - s)
    assert _diff(qs, ps, qt, pt).abs().max() < 1e-6 and (v + target).abs().max() < 1e-6


def test_velocity_is_the_derivative_of_the_interpolant():
    """For every schedule the velocity equals the finite difference of the interpolant in s (not a weight on the
    velocity of another interpolant), and the piecewise schedule is C^1 at its break."""
    q0, p0, q1, p1 = _pair(40, 3)
    s, e = torch.rand(40) * 0.8 + 0.1, 1e-5
    for sched in ("linear", "quad", "piecewise:0.3", "piecewise:0.7"):
        qs, ps, v = btm.interpolant(q0, p0, q1, p1, s, sched)
        a, b = btm.interpolant(q0, p0, q1, p1, s + e, sched), btm.interpolant(q0, p0, q1, p1, s - e, sched)
        fd = (btm.log_pose(qs, ps, a[0], a[1]) - btm.log_pose(qs, ps, b[0], b[1])) / (2 * e)
        assert (fd - v).abs().max() < 1e-5 * (1 + v.abs().max()), (sched, (fd - v).abs().max())
    c = torch.tensor([0.5])
    lo, hi = btm.schedule("piecewise:0.5", c - 1e-9), btm.schedule("piecewise:0.5", c + 1e-9)
    assert abs(lo[0] - hi[0]) < 1e-8 and abs(lo[1] - hi[1]) < 1e-8


def test_embedding_has_the_metric():
    """|dE[xi]| = |xi|_g; the chord in the embedding and the geodesic distance agree to second order; dist2 is the
    squared norm of Log, also at zero distance and with a gradient there."""
    q0, p0, _, _ = _pair(50, 4)
    xi = torch.randn(50, 6)
    e = 1e-6
    a, b = btm.exp_pose(q0, p0, e * xi), btm.exp_pose(q0, p0, -e * xi)
    dE = (btm.embed(*a) - btm.embed(*b)) / (2 * e)
    assert (dE.norm(dim=-1) - xi.norm(dim=-1)).abs().max() < 1e-7
    assert (btm.body_tangent(btm.embed(q0, p0), dE) - xi).abs().max() < 1e-7
    xi = xi / xi.norm(dim=-1, keepdim=True) * torch.rand(50, 1) * 2.5
    q2, p2 = btm.exp_pose(q0, p0, xi)
    assert (btm.dist2(btm.embed(q0, p0), btm.embed(q2, p2)) - xi.pow(2).sum(-1)).abs().max() < 1e-8
    small = btm.exp_pose(q0, p0, 0.01 * xi)
    chord = (btm.embed(q0, p0) - btm.embed(*small)).pow(2).sum(-1)
    assert ((chord - (0.01 * xi).pow(2).sum(-1)).abs() < 1e-4 * chord).all()
    F = btm.embed(q0, p0).requires_grad_(True)
    d = btm.dist2(F, btm.embed(q0, p0))
    assert d.abs().max() < 1e-20 and torch.isfinite(torch.autograd.grad(d.sum(), F)[0]).all()


def test_directional_derivative_against_finite_differences():
    """The Jacobian-vector product through the whole pipeline (body-frame points, table, features, both pooling
    stages, head, Exp, embedding) against central differences of the map, and the finite-difference mode."""
    *_, q, p, disp = _disp(B=6)
    xi = torch.randn(len(q), 6) * 0.3
    F, dF = btm.map_jvp(disp, q, p, xi)
    assert dF.norm(dim=-1).min() > 1e-2
    for e in (1e-5, 1e-6):
        a, b = btm.exp_pose(q, p, e * xi), btm.exp_pose(q, p, -e * xi)
        fd = (btm.embed(*btm.apply_map(disp, *a)) - btm.embed(*btm.apply_map(disp, *b))) / (2 * e)
        assert (fd - dF).abs().max() < 2e-5 * dF.abs().max(), (e, (fd - dF).abs().max(), dF.abs().max())
    F2, dF2 = btm.map_jvp(disp, q, p, xi, mode="fd", fd_eps=1e-5)
    assert (F - F2).abs().max() < 1e-12 and (dF - dF2).abs().max() < 2e-5 * dF.abs().max()
    # the map depends on the pose through the features, not only through Exp: with the network's output frozen the
    # derivative is another one
    f0 = disp(q, p).detach()
    _, dF0 = btm.map_jvp(lambda qq, pp: f0, q, p, xi)
    assert (dF - dF0).norm(dim=-1).min() > 1e-3
    # linear in the tangent
    assert (btm.map_jvp(disp, q, p, 2 * xi)[1] - 2 * dF).abs().max() < 1e-9


def test_stop_gradient():
    """The gradient of the transport term is -2 eta <sg dF, dF/dtheta>, for the value from the forward-mode pass too;
    it is not the gradient of the squared residual, and nothing flows through the target."""
    net, table, pts, cam, q, p, disp = _disp(B=5)
    prm = [x for x in net.parameters() if x.requires_grad]
    xi = torch.randn(len(q), 6) * 0.3
    eta = 0.7
    loss, st = btm.btm_loss(disp, q, p, xi, q, p, eta=eta, lam=0.0)
    g = torch.autograd.grad(loss, prm, allow_unused=True)
    F, dF = btm.map_jvp(disp, q, p, xi)
    assert abs(loss.item() - eta ** 2 * dF.detach().pow(2).sum(-1).mean().item()) < 1e-12 and abs(st["transport"] - loss.item()) < 1e-12
    F_plain = btm.embed(*btm.apply_map(disp, q, p))
    ref = torch.autograd.grad(-2 * eta * (dF.detach() * F_plain).sum(-1).mean(), prm, allow_unused=True)
    res = torch.autograd.grad(eta ** 2 * dF.pow(2).sum(-1).mean(), prm, allow_unused=True)
    cat = lambda gs: torch.cat([x.flatten() for x in gs if x is not None])
    g, ref, res = cat(g), cat(ref), cat(res)
    assert (g - ref).norm() < 1e-9 * ref.norm(), (g - ref).norm() / ref.norm()
    assert (g - res).norm() > 0.1 * g.norm(), "the stop-gradient update must differ from residual minimisation"
    # the finite-difference mode gives the same update
    g2 = cat(torch.autograd.grad(btm.btm_loss(disp, q, p, xi, q, p, eta=eta, lam=0.0, mode="fd")[0], prm, allow_unused=True))
    assert (g - g2).norm() < 1e-3 * g.norm()


def test_intrinsic_form_gives_the_same_update():
    """The transport term as a squared geodesic distance to Exp_T(eta dT[I_s']) has the same value and the same
    gradient as the term in R^12: the gradient of d_g^2(x, c) in x is -2 Log_x(c), and Log_T(Exp_T(eta v)) = eta v
    (while eta times the rotation part of v stays below pi). The two forms are one objective."""
    net, table, pts, cam, q, p, disp = _disp(B=5)
    prm = [x for x in net.parameters() if x.requires_grad]
    xi = torch.randn(len(q), 6) * 0.3
    cat = lambda gs: torch.cat([x.flatten() for x in gs if x is not None])
    for eta in (1.0, 0.2):
        le = btm.btm_loss(disp, q, p, xi, q, p, eta=eta, lam=0.0)[0]
        li = btm.btm_loss(disp, q, p, xi, q, p, eta=eta, lam=0.0, form="intrinsic")[0]
        ge, gi = cat(torch.autograd.grad(le, prm, allow_unused=True)), cat(torch.autograd.grad(li, prm, allow_unused=True))
        assert abs(le.item() - li.item()) < 1e-9 * le.item() and (ge - gi).norm() < 1e-8 * ge.norm(), (eta, (ge - gi).norm() / ge.norm())


def test_boundary_term():
    """Zero exactly when T(z1) = z1; otherwise the squared chord between T(z1) and z1."""
    *_, q, p, disp = _disp()
    xi = torch.zeros(len(q), 6)
    _, st = btm.btm_loss(disp, q, p, xi, q, p, lam=1.0)
    moved = btm.embed(*btm.apply_map(disp, q, p)) - btm.embed(q, p)
    assert st["transport"] == 0 and abs(st["boundary"] - moved.pow(2).sum(-1).mean().item()) < 1e-12 and st["boundary"] > 1e-6
    shift = btm.log_pose(*btm.apply_map(disp, q, p), q, p)
    fixed = lambda qq, pp: disp(qq, pp) * 0        # a map that leaves z1 where it is
    assert btm.btm_loss(fixed, q, p, xi, q, p)[1]["boundary"] < 1e-24 and shift.abs().max() > 1e-3


def test_regression_and_flow_matching_losses():
    *_, q, p, disp = _disp()
    q0, p0, q1, p1 = _pair(len(q))
    qs, ps, v = btm.interpolant(q0, p0, q1, p1, torch.rand(len(q)))
    perfect = lambda qq, pp: btm.log_pose(qq, pp, q1, p1)
    assert btm.reg_loss(perfect, qs, ps, q1, p1)[0] < 1e-12 and btm.reg_loss(disp, qs, ps, q1, p1)[0] > 1e-3
    assert btm.afm_loss(lambda qq, pp: v, qs, ps, v)[0] == 0 and btm.afm_loss(disp, qs, ps, v)[0] > 1e-3


def test_batched_hypotheses():
    """Hypotheses are independent: a batch gives what each gives alone, for the map and for the Euler steps."""
    net, table, pts, cam, q, p, disp = _disp(B=6)
    ck = {"kind": "btm", "config": {"t_const": 1.0}}
    for kind, steps, h in (("btm", 2, 0), ("afm", 3, 0.4)):
        ck["kind"] = kind
        f, _ = btm.solver(net, ck, table, steps, h)
        qa, pa = f(pts, cam, q, p)
        for i in range(len(q)):
            qi, pi = f(pts[i:i + 1], cam[i:i + 1], q[i:i + 1], p[i:i + 1])
            assert _diff(qa[i:i + 1], pa[i:i + 1], qi, pi).abs().max() < 1e-10


def test_pose_stage_interface():
    """A checkpoint is read back as the pose_solve of flow.propose: (pts, cam, q) -> q, p, starting at p = 0."""
    torch.set_default_dtype(torch.float32)
    try:
        net = model.FlowNet()
        for prm in net.head[-1].parameters():
            torch.nn.init.normal_(prm, std=0.05)
        G = 16
        a = (torch.arange(G) + 0.5) / G * 2 * model.TABLE_HALF - model.TABLE_HALF
        c = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
        table = torch.cat([0.05 * c / c.norm(dim=-1, keepdim=True), c / c.norm(dim=-1, keepdim=True)], -1)
        X, cam, q = torch.randn(7, 64, 3) * 0.06, torch.sign(torch.randn(7, 64)), geom.qrand(7, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("afm", "btm", "reg"):           # "rmf": flow/tests_rmf.py
                path = Path(tmp) / f"{kind}.pt"
                torch.save({"kind": kind, "model": net.state_dict(), "width": 1, "config": {"t_const": 1.0, "act": "gelu"}}, path)
                f, name = btm.load_pose(path, table, torch.device("cpu"), 2)
                qe, pe = f(X, cam, q)
                assert qe.shape == (7, 4) and pe.shape == (7, 3) and (qe.norm(dim=-1) - 1).abs().max() < 1e-5, name
                ref = btm.iterate(btm.net_disp(net.eval(), table, X, cam), q, torch.zeros(7, 3), 2, 0.5 if kind == "afm" else 1.0)
                assert (qe - ref[0]).abs().max() < 1e-6 and (pe - ref[1]).abs().max() < 1e-6
    finally:
        torch.set_default_dtype(torch.float64)


def test_initialisation_from_flow_matching():
    """--init fm: the map is one Euler step of the flow-matching model over the whole interval."""
    net, table, pts, cam, q, p = _setup()
    with tempfile.TemporaryDirectory() as tmp:
        torch.save({"model": net.float().state_dict(), "width": 1, "config": {}}, Path(tmp) / "fm.pt")
        m = btm.init_net("fm", fm_path=Path(tmp) / "fm.pt").double().eval()
        z = btm.init_net("fm-zero", fm_path=Path(tmp) / "fm.pt").double().eval()
    net = net.double()
    qm, pm = btm.apply_map(btm.net_disp(m, table, pts, cam, 1.0), q, p)
    qe, pe = model.integrate(net, table, pts, cam, q, p, 1.0, 0.0, 1, solver="euler")
    assert _diff(qm, pm, qe, pe).abs().max() < 1e-6
    qz, pz = btm.apply_map(btm.net_disp(z, table, pts, cam, 1.0), q, p)
    assert _diff(q, p, qz, pz).abs().max() < 1e-12


def test_sources():
    """The kinds of start: local starts are near the truth, global ones uniform, deployment-like ones at the seed."""
    torch.manual_seed(0)
    B = 4000
    b = {"q1": geom.qrand(B, "cpu").double(), "p1": torch.randn(B, 3) * 0.03, "dep": torch.rand(B) < 0.7}
    for mix, want in (((0, 1, 0), (0, 1, 0)), ((0.4, 0.3, 0.3), (0.4, 0.3, 0.3))):
        k = btm.source_kinds(B, mix, "cpu")
        for i in range(3):
            assert abs((k == i).float().mean().item() - want[i]) < 0.03
        q0, p0 = btm.sample_source(k, b)
        er, ep = btm.errors(q0, p0, b["q1"], b["p1"])
        loc, dep, glo = k == 1, (k == 2) & b["dep"], (k == 0) | ((k == 2) & ~b["dep"])
        if loc.any():
            assert 45 < er[loc].median() < 62, er[loc].median()                 # chi(3) x 0.6 rad
        if glo.any():
            assert 115 < er[glo].median() < 135, er[glo].median()               # Haar: median angle 126 degrees
            assert 50 < ep[glo].median() < 75                                   # 40 mm per axis
        if dep.any():
            assert p0[dep].norm(dim=-1).max() < 6 * btm.POS_JITTER * math.sqrt(3) and 115 < er[dep].median() < 135
    assert btm.parse_source("existing") == (0, 1, 0) and btm.parse_source("mix:0.4,0.3,0.3") == (0.4, 0.3, 0.3)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("PASS", name)
    torch.set_default_dtype(torch.float32)
