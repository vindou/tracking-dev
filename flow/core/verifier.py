"""A learned check of pose hypotheses: is this pose, after refinement, the pose of the object?

Why: the errors left after flow + ICP are mostly wrong poses that pass the tracker's fit check (hand on the object,
heavy clutter). Pose papers that rank or reject hypotheses with a learned score report it as one of their larger
gains (GenPose energy ranking, FoundationPose pose ranking, MegaPose coarse scorer; ZePHyR for point clouds).

  icp()        point-to-plane refinement against the closest-point table (a stand-in for the tracker's ICP: the
               verifier has to judge poses where ICP has converged, right or wrong).
  Verifier     two PointNet branches: the cloud in the body frame of the pose with its residuals against the model
               (the features of the flow network), and points of the model with their distance to the nearest cloud
               point (how much of the model the cloud explains). One logit.
Training: flow/training/train_verifier.py."""
import torch
import torch.nn as nn

from . import geom, model
from .model import mlp

N_MODEL = 256
OK_MM, OK_DEG = 10.0, 10.0


def model_points(table, n=N_MODEL):
    """n points of the model surface with their normals [n, 6], from the closest-point table (farthest-point order)."""
    G = table.shape[0]
    a = (torch.arange(G, device=table.device) + 0.5) / G * 2 * model.TABLE_HALF - model.TABLE_HALF
    cen = torch.stack(torch.meshgrid(a, a, a, indexing="ij"), -1)
    near = (table[..., :3] - cen).norm(dim=-1) < model.TABLE_HALF / G          # cells that contain the surface
    cand = table[near]
    cand = cand[torch.randperm(len(cand), generator=torch.Generator().manual_seed(0))[:20000].to(cand.device)]
    idx = [0]
    d = torch.full((len(cand),), float("inf"), device=cand.device)
    for _ in range(n - 1):
        d = torch.minimum(d, (cand[:, :3] - cand[idx[-1], :3]).pow(2).sum(-1))
        idx.append(int(d.argmax()))
    return cand[idx].clone()


def solve6(H, g):
    """H x = g for symmetric positive definite H [B, 6, 6] by elimination without pivoting, written out so that it
    exports to ONNX (float32)."""
    A = [[H[:, i, j] for j in range(6)] for i in range(6)]
    b = [g[:, i] for i in range(6)]
    for k in range(6):
        for i in range(k + 1, 6):
            f = A[i][k] / A[k][k]
            for j in range(k + 1, 6):
                A[i][j] = A[i][j] - f * A[k][j]
            b[i] = b[i] - f * b[k]
    x = [None] * 6
    for i in reversed(range(6)):
        s = b[i]
        for j in range(i + 1, 6):
            s = s - A[i][j] * x[j]
        x[i] = s / A[i][i]
    return torch.stack(x, -1)


@torch.no_grad()
def icp(table, pts, q, p, iters=6, d0=0.020, d1=0.008, export=False):
    """Point-to-plane Gauss-Newton steps of the pose (q, p) on the points pts [B, N, 3]; correspondences from the
    table, used within a distance that shrinks from d0 to d1. Returns q, p. export = True: the same steps with
    operations that export to ONNX and a float32 solve (flow/export/graphs.py)."""
    eye = 1e-6 * torch.eye(6, device=pts.device, dtype=pts.dtype)
    for i in range(iters):
        xm = (pts - p[:, None]) @ geom.qmat(q)
        e = model.lookup(table, xm)
        cp, n = e[..., :3], e[..., 3:]
        dmax = d0 + (d1 - d0) * i / max(1, iters - 1)
        w = ((cp - xm).norm(dim=-1) < dmax).to(pts.dtype)
        r = ((xm - cp) * n).sum(-1)
        A = torch.cat([torch.cross(xm, n, dim=-1), n], -1)                    # d r / d (rotation, translation), body frame
        if export:
            wA = w[..., None] * A
            H = wA.transpose(1, 2) @ A
            H = H + eye * (1.0 + 1e3 * (H * torch.eye(6, device=pts.device, dtype=pts.dtype)).sum((1, 2)) / 6.0)[:, None, None]
            delta = solve6(H, (wA * r[..., None]).sum(1))
            usable = (w.sum(1) >= 12) & (delta.pow(2).sum(-1) < 1.0)          # a NaN compares false
        else:
            H = torch.einsum("bn,bni,bnj->bij", w, A, A)
            H = H + eye * (1.0 + 1e3 * torch.diagonal(H, dim1=1, dim2=2).mean(-1))[:, None, None]      # damping relative to the scale
            g = torch.einsum("bn,bni,bn->bi", w, A, r)
            delta = torch.linalg.solve_ex(H.cpu().double(), g.cpu().double()[..., None]).result.squeeze(-1).to(pts)     # 6 x 6, float64: on the CPU (no float64 on MPS)
            usable = (w.sum(1) >= 12) & torch.isfinite(delta).all(-1) & (delta.norm(dim=-1) < 1.0)
        delta = torch.where(usable[:, None], delta, torch.zeros_like(delta))
        q = geom.qmul(q, model.qexp(delta[:, :3]))
        q = q / q.norm(dim=-1, keepdim=True)
        p = p + (geom.qmat(q) @ delta[:, 3:, None]).squeeze(-1)
    return q, p


class Verifier(nn.Module):
    def __init__(self, model_pts, w=1):
        super().__init__()
        self.register_buffer("model_pts", model_pts)
        b = 128 * w
        self.cloud1 = mlp([model.N_FEAT, 64 * w, 128 * w, b], norm=False)
        self.cloud2 = mlp([2 * b, 256 * w, 256 * w], norm=False)
        self.model1 = mlp([3 + 3 + 3, 64 * w, b], norm=False)
        self.model2 = mlp([2 * b, 256 * w], norm=False)
        self.head = nn.Sequential(mlp([4 * 256 * w, 256, 128]), nn.Linear(128, 1))

    def forward(self, table, pts, cam, q, p):
        R = geom.qmat(q)
        xm = (pts - p[:, None]) @ R
        f = self.cloud1(model.features(table, xm, cam))
        h = self.cloud2(torch.cat([f, f.max(1, keepdim=True).values.expand_as(f)], -1))
        # the model points in the frame of the cloud: distance and direction to the nearest cloud point, bounded
        mp, mn = self.model_pts[None, :, :3], self.model_pts[None, :, 3:]
        d, j = torch.cdist(mp.expand(len(xm), -1, -1), xm).min(dim=-1)
        near = torch.gather(xm, 1, j[..., None].expand(-1, -1, 3))
        v = (near - mp) / model.RES_SCALE
        dn = d[..., None] / model.RES_SCALE
        m = self.model1(torch.cat([mp.expand(len(xm), -1, -1) / model.SET_RADIUS, mn.expand(len(xm), -1, -1), v * torch.tanh(dn) / (dn + 1e-6)], -1))
        k = self.model2(torch.cat([m, m.max(1, keepdim=True).values.expand_as(m)], -1))
        return self.head(torch.cat([h.max(1).values, h.mean(1), k.max(1).values, k.mean(1)], -1)).squeeze(-1)


def errors(q, p, q1, p1):
    return (geom.qlog(geom.qmul(geom.qconj(q), q1)).norm(dim=-1).rad2deg(), (p - p1).norm(dim=-1) * 1000)


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    net = Verifier(ck["model"]["model_pts"], ck.get("width", 1)).to(dev)
    net.load_state_dict(ck["model"])
    return net.eval()
