"""Shared by the model tools: loading a CAD or mesh file, its check values, exact distances for the checks."""
import os

import numpy as np
import trimesh

STEP = (".step", ".stp")


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def load(path, units="m"):
    """The file as one mesh in meters, vertices joined. STEP comes in meters from the loader (cascadio); a mesh
    file (STL, OBJ, PLY) has no unit, so `units` says what its numbers are ("m" or "mm")."""
    s = trimesh.load(path)
    m = s.to_geometry() if isinstance(s, trimesh.Scene) else s
    m.merge_vertices()
    if units == "mm" and not path.lower().endswith(STEP):
        m.apply_scale(0.001)
    return m


def orient(m):
    """Faces wound so that the normals point out of the solid."""
    if not m.is_winding_consistent or m.volume < 0:
        m.fix_normals()
    return m


def checks(m, source):
    return {
        "source": os.path.basename(source),
        "triangles": int(len(m.faces)),
        "vertices": int(len(m.vertices)),
        "closed_surface": bool(m.is_watertight),
        "winding_consistent": bool(m.is_winding_consistent),
        "size_mm": [round(float(v) * 1000, 3) for v in m.extents],
        "bounds_m": m.bounds.tolist(),
        "volume_m3": float(m.volume),
        "area_m2": float(m.area),
    }


def is_solid(m):
    """Closed, consistently wound, normals out: the surface has an inside, so a signed distance exists."""
    return bool(m.is_watertight and m.is_winding_consistent and m.volume > 0)


def exact_signed_distance(m, pts, chunk=2_000_000):
    """Signed distance (m, negative inside) of pts [K, 3] to the mesh, by going through every triangle: the closest
    point on each triangle (Ericson, Real-Time Collision Detection 5.1.5) and the winding number for the sign.
    numpy only and slow: the reference the faster paths are checked against."""
    tri = np.asarray(m.triangles, dtype=np.float64)
    A, B, C = tri[None, :, 0], tri[None, :, 1], tri[None, :, 2]
    ab, ac = B - A, C - A
    out = np.empty(len(pts))
    step = max(1, chunk // len(tri))
    for i in range(0, len(pts), step):
        P = np.asarray(pts[i:i + step], dtype=np.float64)[:, None]
        ap, bp, cp = P - A, P - B, P - C
        d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
        d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
        d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        with np.errstate(divide="ignore", invalid="ignore"):
            t_ab, t_ac = d1 / (d1 - d3), d2 / (d2 - d6)
            t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            den = 1.0 / (va + vb + vc)
        zero, one = np.zeros_like(d1), np.ones_like(d1)
        cond = [(d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (vc <= 0) & (d1 >= 0) & (d3 <= 0),
                (d6 >= 0) & (d5 <= d6), (vb <= 0) & (d2 >= 0) & (d6 <= 0),
                (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)]
        v = np.select(cond, [zero, one, t_ab, zero, zero, 1 - t_bc], vb * den)     # closest = A + v ab + w ac
        w = np.select(cond, [zero, zero, zero, one, t_ac, t_bc], vc * den)
        e = ap - v[..., None] * ab - w[..., None] * ac
        dist = np.sqrt((e * e).sum(-1).min(1))
        # winding number: the solid angles of the triangles seen from the point (Van Oosterom and Strackee)
        la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (ap, bp, cp))
        num = (ap * np.cross(bp, cp)).sum(-1)
        den = la * lb * lc + (ap * bp).sum(-1) * lc + (bp * cp).sum(-1) * la + (cp * ap).sum(-1) * lb
        inside = (2.0 * np.arctan2(num, den)).sum(1) / (4.0 * np.pi) < -0.5       # faces wound outward: -1 inside
        out[i:i + step] = np.where(inside, -dist, dist)
    return out
