#!/usr/bin/env python3
"""Signed distance field of the object on a regular grid, for the tracker (Mac; open3d, trimesh, numpy).

    make_sdf.py [SOURCE=models/test_object.stl] [--out models] [--name NAME] [--voxel 0.001] [--margin 0.05]
                [--units m|mm] [--check-points 4000]

SOURCE is the mesh the tracker uses (the .stl of make_model.py, so both are in the same frame) or any STEP / mesh
file. The surface must be closed: without an inside there is no sign. Writes
  <out>/<name>.sdf        the field (format below)
  <out>/<name>.sdf.json   the grid and the check values

The grid covers the bounding box of the object plus `margin` on every side (the largest correspondence distance of
the ICP, icp.distances_m[0]); values are at the grid nodes, in meters, negative inside. Between nodes: trilinear
interpolation (`sample` below is the reference of that). Nothing is truncated.

.sdf format (little-endian, 64 byte header):
  offset 0   char[8]  magic "TRKSDF\\0\\0"
  offset 8   u32      version = 1
  offset 12  u32[3]   node counts nx, ny, nz
  offset 24  f64[3]   position of node (0, 0, 0) (m, object frame)
  offset 48  f64      node spacing (m)
  offset 56  f64      margin (m)
  offset 64  f32[nx ny nz]  node (ix, iy, iz) at index (ix ny + iy) nz + iz

Checks (exit status 1 if one fails), against the exact distance from every triangle (mesh.exact_signed_distance):
  nodes   random nodes: the stored value is the exact one (1e-5 m)
  sign    random points further than one node spacing from the surface: the interpolated sign is the exact one
The interpolation error at random points is reported (all points, and those within 10 mm of the surface); it is zero
next to a flat face and largest at edges and corners, and it is what the node spacing buys.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
import open3d as o3d

import mesh

MAGIC = b"TRKSDF\0\0"


def build(m, voxel, margin):
    """(origin [3], values [nx, ny, nz] float32): the signed distance at the nodes."""
    lo = m.bounds[0] - margin
    n = np.ceil((m.bounds[1] + margin - lo) / voxel - 1e-9).astype(int) + 1
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, dtype=np.float32)),
                        o3d.core.Tensor(np.asarray(m.faces, dtype=np.uint32)))
    y, z = lo[1] + voxel * np.arange(n[1]), lo[2] + voxel * np.arange(n[2])
    values = np.empty(n, dtype=np.float32)
    q = np.empty((n[1], n[2], 3), dtype=np.float32)
    q[..., 1], q[..., 2] = y[:, None], z[None, :]
    for ix in range(n[0]):                                   # one slab at a time
        q[..., 0] = lo[0] + voxel * ix
        values[ix] = scene.compute_signed_distance(o3d.core.Tensor(q)).numpy()
    return lo, values


def write(path, origin, voxel, margin, values):
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", 1, *values.shape))
        f.write(struct.pack("<5d", *origin, voxel, margin))
        f.write(np.ascontiguousarray(values, dtype="<f4").tobytes())


def read(path):
    """(origin, voxel, margin, values [nx, ny, nz])."""
    with open(path, "rb") as f:
        h = f.read(64)
        if h[:8] != MAGIC or struct.unpack("<I", h[8:12])[0] != 1:
            raise ValueError(path + ": not a version 1 .sdf file")
        n = struct.unpack("<3I", h[12:24])
        v = struct.unpack("<5d", h[24:64])
        values = np.frombuffer(f.read(), dtype="<f4").reshape(n)
    return np.array(v[:3]), v[3], v[4], values


def sample(origin, voxel, values, pts):
    """Trilinear interpolation at pts [K, 3] (inside the grid)."""
    u = (np.asarray(pts) - origin) / voxel
    i = np.clip(np.floor(u).astype(int), 0, np.array(values.shape) - 2)
    t = u - i
    out = np.zeros(len(u))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                out += w * values[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
    return out


def check(m, origin, voxel, values, k, seed=1):
    rng = np.random.default_rng(seed)
    n = np.array(values.shape)
    idx = rng.integers(0, n, size=(k, 3))
    node_err = np.abs(values[idx[:, 0], idx[:, 1], idx[:, 2]] - mesh.exact_signed_distance(m, origin + voxel * idx))
    pts = origin + rng.random((k, 3)) * voxel * (n - 1)
    exact, got = mesh.exact_signed_distance(m, pts), sample(origin, voxel, values, pts)
    err, near, far = np.abs(got - exact), np.abs(exact) < 0.01, np.abs(exact) > voxel
    return {
        "points": int(k),
        "node_error_max_m": float(node_err.max()),
        "sign_mismatches": int((np.sign(got[far]) != np.sign(exact[far])).sum()),
        "interpolation_error_max_m": float(err.max()),
        "interpolation_error_rms_m": float(np.sqrt((err ** 2).mean())),
        "near_surface_points": int(near.sum()),
        "near_surface_error_max_m": float(err[near].max()) if near.any() else None,
        "near_surface_error_rms_m": float(np.sqrt((err[near] ** 2).mean())) if near.any() else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", default="models/test_object.stl")
    ap.add_argument("--out", default="models")
    ap.add_argument("--name")
    ap.add_argument("--voxel", type=float, default=0.001)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--units", choices=["m", "mm"], default="m")
    ap.add_argument("--check-points", type=int, default=4000)
    a = ap.parse_args()
    m = mesh.orient(mesh.load(a.source, a.units))
    if not mesh.is_solid(m):
        print(a.source + ": the surface is not closed, so there is no signed distance", file=sys.stderr)
        return 1
    name = a.name or mesh.name_of(a.source)
    os.makedirs(a.out, exist_ok=True)
    origin, values = build(m, a.voxel, a.margin)
    path = os.path.join(a.out, name + ".sdf")
    write(path, origin, a.voxel, a.margin, values)
    origin, voxel, _, values = read(path)                    # the checks are of the file
    info = {
        "source": os.path.basename(a.source),
        "triangles": int(len(m.faces)),
        "size_mm": [round(float(v) * 1000, 3) for v in m.extents],
        "voxel_m": a.voxel,
        "margin_m": a.margin,
        "nodes": list(map(int, values.shape)),
        "origin_m": origin.tolist(),
        "bytes": os.path.getsize(path),
        "value_range_m": [float(values.min()), float(values.max())],
        "checks": check(m, origin, voxel, values, a.check_points),
    }
    with open(path + ".json", "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))
    ok = info["checks"]["node_error_max_m"] < 1e-5 and info["checks"]["sign_mismatches"] == 0
    print("checks (node values exact, sign right):", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
