#!/usr/bin/env python3
"""Reference data for the C++ reader of .sdf files (tracker/src/core/sdf_grid.hpp, tracker/tests/test_sdf_grid.cpp).

    uv run python model_tools/make_sdf_fixture.py [--out tracker/tests/data]

Writes, with make_sdf.py's own build, write, read and sample:
  box.sdf          a box of 100 x 60 x 40 mm, node spacing 10 mm, margin 20 mm: 15 x 11 x 9 nodes, 6 kB
  box_samples.txt  one line per point: kind x y z value (m, 17 significant digits: the exact doubles), where value is
                   make_sdf.sample of the file at the point. Lines starting with # are comments. Kinds:
                     inside   inside the box (value < 0)
                     outside  in the grid, outside the box
                     border   within 1e-9 m of a face of the grid, or on a node of a face (the last nodes included)
                     beyond   outside the grid by up to 30 mm: the outermost cell continued linearly
The points are drawn with a fixed seed: a second run writes the same bytes.
"""
import argparse
import os

import numpy as np
import trimesh

import make_sdf

HALF = np.array([0.05, 0.03, 0.02])
VOXEL, MARGIN = 0.01, 0.02


def points(origin, n, rng):
    """[(kind, [K, 3])] over the grid of n nodes from origin."""
    top = origin + VOXEL * (n - 1)
    inside = rng.uniform(-HALF, HALF, (40, 3))
    outside = rng.uniform(origin, top, (400, 3))
    outside = outside[np.any(np.abs(outside) > HALF + 1e-3, axis=1)][:40]
    # border: one coordinate on or next to a face of the grid, then nodes of the faces, the corners among them
    border = rng.uniform(origin, top, (36, 3))
    for k in range(len(border)):
        axis, side, eps = k % 3, (k // 3) % 2, (0.0, 1e-9, -1e-9)[(k // 6) % 3]
        border[k, axis] = (top if side else origin)[axis] + eps
    idx = rng.integers(0, n, (12, 3))
    idx[:, 0] = np.where(np.arange(12) % 2, n[0] - 1, 0)
    corners = np.array([[i, j, k] for i in (0, n[0] - 1) for j in (0, n[1] - 1) for k in (0, n[2] - 1)])
    border = np.vstack([border, origin + VOXEL * idx, origin + VOXEL * corners])
    # beyond: outside along one, two or three axes, on either side
    beyond = rng.uniform(origin, top, (42, 3))
    for k in range(len(beyond)):
        axes = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2)][k % 7]
        for axis in axes:
            d = rng.uniform(1e-4, 0.03)
            beyond[k, axis] = top[axis] + d if rng.random() < 0.5 else origin[axis] - d
    return [("inside", inside), ("outside", outside), ("border", border), ("beyond", beyond)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tracker/tests/data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "box.sdf")
    origin, values = make_sdf.build(trimesh.creation.box(extents=2 * HALF), VOXEL, MARGIN)
    make_sdf.write(path, origin, VOXEL, MARGIN, values)
    origin, voxel, margin, values = make_sdf.read(path)      # the samples are of the file
    n = np.array(values.shape)
    lines = ["# make_sdf_fixture.py: make_sdf.sample of box.sdf (%d x %d x %d nodes, origin %r %r %r, voxel %r, margin %r)"
             % (*n, *map(float, origin), voxel, margin), "# kind x y z value (m)"]
    count = {}
    for kind, pts in points(origin, n, np.random.default_rng(7)):
        got = make_sdf.sample(origin, voxel, values, pts)
        if kind == "inside":
            assert np.all(got < 0)
        if kind == "beyond":
            assert np.all(np.any((pts < origin) | (pts > origin + voxel * (n - 1)), axis=1))
        lines += ["%s %.17g %.17g %.17g %.17g" % (kind, *p, v) for p, v in zip(pts, got)]
        count[kind] = len(pts)
    with open(os.path.join(a.out, "box_samples.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(path, os.path.getsize(path), "bytes,", "x".join(map(str, n)), "nodes; samples:", count)


if __name__ == "__main__":
    main()
