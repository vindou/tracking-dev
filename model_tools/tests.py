"""Checks of the model tools on shapes with a known answer.   python model_tools/tests.py

A box (distance in closed form) and a torus saved as an STL in millimeters (a second shape, with a hole)."""
import os
import subprocess
import sys
import tempfile

import numpy as np
import trimesh

import make_sdf
import mesh

HERE = os.path.dirname(os.path.abspath(__file__))
HALF = np.array([0.05, 0.03, 0.02])


def box_distance(p):
    q = np.abs(p) - HALF
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0)


def run(tool, *args):
    return subprocess.run([sys.executable, os.path.join(HERE, tool), *map(str, args)], capture_output=True, text=True)


def read_model(path):
    with open(path, "rb") as f:
        h = f.read(64)
        assert h[:8] == b"TRKMODEL"
        return np.frombuffer(f.read(), dtype="<f8").reshape(-1, 6)


def test_exact_distance_of_a_box():
    box = trimesh.creation.box(extents=2 * HALF)
    p = np.random.default_rng(0).uniform(-0.09, 0.09, (3000, 3))
    assert np.abs(mesh.exact_signed_distance(box, p) - box_distance(p)).max() < 1e-12


def test_sdf_of_a_box(tmp):
    box = trimesh.creation.box(extents=2 * HALF)
    origin, values = make_sdf.build(box, 0.002, 0.03)
    make_sdf.write(os.path.join(tmp, "box.sdf"), origin, 0.002, 0.03, values)
    o, voxel, margin, v = make_sdf.read(os.path.join(tmp, "box.sdf"))
    assert (voxel, margin) == (0.002, 0.03) and np.array_equal(v, values)
    assert np.all(o <= -HALF - 0.03 + 1e-9) and np.all(o + voxel * (np.array(v.shape) - 1) >= HALF + 0.03 - 1e-9)
    n = v.shape
    g = np.stack(np.meshgrid(*(o[k] + voxel * np.arange(n[k]) for k in range(3)), indexing="ij"), -1).reshape(-1, 3)
    assert np.abs(v.reshape(-1) - box_distance(g)).max() < 1e-6            # every node, float32
    p = np.random.default_rng(1).uniform(-HALF - 0.03, HALF + 0.03, (5000, 3))
    assert np.abs(make_sdf.sample(o, voxel, v, p) - box_distance(p)).max() < voxel


def test_tools_on_a_second_object(tmp):
    torus = trimesh.creation.torus(major_radius=40.0, minor_radius=12.0)   # millimeters, as a CAD export
    stl = os.path.join(tmp, "ring.stl")
    torus.export(stl)
    r = run("make_model.py", stl, "--units", "mm", "--out", tmp, "--points", 500)
    assert r.returncode == 0, r.stdout + r.stderr
    pn = read_model(os.path.join(tmp, "ring.model"))
    assert len(pn) == 500 and np.abs(np.linalg.norm(pn[:, 3:], axis=1) - 1).max() < 1e-9
    m = mesh.load(os.path.join(tmp, "ring.stl"))                           # the tool's output: meters
    assert abs(m.extents.max() - 0.104) < 1e-6
    assert np.abs(mesh.exact_signed_distance(m, pn[:, :3])).max() < 1e-7   # on the surface (the STL is float32)
    assert np.all(mesh.exact_signed_distance(m, pn[:, :3] + 1e-4 * pn[:, 3:]) > 0)     # the normals point out
    r = run("make_sdf.py", os.path.join(tmp, "ring.stl"), "--out", tmp, "--voxel", 0.002, "--margin", 0.02)
    assert r.returncode == 0, r.stdout + r.stderr
    o, voxel, _, v = make_sdf.read(os.path.join(tmp, "ring.sdf"))
    assert make_sdf.sample(o, voxel, v, np.zeros((1, 3)))[0] > 0.02        # the hole is outside


def test_open_surface_is_refused(tmp):
    box = trimesh.creation.box(extents=2 * HALF)
    box.update_faces(np.arange(len(box.faces)) > 1)                        # one side missing
    stl = os.path.join(tmp, "open.stl")
    box.export(stl)
    assert run("make_sdf.py", stl, "--out", tmp).returncode == 1
    assert not os.path.exists(os.path.join(tmp, "open.sdf"))
    assert run("make_model.py", stl, "--out", os.path.join(tmp, "o")).returncode == 1


def main():
    tests = [(k, f) for k, f in globals().items() if k.startswith("test_")]
    for name, f in tests:
        with tempfile.TemporaryDirectory() as tmp:
            f(tmp) if f.__code__.co_argcount else f()
        print("ok  ", name)
    print(len(tests), "tests passed")


if __name__ == "__main__":
    main()
