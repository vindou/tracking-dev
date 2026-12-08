"""The rig as the flow module sees it: the two D435i (nominal poses and intrinsics), the work volume and the object
model of the tracker, and the point cloud built from a depth pair.

Everything that names the rig and the object comes from one file, the tracker configuration: camera poses, work
volume, and the object through its entries model_file and mesh_file (paths relative to the configuration, as the
tracker reads them). The configuration is tracker/config/tracker.json; another one is given by the environment
variable FLOW_TRACKER_CONFIG (a path, relative to the repository root or absolute) or by Rig(config=...).

Depth images are 848 x 480 uint16 in units of 1 mm, 0 = no data, like the capture program's."""
import json
import os
import struct
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
CONFIG = "tracker/config/tracker.json"      # the default configuration; FLOW_TRACKER_CONFIG or Rig(config=...) names another
W, H = 848, 480
INTR = [(431.372, 424.663, 234.116), (430.382, 424.649, 235.569)]   # f, ppx, ppy of camera A (D435i_1), B (D435i_2)
BASELINE = 0.050       # D435 stereo baseline, m (for the disparity noise model)
CLOUD_STRIDE = 2       # the flow module takes every 2nd pixel in rows and columns


class Rig:
    def __init__(self, config=None):
        self.config = ROOT / (config or os.environ.get("FLOW_TRACKER_CONFIG") or CONFIG)      # an absolute path stays as it is
        cfg = json.load(open(self.config))
        if not cfg.get("model_file") or not cfg.get("mesh_file"):
            raise SystemExit(f"{self.config}: the flow module needs both model_file and mesh_file")
        self.model_file, self.mesh_file = (self.config.parent / cfg[k] for k in ("model_file", "mesh_file"))
        self.T_rig_cam = []
        for name in ("D435i_1", "D435i_2"):
            T = np.array(cfg["cameras"][name]["T_rig_from_camera_mm"], float)
            T[:3, 3] /= 1000.0
            self.T_rig_cam.append(T)
        self.wv_min = np.array(cfg["work_volume"]["min"])
        self.wv_max = np.array(cfg["work_volume"]["max"])
        m = trimesh.load(self.mesh_file)
        self.V = np.asarray(m.vertices, np.float64)
        self.F = np.asarray(m.faces, np.uint32)
        with open(self.model_file, "rb") as f:
            assert f.read(8) == b"TRKMODEL"
            _, n = struct.unpack("<II", f.read(8))
            f.read(48)
            pn = np.frombuffer(f.read(48 * n), "<f8").reshape(n, 6)
        self.model_pts = pn[:, :3].copy()
        self.centroid = self.model_pts.mean(0)
        self.radius = float(np.linalg.norm(self.model_pts - self.centroid, axis=1).max())
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        self.dirs_cam = [np.stack([(u - c) / f, (v - d) / f, np.ones_like(u, float)], -1).reshape(-1, 3)
                         for f, c, d in INTR]

    def project(self, c, p):
        """Rig point -> (u, v, z) in camera c (nominal pose)."""
        T = self.T_rig_cam[c]
        q = (p - T[:3, 3]) @ T[:3, :3]
        f, cx, cy = INTR[c]
        return f * q[0] / q[2] + cx, f * q[1] / q[2] + cy, q[2]

    def cloud(self, depth, stride=CLOUD_STRIDE, labels=None):
        """Depth pair -> points in the rig frame inside the work volume (nominal camera poses), camera index per point
        (and the label of each point's pixel)."""
        P, C, L = [], [], []
        for c in range(2):
            d = depth[c][::stride, ::stride]
            m = d > 0
            z = d[m].astype(np.float64) * 0.001
            dirs = self.dirs_cam[c].reshape(H, W, 3)[::stride, ::stride][m]
            T = self.T_rig_cam[c]
            p = (dirs * z[:, None]) @ T[:3, :3].T + T[:3, 3]
            keep = np.all((p >= self.wv_min) & (p <= self.wv_max), axis=1)
            P.append(p[keep])
            C.append(np.full(int(keep.sum()), c, np.uint8))
            if labels is not None:
                L.append(labels[c][::stride, ::stride][m][keep])
        P, C = np.concatenate(P).astype(np.float32), np.concatenate(C)
        return (P, C, np.concatenate(L)) if labels is not None else (P, C)
