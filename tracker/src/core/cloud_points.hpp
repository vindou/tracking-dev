// Cloud builder, the loop over one camera's crop rectangle: every step-th pixel with a depth in range -> point in the
// rig frame. Three ways to do the arithmetic; all take the same pixels (the depth test is the same expression).
//   kPlain       camera-frame point (two divisions by the focal lengths), then R * p + t
//   kReciprocal  the same with the divisions replaced by multiplications (benchmark only: what the divisions cost)
//   kFolded      cloud.fold_backprojection: the point is t + z * ray(u, v) with ray = R * K^-1 * (u, v, 1), which is
//                linear in u and v: ray = c0 + v * b + u * a. c0 + v * b once per row; per point 6 multiplications,
//                6 additions, no division. Same points up to rounding.
#pragma once
#include <cstddef>
#include <cstdint>

#include "camera.hpp"

namespace trk {

enum BackprojectMode { kPlain = 0, kReciprocal = 1, kFolded = 2 };

// Pixels (u0..u1, v0..v1 inclusive, every step-th in both directions) of img (cam.width per row); at most max_points
// points are written to out. Returns their number.
inline int backproject_crop(const Camera& cam, const uint16_t* img, int u0, int v0, int u1, int v1, int step, double min_depth,
                            double max_depth, int max_points, BackprojectMode mode, Vec3* out) {
    if (max_points <= 0) return 0;
    const Mat3 R = cam.T_rig_cam.block<3, 3>(0, 0);
    const Vec3 t = cam.T_rig_cam.block<3, 1>(0, 3);
    const double scale = cam.depth_scale;
    int n = 0;
    if (mode == kFolded) {
        const Vec3 a = R.col(0) / cam.fx, b = R.col(1) / cam.fy;
        const Vec3 c0 = R.col(2) - cam.ppx * a - cam.ppy * b;
        const double ax = a.x(), ay = a.y(), az = a.z(), tx = t.x(), ty = t.y(), tz = t.z();
        for (int v = v0; v <= v1; v += step) {
            const uint16_t* row = img + std::size_t(v) * std::size_t(cam.width);
            const Vec3 base = c0 + double(v) * b;
            const double bx = base.x(), by = base.y(), bz = base.z();
            for (int u = u0; u <= u1; u += step) {
                const uint16_t d = row[u];
                if (!d) continue;
                const double z = d * scale;
                if (z < min_depth || z > max_depth) continue;
                const double uf = double(u);
                out[n] = Vec3(tx + z * (bx + uf * ax), ty + z * (by + uf * ay), tz + z * (bz + uf * az));
                if (++n >= max_points) return n;
            }
        }
        return n;
    }
    const double ifx = 1.0 / cam.fx, ify = 1.0 / cam.fy;
    for (int v = v0; v <= v1; v += step) {
        const uint16_t* row = img + std::size_t(v) * std::size_t(cam.width);
        for (int u = u0; u <= u1; u += step) {
            const uint16_t d = row[u];
            if (!d) continue;
            const double z = d * scale;
            if (z < min_depth || z > max_depth) continue;
            out[n] = mode == kPlain ? Vec3(R * cam.backproject(u, v, z) + t)
                                    : Vec3(R * Vec3((u - cam.ppx) * ifx * z, (v - cam.ppy) * ify * z, z) + t);
            if (++n >= max_points) return n;
        }
    }
    return n;
}

}  // namespace trk
