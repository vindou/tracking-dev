// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Ported from Open3D v0.20.0 (commit b6c5e196384ad71e75b6e6f9c5da22d046221f1d) for the tracker. Changes from the
// original are listed in docs/tracker/DEVIATIONS.md (no TBB: sequential loops; no logging; minimal PointCloud).

#include "RegistrationPrealloc.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "../common/prof.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace open3d {
namespace pipelines {
namespace registration {

namespace {

// PointCloud::Transform for the points only (same arithmetic).
inline void TransformPoints(const Eigen::Matrix4d &transformation, std::vector<Eigen::Vector3d> &points) {
    TRK_PROF(kTransform);
    for (auto &point : points) {
        Eigen::Vector4d new_point = transformation * Eigen::Vector4d(point(0), point(1), point(2), 1.0);
        point = new_point.head<3>() / new_point(3);
    }
}

// ICPOptions::lowlevel: a rigid transform has the last row (0, 0, 0, 1), so the fourth component is 1 and the
// division does nothing.
inline void TransformPointsAffine(const Eigen::Matrix4d &T, const Eigen::Vector3d *in, std::size_t n, Eigen::Vector3d *out) {
    TRK_PROF(kTransform);
    const double r00 = T(0, 0), r01 = T(0, 1), r02 = T(0, 2), t0 = T(0, 3);
    const double r10 = T(1, 0), r11 = T(1, 1), r12 = T(1, 2), t1 = T(1, 3);
    const double r20 = T(2, 0), r21 = T(2, 1), r22 = T(2, 2), t2 = T(2, 3);
    for (std::size_t i = 0; i < n; i++) {
        const double x = in[i].x(), y = in[i].y(), z = in[i].z();
        out[i] = Eigen::Vector3d(r00 * x + r01 * y + r02 * z + t0, r10 * x + r11 * y + r12 * z + t1, r20 * x + r21 * y + r22 * z + t2);
    }
}

// ICPOptions::simd: two points per step (the coordinates of two points side by side in three registers).
inline void TransformPointsSimd(const Eigen::Matrix4d &T, const Eigen::Vector3d *in, std::size_t n, Eigen::Vector3d *out) {
#if defined(__aarch64__)
    TRK_PROF(kTransform);
    const float64x2_t r00 = vdupq_n_f64(T(0, 0)), r01 = vdupq_n_f64(T(0, 1)), r02 = vdupq_n_f64(T(0, 2)), t0 = vdupq_n_f64(T(0, 3));
    const float64x2_t r10 = vdupq_n_f64(T(1, 0)), r11 = vdupq_n_f64(T(1, 1)), r12 = vdupq_n_f64(T(1, 2)), t1 = vdupq_n_f64(T(1, 3));
    const float64x2_t r20 = vdupq_n_f64(T(2, 0)), r21 = vdupq_n_f64(T(2, 1)), r22 = vdupq_n_f64(T(2, 2)), t2 = vdupq_n_f64(T(2, 3));
    const double *p = in[0].data();
    double *o = out[0].data();
    std::size_t i = 0;
    for (; i + 2 <= n; i += 2, p += 6, o += 6) {
        const float64x2_t a = vld1q_f64(p), b = vld1q_f64(p + 2), c = vld1q_f64(p + 4);     // x0 y0 | z0 x1 | y1 z1
        const float64x2_t x = vcombine_f64(vget_low_f64(a), vget_high_f64(b));
        const float64x2_t y = vcombine_f64(vget_high_f64(a), vget_low_f64(c));
        const float64x2_t z = vcombine_f64(vget_low_f64(b), vget_high_f64(c));
        const float64x2_t X = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r00, x), r01, y), r02, z), t0);
        const float64x2_t Y = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r10, x), r11, y), r12, z), t1);
        const float64x2_t Z = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(r20, x), r21, y), r22, z), t2);
        vst1q_f64(o, vcombine_f64(vget_low_f64(X), vget_low_f64(Y)));
        vst1q_f64(o + 2, vcombine_f64(vget_low_f64(Z), vget_high_f64(X)));
        vst1q_f64(o + 4, vcombine_f64(vget_high_f64(Y), vget_high_f64(Z)));
    }
    if (i < n) TransformPointsAffine(T, in + i, 1, out + i);
#else
    TransformPointsAffine(T, in, n, out);
#endif
}

inline void Transform(const Eigen::Matrix4d &T, ICPWorkspace &ws) {
    if (ws.opt.simd) TransformPointsSimd(T, ws.pcd.data(), ws.pcd.size(), ws.pcd.data());
    else if (ws.opt.lowlevel) TransformPointsAffine(T, ws.pcd.data(), ws.pcd.size(), ws.pcd.data());
    else TransformPoints(T, ws.pcd);
}

// The squared distance from q to target point index, as the searches of the workspace's method compute it.
inline double Distance2(const ICPWorkspace &ws, const geometry::KDTreeFlann &tree, const Eigen::Vector3d &q, int index) {
    if (ws.search == ICPWorkspace::kTableExact && ws.table) return geometry::ClosestTable::Dist2(q, ws.table->point(index));
    return tree.Distance2(q, index);
}

// One search for source point i at q. Returns 1 with (index, dist2) if a target point is in range. Leaves in the
// workspace what is known about the point (nn / nd2 / none) and, with certify, the certificate of the cache.
inline int Query(ICPWorkspace &ws, const geometry::KDTreeFlann &tree, std::size_t i, const Eigen::Vector3d &q, double radius,
                 bool certify, int &index, double &dist2) {
    ws.stat().searches++;
    int found = 0;
    if (ws.search == ICPWorkspace::kTableExact && ws.table) {
        if (ws.opt.cache) {
            geometry::ClosestTable::Cert c;
            found = ws.table->SearchExactCert(tree, q, radius, index, dist2, c);
            ws.nn[i] = c.nn;
            ws.nd2[i] = c.nd2;
            ws.none[i] = c.nn < 0 ? std::max(c.none, radius) : 0.0;
            ws.cq[i] = q;
            if (c.nn >= 0) {
                const double safe = c.safe * (1.0 - 1e-9) - 1e-12;
                ws.cnn[i] = safe > 0.0 ? c.nn : -2;
                ws.cval[i] = safe * safe;
            } else {
                ws.cnn[i] = -1;
                ws.cval[i] = ws.none[i];
            }
            return found;
        }
        found = ws.table->has_coordinates() ? ws.table->SearchExactCoords(tree, q, radius, index, dist2)
                : ws.opt.simd ? ws.table->SearchExact1Simd(tree, q, radius, index, dist2)
                              : ws.table->SearchExact1(tree, q, radius, index, dist2);
    } else if (ws.search == ICPWorkspace::kTable && ws.table) {
        found = ws.table->Search1(q, radius, index, dist2);
    } else if (ws.opt.cache && certify) {       // the tree, with the second closest point for the certificate
        double second = 0.0;
        if (tree.SearchNearest2(q, ws.nn[i], ws.nd2[i], second) < 1) {
            ws.nn[i] = -1;
            ws.none[i] = 1e300;
            ws.cnn[i] = -2;
            return 0;
        }
        const double safe = 0.5 * (std::sqrt(second) - std::sqrt(ws.nd2[i])) * (1.0 - 1e-9) - 1e-12;
        ws.cq[i] = q;
        ws.cnn[i] = safe > 0.0 ? ws.nn[i] : -2;
        ws.cval[i] = safe * safe;
        if (ws.search == ICPWorkspace::kBounded) ws.prev[i] = ws.nn[i];
        if (!(ws.nd2[i] < radius * radius)) return 0;
        index = ws.nn[i];
        dist2 = ws.nd2[i];
        return 1;
    } else if (ws.search == ICPWorkspace::kBounded) {
        found = tree.SearchBounded1(q, radius, ws.prev[i], index, dist2);
        ws.prev[i] = found > 0 ? index : -1;
    } else {
        found = tree.SearchHybrid1(q, radius, index, dist2);
    }
    if (found > 0) {
        ws.nn[i] = index;
        ws.nd2[i] = dist2;
    } else {
        ws.nn[i] = -1;
        ws.none[i] = radius;
        if (ws.opt.cache) {         // nothing within the radius of q: a certificate without a second search
            ws.cq[i] = q;
            ws.cnn[i] = -1;
            ws.cval[i] = radius;
        }
    }
    return found;
}

// GetRegistrationResultAndCorrespondences into the workspace. reuse: the points have not moved since the last
// evaluation, only the distance has changed.
inline void GetResultAndCorrespondences(const std::vector<Eigen::Vector3d> &pcd,
                                        const geometry::KDTreeFlann &target_kdtree,
                                        double max_correspondence_distance,
                                        ICPWorkspace &ws,
                                        double &fitness,
                                        double &inlier_rmse,
                                        bool reuse = false,
                                        bool certify = true,
                                        const geometry::PointCloud *gather = nullptr) {
    TRK_PROF(kCorres);
    ws.corres.clear();
    ws.inlier.assign(pcd.size(), 0);
    double error2 = 0.0;
    const double r = max_correspondence_distance, r2 = r * r;
    const bool cache = ws.opt.cache && ws.search != ICPWorkspace::kTable;
    ws.stat().passes++;
    ws.stat().queries += pcd.size();
    if (reuse) ws.stat().reused_passes++;
    // simd with the exact table: the cell and the list of the points a few steps ahead are fetched into the cache
    const bool ahead = ws.opt.simd && !reuse && ws.search == ICPWorkspace::kTableExact && ws.table;
    for (std::size_t i = 0; i < pcd.size(); ++i) {
        const Eigen::Vector3d &q = pcd[i];
        if (ahead) {
            if (i + 12 < pcd.size()) ws.table->PrefetchCell(pcd[i + 12]);
            if (i + 6 < pcd.size()) ws.table->PrefetchList(pcd[i + 6]);
        }
        int index = 0;
        double dist2 = 0.0;
        int found = -1;                        // -1: a search is needed
        if (reuse) {
            if (ws.nn[i] >= 0) {
                index = ws.nn[i];
                dist2 = ws.nd2[i];
                found = dist2 < r2;
            } else if (r <= ws.none[i]) {
                found = 0;
            }
        } else if (cache && ws.cnn[i] != -2) {
            const double dq2 = (q - ws.cq[i]).squaredNorm();
            if (ws.cnn[i] >= 0) {
                if (dq2 < ws.cval[i]) {        // still the closest point: its distance, as a search would give it
                    index = ws.cnn[i];
                    dist2 = Distance2(ws, target_kdtree, q, index);
                    ws.nn[i] = index;
                    ws.nd2[i] = dist2;
                    if (ws.search == ICPWorkspace::kBounded) ws.prev[i] = index;
                    found = dist2 < r2;
                    ws.stat().cache_hits++;
                }
            } else {
                const double m = ws.cval[i] - r - 1e-12;
                if (m > 0.0 && dq2 < m * m * (1.0 - 1e-9)) {   // still nothing within r
                    ws.nn[i] = -1;
                    ws.none[i] = r;
                    if (ws.search == ICPWorkspace::kBounded) ws.prev[i] = -1;
                    found = 0;
                    ws.stat().cache_hits++;
                }
            }
        }
        if (found < 0) found = Query(ws, target_kdtree, i, q, r, certify, index, dist2);
        if (found > 0) {
            error2 += dist2;
            if (gather) {
                const std::size_t m = ws.corres.size();
                const Eigen::Vector3d &t = gather->points_[std::size_t(index)], &nrm = gather->normals_[std::size_t(index)];
                ws.g[0][m] = q.x(); ws.g[1][m] = q.y(); ws.g[2][m] = q.z();
                ws.g[3][m] = t.x(); ws.g[4][m] = t.y(); ws.g[5][m] = t.z();
                ws.g[6][m] = nrm.x(); ws.g[7][m] = nrm.y(); ws.g[8][m] = nrm.z();
            }
            ws.corres.emplace_back(int(i), index);
            ws.inlier[i] = 1;
        }
    }
    if (ws.corres.empty()) {
        fitness = 0.0;
        inlier_rmse = 0.0;
    } else {
        std::size_t corres_number = ws.corres.size();
        fitness = (double)corres_number / (double)pcd.size();
        inlier_rmse = std::sqrt(error2 / (double)corres_number);
    }
}

// TransformationEstimationPointToPlane::ComputeTransformation with utility::ComputeJTJandJTr inlined (same order).
inline Eigen::Matrix4d ComputeTransformationPointToPlane(const std::vector<Eigen::Vector3d> &source,
                                                         const geometry::PointCloud &target,
                                                         const std::vector<Eigen::Vector2i> &corres,
                                                         const RobustKernel &kernel,
                                                         RegistrationResultPrealloc &out,
                                                         bool lowlevel = false,
                                                         Eigen::Vector6d *step = nullptr,
                                                         bool simd = false) {
    if (corres.empty() || !target.HasNormals()) return Eigen::Matrix4d::Identity();
    Eigen::Matrix6d JTJ = Eigen::Matrix6d::Zero();
    Eigen::Vector6d JTr = Eigen::Vector6d::Zero();
    Eigen::Vector6d J_r = Eigen::Vector6d::Zero();
    double r = 0.0, w = 0.0, wsum = 0.0;
    Eigen::Vector3d csum = Eigen::Vector3d::Zero();
    {
    TRK_PROF(kAccumulate);
    const TukeyLoss *tukey = lowlevel ? dynamic_cast<const TukeyLoss *>(&kernel) : nullptr;
    const bool l2 = lowlevel && dynamic_cast<const L2Loss *>(&kernel) != nullptr;
#if defined(__aarch64__)
    if (simd && (tukey || l2)) {
        // The lower triangle in registers of two columns: row a of J^T w J is J_a w times (J_0 J_1), (J_2 J_3), (J_4 J_5),
        // as far as the row reaches.
        const double k = tukey ? tukey->k_ : 1.0;
        float64x2_t A[6][3], b01 = vdupq_n_f64(0.0), b23 = b01, b45 = b01;
        for (auto &row : A)
            for (auto &v : row) v = vdupq_n_f64(0.0);
        for (int i = 0; i < (int)corres.size(); ++i) {
            const Eigen::Vector3d &vs = source[corres[i][0]];
            const Eigen::Vector3d &vt = target.points_[corres[i][1]];
            const Eigen::Vector3d &nt = target.normals_[corres[i][1]];
            r = (vs - vt).dot(nt);
            if (tukey) {
                const double t = std::min(1.0, std::abs(r) / k), u = 1.0 - t * t;
                w = u * u;
            } else {
                w = 1.0;
            }
            const double J[6] = {vs.y() * nt.z() - vs.z() * nt.y(), vs.z() * nt.x() - vs.x() * nt.z(),
                                 vs.x() * nt.y() - vs.y() * nt.x(), nt.x(), nt.y(), nt.z()};
            const float64x2_t J01 = vld1q_f64(J), J23 = vld1q_f64(J + 2), J45 = vld1q_f64(J + 4);
            A[0][0] = vfmaq_n_f64(A[0][0], J01, J[0] * w);
            A[1][0] = vfmaq_n_f64(A[1][0], J01, J[1] * w);
            A[2][0] = vfmaq_n_f64(A[2][0], J01, J[2] * w);
            A[2][1] = vfmaq_n_f64(A[2][1], J23, J[2] * w);
            A[3][0] = vfmaq_n_f64(A[3][0], J01, J[3] * w);
            A[3][1] = vfmaq_n_f64(A[3][1], J23, J[3] * w);
            A[4][0] = vfmaq_n_f64(A[4][0], J01, J[4] * w);
            A[4][1] = vfmaq_n_f64(A[4][1], J23, J[4] * w);
            A[4][2] = vfmaq_n_f64(A[4][2], J45, J[4] * w);
            A[5][0] = vfmaq_n_f64(A[5][0], J01, J[5] * w);
            A[5][1] = vfmaq_n_f64(A[5][1], J23, J[5] * w);
            A[5][2] = vfmaq_n_f64(A[5][2], J45, J[5] * w);
            b01 = vfmaq_n_f64(b01, vmulq_n_f64(J01, w), r);
            b23 = vfmaq_n_f64(b23, vmulq_n_f64(J23, w), r);
            b45 = vfmaq_n_f64(b45, vmulq_n_f64(J45, w), r);
            wsum += w;
            csum += vs;
        }
        double row[6];
        for (int a = 0; a < 6; a++) {
            vst1q_f64(row, A[a][0]);
            vst1q_f64(row + 2, A[a][1]);
            vst1q_f64(row + 4, A[a][2]);
            for (int c = 0; c <= a; c++) JTJ(a, c) = JTJ(c, a) = row[c];
        }
        vst1q_f64(JTr.data(), b01);
        vst1q_f64(JTr.data() + 2, b23);
        vst1q_f64(JTr.data() + 4, b45);
    } else
#else
    (void)simd;
#endif
    if (tukey || l2) {
        // The lower triangle only (the solver and the eigenvalues read no more), with the products in the order of
        // the general loop below: (J_i w) J_j and (J_i w) r. The weight is TukeyLoss::Weight written out.
        const double k = tukey ? tukey->k_ : 1.0;
        double L[21] = {0}, b[6] = {0};
        for (int i = 0; i < (int)corres.size(); ++i) {
            const Eigen::Vector3d &vs = source[corres[i][0]];
            const Eigen::Vector3d &vt = target.points_[corres[i][1]];
            const Eigen::Vector3d &nt = target.normals_[corres[i][1]];
            r = (vs - vt).dot(nt);
            if (tukey) {
                const double t = std::min(1.0, std::abs(r) / k), u = 1.0 - t * t;
                w = u * u;
            } else {
                w = 1.0;
            }
            const double J[6] = {vs.y() * nt.z() - vs.z() * nt.y(), vs.z() * nt.x() - vs.x() * nt.z(),
                                 vs.x() * nt.y() - vs.y() * nt.x(), nt.x(), nt.y(), nt.z()};
            int m = 0;
            for (int a = 0; a < 6; a++) {
                const double Jw = J[a] * w;
                for (int c = 0; c <= a; c++) L[m++] += Jw * J[c];
                b[a] += Jw * r;
            }
            wsum += w;
            csum += vs;
        }
        int m = 0;
        for (int a = 0; a < 6; a++) {
            for (int c = 0; c <= a; c++, m++) JTJ(a, c) = JTJ(c, a) = L[m];
            JTr(a) = b[a];
        }
    } else {
    for (int i = 0; i < (int)corres.size(); ++i) {
        const Eigen::Vector3d &vs = source[corres[i][0]];
        const Eigen::Vector3d &vt = target.points_[corres[i][1]];
        const Eigen::Vector3d &nt = target.normals_[corres[i][1]];
        r = (vs - vt).dot(nt);
        w = kernel.Weight(r);
        J_r.block<3, 1>(0, 0) = vs.cross(nt);
        J_r.block<3, 1>(3, 0) = nt;
        JTJ.noalias() += J_r * w * J_r.transpose();
        JTr.noalias() += J_r * w * r;
        wsum += w;
        csum += vs;
    }
    }
    }
    TRK_PROF(kSolve);
    out.JTJ = JTJ;
    out.JTr = JTr;
    out.weight_sum = wsum;
    out.centroid = csum / double(corres.size());
    out.has_system = true;
    // utility::SolveJacobianSystemAndObtainExtrinsicMatrix -> SolveLinearSystemPSD (dense path: ldlt) with fixed-size
    // matrices (the original converts to dynamic matrices, which allocates).
    const Eigen::Vector6d x = JTJ.ldlt().solve(-JTr);
    if (step) *step = x;
    return utility::TransformVector6dToMatrix4d(x);
}

#if defined(__aarch64__)
// ICPOptions::gather: the normal equations from the gathered arrays, two correspondences per step (one per lane; the
// two lanes are added at the end, so the sums are in another order than in the loop over the correspondences).
inline Eigen::Matrix4d ComputeTransformationGathered(const ICPWorkspace &ws, const RobustKernel &kernel, RegistrationResultPrealloc &out,
                                                     Eigen::Vector6d *step) {
    const std::size_t m = ws.corres.size();
    if (m == 0) return Eigen::Matrix4d::Identity();
    const TukeyLoss *tukey = dynamic_cast<const TukeyLoss *>(&kernel);
    Eigen::Matrix6d JTJ = Eigen::Matrix6d::Zero();
    Eigen::Vector6d JTr = Eigen::Vector6d::Zero();
    double wsum = 0.0;
    Eigen::Vector3d csum = Eigen::Vector3d::Zero();
    {
    TRK_PROF(kAccumulate);
    const float64x2_t zero = vdupq_n_f64(0.0), one = vdupq_n_f64(1.0), inv_k = vdupq_n_f64(tukey ? 1.0 / tukey->k_ : 1.0);
    float64x2_t L[21], b[6], ws2 = zero, cx = zero, cy = zero, cz = zero;
    for (auto &v : L) v = zero;
    for (auto &v : b) v = zero;
    const double *g0 = ws.g[0].data(), *g1 = ws.g[1].data(), *g2 = ws.g[2].data(), *g3 = ws.g[3].data(), *g4 = ws.g[4].data(),
                 *g5 = ws.g[5].data(), *g6 = ws.g[6].data(), *g7 = ws.g[7].data(), *g8 = ws.g[8].data();
    const uint64_t last_mask[2] = {~uint64_t(0), 0};
    for (std::size_t k = 0; k < m; k += 2) {
        const float64x2_t sx = vld1q_f64(g0 + k), sy = vld1q_f64(g1 + k), sz = vld1q_f64(g2 + k);
        const float64x2_t nx = vld1q_f64(g6 + k), ny = vld1q_f64(g7 + k), nz = vld1q_f64(g8 + k);
        const float64x2_t r = vfmaq_f64(vfmaq_f64(vmulq_f64(vsubq_f64(sx, vld1q_f64(g3 + k)), nx), vsubq_f64(sy, vld1q_f64(g4 + k)), ny),
                                        vsubq_f64(sz, vld1q_f64(g5 + k)), nz);
        float64x2_t w = one;
        if (tukey) {
            const float64x2_t t = vminq_f64(one, vmulq_f64(vabsq_f64(r), inv_k)), u = vfmsq_f64(one, t, t);
            w = vmulq_f64(u, u);
        }
        if (k + 1 == m) {      // an odd count: the second lane holds nothing
            w = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(w), vld1q_u64(last_mask)));
            cx = vaddq_f64(cx, vsetq_lane_f64(0.0, sx, 1));
            cy = vaddq_f64(cy, vsetq_lane_f64(0.0, sy, 1));
            cz = vaddq_f64(cz, vsetq_lane_f64(0.0, sz, 1));
        } else {
            cx = vaddq_f64(cx, sx);
            cy = vaddq_f64(cy, sy);
            cz = vaddq_f64(cz, sz);
        }
        const float64x2_t J[6] = {vfmsq_f64(vmulq_f64(sy, nz), sz, ny), vfmsq_f64(vmulq_f64(sz, nx), sx, nz),
                                  vfmsq_f64(vmulq_f64(sx, ny), sy, nx), nx, ny, nz};
        int q = 0;
        for (int a = 0; a < 6; a++) {
            const float64x2_t Jw = vmulq_f64(J[a], w);
            for (int c = 0; c <= a; c++, q++) L[q] = vfmaq_f64(L[q], Jw, J[c]);
            b[a] = vfmaq_f64(b[a], Jw, r);
        }
        ws2 = vaddq_f64(ws2, w);
    }
    int q = 0;
    for (int a = 0; a < 6; a++) {
        for (int c = 0; c <= a; c++, q++) JTJ(a, c) = JTJ(c, a) = vaddvq_f64(L[q]);
        JTr(a) = vaddvq_f64(b[a]);
    }
    wsum = vaddvq_f64(ws2);
    csum = Eigen::Vector3d(vaddvq_f64(cx), vaddvq_f64(cy), vaddvq_f64(cz));
    }
    TRK_PROF(kSolve);
    out.JTJ = JTJ;
    out.JTr = JTr;
    out.weight_sum = wsum;
    out.centroid = csum / double(m);
    out.has_system = true;
    const Eigen::Vector6d x = JTJ.ldlt().solve(-JTr);
    if (step) *step = x;
    return utility::TransformVector6dToMatrix4d(x);
}
#endif

// ---- ICPOptions::anderson -------------------------------------------------------------------------------------------
inline Eigen::Matrix3d Hat(const Eigen::Vector3d &w) {
    Eigen::Matrix3d m;
    m << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0;
    return m;
}

// Logarithm of a rigid transform: (rotation vector, V^-1 t / length).
inline Eigen::Vector6d Log6(const Eigen::Matrix4d &T, double length) {
    const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
    const double c = std::min(1.0, std::max(-1.0, 0.5 * (R.trace() - 1.0))), th = std::acos(c);
    const Eigen::Vector3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    const Eigen::Vector3d w = (th < 1e-6 ? 0.5 + th * th / 12.0 : 0.5 * th / std::sin(th)) * v;
    const Eigen::Matrix3d W = Hat(w);
    const double a = th < 1e-4 ? 1.0 / 12.0 : (1.0 - 0.5 * th * std::sin(th) / (1.0 - std::cos(th))) / (th * th);
    Eigen::Vector6d x;
    x.head<3>() = w;
    x.tail<3>() = (Eigen::Matrix3d::Identity() - 0.5 * W + a * W * W) * T.block<3, 1>(0, 3) / length;
    return x;
}

inline Eigen::Matrix4d Exp6(const Eigen::Vector6d &x, double length) {
    const Eigen::Vector3d w = x.head<3>();
    const double th = w.norm();
    const Eigen::Matrix3d W = Hat(w);
    const double a = th < 1e-4 ? 1.0 - th * th / 6.0 : std::sin(th) / th;
    const double b = th < 1e-4 ? 0.5 - th * th / 24.0 : (1.0 - std::cos(th)) / (th * th);
    const double c = th < 1e-4 ? 1.0 / 6.0 - th * th / 120.0 : (th - std::sin(th)) / (th * th * th);
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() + a * W + b * W * W;
    T.block<3, 1>(0, 3) = (Eigen::Matrix3d::Identity() + b * W + c * W * W) * x.tail<3>() * length;
    return T;
}

// The energy the safeguard watches: the loss of the kernel (Tukey: k^2 / 6 (1 - (1 - (r / k)^2)^3), at most k^2 / 6;
// L2: r^2 / 2) over the correspondences, and the largest value of the loss in the stage for every point without one
// (otherwise losing inliers would lower the energy).
inline double Energy(const ICPWorkspace &ws, const geometry::PointCloud &target, const TukeyLoss *tukey, double distance,
                     const Eigen::Vector3d *pts = nullptr) {
    if (!pts) pts = ws.pcd.data();
    const double k = tukey ? tukey->k_ : distance, top = tukey ? k * k / 6.0 : 0.5 * distance * distance;
    double e = double(ws.pcd.size() - ws.corres.size()) * top;
    for (const Eigen::Vector2i &c : ws.corres) {
        const double r = (pts[std::size_t(c[0])] - target.points_[std::size_t(c[1])]).dot(target.normals_[std::size_t(c[1])]);
        if (tukey) {
            const double t = std::min(1.0, std::abs(r) / k), u = 1.0 - t * t;
            e += top * (1.0 - u * u * u);
        } else {
            e += 0.5 * r * r;
        }
    }
    return e;
}

struct Anderson {
    static constexpr int M = 3;                 // differences kept
    Eigen::Vector6d X = Eigen::Vector6d::Zero(), F_prev = Eigen::Vector6d::Zero(), G_prev = Eigen::Vector6d::Zero();
    Eigen::Matrix<double, 6, M> dF = Eigen::Matrix<double, 6, M>::Zero(), dG = Eigen::Matrix<double, 6, M>::Zero();
    int count = 0, head = 0;
    bool have_prev = false;
    // The accelerated iterate from the plain one G (Zhang et al., equation 7); false: use the plain one.
    bool Step(const Eigen::Vector6d &G, Eigen::Vector6d &X_aa) {
        const Eigen::Vector6d F = G - X;
        bool use = false;
        if (have_prev) {
            dF.col(head) = F - F_prev;
            dG.col(head) = G - G_prev;
            head = (head + 1) % M;
            count = std::min(count + 1, M);
            Eigen::Matrix<double, M, M> N = dF.transpose() * dF;
            N.diagonal().array() += 1e-12 * N.trace() + 1e-300;
            const Eigen::Matrix<double, M, 1> theta = N.ldlt().solve(dF.transpose() * F);
            X_aa = G - dG * theta;
            use = X_aa.allFinite() && (X_aa - G).norm() <= 10.0 * F.norm();
        }
        F_prev = F;
        G_prev = G;
        have_prev = true;
        return use;
    }
};

inline int64_t NowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

RegistrationResultPrealloc RegistrationICPPrealloc(const Eigen::Vector3d *source,
                                                   std::size_t n,
                                                   const geometry::PointCloud &target,
                                                   const geometry::KDTreeFlann &target_kdtree,
                                                   const double *distances,
                                                   int num_distances,
                                                   const Eigen::Matrix4d &init,
                                                   const RobustKernel &kernel,
                                                   const ICPConvergenceCriteria &criteria,
                                                   ICPWorkspace &ws) {
    const RobustKernel *kernels[8];
    for (int s = 0; s < num_distances && s < 8; s++) kernels[s] = &kernel;
    return RegistrationICPPrealloc(source, n, target, target_kdtree, distances, std::min(num_distances, 8), init,
                                   kernels, criteria, ws);
}

RegistrationResultPrealloc RegistrationICPPrealloc(const Eigen::Vector3d *source,
                                                   std::size_t n,
                                                   const geometry::PointCloud &target,
                                                   const geometry::KDTreeFlann &target_kdtree,
                                                   const double *distances,
                                                   int num_distances,
                                                   const Eigen::Matrix4d &init,
                                                   const RobustKernel *const *kernels,
                                                   const ICPConvergenceCriteria &criteria,
                                                   ICPWorkspace &ws) {
    const int64_t t_start = NowNs();
    const ICPOptions &opt = ws.opt;
    RegistrationResultPrealloc result;
    result.transformation = init;
    if (ws.nn.size() < n) ws.Reserve(n);       // a workspace that was not reserved (allocates; not the tracker's case)
    ws.pcd.assign(source, source + n);
    if (ws.search == ICPWorkspace::kBounded) ws.prev.assign(n, -1);
    if (opt.cache) std::fill(ws.cnn.begin(), ws.cnn.begin() + std::ptrdiff_t(n), -2);
    if (!init.isIdentity()) {
        Transform(init, ws);
    }
    // cache with a tree search: the certificate costs a search for two points, so it is taken only once the updates
    // are small (bound of the displacement of a point: rotation angle x largest distance from the origin + shift)
    double reach = 0.0;
    const bool tree_cert = opt.cache && opt.cert_step > 0.0 && ws.search != ICPWorkspace::kTableExact;
    if (tree_cert)
        for (const Eigen::Vector3d &p : ws.pcd) reach = std::max(reach, p.squaredNorm());
    reach = std::sqrt(reach);
    bool certify = !tree_cert;
#if defined(__aarch64__)
    const geometry::PointCloud *gather = opt.gather && opt.simd && !opt.anderson && target.HasNormals() ? &target : nullptr;
#else
    const geometry::PointCloud *gather = nullptr;
#endif
    Eigen::Matrix4d transformation = init;
    bool first = true;
    for (int s = 0; s < num_distances; s++) {
        double max_correspondence_distance = distances[s];
        if (max_correspondence_distance <= 0.0) break;
        double fitness = 0.0, rmse = 0.0;
        GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse,
                                    !first && opt.reuse_stages, certify, gather);
        if (first && opt.adaptive_start) {
            // the last stage (distances not increasing up to it) that has enough of the points in range at this pose
            int start = 0;
            for (int t = 1; t < num_distances && distances[t] > 0.0 && distances[t] <= distances[t - 1]; t++) {
                std::size_t in = 0;
                for (std::size_t i = 0; i < n; i++) in += ws.nn[i] >= 0 && ws.nd2[i] < distances[t] * distances[t];
                if (double(in) >= opt.start_min_fitness * double(n)) start = t;
            }
            if (start > 0) {
                ws.stat().skipped_stages += uint64_t(start);
                s = start;
                max_correspondence_distance = distances[s];
                GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, true, true, gather);
            }
        }
        first = false;
        const TukeyLoss *tukey = dynamic_cast<const TukeyLoss *>(kernels[s]);
        const bool accelerate = opt.anderson && (tukey || dynamic_cast<const L2Loss *>(kernels[s]));
        Anderson aa;
        Eigen::Matrix4d T_stage = transformation, T_stage_inv = Eigen::Matrix4d::Identity();
        double energy = 0.0;
        if (accelerate) {
            T_stage_inv.block<3, 3>(0, 0) = T_stage.block<3, 3>(0, 0).transpose();
            T_stage_inv.block<3, 1>(0, 3) = -T_stage.block<3, 3>(0, 0).transpose() * T_stage.block<3, 1>(0, 3);
            energy = Energy(ws, target, tukey, max_correspondence_distance);
        }
        for (int i = 0; i < criteria.max_iteration_; i++) {
            if (opt.stop && opt.stop->load(std::memory_order_relaxed) < opt.rank) {
                result.cancelled = true;
                ws.stat().cancelled++;
                break;
            }
            Eigen::Vector6d x = Eigen::Vector6d::Zero();
#if defined(__aarch64__)
            const bool gathered = gather && (tukey || dynamic_cast<const L2Loss *>(kernels[s]));
            Eigen::Matrix4d update = gathered ? ComputeTransformationGathered(ws, *kernels[s], result, &x)
                                              : ComputeTransformationPointToPlane(ws.pcd, target, ws.corres, *kernels[s], result,
                                                                                  opt.lowlevel || opt.simd, &x, opt.simd);
#else
            Eigen::Matrix4d update = ComputeTransformationPointToPlane(ws.pcd, target, ws.corres, *kernels[s], result,
                                                                       opt.lowlevel || opt.simd, &x, opt.simd);
#endif
            if (tree_cert) certify = x.head<3>().norm() * reach + x.tail<3>().norm() < opt.cert_step;
            const double backup_fitness = fitness, backup_rmse = rmse;
            Eigen::Vector6d X_aa;
            bool try_aa = accelerate && aa.Step(Log6(update * transformation * T_stage_inv, opt.length), X_aa);
            Eigen::Matrix4d T_aa = Eigen::Matrix4d::Identity();
            if (try_aa) {
                // The points at the plain step are kept while the accelerated one is tried. Before the search for the
                // accelerated step: it must be the better of the two on the correspondences at hand.
                TransformPointsAffine(update, ws.pcd.data(), n, ws.trial.data());
                T_aa = Exp6(X_aa, opt.length) * T_stage;
                TransformPointsAffine(T_aa, source, n, ws.pcd.data());
                if (!(Energy(ws, target, tukey, max_correspondence_distance) <
                      Energy(ws, target, tukey, max_correspondence_distance, ws.trial.data()))) {
                    try_aa = false;
                    std::copy(ws.trial.begin(), ws.trial.begin() + std::ptrdiff_t(n), ws.pcd.begin());
                    transformation = update * transformation;
                    GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, false, certify);
                    energy = Energy(ws, target, tukey, max_correspondence_distance);
                    aa.X = Log6(transformation * T_stage_inv, opt.length);
                    ws.stat().aa_screened++;
                    goto stepped;
                }
            }
            if (try_aa) {
                GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, false, certify);
                double e = Energy(ws, target, tukey, max_correspondence_distance);
                if (e < energy) {
                    transformation = T_aa;
                    ws.stat().aa_accepted++;
                } else {
                    std::copy(ws.trial.begin(), ws.trial.begin() + std::ptrdiff_t(n), ws.pcd.begin());
                    transformation = update * transformation;
                    GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, false, certify);
                    e = Energy(ws, target, tukey, max_correspondence_distance);
                    ws.stat().aa_rejected++;
                }
                energy = e;
                aa.X = Log6(transformation * T_stage_inv, opt.length);
            } else {
                transformation = update * transformation;
                Transform(update, ws);
                GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, false, certify, gather);
                if (accelerate) {
                    energy = Energy(ws, target, tukey, max_correspondence_distance);
                    aa.X = Log6(transformation * T_stage_inv, opt.length);
                }
            }
        stepped:
            result.num_iteration++;
            if (std::abs(backup_fitness - fitness) < criteria.relative_fitness_ &&
                std::abs(backup_rmse - rmse) < criteria.relative_rmse_) {
                break;
            }
        }
        result.fitness = fitness;
        result.inlier_rmse = rmse;
        result.num_corres = ws.corres.size();
        if (result.cancelled) break;
    }
    result.transformation = transformation;
    ws.stat().calls++;
    ws.stat().iterations += uint64_t(result.num_iteration);
    ws.stat().ns += uint64_t(NowNs() - t_start);
    return result;
}

}  // namespace registration
}  // namespace pipelines
}  // namespace open3d
