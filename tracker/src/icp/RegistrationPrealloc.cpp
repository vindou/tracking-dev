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

// One search for source point i at q. Returns 1 with (index, dist2) if a target point is in range. Leaves in the
// workspace what is known about the point (nn / nd2 / none), which the first evaluation of the next stage reads.
inline int Query(ICPWorkspace &ws, const geometry::KDTreeFlann &tree, std::size_t i, const Eigen::Vector3d &q, double radius,
                 int &index, double &dist2) {
    ws.stat().searches++;
    int found = 0;
    if (ws.search == ICPWorkspace::kTableExact && ws.table) {
        found = ws.table->has_coordinates() ? ws.table->SearchExactCoords(tree, q, radius, index, dist2)
                : ws.opt.simd ? ws.table->SearchExact1Simd(tree, q, radius, index, dist2)
                              : ws.table->SearchExact1(tree, q, radius, index, dist2);
    } else if (ws.search == ICPWorkspace::kTable && ws.table) {
        found = ws.table->Search1(q, radius, index, dist2);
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
                                        bool reuse = false) {
    TRK_PROF(kCorres);
    ws.corres.clear();
    ws.inlier.assign(pcd.size(), 0);
    double error2 = 0.0;
    const double r = max_correspondence_distance, r2 = r * r;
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
        }
        if (found < 0) found = Query(ws, target_kdtree, i, q, r, index, dist2);
        if (found > 0) {
            error2 += dist2;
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
    // Matched points that do not constrain the pose give a singular matrix; the factorization then returns a finite
    // step with nothing along the free directions, and the caller's eigenvalue test rejects the result.
    return utility::TransformVector6dToMatrix4d(x);
}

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
    if (!init.isIdentity()) {
        Transform(init, ws);
    }
    Eigen::Matrix4d transformation = init;
    bool first = true;
    for (int s = 0; s < num_distances; s++) {
        double max_correspondence_distance = distances[s];
        if (max_correspondence_distance <= 0.0) break;
        double fitness = 0.0, rmse = 0.0;
        GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse,
                                    !first && opt.reuse_stages);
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
                GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse, true);
            }
        }
        first = false;
        bool converged = false;
        for (int i = 0; i < criteria.max_iteration_; i++) {
            if (opt.stop && opt.stop->load(std::memory_order_relaxed) < opt.rank) {
                result.cancelled = true;
                ws.stat().cancelled++;
                break;
            }
            const Eigen::Matrix4d update = ComputeTransformationPointToPlane(ws.pcd, target, ws.corres, *kernels[s], result,
                                                                             opt.lowlevel || opt.simd, opt.simd);
            const double backup_fitness = fitness, backup_rmse = rmse;
            transformation = update * transformation;
            Transform(update, ws);
            GetResultAndCorrespondences(ws.pcd, target_kdtree, max_correspondence_distance, ws, fitness, rmse);
            result.num_iteration++;
            if (std::abs(backup_fitness - fitness) < criteria.relative_fitness_ &&
                std::abs(backup_rmse - rmse) < criteria.relative_rmse_) {
                converged = true;
                break;
            }
        }
        // The 6x6 system is that of the pose before the last step. After a step below the convergence limits that is
        // the final pose for every use of it; a stage that ran out of iterations gets the system of the pose it ended at.
        const bool last = s + 1 >= num_distances || distances[s + 1] <= 0.0;
        if (last && !converged && !result.cancelled && result.has_system)
            ComputeTransformationPointToPlane(ws.pcd, target, ws.corres, *kernels[s], result, opt.lowlevel || opt.simd, opt.simd);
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
