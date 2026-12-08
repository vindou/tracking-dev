// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Ported from Open3D v0.20.0 (commit b6c5e196384ad71e75b6e6f9c5da22d046221f1d) for the tracker. Changes from the
// original are listed in docs/tracker/DEVIATIONS.md (no TBB: sequential loops; no logging; minimal PointCloud).
// Tracker optimization of RegistrationICP (Registration.cpp) with the point-to-plane step of
// TransformationEstimation.cpp, kept in the same structure and the same arithmetic order:
//  - the target tree is built once by the caller (KDTreeFlann) and passed in;
//  - no memory allocation in the call: the transformed source and the correspondences live in a preallocated
//    workspace, the JTJ reduction is a template loop instead of std::function;
//  - a sequence of correspondence distances (each stage starts from the previous result);
//  - the 6x6 matrix (JTJ, JTr) of the last iteration is returned, with the weight sum and the centroid of the matched
//    source points (normalization of the 6x6 matrix). If the last stage ends without convergence, it is computed once
//    more at the final pose.
// With a single distance the result equals RegistrationICP (reference test tests/test_icp.cpp).
// Options (ICPOptions, all off by default: the code path above), docs/tracker/DESIGN.md section 15:
//  - reuse_stages: the correspondences of the first evaluation of a distance stage are those of the last evaluation
//    of the stage before, restricted to the new distance (the points have not moved). Same result.
//  - lowlevel: the point transform without the homogeneous division, the kernel weight without the virtual call, the
//    lower triangle of the 6x6 matrix only. The same numbers up to rounding.
//  - simd: lowlevel with NEON instructions written by hand (arm64; elsewhere it is lowlevel): two points per step in
//    the transform, the 6x6 matrix in registers of two columns, two list entries per step in the exact table, and the
//    table cells of the points ahead fetched into the cache. The same correspondences; numbers up to rounding.
//  - adaptive_start: the run starts at the last distance stage whose share of points in range, at the initial pose,
//    is at least start_min_fitness (the stages before it are for poses farther away). Not the same result.
//  - stop / rank: the run ends early (cancelled = true) once *stop < rank (hint trials in rank order).
#pragma once

#include <Eigen/Core>
#include <atomic>
#include <cstdint>
#include <vector>

#include "ClosestTable.h"
#include "Eigen.h"
#include "KDTreeFlann.h"
#include "PointCloud.h"
#include "Registration.h"
#include "RobustKernel.h"

namespace open3d {
namespace pipelines {
namespace registration {

struct ICPOptions {
    bool reuse_stages = false;
    bool lowlevel = false;
    bool simd = false;
    bool adaptive_start = false;
    double start_min_fitness = 0.6;
    const std::atomic<int> *stop = nullptr;
    int rank = 0;
};

/// Counters of the kernel (benchmarks; summed over the calls with this workspace).
struct ICPStats {
    uint64_t calls = 0, ns = 0, iterations = 0, passes = 0, reused_passes = 0, queries = 0, searches = 0, skipped_stages = 0,
             cancelled = 0;
    void add(const ICPStats &o) {
        calls += o.calls; ns += o.ns; iterations += o.iterations; passes += o.passes; reused_passes += o.reused_passes;
        queries += o.queries; searches += o.searches; skipped_stages += o.skipped_stages; cancelled += o.cancelled;
    }
};

/// Preallocated work arrays (sized once with Reserve()).
struct ICPWorkspace {
    std::vector<Eigen::Vector3d> pcd;         ///< source transformed by the current estimate
    std::vector<Eigen::Vector2i> corres;      ///< correspondence set (source index, target index)
    std::vector<uint8_t> inlier;              ///< per source point: 1 if it has a correspondence (last evaluation)
    /// Tracker extension: how the correspondences are found. kKDTree is the port (SearchHybrid1). kBounded gives the
    /// same correspondences from a search bounded by the radius and the previous correspondence (see
    /// KDTreeFlann::SearchBounded1). kTable takes them from a ClosestTable (table must be set; may differ slightly).
    /// kTableExact: from the exact form of the table (the same correspondences as the tree).
    enum Search { kKDTree = 0, kBounded = 1, kTable = 2, kTableExact = 3 };
    int search = kKDTree;
    const geometry::ClosestTable *table = nullptr;
    std::vector<int> prev;                    ///< kBounded: correspondence of each source point in the last evaluation, -1: none
    ICPOptions opt;
    static constexpr int kStatSlots = 3;
    ICPStats stats[kStatSlots];               ///< counters per kind of call (slot, set by the caller)
    int slot = 0;
    ICPStats &stat() { return stats[slot]; }
    // Per source point, from the last evaluation: nn >= 0: its closest target point and squared distance (also if out
    // of range); nn < 0: no target point within none.
    std::vector<int> nn;
    std::vector<double> nd2, none;
    /// Allocates and writes the arrays once (resident from the start; the capacity stays after clear()).
    void Reserve(std::size_t max_points) {
        pcd.assign(max_points, Eigen::Vector3d::Zero());
        corres.assign(max_points, Eigen::Vector2i::Zero());
        inlier.assign(max_points, 0);
        prev.assign(max_points, -1);
        nn.assign(max_points, -1);
        nd2.assign(max_points, 0.0);
        none.assign(max_points, 0.0);
        pcd.clear();
        corres.clear();
        inlier.clear();
    }
};

/// Result of RegistrationICPPrealloc (RegistrationResult without the correspondence vector, plus the last 6x6 system).
struct RegistrationResultPrealloc {
    Eigen::Matrix4d transformation = Eigen::Matrix4d::Identity();
    double inlier_rmse = 0.0;
    double fitness = 0.0;
    std::size_t num_corres = 0;
    int num_iteration = 0;                    ///< sum over the distance stages
    bool has_system = false;                  ///< JTJ / JTr valid (at least one iteration)
    bool cancelled = false;                   ///< ended early by ICPOptions::stop (the other fields are not final)
    Eigen::Matrix6d JTJ = Eigen::Matrix6d::Zero();   ///< last iteration, parameters (rotation, translation)
    Eigen::Vector6d JTr = Eigen::Vector6d::Zero();
    double weight_sum = 0.0;                  ///< sum of the kernel weights of the last iteration
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();  ///< mean of the matched source points (target frame), last iteration
};

/// ICP over the distance sequence distances[0..num_distances-1] (each > 0). source: n points. ws must be reserved for
/// at least n points. Does not allocate. The same kernel is used in every stage.
RegistrationResultPrealloc RegistrationICPPrealloc(const Eigen::Vector3d *source,
                                                   std::size_t n,
                                                   const geometry::PointCloud &target,
                                                   const geometry::KDTreeFlann &target_kdtree,
                                                   const double *distances,
                                                   int num_distances,
                                                   const Eigen::Matrix4d &init,
                                                   const RobustKernel &kernel,
                                                   const ICPConvergenceCriteria &criteria,
                                                   ICPWorkspace &ws);

/// Same, with one kernel per distance stage (kernels[s] for distances[s]); tracker extension.
RegistrationResultPrealloc RegistrationICPPrealloc(const Eigen::Vector3d *source,
                                                   std::size_t n,
                                                   const geometry::PointCloud &target,
                                                   const geometry::KDTreeFlann &target_kdtree,
                                                   const double *distances,
                                                   int num_distances,
                                                   const Eigen::Matrix4d &init,
                                                   const RobustKernel *const *kernels,
                                                   const ICPConvergenceCriteria &criteria,
                                                   ICPWorkspace &ws);

}  // namespace registration
}  // namespace pipelines
}  // namespace open3d
