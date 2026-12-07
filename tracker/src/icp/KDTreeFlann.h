// ----------------------------------------------------------------------------
// -                        Open3D: www.open3d.org                            -
// ----------------------------------------------------------------------------
// Copyright (c) 2018-2026 www.open3d.org
// SPDX-License-Identifier: MIT
// ----------------------------------------------------------------------------
// Ported from Open3D v0.20.0 (commit b6c5e196384ad71e75b6e6f9c5da22d046221f1d) for the tracker. Changes from the
// original are listed in docs/tracker/DEVIATIONS.md (no TBB: sequential loops; no logging; minimal PointCloud).
// Source: cpp/open3d/geometry/KDTreeFlann.h/.cpp: SetGeometry (points of a PointCloud), SearchHybrid; same nanoflann
// adaptor (KDTreeEigenMatrixAdaptor, column-major 3 x N, metric L2, leaf size 15) as the original.
#pragma once

#include <Eigen/Core>
#include <memory>
#include <vector>

#include "PointCloud.h"

namespace nanoflann {
struct metric_L2;
template <class MatrixType, int32_t DIM, class Distance, bool row_major>
struct KDTreeEigenMatrixAdaptor;
}  // namespace nanoflann

namespace open3d {
namespace geometry {

class KDTreeFlann {
public:
    KDTreeFlann();
    explicit KDTreeFlann(const PointCloud &geometry);
    ~KDTreeFlann();
    KDTreeFlann(const KDTreeFlann &) = delete;
    KDTreeFlann &operator=(const KDTreeFlann &) = delete;

    bool SetGeometry(const PointCloud &geometry);

    int SearchHybrid(const Eigen::Vector3d &query,
                     double radius,
                     int max_nn,
                     std::vector<int> &indices,
                     std::vector<double> &distance2) const;

    /// Allocation-free form for max_nn = 1 (tracker optimization; same result as SearchHybrid(query, radius, 1)).
    int SearchHybrid1(const Eigen::Vector3d &query, double radius, int &index, double &distance2) const;

    /// Tracker optimization: SearchHybrid1 with the search bounded from the start by the radius and, if seed >= 0, by
    /// the distance to the point seed (the correspondence of the previous iteration). The closest point is still
    /// found exactly (the seed is a candidate, and nothing farther than the bound could be returned); only the parts
    /// of the tree that cannot hold a closer point are skipped. Same result as SearchHybrid1, except that of two
    /// points at exactly the same distance the seed is kept.
    int SearchBounded1(const Eigen::Vector3d &query, double radius, int seed, int &index, double &distance2) const;

    /// Tracker optimization (correspondence cache of RegistrationPrealloc): the two closest points without a radius.
    /// index / distance2: the closest point, as SearchHybrid1 finds it; second2: the squared distance of the second
    /// closest (1e300 with a single point). Returns the number of points found (0, 1 or 2).
    int SearchNearest2(const Eigen::Vector3d &query, int &index, double &distance2, double &second2) const;

    /// The squared distance from query to point index, with the arithmetic of the searches above (the values compare
    /// exactly with theirs).
    double Distance2(const Eigen::Vector3d &query, int index) const;

protected:
    bool SetRawData(const Eigen::Map<const Eigen::MatrixXd> &data);

    using KDTree_t = nanoflann::KDTreeEigenMatrixAdaptor<const Eigen::MatrixXd,
                                                         -1,
                                                         nanoflann::metric_L2,
                                                         false>;

    /// Tracker optimization: the same tree with the dimension fixed at compile time (3). nanoflann allocates a
    /// per-query vector when the dimension is dynamic (-1); with 3 the search is the same and allocation-free.
    /// (nanoflann takes the index dimension from the matrix type's compile-time rows, so the data is 3 x N fixed-row.)
    using Matrix3Xd = Eigen::Matrix<double, 3, Eigen::Dynamic>;
    using KDTree3_t = nanoflann::KDTreeEigenMatrixAdaptor<const Matrix3Xd, 3, nanoflann::metric_L2, false>;

    Eigen::MatrixXd data_;
    Matrix3Xd data3_;
    std::unique_ptr<KDTree_t> nanoflann_index_;
    std::unique_ptr<KDTree3_t> nanoflann_index3_;
};

}  // namespace geometry
}  // namespace open3d
