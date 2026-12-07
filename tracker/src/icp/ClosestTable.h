// Tracker extension (not part of the Open3D port): correspondences from a table instead of the KD-tree.
// A regular grid around the target cloud: its bounding box plus the largest correspondence distance on every side.
// Two forms (icp.correspondence_search; the KD-tree stays the default):
//   "table_exact"  Per cell, the target points that can be the closest one for some query in the cell. With d the
//                  distance from the cell centre c to the cloud and h the half diagonal, the closest point p of a
//                  query q in the cell has |p - c| <= |p - q| + h <= (d + h) + h: it is among the points within
//                  d + 2 h of c (the full set). Of these, a point is kept in the first part of the list only if it is
//                  closer than another point of the set somewhere in the cell (a half-space test against the box,
//                  first against the point closest to the centre, then pairwise if the list is still long). A query
//                  takes the minimum over the first part: the closest point, as the tree finds it. The rest of the
//                  full set follows in the list (if it is short enough) and is read only for the certificate below.
//                  Cells whose first part would be longer than kMaxList, or whose full set is larger than kMaxGather,
//                  are answered by the tree. Equal lists are stored once; a cell is one 32-bit entry and one 16-bit
//                  distance. Same correspondences as the KD-tree path.
//                  Certificate (correspondence cache of RegistrationPrealloc): with the second smallest distance s
//                  over the full set and the bound d + h for every point outside it, no other point is closer than
//                  min(s, d + h) to the query, so the closest point stays the closest while the query moves less than
//                  half the difference to its own distance.
//   "table"        Per cell only the point closest to the centre; a query takes the best among that point and its
//                  kNeighbours nearest neighbours in the cloud. Faster to build, but the answer is not always the
//                  closest point, so poses can differ slightly.
// Nothing in the table is specific to one object: the extent comes from the cloud and the distance, the cell from the
// caller (AutoCell gives the spacing of the cloud's points), the indices are 32 bit.
#pragma once

#include <Eigen/Core>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "KDTreeFlann.h"
#include "PointCloud.h"

namespace open3d {
namespace geometry {

class ClosestTable {
public:
    static constexpr int kNeighbours = 8;
    static constexpr int kMaxList = 24;      ///< longest first part of a list (points that can be the closest)
    static constexpr int kMaxFull = 48;      ///< longest list with the rest of the full set
    static constexpr int kMaxGather = 160;   ///< largest full set looked at when the table is built
    /// What a query with certificate returns besides the correspondence.
    struct Cert {
        int nn = -1;          ///< the closest target point, also if it is outside the radius; -1: not known
        double nd2 = 0.0;     ///< its squared distance
        double safe = 0.0;    ///< nn >= 0: nn stays the closest while the query moves less than this (0: no statement)
        double none = 0.0;    ///< nn < 0: no target point is closer than this to the query
    };
    /// The median distance of a target point to its nearest neighbour, made larger if needed to keep the grid under
    /// max_cells: the cell edge used when the configuration gives none.
    static double AutoCell(const PointCloud &target, const KDTreeFlann &tree, double max_distance,
                           std::size_t max_cells = 4000000);
    /// Builds the table (allocates; call once). cell: edge length; max_distance: largest correspondence distance;
    /// exact: the exact form (otherwise the short form). certificates: the lists also hold the rest of the full set
    /// (SearchExactCert can then say how far a query may move; without it the table is smaller).
    /// coordinates: the lists hold the coordinates of their points (x x .., y y .., z z .., padded to an even count)
    /// instead of indices into the cloud; only SearchExactCoords can then be used.
    void Build(const PointCloud &target, const KDTreeFlann &tree, double cell, double max_distance, bool exact = false,
               bool certificates = false, bool coordinates = false);
    bool empty() const { return cells_.empty() && ent_.empty(); }
    bool has_coordinates() const { return !cpool_.empty(); }
    std::size_t bytes() const {
        return (cells_.size() + near_.size() + ent_.size() + pool_.size()) * sizeof(int32_t) + dcq_.size() * sizeof(uint16_t) +
               cpool_.size() * sizeof(double);
    }
    double cell() const { return inv_cell_ > 0.0 ? 1.0 / inv_cell_ : 0.0; }
    double fallback_share() const { return ent_.empty() ? 0.0 : double(n_fallback_) / double(ent_.size()); }
    double mean_first() const { return n_listed_ ? double(sum_first_) / double(n_listed_) : 0.0; }   ///< per cell with a list
    double mean_full() const { return n_listed_ ? double(sum_full_) / double(n_listed_) : 0.0; }
    std::size_t lists() const { return n_lists_; }           ///< distinct lists stored
    std::size_t listed_cells() const { return n_listed_; }

    /// The exact form. As KDTreeFlann::SearchHybrid1 (radius <= max_distance of Build).
    inline int SearchExact1(const KDTreeFlann &tree, const Eigen::Vector3d &q, double radius, int &index, double &distance2) const {
        const uint32_t e = Entry(q);
        if (e == kEmpty) return 0;
        if (e == kTree) {              // the point from the tree, the distance as below (one arithmetic for the table)
            double d = 0.0;
            if (tree.SearchHybrid1(q, 1e150, index, d) < 1) return 0;
            distance2 = Dist2(q, points_[index]);
            return distance2 < radius * radius ? 1 : 0;
        }
        const uint32_t *l = &pool_[e];
        const int n = int(l[0] & 0xff);
        const Eigen::Vector3d *P = points_;
        int best = int(l[1]);
        double d2 = 1e300;
        for (int k = 1; k <= n; k++) {
            const double d = Dist2(q, P[l[k]]);
            if (d < d2) { d2 = d; best = int(l[k]); }
        }
        if (!(d2 < radius * radius)) return 0;
        index = best;
        distance2 = d2;
        return 1;
    }

    /// SearchExact1 with what the correspondence cache needs (same correspondence and distance).
    inline int SearchExactCert(const KDTreeFlann &tree, const Eigen::Vector3d &q, double radius, int &index, double &distance2,
                               Cert &c) const {
        std::size_t cell = 0;
        const uint32_t e = Entry(q, &cell);
        if (e == kEmpty) {             // nothing within the build distance of any query in the cell (or outside the grid)
            c.nn = -1;
            c.none = max_distance_;
            return 0;
        }
        double second = 1e300;
        if (e == kTree) {
            if (tree.SearchNearest2(q, c.nn, c.nd2, second) < 1) { c.nn = -1; c.none = 0.0; return 0; }
            c.nd2 = Dist2(q, points_[c.nn]);
        } else {
            const uint32_t *l = &pool_[e];
            const int n1 = int(l[0] & 0xff), n2 = int((l[0] >> 8) & 0xff);
            const Eigen::Vector3d *P = points_;
            int best = int(l[1]);
            double d2 = 1e300;
            for (int k = 1; k <= n1; k++) {     // the same loop as SearchExact1: the same point and distance
                const double d = Dist2(q, P[l[k]]);
                if (d < d2) { second = d2; d2 = d; best = int(l[k]); }
                else if (d < second) second = d;
            }
            if (l[0] >> 16) {                   // the full set is in the list: the rest of it, and the bound outside it
                for (int k = n1 + 1; k <= n2; k++) {
                    const double d = Dist2(q, P[l[k]]);
                    if (d < second) second = d;
                }
                const double out = double(dcq_[cell]) * dc_unit_ + half_diag_;
                if (out * out < second) second = out * out;
            } else {
                second = 0.0;                   // no statement about the second closest
            }
            c.nn = best;
            c.nd2 = d2;
        }
        c.safe = second > c.nd2 ? 0.5 * (std::sqrt(second) - std::sqrt(c.nd2)) : 0.0;
        if (!(c.nd2 < radius * radius)) return 0;
        index = c.nn;
        distance2 = c.nd2;
        return 1;
    }

    /// The squared distance as the exact form computes it (the correspondence cache evaluates kept correspondences
    /// with it, so that the values are the same as from a query).
    /// Written with explicit fused multiply-adds where the processor has them, so that every compiler and the NEON
    /// form below give the same bits.
    static inline double Dist2(const Eigen::Vector3d &q, const Eigen::Vector3d &p) {
        const double dx = q.x() - p.x(), dy = q.y() - p.y(), dz = q.z() - p.z();
#if defined(__aarch64__) || defined(__FMA__)
        return std::fma(dz, dz, std::fma(dy, dy, dx * dx));
#else
        return dx * dx + dy * dy + dz * dz;
#endif
    }

    /// SearchExact1 with two list entries per step (NEON; elsewhere SearchExact1). The same point and distance.
    inline int SearchExact1Simd(const KDTreeFlann &tree, const Eigen::Vector3d &q, double radius, int &index, double &distance2) const {
#if defined(__aarch64__)
        const uint32_t e = Entry(q);
        if (e == kEmpty) return 0;
        if (e == kTree) return SearchExact1(tree, q, radius, index, distance2);
        const uint32_t *l = &pool_[e];
        const int n = int(l[0] & 0xff);
        const Eigen::Vector3d *P = points_;
        const float64x2_t qx = vdupq_n_f64(q.x()), qy = vdupq_n_f64(q.y()), qz = vdupq_n_f64(q.z());
        int best = int(l[1]);
        double d2 = 1e300;
        int k = 1;
        for (; k + 1 <= n; k += 2) {
            const double *a = P[l[k]].data(), *b = P[l[k + 1]].data();
            const float64x2_t dx = vsubq_f64(qx, vcombine_f64(vld1_f64(a), vld1_f64(b)));
            const float64x2_t dy = vsubq_f64(qy, vcombine_f64(vld1_f64(a + 1), vld1_f64(b + 1)));
            const float64x2_t dz = vsubq_f64(qz, vcombine_f64(vld1_f64(a + 2), vld1_f64(b + 2)));
            const float64x2_t d = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            const double d0 = vgetq_lane_f64(d, 0), d1 = vgetq_lane_f64(d, 1);
            if (d0 < d2) { d2 = d0; best = int(l[k]); }
            if (d1 < d2) { d2 = d1; best = int(l[k + 1]); }
        }
        if (k <= n) {
            const double d = Dist2(q, P[l[k]]);
            if (d < d2) { d2 = d; best = int(l[k]); }
        }
        if (!(d2 < radius * radius)) return 0;
        index = best;
        distance2 = d2;
        return 1;
#else
        return SearchExact1(tree, q, radius, index, distance2);
#endif
    }

    /// The exact form on a table built with coordinates: a list is (count, x[np], y[np], z[np], index[np]) in one array of
    /// doubles, np = the count made even (the padding is a point far away). Two entries per step, each step one
    /// contiguous load per coordinate. The same point and distance as SearchExact1 on a table without coordinates.
    inline int SearchExactCoords(const KDTreeFlann &tree, const Eigen::Vector3d &q, double radius, int &index, double &distance2) const {
        const uint32_t e = Entry(q);
        if (e == kEmpty) return 0;
        if (e == kTree) {
            double d = 0.0;
            if (tree.SearchHybrid1(q, 1e150, index, d) < 1) return 0;
            distance2 = Dist2(q, points_[index]);
            return distance2 < radius * radius ? 1 : 0;
        }
        const double *c = &cpool_[e];
        const int np = int(c[0]);
        const double *X = c + 1, *Y = X + np, *Z = Y + np, *I = Z + np;
        int best = 0;
        double d2 = 1e300;
#if defined(__aarch64__)
        const float64x2_t qx = vdupq_n_f64(q.x()), qy = vdupq_n_f64(q.y()), qz = vdupq_n_f64(q.z());
        for (int k = 0; k < np; k += 2) {
            const float64x2_t dx = vsubq_f64(qx, vld1q_f64(X + k)), dy = vsubq_f64(qy, vld1q_f64(Y + k)), dz = vsubq_f64(qz, vld1q_f64(Z + k));
            const float64x2_t d = vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz);
            const double d0 = vgetq_lane_f64(d, 0), d1 = vgetq_lane_f64(d, 1);
            if (d0 < d2) { d2 = d0; best = k; }
            if (d1 < d2) { d2 = d1; best = k + 1; }
        }
#else
        for (int k = 0; k < np; k++) {
            const double d = Dist2(q, Eigen::Vector3d(X[k], Y[k], Z[k]));
            if (d < d2) { d2 = d; best = k; }
        }
#endif
        if (!(d2 < radius * radius)) return 0;
        index = int(I[best]);
        distance2 = d2;
        return 1;
    }

    /// Brings the cell of q, or the list of its cell, into the cache ahead of the query (no effect on the result).
    inline void PrefetchCell(const Eigen::Vector3d &q) const {
        const Eigen::Vector3d u = (q - lo_) * inv_cell_;
        if (!(u.x() >= 0.0 && u.y() >= 0.0 && u.z() >= 0.0)) return;
        const int ix = int(u.x()), iy = int(u.y()), iz = int(u.z());
        if (ix >= nx_ || iy >= ny_ || iz >= nz_) return;
        __builtin_prefetch(&ent_[(std::size_t(ix) * std::size_t(ny_) + std::size_t(iy)) * std::size_t(nz_) + std::size_t(iz)]);
    }
    inline void PrefetchList(const Eigen::Vector3d &q) const {
        const uint32_t e = Entry(q);
        if (e >= kTree) return;
        if (cpool_.empty()) {
            __builtin_prefetch(&pool_[e]);
        } else {
            __builtin_prefetch(&cpool_[e]);
            __builtin_prefetch(&cpool_[e] + 8);
        }
    }
    const Eigen::Vector3d &point(int i) const { return points_[i]; }

    /// As KDTreeFlann::SearchHybrid1: 1 and (index, squared distance) if a point lies within radius, else 0.
    inline int Search1(const Eigen::Vector3d &q, double radius, int &index, double &distance2) const {
        const Eigen::Vector3d u = (q - lo_) * inv_cell_;
        if (!(u.x() >= 0.0 && u.y() >= 0.0 && u.z() >= 0.0)) return 0;
        const int ix = int(u.x()), iy = int(u.y()), iz = int(u.z());
        if (ix >= nx_ || iy >= ny_ || iz >= nz_) return 0;
        const int32_t seed = cells_[(std::size_t(ix) * std::size_t(ny_) + std::size_t(iy)) * std::size_t(nz_) + std::size_t(iz)];
        if (seed < 0) return 0;
        const Eigen::Vector3d *P = points_;
        int best = seed;
        double d2 = (P[seed] - q).squaredNorm();
        const int32_t *nb = &near_[std::size_t(seed) * kNeighbours];
        for (int k = 0; k < kNeighbours; k++) {
            const double d = (P[nb[k]] - q).squaredNorm();
            if (d < d2) { d2 = d; best = nb[k]; }
        }
        if (!(d2 < radius * radius)) return 0;
        index = best;
        distance2 = d2;
        return 1;
    }

private:
    static constexpr uint32_t kEmpty = 0xffffffffu, kTree = 0xfffffffeu;
    inline uint32_t Entry(const Eigen::Vector3d &q, std::size_t *cell = nullptr) const {
        const Eigen::Vector3d u = (q - lo_) * inv_cell_;
        if (!(u.x() >= 0.0 && u.y() >= 0.0 && u.z() >= 0.0)) return kEmpty;
        const int ix = int(u.x()), iy = int(u.y()), iz = int(u.z());
        if (ix >= nx_ || iy >= ny_ || iz >= nz_) return kEmpty;
        const std::size_t k = (std::size_t(ix) * std::size_t(ny_) + std::size_t(iy)) * std::size_t(nz_) + std::size_t(iz);
        if (cell) *cell = k;
        return ent_[k];
    }

    const Eigen::Vector3d *points_ = nullptr;   // the target's points (the target must outlive the table)
    Eigen::Vector3d lo_ = Eigen::Vector3d::Zero();
    double inv_cell_ = 0.0, max_distance_ = 0.0, half_diag_ = 0.0, dc_unit_ = 0.0;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    // short form: per cell the point closest to the centre (-1: none in reach); per target point its neighbours
    std::vector<int32_t> cells_;
    std::vector<int32_t> near_;
    // exact form: per cell kEmpty, kTree or the position of its list in pool_; a list is one word
    // (first part length | list length << 8 | full set complete << 16) and the point indices. dcq_: the distance of
    // the cell centre to the cloud in units of dc_unit_, rounded down.
    std::vector<uint32_t> ent_, pool_;
    std::vector<double> cpool_;                 // lists with coordinates (ent_ then holds positions in it)
    std::vector<uint16_t> dcq_;
    std::size_t n_fallback_ = 0, n_listed_ = 0, n_lists_ = 0, sum_first_ = 0, sum_full_ = 0;
};

}  // namespace geometry
}  // namespace open3d
