#include "ClosestTable.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>

namespace open3d {
namespace geometry {

double ClosestTable::AutoCell(const PointCloud &target, const KDTreeFlann &tree, double max_distance, std::size_t max_cells) {
    const std::vector<Eigen::Vector3d> &P = target.points_;
    if (P.size() < 2) return 0.002;
    std::vector<double> nn;
    const std::size_t step = std::max<std::size_t>(1, P.size() / 2000);
    for (std::size_t i = 0; i < P.size(); i += step) {
        int idx = 0;
        double d2 = 0.0, s2 = 0.0;
        if (tree.SearchNearest2(P[i], idx, d2, s2) == 2) nn.push_back(std::sqrt(s2));   // the first is the point itself
    }
    if (nn.empty()) return 0.002;
    std::nth_element(nn.begin(), nn.begin() + std::ptrdiff_t(nn.size() / 2), nn.end());
    double cell = std::max(nn[nn.size() / 2], 1e-5);
    Eigen::Vector3d lo = P[0], hi = P[0];
    for (const auto &p : P) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    for (;;) {
        const Eigen::Vector3d n = ((hi - lo).array() + 2.0 * (max_distance + cell)) / cell;
        if (std::ceil(n.x()) * std::ceil(n.y()) * std::ceil(n.z()) <= double(max_cells)) return cell;
        cell *= 1.1;
    }
}

void ClosestTable::Build(const PointCloud &target, const KDTreeFlann &tree, double cell, double max_distance, bool exact,
                         bool certificates, bool coordinates) {
    const std::vector<Eigen::Vector3d> &P = target.points_;
    points_ = P.data();
    cells_.clear();
    near_.clear();
    ent_.clear();
    pool_.clear();
    cpool_.clear();
    dcq_.clear();
    n_fallback_ = n_listed_ = n_lists_ = sum_first_ = sum_full_ = 0;
    if (P.empty() || !(cell > 0.0)) return;
    Eigen::Vector3d lo = P[0], hi = P[0];
    for (const auto &p : P) {
        lo = lo.cwiseMin(p);
        hi = hi.cwiseMax(p);
    }
    lo_ = lo - Eigen::Vector3d::Constant(max_distance + cell);
    inv_cell_ = 1.0 / cell;
    max_distance_ = max_distance;
    const Eigen::Vector3d ext = hi - lo + Eigen::Vector3d::Constant(2.0 * (max_distance + cell));
    nx_ = int(std::ceil(ext.x() / cell));
    ny_ = int(std::ceil(ext.y() / cell));
    nz_ = int(std::ceil(ext.z() / cell));
    const std::size_t ncell = std::size_t(nx_) * std::size_t(ny_) * std::size_t(nz_);
    const double half_diag = 0.5 * cell * std::sqrt(3.0);
    half_diag_ = half_diag;
    const double reach = max_distance + half_diag;   // a cell whose centre is farther than this from every point has no inlier
    dc_unit_ = reach / 65535.0;
    if (!exact) {
        cells_.assign(ncell, -1);
        std::size_t k = 0;
        for (int ix = 0; ix < nx_; ix++)
            for (int iy = 0; iy < ny_; iy++)
                for (int iz = 0; iz < nz_; iz++, k++) {
                    const Eigen::Vector3d c = lo_ + Eigen::Vector3d(ix + 0.5, iy + 0.5, iz + 0.5) * cell;
                    int index = 0;
                    double d2 = 0.0;
                    if (tree.SearchHybrid1(c, reach, index, d2) > 0) cells_[k] = index;
                }
        // neighbours of every target point (the point itself excluded); fewer points than kNeighbours + 1: repeats
        const int nn = std::min<int>(kNeighbours + 1, int(P.size()));
        std::vector<int> idx;
        std::vector<double> dist;
        near_.assign(P.size() * kNeighbours, 0);
        for (std::size_t i = 0; i < P.size(); i++) {
            tree.SearchHybrid(P[i], 1e9, nn, idx, dist);
            int m = 0;
            for (int j : idx)
                if (j != int(i) && m < kNeighbours) near_[i * kNeighbours + std::size_t(m++)] = j;
            for (; m < kNeighbours; m++) near_[i * kNeighbours + std::size_t(m)] = int(i);
        }
        return;
    }
    ent_.assign(ncell, kEmpty);
    if (certificates) dcq_.assign(ncell, 0);   // read only for the certificate
    std::vector<double> crec;
    std::vector<int> li;
    std::vector<double> ld;
    std::vector<uint8_t> keep;
    std::vector<uint32_t> rec;
    std::unordered_map<std::string, uint32_t> seen;   // list contents -> position in pool_
    const double hc = 0.5 * cell, tol = 1e-12;
    // can a be closer than b somewhere in the box around c? (the box against the half space of the points closer to a)
    auto can_beat = [&](const Eigen::Vector3d &a, const Eigen::Vector3d &b, const Eigen::Vector3d &c) {
        const Eigen::Vector3d d = a - b;
        return d.dot(c) + hc * (std::fabs(d.x()) + std::fabs(d.y()) + std::fabs(d.z())) >= 0.5 * (a.squaredNorm() - b.squaredNorm()) - tol;
    };
    std::size_t k = 0;
    for (int ix = 0; ix < nx_; ix++)
        for (int iy = 0; iy < ny_; iy++)
            for (int iz = 0; iz < nz_; iz++, k++) {
                const Eigen::Vector3d c = lo_ + Eigen::Vector3d(ix + 0.5, iy + 0.5, iz + 0.5) * cell;
                int index = 0;
                double d2 = 0.0;
                if (tree.SearchHybrid1(c, reach, index, d2) <= 0) continue;
                const double dc = std::sqrt(d2);
                if (certificates) dcq_[k] = uint16_t(std::min(65535.0, std::floor(dc / dc_unit_)));
                // the full set: every point within d + 2 h of the centre (a little more, for rounding)
                const double rad = dc + 2.0 * half_diag + 1e-9;
                const int n = tree.SearchHybrid(c, rad, kMaxGather + 1, li, ld);
                if (n > kMaxGather || n < 1) {
                    ent_[k] = kTree;
                    n_fallback_++;
                    continue;
                }
                // first part: points that are closer than the point closest to the centre somewhere in the cell
                keep.assign(std::size_t(n), 1);
                int n1 = 1;
                for (int j = 1; j < n; j++) {
                    keep[std::size_t(j)] = can_beat(P[std::size_t(li[j])], P[std::size_t(li[0])], c);
                    n1 += keep[std::size_t(j)];
                }
                if (n1 > kMaxList) {            // still long: every kept point against every other kept point
                    for (int j = 1; j < n; j++) {
                        if (!keep[std::size_t(j)]) continue;
                        for (int i = 1; i < n; i++)
                            if (i != j && keep[std::size_t(i)] && !can_beat(P[std::size_t(li[j])], P[std::size_t(li[i])], c)) {
                                keep[std::size_t(j)] = 0;
                                n1--;
                                break;
                            }
                    }
                }
                if (n1 > kMaxList) {
                    ent_[k] = kTree;
                    n_fallback_++;
                    continue;
                }
                const bool full = certificates && n <= kMaxFull;
                rec.clear();
                rec.push_back(0);
                for (int j = 0; j < n; j++)
                    if (keep[std::size_t(j)]) rec.push_back(uint32_t(li[j]));
                std::sort(rec.begin() + 1, rec.end());
                if (full) {
                    for (int j = 0; j < n; j++)
                        if (!keep[std::size_t(j)]) rec.push_back(uint32_t(li[j]));
                    std::sort(rec.begin() + 1 + n1, rec.end());
                }
                const int n2 = int(rec.size()) - 1;
                rec[0] = uint32_t(n1) | (uint32_t(n2) << 8) | (uint32_t(full) << 16);
                const std::string key(reinterpret_cast<const char *>(rec.data()), rec.size() * sizeof(uint32_t));
                auto it = seen.find(key);
                if (it == seen.end() && coordinates) {
                    // count, x.., y.., z.., index.. of the first part; an odd count is padded with a point far away
                    const int np = (n1 + 1) & ~1;
                    crec.assign(std::size_t(1 + 4 * np), 1e150);
                    crec[0] = double(np);
                    for (int j = 0; j < n1; j++) {
                        const Eigen::Vector3d &p = P[std::size_t(rec[std::size_t(1 + j)])];
                        crec[std::size_t(1 + j)] = p.x();
                        crec[std::size_t(1 + np + j)] = p.y();
                        crec[std::size_t(1 + 2 * np + j)] = p.z();
                        crec[std::size_t(1 + 3 * np + j)] = double(rec[std::size_t(1 + j)]);
                    }
                    if (np > n1) crec[std::size_t(1 + 3 * np + n1)] = double(rec[1]);
                    it = seen.emplace(key, uint32_t(cpool_.size())).first;
                    cpool_.insert(cpool_.end(), crec.begin(), crec.end());
                    n_lists_++;
                } else if (it == seen.end()) {
                    it = seen.emplace(key, uint32_t(pool_.size())).first;
                    pool_.insert(pool_.end(), rec.begin(), rec.end());
                    n_lists_++;
                }
                ent_[k] = it->second;
                n_listed_++;
                sum_first_ += std::size_t(n1);
                sum_full_ += std::size_t(n2);
            }
}

}  // namespace geometry
}  // namespace open3d
