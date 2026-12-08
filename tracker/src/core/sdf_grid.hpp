// Signed distance field of the object on a regular grid: reader of the .sdf file of model_tools/make_sdf.py
// (the format is in that script's docstring). Not used by the tracker's algorithm; tests/test_sdf_grid.cpp compares
// it with the Python reference on tests/data/box.sdf.
#pragma once
#include <Eigen/Core>
#include <string>
#include <vector>

namespace trk {

struct SdfGrid {
    int nx = 0, ny = 0, nz = 0;                              // node counts
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();        // position of node (0, 0, 0) (object frame, m)
    double voxel = 0;                                        // node spacing (m)
    double margin = 0;                                       // margin around the object's bounding box (m)
    std::vector<float> values;                               // node (ix, iy, iz) at index (ix ny + iy) nz + iz (m, negative inside)

    float at(int ix, int iy, int iz) const { return values[(std::size_t(ix) * ny + iy) * nz + iz]; }
    // Trilinear interpolation at p (object frame, m): the same arithmetic as `sample` in make_sdf.py. Outside the grid
    // the outermost cell is continued linearly (the cell index is clamped, the weights are not), as there; the value
    // is then not a distance.
    double sample(const Eigen::Vector3d& p) const;
    // True if p is within the grid (its border included), where `sample` interpolates.
    bool contains(const Eigen::Vector3d& p) const;
};

// Refused (false, with err): unreadable file, wrong magic, version other than 1, fewer than 2 nodes along an axis,
// a node spacing that is not a positive number, or a file length other than 64 + 4 nx ny nz bytes.
bool load_sdf(const std::string& path, SdfGrid& g, std::string& err);

}  // namespace trk
