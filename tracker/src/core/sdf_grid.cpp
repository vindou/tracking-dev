#include "sdf_grid.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace trk {

namespace {
// Cell index along one axis: floor(u) clamped to [0, n - 2] (in double, so that no u is out of range for the int).
int cell(double u, int n) {
    const double hi = double(n - 2);
    return u >= hi ? n - 2 : (u > 0 ? int(std::floor(u)) : 0);
}
}  // namespace

double SdfGrid::sample(const Eigen::Vector3d& p) const {
    const double ux = (p.x() - origin.x()) / voxel, uy = (p.y() - origin.y()) / voxel, uz = (p.z() - origin.z()) / voxel;
    const int ix = cell(ux, nx), iy = cell(uy, ny), iz = cell(uz, nz);
    const double tx = ux - ix, ty = uy - iy, tz = uz - iz;
    double out = 0;                                          // the order of the sums and products of make_sdf.sample
    for (int dx = 0; dx < 2; dx++)
        for (int dy = 0; dy < 2; dy++)
            for (int dz = 0; dz < 2; dz++) {
                const double w = (dx ? tx : 1 - tx) * (dy ? ty : 1 - ty) * (dz ? tz : 1 - tz);
                out += w * double(at(ix + dx, iy + dy, iz + dz));
            }
    return out;
}

bool SdfGrid::contains(const Eigen::Vector3d& p) const {
    const int n[3] = {nx, ny, nz};
    for (int k = 0; k < 3; k++) {
        const double u = (p[k] - origin[k]) / voxel;
        if (!(u >= 0 && u <= double(n[k] - 1))) return false;
    }
    return true;
}

bool load_sdf(const std::string& path, SdfGrid& g, std::string& err) {
    g = SdfGrid();
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot read " + path; return false; }
    // The file is little-endian, as are the machines the tracker is built for: the fields are copied as they are.
    unsigned char h[64];
    uint32_t ver = 0, n[3] = {0, 0, 0};
    double v[5] = {0, 0, 0, 0, 0};
    long size = 0;
    const bool header = std::fread(h, 1, 64, f) == 64 && std::fseek(f, 0, SEEK_END) == 0 && (size = std::ftell(f)) >= 64 &&
                        std::fseek(f, 64, SEEK_SET) == 0;
    auto fail = [&](const std::string& what) { std::fclose(f); g = SdfGrid(); err = path + ": " + what; return false; };
    if (!header) return fail("shorter than the 64 byte header of an .sdf file");
    if (std::memcmp(h, "TRKSDF\0\0", 8) != 0) return fail("not an .sdf file (magic)");
    std::memcpy(&ver, h + 8, 4);
    std::memcpy(n, h + 12, 12);
    std::memcpy(v, h + 24, 40);
    if (ver != 1) return fail("version " + std::to_string(ver) + " of the .sdf format, this reader reads version 1");
    // Node counts: at least one cell along every axis, and a product that is the number of values in the file (the
    // division first, so that no count can overflow).
    const uint64_t have = uint64_t(size - 64) / 4;
    const bool counts = n[0] >= 2 && n[1] >= 2 && n[2] >= 2 && n[0] <= have && n[1] <= have / n[0] &&
                        n[2] <= have / n[0] / n[1];
    if (!counts || uint64_t(n[0]) * n[1] * n[2] != have || (size - 64) % 4 != 0)
        return fail("node counts " + std::to_string(n[0]) + " x " + std::to_string(n[1]) + " x " + std::to_string(n[2]) +
                    " do not fit the " + std::to_string(size - 64) + " bytes of values");
    if (!(v[3] > 0) || !std::isfinite(v[3]) || !std::isfinite(v[0]) || !std::isfinite(v[1]) || !std::isfinite(v[2]))
        return fail("origin or node spacing is not a usable number");
    g.values.resize(std::size_t(have));
    if (std::fread(g.values.data(), 4, g.values.size(), f) != g.values.size()) return fail("cannot read the values");
    std::fclose(f);
    g.nx = int(n[0]);
    g.ny = int(n[1]);
    g.nz = int(n[2]);
    g.origin = Eigen::Vector3d(v[0], v[1], v[2]);
    g.voxel = v[3];
    g.margin = v[4];
    return true;
}

}  // namespace trk
