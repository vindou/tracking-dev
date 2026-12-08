// Reader of .sdf files (core/sdf_grid.hpp) against the Python reference: tests/data/box.sdf and box_samples.txt are
// written by model_tools/make_sdf_fixture.py with make_sdf.py's write and sample.
// Pass: the header of the fixture, every sample within 1e-12 m of Python's value, damaged files refused.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/core/sdf_grid.hpp"
#include "test_framework.hpp"

using namespace trk;

namespace {
const std::string kData = std::string(TRK_SOURCE_DIR) + "/tests/data/";

std::vector<unsigned char> file_bytes(const std::string& path) {
    std::vector<unsigned char> b;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return b;
    unsigned char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) b.insert(b.end(), buf, buf + n);
    std::fclose(f);
    return b;
}

// Writes the bytes next to the test program's working directory and returns whether load_sdf takes them.
bool loads(const std::vector<unsigned char>& b, std::string& err) {
    const std::string path = "trk_test_sdf_grid.tmp.sdf";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot write " + path; return true; }   // counted as a failure by the callers
    std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    SdfGrid g;
    err.clear();
    const bool ok = load_sdf(path, g, err);
    std::remove(path.c_str());
    if (!ok && (g.nx != 0 || !g.values.empty())) { err = "a refused file left values in the grid"; return true; }
    return ok;
}
}  // namespace

TEST(sdf_grid_header_of_the_fixture) {
    SdfGrid g;
    std::string err;
    const bool ok = load_sdf(kData + "box.sdf", g, err);
    if (!ok) std::printf("  %s\n", err.c_str());
    CHECK(ok);
    if (!ok) return;
    // The box of make_sdf_fixture.py: half sizes 50, 30, 20 mm, margin 20 mm, node spacing 10 mm.
    CHECK_EQ(g.nx, 15);
    CHECK_EQ(g.ny, 11);
    CHECK_EQ(g.nz, 9);
    CHECK_EQ(g.voxel, 0.01);
    CHECK_EQ(g.margin, 0.02);
    CHECK_LE((g.origin - Eigen::Vector3d(-0.07, -0.05, -0.04)).cwiseAbs().maxCoeff(), 1e-12);
    CHECK_EQ(g.values.size(), std::size_t(15 * 11 * 9));
    // Order of the values: the node at the center of the box is 20 mm inside, the corner node is 20 mm from the
    // box's corner along every axis, and the nodes on the x, y and z faces of the box are on the surface.
    CHECK_LE(std::fabs(g.at(7, 5, 4) + 0.02), 1e-6);
    CHECK_LE(std::fabs(g.at(0, 0, 0) - 0.02 * std::sqrt(3.0)), 1e-6);
    CHECK_LE(std::fabs(g.at(12, 5, 4)), 1e-6);
    CHECK_LE(std::fabs(g.at(7, 8, 4)), 1e-6);
    CHECK_LE(std::fabs(g.at(7, 5, 6)), 1e-6);
    CHECK_LE(std::fabs(g.at(14, 5, 4) - 0.02), 1e-6);
    CHECK_LE(std::fabs(g.at(7, 10, 4) - 0.02), 1e-6);
    CHECK_LE(std::fabs(g.at(7, 5, 8) - 0.02), 1e-6);
    CHECK_LE(std::fabs(g.sample(g.origin + g.voxel * Eigen::Vector3d(3, 2, 1)) - double(g.at(3, 2, 1))), 1e-12);
    std::printf("  %d x %d x %d nodes, origin %.3f %.3f %.3f, voxel %.3f, margin %.3f\n", g.nx, g.ny, g.nz, g.origin.x(),
                g.origin.y(), g.origin.z(), g.voxel, g.margin);
}

TEST(sdf_grid_sample_matches_python) {
    SdfGrid g;
    std::string err;
    CHECK(load_sdf(kData + "box.sdf", g, err));
    FILE* f = std::fopen((kData + "box_samples.txt").c_str(), "r");
    CHECK(f != nullptr);
    if (!f || g.values.empty()) { if (f) std::fclose(f); return; }
    const char* kinds[4] = {"inside", "outside", "border", "beyond"};
    int count[4] = {0, 0, 0, 0}, bad_lines = 0, wrong_side = 0;
    double max_d[4] = {0, 0, 0, 0};
    char line[512];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        char kind[16];
        double x, y, z, ref;
        int k = 0;
        if (std::sscanf(line, "%15s %lf %lf %lf %lf", kind, &x, &y, &z, &ref) != 5) { bad_lines++; continue; }
        while (k < 4 && std::strcmp(kind, kinds[k]) != 0) k++;
        if (k == 4) { bad_lines++; continue; }
        const Eigen::Vector3d p(x, y, z);
        const double got = g.sample(p);
        count[k]++;
        max_d[k] = std::max(max_d[k], std::fabs(got - ref));
        if (!(std::fabs(got - ref) <= 1e-12)) std::printf("  %s %.17g %.17g %.17g: %.17g, Python %.17g\n", kind, x, y, z, got, ref);
        // The fixture's kinds are what they say (border points are on either side of the grid's faces).
        if ((k < 2 && !g.contains(p)) || (k == 3 && g.contains(p)) || (k == 0 && got >= 0)) wrong_side++;
    }
    std::fclose(f);
    CHECK_EQ(bad_lines, 0);
    CHECK_EQ(wrong_side, 0);
    for (int k = 0; k < 4; k++) {
        std::printf("  %-7s %3d points: max |C++ - Python| %.3e m\n", kinds[k], count[k], max_d[k]);
        CHECK_GE(count[k], 30);
        // The same sums and products in the same order on the same float32 values: the difference is rounding only
        // (zero unless the compiler fuses a multiplication and an addition), far below the 1e-6 m of float32 values.
        CHECK_LE(max_d[k], 1e-12);
    }
}

TEST(sdf_grid_refuses_damaged_files) {
    const std::vector<unsigned char> good = file_bytes(kData + "box.sdf");
    CHECK_EQ(good.size(), std::size_t(64 + 4 * 15 * 11 * 9));
    if (good.size() < 64) return;
    std::string err;
    CHECK(loads(good, err));                                 // the copy itself is read
    struct Case { const char* name; std::vector<unsigned char> bytes; };
    std::vector<Case> cases;
    auto with_u32 = [&](std::size_t offset, uint32_t v) { auto b = good; std::memcpy(b.data() + offset, &v, 4); return b; };
    auto with_f64 = [&](std::size_t offset, double v) { auto b = good; std::memcpy(b.data() + offset, &v, 8); return b; };
    auto magic = good;
    magic[5] = 'G';
    auto model = good;
    std::memcpy(model.data(), "TRKMODEL", 8);
    cases.push_back({"wrong magic", magic});
    cases.push_back({"magic of a model file", model});
    cases.push_back({"version 2", with_u32(8, 2)});
    cases.push_back({"empty file", {}});
    cases.push_back({"header cut", std::vector<unsigned char>(good.begin(), good.begin() + 40)});
    cases.push_back({"header only", std::vector<unsigned char>(good.begin(), good.begin() + 64)});
    cases.push_back({"one value missing", std::vector<unsigned char>(good.begin(), good.end() - 4)});
    cases.push_back({"one byte missing", std::vector<unsigned char>(good.begin(), good.end() - 1)});
    auto longer = good;
    longer.insert(longer.end(), 4, 0);
    cases.push_back({"one value too many", longer});
    cases.push_back({"nx one more", with_u32(12, 16)});
    cases.push_back({"nz = 0", with_u32(20, 0)});
    cases.push_back({"ny = 1", with_u32(16, 1)});
    cases.push_back({"nx = 2^32 - 1", with_u32(12, 0xffffffffu)});
    cases.push_back({"voxel = 0", with_f64(48, 0.0)});
    cases.push_back({"voxel < 0", with_f64(48, -0.01)});
    cases.push_back({"voxel not a number", with_f64(48, std::nan(""))});
    int accepted = 0;
    for (const Case& c : cases) {
        const bool ok = loads(c.bytes, err);
        if (ok) accepted++;
        std::printf("  %-20s %s\n", c.name, ok ? "ACCEPTED  <-- should be refused" : err.c_str());
        if (!ok) CHECK(!err.empty());
    }
    CHECK_EQ(accepted, 0);
    SdfGrid g;
    CHECK(!load_sdf(kData + "no_such_file.sdf", g, err));
}
