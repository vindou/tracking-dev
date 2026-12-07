// The options of the ICP kernel and of the cycle (DESIGN.md section 15). Those that must not change the result are
// compared bit for bit with the same run without them; the others against the true pose.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#include "../src/icp/RegistrationPrealloc.h"
#include "icp_ref_data.hpp"
#include "synth_harness.hpp"
#include "test_framework.hpp"

using namespace open3d;
using namespace open3d::pipelines::registration;
using namespace trkt;

namespace {
const IcpRefData& ref3() {
    static IcpRefData d;
    static bool loaded = load_icp_ref(std::string(TRK_SOURCE_DIR) + "/tests/data/icp_ref.bin", d);
    (void)loaded;
    return d;
}

struct Fixture {
    geometry::PointCloud target;
    std::unique_ptr<geometry::KDTreeFlann> tree;
    geometry::ClosestTable table, table_cert;
    std::size_t maxn = 0;
    Fixture() {
        const IcpRefData& d = ref3();
        target.points_ = d.tp;
        target.normals_ = d.tn;
        tree.reset(new geometry::KDTreeFlann(target));
        const double cell = geometry::ClosestTable::AutoCell(target, *tree, 0.05);
        table.Build(target, *tree, cell, 0.05, true, false);
        table_cert.Build(target, *tree, cell, 0.05, true, true);
        for (const auto& k : d.cases) maxn = std::max(maxn, k.src.size());
    }
    ICPWorkspace workspace(int search, const ICPOptions& opt) const {
        ICPWorkspace w;
        w.Reserve(maxn);
        w.search = search;
        w.table = opt.cache ? &table_cert : &table;
        w.opt = opt;
        return w;
    }
};
const Fixture& fx() { static Fixture f; return f; }

// Starts of the reference cases moved away from the truth, as a search or a hint would give them.
Eigen::Matrix4d start(const IcpRefCase& k, int j) {
    const double a[4] = {0.0, 0.1, 0.25, 0.4}, t[4] = {0.0, 0.004, 0.012, 0.025};
    Eigen::Matrix4d P = Eigen::Matrix4d::Identity();
    P.block<3, 3>(0, 0) = Eigen::AngleAxisd(a[j % 4], Eigen::Vector3d(1, 2 - j, 3).normalized()).toRotationMatrix();
    P.block<3, 1>(0, 3) = Eigen::Vector3d(1, -0.7, 0.6).normalized() * t[j % 4];
    return j % 4 == 0 ? k.init : Eigen::Matrix4d(P * k.truth);
}

bool same(const RegistrationResultPrealloc& a, const RegistrationResultPrealloc& b) {
    return a.transformation == b.transformation && a.num_iteration == b.num_iteration && a.fitness == b.fitness &&
           a.inlier_rmse == b.inlier_rmse && a.num_corres == b.num_corres && a.JTJ == b.JTJ && a.JTr == b.JTr &&
           a.weight_sum == b.weight_sum && a.centroid == b.centroid;
}

void pose_error(const Eigen::Matrix4d& T, const Eigen::Matrix4d& truth, double& mm, double& deg) {
    const Eigen::Matrix4d E = T * truth.inverse();
    mm = 1000.0 * E.block<3, 1>(0, 3).norm();
    deg = std::acos(std::min(1.0, std::max(-1.0, (E.block<3, 3>(0, 0).trace() - 1) / 2))) * 180.0 / M_PI;
}
}  // namespace

// Reuse between stages and the correspondence cache, alone and together, with each exact search: the result and the
// inlier flags are those of the same search without them, bit for bit.
TEST(icp_reuse_and_cache_do_not_change_the_result) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    const double dist[3] = {0.05, 0.02, 0.01};
    const TukeyLoss kernel(0.005);
    const ICPConvergenceCriteria crit(1e-5, 1e-5, 30);
    const int searches[3] = {ICPWorkspace::kKDTree, ICPWorkspace::kBounded, ICPWorkspace::kTableExact};
    const char* names[3] = {"kdtree", "bounded", "table_exact"};
    int total_diff = 0;
    for (int s = 0; s < 3; s++) {
        ICPOptions none, reuse, cache, both, far;
        reuse.reuse_stages = true;
        cache.cache = true;
        both.reuse_stages = both.cache = true;
        far = both;
        far.cert_step = 0.0008;                 // the tree searches: certificates only after small updates
        ICPWorkspace w0 = f.workspace(searches[s], none);
        ICPWorkspace w[4] = {f.workspace(searches[s], reuse), f.workspace(searches[s], cache), f.workspace(searches[s], both),
                             f.workspace(searches[s], far)};
        int diff[4] = {0, 0, 0, 0}, runs = 0;
        for (const IcpRefCase& k : d.cases)
            for (int j = 0; j < 4; j++, runs++) {
                const Eigen::Matrix4d init = start(k, j);
                const RegistrationResultPrealloc a = RegistrationICPPrealloc(k.src.data(), k.src.size(), f.target, *f.tree, dist, 3, init, kernel, crit, w0);
                for (int o = 0; o < 4; o++) {
                    const RegistrationResultPrealloc b = RegistrationICPPrealloc(k.src.data(), k.src.size(), f.target, *f.tree, dist, 3, init, kernel, crit, w[o]);
                    if (!same(a, b) || w0.inlier != w[o].inlier) diff[o]++;
                }
            }
        const ICPStats& sc = w[1].stats[0];
        const ICPStats& sr = w[0].stats[0];
        std::printf("  %-11s %d runs: differ with reuse %d, cache %d, both %d, both and certificates after small updates only %d; "
                    "cache: %.1f %% of the queries without a search; reuse: %.1f %% of the passes\n", names[s], runs, diff[0], diff[1],
                    diff[2], diff[3], 100.0 * double(sc.cache_hits) / double(sc.queries), 100.0 * double(sr.reused_passes) / double(sr.passes));
        for (int o = 0; o < 4; o++) total_diff += diff[o];
    }
    CHECK_EQ(total_diff, 0);
}

// The certificate of the exact table: the query with it returns what the query without it returns, and within the
// distance it states, the closest point stays the closest (checked with the tree at moved positions).
TEST(exact_table_certificate_holds) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    std::mt19937_64 rng(21);
    std::uniform_real_distribution<double> u(-1, 1);
    std::uniform_int_distribution<int> pick(0, int(d.tp.size()) - 1);
    int differ = 0, violated = 0, with_cert = 0, none_violated = 0;
    double sum_safe = 0;
    const int N = 200000;
    for (int k = 0; k < N; k++) {
        const double r = k % 2 ? 0.05 : 0.01;
        const Eigen::Vector3d q = d.tp[std::size_t(pick(rng))] + Eigen::Vector3d(u(rng), u(rng), u(rng)) * (k % 3 == 0 ? 0.07 : 0.008);
        int ia = -1, ib = -1;
        double da = 0, db = 0;
        geometry::ClosestTable::Cert c;
        const int na = f.table.SearchExact1(*f.tree, q, r, ia, da), nb = f.table_cert.SearchExactCert(*f.tree, q, r, ib, db, c);
        if (na != nb || (na == 1 && (ia != ib || da != db))) differ++;
        const Eigen::Vector3d dir = Eigen::Vector3d(u(rng), u(rng), u(rng)).normalized();
        int it = -1;
        double dt = 0;
        if (c.nn >= 0 && c.safe > 0) {
            with_cert++;
            sum_safe += c.safe;
            f.tree->SearchHybrid1(q + dir * (0.999 * c.safe), 1e9, it, dt);
            if (it != c.nn) violated++;
        } else if (c.nn < 0 && c.none > 0) {
            if (f.tree->SearchHybrid1(q + dir * (0.5 * c.none), 0.499 * c.none, it, dt) > 0) none_violated++;
        }
    }
    std::printf("  %d queries: %d differ from the query without certificate; %d with a certificate (mean %.2f mm), violated %d; "
                "\"no point in range\" violated %d; table %.1f MB with the full sets, %.1f MB without (%.2f mm cells, lists of %.1f / %.1f "
                "points, %.2f %% of the cells answered by the tree)\n", N, differ, with_cert, 1e3 * sum_safe / std::max(1, with_cert), violated,
                none_violated, double(f.table_cert.bytes()) / 1e6, double(f.table.bytes()) / 1e6, f.table.cell() * 1e3, f.table.mean_first(),
                f.table_cert.mean_full(), 100.0 * f.table.fallback_share());
    CHECK_EQ(differ, 0);
    CHECK_EQ(violated, 0);
    CHECK_EQ(none_violated, 0);
    CHECK_GE(with_cert, N / 4);
}

// The low-level arithmetic: the same iterations and the same pose up to rounding.
TEST(icp_low_level_equals_plain_up_to_rounding) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    const double dist[3] = {0.05, 0.02, 0.01};
    const TukeyLoss tukey(0.005);
    const L2Loss l2;
    const ICPConvergenceCriteria crit(1e-5, 1e-5, 30);
    ICPOptions low;
    low.lowlevel = true;
    ICPWorkspace w0 = f.workspace(ICPWorkspace::kKDTree, ICPOptions()), w1 = f.workspace(ICPWorkspace::kKDTree, low);
    int runs = 0, identical = 0, iterations_differ = 0;
    double worst = 0;
    for (const IcpRefCase& k : d.cases)
        for (int j = 0; j < 4; j++, runs++) {
            const RobustKernel& kernel = j == 3 ? static_cast<const RobustKernel&>(l2) : tukey;
            const Eigen::Matrix4d init = start(k, j);
            const RegistrationResultPrealloc a = RegistrationICPPrealloc(k.src.data(), k.src.size(), f.target, *f.tree, dist, 3, init, kernel, crit, w0);
            const RegistrationResultPrealloc b = RegistrationICPPrealloc(k.src.data(), k.src.size(), f.target, *f.tree, dist, 3, init, kernel, crit, w1);
            identical += same(a, b);
            iterations_differ += a.num_iteration != b.num_iteration;
            worst = std::max(worst, (a.transformation - b.transformation).cwiseAbs().maxCoeff());
        }
    std::printf("  %d runs: %d bit for bit the same, %d with another number of iterations, largest difference of a pose entry %.1e\n",
                runs, identical, iterations_differ, worst);
    CHECK_LE(worst, 1e-9);
    CHECK_EQ(iterations_differ, 0);
}

// Start at a later distance stage, and Anderson acceleration: other iterates, the same pose within the accuracy of the
// ICP itself. Starts up to 23 degrees / 12 mm from the truth (the last start of start() is beyond what a later stage
// can be entered with, so the rule must fall back to the full sequence there).
TEST(icp_adaptive_start_and_anderson_reach_the_same_pose) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    const double dist[3] = {0.05, 0.02, 0.01};
    const TukeyLoss kernel(0.005);
    const ICPConvergenceCriteria crit(1e-5, 1e-5, 30);
    ICPOptions adaptive, anderson;
    adaptive.adaptive_start = true;
    adaptive.start_min_fitness = 0.6;
    anderson.anderson = true;
    ICPWorkspace w[3] = {f.workspace(ICPWorkspace::kKDTree, ICPOptions()), f.workspace(ICPWorkspace::kKDTree, adaptive),
                         f.workspace(ICPWorkspace::kKDTree, anderson)};
    int runs = 0, good[3] = {0, 0, 0};
    double worst[3] = {0, 0, 0};
    for (const IcpRefCase& k : d.cases)
        for (int j = 0; j < 4; j++, runs++) {
            const Eigen::Matrix4d init = start(k, j);
            RegistrationResultPrealloc r[3];
            bool ok[3];
            for (int o = 0; o < 3; o++) {
                r[o] = RegistrationICPPrealloc(k.src.data(), k.src.size(), f.target, *f.tree, dist, 3, init, kernel, crit, w[o]);
                double mm, deg;
                pose_error(r[o].transformation, k.truth, mm, deg);
                ok[o] = mm < 2.0 && deg < 1.0;
                good[o] += ok[o];
            }
            for (int o = 1; o < 3; o++) {        // where both are at the truth: how far apart
                double mm, deg;
                pose_error(r[o].transformation, r[0].transformation, mm, deg);
                if (ok[0] && ok[o]) worst[o] = std::max(worst[o], mm);
            }
        }
    const ICPStats &s0 = w[0].stats[0], &s1 = w[1].stats[0], &s2 = w[2].stats[0];
    std::printf("  %d runs, within 2 mm / 1 deg of the truth: plain %d, adaptive start %d, Anderson %d; largest distance to the plain "
                "result where both are %.2f / %.2f mm; passes per run %.1f / %.1f / %.1f; stages skipped %llu; Anderson steps kept %llu, undone %llu, "
                "not tried %llu\n", runs, good[0], good[1], good[2], worst[1], worst[2], double(s0.passes) / runs, double(s1.passes) / runs,
                double(s2.passes) / runs, (unsigned long long)s1.skipped_stages, (unsigned long long)s2.aa_accepted,
                (unsigned long long)s2.aa_rejected, (unsigned long long)s2.aa_screened);
    CHECK_GE(good[1], good[0] - runs / 50);
    CHECK_GE(good[2], good[0] - runs / 50);
    CHECK_GE(s1.skipped_stages, uint64_t(runs / 4));
}

// The scene index and the early end of hint trials do not change a cycle: acquisition from the search state, the
// search not time-sliced (so that the work per cycle does not depend on the machine), with and without them.
TEST(scene_index_and_hint_early_stop_do_not_change_the_cycle) {
    std::mt19937_64 rng(77);
    Camera cams[2];
    default_cameras(cams);
    int differ_index = 0, differ_stop = 0, cycles_total = 0, accepted = 0;
    const int N = 8;
    for (int k = 0; k < N; k++) {
        SynthScenario s;
        s.T0 = random_pose_in_view(cams, object_mesh(), rng);
        s.render.noise_sigma_m = 0.001;
        s.seed = uint64_t(900 + k);
        Mat4 hint[8];
        std::uniform_real_distribution<double> u(-1, 1);
        for (int j = 0; j < 8; j++) {
            const Eigen::AngleAxisd aa((j < 2 ? 80 : 8) * M_PI / 180 * u(rng), Vec3(u(rng), u(rng), u(rng) + 1.5).normalized());
            hint[j] = s.T0 * make_pose(aa.toRotationMatrix(), Vec3(u(rng), u(rng), u(rng)) * (j < 2 ? 0.1 : 0.01));
        }
        // variants: 0 plain, 1 scene index; 2 hints in order on 4 threads, 3 the same with the early end
        PoseRecord rec[4][6];
        int ncyc[4] = {0, 0, 0, 0};
        for (int v = 0; v < 4; v++) {
            TrackerConfig cfg = test_config();
            cfg.search_time_ms = 1e6;
            cfg.scene_index = v == 1;
            if (v >= 2) {
                cfg.hint_threads = 4;
                cfg.hint_accept = "first";
                cfg.hint_early_stop = v == 3;
            }
            Harness h(s, cfg);
            if (v >= 2 || k % 2) h.core().set_hints(hint, 8);
            for (int c = 0; c < 6; c++) {
                rec[v][c] = h.step(c);
                std::memset(rec[v][c].stage_us, 0, sizeof rec[v][c].stage_us);
                ncyc[v]++;
                if (rec[v][c].valid) break;
            }
        }
        cycles_total += ncyc[0];
        accepted += rec[0][ncyc[0] - 1].valid;
        if (ncyc[0] != ncyc[1] || std::memcmp(rec[0], rec[1], sizeof(PoseRecord) * std::size_t(ncyc[0])) != 0) differ_index++;
        if (ncyc[2] != ncyc[3] || std::memcmp(rec[2], rec[3], sizeof(PoseRecord) * std::size_t(ncyc[2])) != 0) differ_stop++;
    }
    std::printf("  %d scenes, %d cycles, %d acquired: pose records that differ with the scene index %d, with the early end of hint "
                "trials %d\n", N, cycles_total, accepted, differ_index, differ_stop);
    CHECK_EQ(differ_index, 0);
    CHECK_EQ(differ_stop, 0);
    CHECK_GE(accepted, N - 1);
}

// The NEON paths: the table query with two entries per step returns the same point and distance bit for bit; the ICP
// with them gives the same iterations and the same pose up to rounding, with the tree and with the table (odd and
// even numbers of points occur in the cases).
TEST(icp_simd_equals_plain_up_to_rounding) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    std::mt19937_64 rng(31);
    std::uniform_real_distribution<double> u(-1, 1);
    std::uniform_int_distribution<int> pick(0, int(d.tp.size()) - 1);
    int query_differ = 0;
    for (int k = 0; k < 200000; k++) {
        const double r = k % 2 ? 0.05 : 0.01;
        const Eigen::Vector3d q = d.tp[std::size_t(pick(rng))] + Eigen::Vector3d(u(rng), u(rng), u(rng)) * (k % 3 == 0 ? 0.07 : 0.008);
        int ia = -1, ib = -1;
        double da = 0, db = 0;
        const int na = f.table.SearchExact1(*f.tree, q, r, ia, da), nb = f.table.SearchExact1Simd(*f.tree, q, r, ib, db);
        if (na != nb || (na == 1 && (ia != ib || da != db))) query_differ++;
    }
    const double dist[3] = {0.05, 0.02, 0.01};
    const TukeyLoss tukey(0.005);
    const L2Loss l2;
    const ICPConvergenceCriteria crit(1e-5, 1e-5, 30);
    ICPOptions simd;
    simd.simd = true;
    int runs = 0, iterations_differ = 0, inliers_differ = 0;
    double worst = 0;
    for (int search : {int(ICPWorkspace::kKDTree), int(ICPWorkspace::kTableExact)}) {
        ICPWorkspace w0 = f.workspace(search, ICPOptions()), w1 = f.workspace(search, simd);
        for (const IcpRefCase& k : d.cases)
            for (int j = 0; j < 4; j++, runs++) {
                const RobustKernel& kernel = j == 3 ? static_cast<const RobustKernel&>(l2) : tukey;
                const Eigen::Matrix4d init = start(k, j);
                const std::size_t n = k.src.size() - std::size_t(j % 2);     // odd and even
                const RegistrationResultPrealloc a = RegistrationICPPrealloc(k.src.data(), n, f.target, *f.tree, dist, 3, init, kernel, crit, w0);
                const RegistrationResultPrealloc b = RegistrationICPPrealloc(k.src.data(), n, f.target, *f.tree, dist, 3, init, kernel, crit, w1);
                iterations_differ += a.num_iteration != b.num_iteration;
                inliers_differ += w0.inlier != w1.inlier;
                worst = std::max(worst, (a.transformation - b.transformation).cwiseAbs().maxCoeff());
            }
    }
    std::printf("  table query, two entries per step: %d of 200000 differ; %d ICP runs: %d with another number of iterations, %d with "
                "other inliers, largest difference of a pose entry %.1e\n", query_differ, runs, iterations_differ, inliers_differ, worst);
    CHECK_EQ(query_differ, 0);
    CHECK_EQ(iterations_differ, 0);
    CHECK_EQ(inliers_differ, 0);
    CHECK_LE(worst, 1e-9);
}

// The data layout experiments. The table whose lists hold coordinates gives the answer of the index lists bit for bit;
// the gathered accumulation and another order of the points change the sums' order only.
TEST(icp_layout_experiments_equal_plain_up_to_rounding) {
    const IcpRefData& d = ref3();
    const Fixture& f = fx();
    geometry::ClosestTable coords;
    coords.Build(f.target, *f.tree, f.table.cell(), 0.05, true, false, true);
    CHECK(coords.has_coordinates());
    std::mt19937_64 rng(37);
    std::uniform_real_distribution<double> u(-1, 1);
    std::uniform_int_distribution<int> pick(0, int(d.tp.size()) - 1);
    int query_differ = 0;
    for (int k = 0; k < 200000; k++) {
        const double r = k % 2 ? 0.05 : 0.01;
        const Eigen::Vector3d q = d.tp[std::size_t(pick(rng))] + Eigen::Vector3d(u(rng), u(rng), u(rng)) * (k % 3 == 0 ? 0.07 : 0.008);
        int ia = -1, ib = -1;
        double da = 0, db = 0;
        const int na = f.table.SearchExact1(*f.tree, q, r, ia, da), nb = coords.SearchExactCoords(*f.tree, q, r, ib, db);
        if (na != nb || (na == 1 && (ia != ib || da != db))) query_differ++;
    }
    const double dist[3] = {0.05, 0.02, 0.01};
    const TukeyLoss tukey(0.005);
    const L2Loss l2;
    const ICPConvergenceCriteria crit(1e-5, 1e-5, 30);
    ICPOptions simd, gather;
    simd.simd = true;
    gather.simd = gather.gather = true;
    ICPWorkspace w0 = f.workspace(ICPWorkspace::kTableExact, simd), wc = f.workspace(ICPWorkspace::kTableExact, simd),
                 wg = f.workspace(ICPWorkspace::kTableExact, gather);
    wc.table = &coords;
    int runs = 0, coords_differ = 0, iterations_differ = 0, inliers_differ = 0;
    double worst = 0;
    for (const IcpRefCase& k : d.cases)
        for (int j = 0; j < 4; j++, runs++) {
            const RobustKernel& kernel = j == 3 ? static_cast<const RobustKernel&>(l2) : tukey;
            const Eigen::Matrix4d init = start(k, j);
            const std::size_t n = k.src.size() - std::size_t(j % 2);
            const RegistrationResultPrealloc a = RegistrationICPPrealloc(k.src.data(), n, f.target, *f.tree, dist, 3, init, kernel, crit, w0);
            const RegistrationResultPrealloc b = RegistrationICPPrealloc(k.src.data(), n, f.target, *f.tree, dist, 3, init, kernel, crit, wc);
            const RegistrationResultPrealloc c = RegistrationICPPrealloc(k.src.data(), n, f.target, *f.tree, dist, 3, init, kernel, crit, wg);
            coords_differ += !same(a, b) || w0.inlier != wc.inlier;
            iterations_differ += a.num_iteration != c.num_iteration;
            inliers_differ += w0.inlier != wg.inlier;
            worst = std::max(worst, (a.transformation - c.transformation).cwiseAbs().maxCoeff());
        }
    std::printf("  lists with coordinates: %d of 200000 queries differ, %d of %d ICP runs differ; table %.1f MB against %.1f MB\n"
                "  gathered: %d runs with another number of iterations, %d with other inliers, largest difference of a pose entry %.1e\n",
                query_differ, coords_differ, runs, double(coords.bytes()) / 1e6, double(f.table.bytes()) / 1e6, iterations_differ,
                inliers_differ, worst);
    CHECK_EQ(query_differ, 0);
    CHECK_EQ(coords_differ, 0);
    CHECK_EQ(iterations_differ, 0);
    CHECK_EQ(inliers_differ, 0);
    CHECK_LE(worst, 1e-9);
}
