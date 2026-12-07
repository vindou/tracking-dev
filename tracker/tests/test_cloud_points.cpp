// cloud.fold_backprojection (core/cloud_points.hpp): the same points up to rounding, and the same cycles.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../src/core/cloud_points.hpp"
#include "synth_harness.hpp"
#include "test_framework.hpp"

using namespace trkt;

// The three ways to compute the points take the same pixels and give the same coordinates within 1e-12 m: whole
// images with a background plane, steps 1 to 5, rectangles that do not start at the origin, and a point limit.
TEST(cloud_fold_same_points_up_to_rounding) {
    std::mt19937_64 rng(5);
    Camera cams[2];
    default_cameras(cams);
    const TrackerConfig cfg = test_config();
    const int W = cams[0].width, H = cams[0].height;
    const std::size_t npix = std::size_t(W) * std::size_t(H);
    std::vector<uint16_t> img[2] = {std::vector<uint16_t>(npix), std::vector<uint16_t>(npix)};
    std::vector<Vec3> out[3];
    for (auto& o : out) o.assign(npix, Vec3::Zero());
    long points = 0, count_differs = 0;
    double worst[3] = {0, 0, 0};
    for (int k = 0; k < 6; k++) {
        SynthScenario s;
        s.T0 = random_pose_in_view(cams, object_mesh(), rng);
        s.render.noise_sigma_m = 0.001;
        s.render.plane = true;
        s.render.plane_z = cfg.work_volume.min.z() + 0.02;
        s.seed = uint64_t(50 + k);
        SynthGenerator gen(object_mesh(), cams, s);
        cap::PairRecord rec;
        Mat4 truth;
        bool present = true;
        gen.make(0, img[0].data(), img[1].data(), rec, truth, present);
        for (int c = 0; c < 2; c++)
            for (int step = 1; step <= 5; step++) {
                const int u0 = 7 * k, v0 = 3 * k, u1 = W - 1 - 11 * k, v1 = H - 1 - 5 * k;
                const int limit = step == 3 ? 1000 : int(npix);
                int n[3];
                for (int m = 0; m < 3; m++)
                    n[m] = backproject_crop(cams[c], img[c].data(), u0, v0, u1, v1, step, cfg.min_depth, cfg.max_depth, limit,
                                            BackprojectMode(m), out[m].data());
                count_differs += n[0] != n[1] || n[0] != n[2];
                if (step == 3) CHECK_LE(n[0], 1000);
                points += n[0];
                for (int m = 1; m < 3; m++)
                    for (int i = 0; i < std::min(n[0], n[m]); i++)
                        worst[m] = std::max(worst[m], (out[m][std::size_t(i)] - out[0][std::size_t(i)]).cwiseAbs().maxCoeff());
            }
    }
    std::printf("  %ld points: largest difference of a coordinate to the plain arithmetic %.1e m (reciprocal), %.1e m (folded)\n",
                points, worst[1], worst[2]);
    CHECK_EQ(count_differs, 0L);
    CHECK_GE(points, 100000L);
    CHECK_LE(worst[1], 1e-12);
    CHECK_LE(worst[2], 1e-12);
}

// A moving object in track state with and without the option: the same states and verdicts, the same number of
// solver points, and poses within 1e-6 m / 1e-6 rad of each other in every cycle.
TEST(cloud_fold_does_not_change_the_cycle) {
    std::mt19937_64 rng(6);
    Camera cams[2];
    default_cameras(cams);
    int cycles = 0, valid = 0, verdict_differs = 0, points_differ = 0;
    double worst_m = 0, worst_rad = 0;
    for (int k = 0; k < 6; k++) {
        SynthScenario s;
        s.T0 = random_pose_in_view(cams, object_mesh(), rng);
        s.velocity = Vec3(0.1, 0.02, 0.0);
        s.angular_velocity = Vec3(0.3, -0.5, 0.8).normalized() * (40.0 * M_PI / 180);
        s.render.noise_sigma_m = 0.001;
        s.seed = uint64_t(600 + k);
        TrackerConfig cfg = test_config();
        Harness plain(s, cfg);
        cfg.cloud_fold = true;
        Harness fold(s, cfg);
        plain.core().force_track(s.T0);
        fold.core().force_track(s.T0);
        for (int i = 0; i < 45; i++, cycles++) {
            const PoseRecord a = plain.step(i), b = fold.step(i);
            valid += a.valid;
            verdict_differs += a.valid != b.valid || a.track_state != b.track_state || a.reject_reasons != b.reject_reasons;
            points_differ += a.point_count != b.point_count;
            if (a.valid && b.valid) {
                const PoseError e = pose_error(icp_pose(a), icp_pose(b));
                worst_m = std::max(worst_m, e.pos_m);
                worst_rad = std::max(worst_rad, e.rot_rad);
            }
        }
    }
    std::printf("  %d cycles, %d valid: verdicts that differ %d, point counts that differ %d, largest pose difference %.1e m / %.1e rad\n",
                cycles, valid, verdict_differs, points_differ, worst_m, worst_rad);
    CHECK_EQ(verdict_differs, 0);
    CHECK_EQ(points_differ, 0);
    CHECK_GE(valid, cycles * 9 / 10);
    CHECK_LE(worst_m, 1e-6);
    CHECK_LE(worst_rad, 1e-6);
}
