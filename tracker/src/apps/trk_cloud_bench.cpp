// The cloud builder's loop (core/cloud_points.hpp) alone: time per point of the three ways to do the arithmetic, and
// how far their points are apart. Images: synthetic pairs of the object at random poses in view ("rendered": the
// object, the rest without data; "plane": with a background plane) and an image with a depth in range at every pixel
// ("dense": no pixel skipped, the arithmetic alone). Rectangles and steps as the core takes them: "track" (crops() in
// track state at the true pose, cloud.max_points_per_camera), "search" (crops() in search state,
// max_points_per_camera_search), and "all" (the whole image, every pixel).
// The modes are timed in turn within a round; the fastest of --rounds rounds counts. One line "CLOUD ..." per case.
//   trk_cloud_bench [--config config/tracker.json] [--stl ../models/test_object.stl] [--scenes 16] [--rounds 9]
//                   [--target-ms 40] [--seed 1] [--noise-mm 1.0]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "common/clock.hpp"
#include "core/calib.hpp"
#include "core/cloud_points.hpp"
#include "core/config.hpp"
#include "core/mesh.hpp"
#include "core/synth.hpp"
#include "core/tracker_core.hpp"

using namespace trk;

namespace {
struct Job {   // one camera image and the rectangle read from it
    const uint16_t* img;
    int cam;
    CropRect r;
    int step, max_points;
};
// The mode is not known at compile time, as in the core.
__attribute__((noinline)) int run(const Camera* cams, const std::vector<Job>& jobs, double zmin, double zmax, BackprojectMode mode, Vec3* out) {
    int n = 0;
    for (const Job& j : jobs)
        n += backproject_crop(cams[j.cam], j.img, j.r.u0, j.r.v0, j.r.u1, j.r.v1, j.step, zmin, zmax, j.max_points, mode, out + n);
    return n;
}
}  // namespace

int main(int argc, char** argv) {
    std::string cfgp = "config/tracker.json", stl = "../models/test_object.stl";
    int scenes = 16, rounds = 9;
    double noise_mm = 1.0, target_ms = 40;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--config") cfgp = argv[i + 1];
        else if (a == "--stl") stl = argv[i + 1];
        else if (a == "--scenes") scenes = std::atoi(argv[i + 1]);
        else if (a == "--rounds") rounds = std::atoi(argv[i + 1]);
        else if (a == "--target-ms") target_ms = std::atof(argv[i + 1]);
        else if (a == "--seed") seed = uint64_t(std::atoll(argv[i + 1]));
        else if (a == "--noise-mm") noise_mm = std::atof(argv[i + 1]);
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    TrackerConfig cfg;
    std::string err;
    if (!load_tracker_config(cfgp, cfg, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    Mesh mesh;
    if (!load_stl(stl, mesh, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    Camera cams[2];
    default_cameras(cams);
    cap::CameraInfo ci[2];
    camera_infos(cams, ci);
    TrackerCore core;
    if (!core.init(cfg, err) || !core.set_cameras(ci, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    const int W = cams[0].width, H = cams[0].height;
    const std::size_t npix = std::size_t(W) * std::size_t(H);

    // images: [kind][scene][camera]
    enum { kRendered = 0, kPlaneBg = 1, kDense = 2, kKinds = 3 };
    static const char* kind_name[kKinds] = {"rendered", "plane", "dense"};
    std::vector<std::vector<uint16_t>> img[kKinds];
    std::vector<CropRect> crop_track, crop_search;   // [scene * 2 + camera]
    std::mt19937_64 rng(seed);
    const double zmid = 0.5 * (cfg.min_depth + cfg.max_depth);
    for (int q = 0; q < scenes; q++) {
        SynthScenario s;
        s.T0 = random_pose_in_view(cams, mesh, rng);
        s.render.noise_sigma_m = noise_mm * 1e-3;
        s.seed = seed * 1000 + uint64_t(q);
        for (int kind = 0; kind < 2; kind++) {
            s.render.plane = kind == kPlaneBg;
            s.render.plane_z = cfg.work_volume.min.z() + 0.02;   // inside the work volume, as a table would be
            SynthGenerator gen(mesh, cams, s);
            std::vector<uint16_t> a(npix), b(npix);
            cap::PairRecord rec;
            Mat4 truth;
            bool present = true;
            gen.make(0, a.data(), b.data(), rec, truth, present);
            img[kind].push_back(std::move(a));
            img[kind].push_back(std::move(b));
        }
        for (int c = 0; c < 2; c++) {   // depths in range everywhere, not constant
            std::vector<uint16_t> d(npix);
            for (std::size_t i = 0; i < npix; i++)
                d[i] = uint16_t((zmid + 0.1 * std::sin(0.01 * double(i % std::size_t(W)) + double(q))) / cams[c].depth_scale);
            img[kDense].push_back(std::move(d));
        }
        CropRect cr[2];
        core.reset_to_search();
        core.crops(cr);
        crop_search.push_back(cr[0]);
        crop_search.push_back(cr[1]);
        core.force_track(s.T0);
        core.crops(cr);
        crop_track.push_back(cr[0]);
        crop_track.push_back(cr[1]);
    }

    enum { kTrack = 0, kSearch = 1, kAll = 2, kGeoms = 3 };
    static const char* geom_name[kGeoms] = {"track", "search", "all"};
    static const char* mode_name[3] = {"plain", "reciprocal", "folded"};
    std::vector<Vec3> out[3];
    std::printf("%d scenes, %d x %d, fastest of %d rounds; ns per point\n", scenes, W, H, rounds);
    std::printf("%-9s %-7s %9s %7s %6s | %7s %10s %7s | %6s %6s | %9s %9s\n", "image", "rect", "points", "valid", "step", "plain",
                "reciprocal", "folded", "rec x", "fold x", "diff rec", "diff fold");
    for (int kind = 0; kind < kKinds; kind++)
        for (int g = 0; g < kGeoms; g++) {
            std::vector<Job> jobs;
            long visited = 0;
            double step_sum = 0;
            for (int i = 0; i < scenes * 2; i++) {
                Job j;
                j.img = img[kind][std::size_t(i)].data();
                j.cam = i % 2;
                CropRect full;
                full.u0 = full.v0 = 0;
                full.u1 = W - 1;
                full.v1 = H - 1;
                j.r = g == kTrack ? crop_track[std::size_t(i)] : g == kSearch ? crop_search[std::size_t(i)] : full;
                if (j.r.empty()) continue;
                const double area = double(j.r.u1 - j.r.u0 + 1) * double(j.r.v1 - j.r.v0 + 1);
                const int per_cam = g == kTrack ? cfg.max_points_per_camera : g == kSearch ? cfg.max_points_per_camera_search : int(npix);
                j.step = std::max(1, int(std::ceil(std::sqrt(area / double(per_cam)))));   // as TrackerCore::build_cloud
                j.max_points = per_cam;
                visited += long((j.r.u1 - j.r.u0) / j.step + 1) * long((j.r.v1 - j.r.v0) / j.step + 1);
                step_sum += j.step;
                jobs.push_back(j);
            }
            if (jobs.empty()) continue;
            for (auto& o : out) o.assign(std::size_t(visited), Vec3::Zero());   // no case writes more points than it visits pixels
            int n[3];
            for (int m = 0; m < 3; m++) n[m] = run(cams, jobs, cfg.min_depth, cfg.max_depth, BackprojectMode(m), out[m].data());
            if (n[0] != n[1] || n[0] != n[2]) { std::fprintf(stderr, "point counts differ: %d %d %d\n", n[0], n[1], n[2]); return 4; }
            if (!n[0]) continue;
            double diff[3] = {0, 0, 0};
            for (int m = 1; m < 3; m++)
                for (int i = 0; i < n[0]; i++)
                    diff[m] = std::max(diff[m], (out[m][std::size_t(i)] - out[0][std::size_t(i)]).cwiseAbs().maxCoeff());
            // repetitions per timing so that one timing takes about target_ms
            int64_t t0 = mono_ns();
            run(cams, jobs, cfg.min_depth, cfg.max_depth, kPlain, out[0].data());
            const double once_ms = std::max(1e-6, double(mono_ns() - t0) / 1e6);
            const int reps = std::max(1, int(target_ms / once_ms));
            double best[3] = {1e30, 1e30, 1e30};
            volatile int sink = 0;
            for (int round = 0; round < rounds; round++)
                for (int k = 0; k < 3; k++) {
                    const int m = (k + round) % 3;   // the order changes from round to round
                    t0 = mono_ns();
                    for (int r = 0; r < reps; r++) sink = sink + run(cams, jobs, cfg.min_depth, cfg.max_depth, BackprojectMode(m), out[m].data());
                    best[m] = std::min(best[m], double(mono_ns() - t0) / double(reps));
                }
            const double pts = double(n[0]);
            std::printf("%-9s %-7s %9.0f %6.1f%% %6.1f | %7.3f %10.3f %7.3f | %6.2f %6.2f | %9.1e %9.1e\n", kind_name[kind], geom_name[g],
                        pts / double(scenes), 100.0 * pts / double(visited), step_sum / double(jobs.size()), best[0] / pts, best[1] / pts,
                        best[2] / pts, best[0] / best[1], best[0] / best[2], diff[1], diff[2]);
            std::printf("CLOUD image=%s rect=%s points_per_pair=%.0f valid_share=%.4f ns_per_point_%s=%.4f ns_per_point_%s=%.4f "
                        "ns_per_point_%s=%.4f us_per_pair_%s=%.3f us_per_pair_%s=%.3f max_diff_reciprocal_m=%.3e max_diff_folded_m=%.3e\n",
                        kind_name[kind], geom_name[g], pts / double(scenes), pts / double(visited), mode_name[0], best[0] / pts, mode_name[1],
                        best[1] / pts, mode_name[2], best[2] / pts, mode_name[0], best[0] / 1e3 / double(scenes), mode_name[2],
                        best[2] / 1e3 / double(scenes), diff[1], diff[2]);
        }
    return 0;
}
