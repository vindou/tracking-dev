// The ICP of the track state on synthetic sequences (benchmark of the options of DESIGN.md section 15).
// Each sequence: the object at a random pose in view of both cameras, moving with constant linear and angular
// velocity (the speeds cycle through --speeds, m/s : deg/s); the tracker starts in track state at the true pose. The
// images are rendered before the timed call. One CSV line per cycle (with the times of the cloud builder and the scene
// filter), and at the end one line "TRACK ..." and the
// kernel counters ("KERNEL ...").
//   trk_track_bench --out CSV [--config config/tracker.json] [--stl ../models/test_object.stl] [--sequences 24]
//                   [--frames 90] [--speeds 0.05:20,0.2:60,0.5:150] [--noise-mm 1.0] [--seed 1]
//                   [--corr kdtree|bounded|table_exact|table] [--opt NAME,...] (core/bench_options.hpp)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common/clock.hpp"
#include "common/prof.hpp"
#include "core/bench_options.hpp"
#include "core/calib.hpp"
#include "core/config.hpp"
#include "core/geometry.hpp"
#include "core/mesh.hpp"
#include "core/synth.hpp"
#include "core/tracker_core.hpp"

using namespace trk;

int main(int argc, char** argv) {
    std::string out, cfgp = "config/tracker.json", stl = "../models/test_object.stl", corr, opts, speeds = "0.05:20,0.2:60,0.5:150";
    int sequences = 24, frames = 90;
    double noise_mm = 1.0;
    uint64_t seed = 1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--out") out = argv[i + 1];
        else if (a == "--config") cfgp = argv[i + 1];
        else if (a == "--stl") stl = argv[i + 1];
        else if (a == "--sequences") sequences = std::atoi(argv[i + 1]);
        else if (a == "--frames") frames = std::atoi(argv[i + 1]);
        else if (a == "--speeds") speeds = argv[i + 1];
        else if (a == "--noise-mm") noise_mm = std::atof(argv[i + 1]);
        else if (a == "--seed") seed = uint64_t(std::atoll(argv[i + 1]));
        else if (a == "--corr") corr = argv[i + 1];
        else if (a == "--opt") opts = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (out.empty()) { std::fprintf(stderr, "usage: trk_track_bench --out CSV [options]\n"); return 2; }
    std::vector<std::pair<double, double>> sp;
    for (std::size_t a = 0; a < speeds.size();) {
        std::size_t b = speeds.find(',', a);
        if (b == std::string::npos) b = speeds.size();
        const std::string t = speeds.substr(a, b - a);
        const std::size_t c = t.find(':');
        if (c == std::string::npos) { std::fprintf(stderr, "--speeds: m/s:deg/s,...\n"); return 2; }
        sp.emplace_back(std::atof(t.substr(0, c).c_str()), std::atof(t.substr(c + 1).c_str()));
        a = b + 1;
    }
    TrackerConfig cfg;
    std::string err;
    if (!load_tracker_config(cfgp, cfg, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    if (!corr.empty() || !opts.empty()) cfg.options_off();   // a variant is what its arguments name
    if (!corr.empty()) cfg.corr_search = corr;
    if (!apply_bench_options(opts, cfg, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    Mesh mesh;
    if (!load_stl(stl, mesh, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    Camera cams[2];
    default_cameras(cams);
    cap::CameraInfo ci[2];
    camera_infos(cams, ci);
    FILE* o = std::fopen(out.c_str(), "w");
    if (!o) { std::fprintf(stderr, "cannot write %s\n", out.c_str()); return 3; }
    std::fprintf(o, "sequence,frame,speed_m_s,speed_deg_s,state,valid,build_us,filter_us,solve_ms,cycle_ms,iterations,err_mm,err_deg,px,py,pz,qw,qx,qy,qz\n");
    const std::size_t npix = std::size_t(cams[0].width) * std::size_t(cams[0].height);
    std::vector<uint16_t> a(npix), b(npix);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<double> solve, build, filter, cycle, emm, edeg;
    long cycles = 0, valid = 0, not_track = 0, lost_sequences = 0;
    TrackerCore core;
    if (!core.init(cfg, err) || !core.set_cameras(ci, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 3; }
    for (int q = 0; q < sequences; q++) {
        SynthScenario s;
        s.T0 = random_pose_in_view(cams, mesh, rng);
        const std::pair<double, double>& v = sp[std::size_t(q) % sp.size()];
        // towards the middle of the work volume, so that the object stays in view
        const Vec3 mid = 0.5 * (cfg.work_volume.min + cfg.work_volume.max);
        Vec3 dir = mid - s.T0.block<3, 1>(0, 3);
        dir = dir.norm() > 1e-6 ? Vec3(dir.normalized()) : Vec3(1, 0, 0);
        s.velocity = v.first * dir;
        s.angular_velocity = Vec3(u(rng), u(rng), u(rng)).normalized() * (v.second * M_PI / 180.0);
        s.render.noise_sigma_m = noise_mm * 1e-3;
        s.seed = seed * 1000 + uint64_t(q);
        SynthGenerator gen(mesh, cams, s);
        core.reset_to_search();
        core.force_track(s.T0);
        bool lost = false;
        for (int f = 0; f < frames; f++) {
            CropRect cr[2];
            core.crops(cr);
            cap::PairRecord rec;
            Mat4 truth;
            bool present = true;
            gen.make(f, a.data(), b.data(), rec, truth, present);
            const uint16_t* img[2] = {a.data(), b.data()};
            PoseRecord p;
            const int64_t t0 = mono_ns();
            core.process(rec, img, p, nullptr);
            const double ms = double(mono_ns() - t0) / 1e6;
            double e_mm = -1, e_deg = -1;
            if (p.valid) {
                const Mat3 R = R_from_quat(p.icp_orientation);
                e_mm = 1000.0 * (Vec3(p.icp_position[0], p.icp_position[1], p.icp_position[2]) - truth.block<3, 1>(0, 3)).norm();
                e_deg = rotation_angle(R * truth.block<3, 3>(0, 0).transpose()) * 180.0 / M_PI;
                emm.push_back(e_mm);
                edeg.push_back(e_deg);
                valid++;
            }
            cycles++;
            if (p.track_state != kStateTrack) { not_track++; lost = true; }
            solve.push_back(double(p.stage_us[kStageSolve]) / 1e3);
            build.push_back(double(p.stage_us[kStageBuild]));
            filter.push_back(double(p.stage_us[kStageFilter]));
            cycle.push_back(ms * 1e3);
            std::fprintf(o, "%d,%d,%.3f,%.1f,%u,%u,%.2f,%.2f,%.4f,%.4f,%u,%.3f,%.3f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f\n", q, f, v.first, v.second,
                         unsigned(p.track_state), unsigned(p.valid), double(p.stage_us[kStageBuild]), double(p.stage_us[kStageFilter]),
                         double(p.stage_us[kStageSolve]) / 1e3, ms, p.icp_iterations, e_mm, e_deg,
                         p.icp_position[0], p.icp_position[1], p.icp_position[2], p.icp_orientation[0], p.icp_orientation[1],
                         p.icp_orientation[2], p.icp_orientation[3]);
        }
        lost_sequences += lost;
    }
    std::fclose(o);
    auto pct = [](std::vector<double>& v, double p) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, std::size_t(p * double(v.size())))];
    };
    auto mean = [](const std::vector<double>& v) { double t = 0; for (double x : v) t += x; return v.empty() ? 0.0 : t / double(v.size()); };
#ifdef TRK_PROFILE
    prof::report(stdout);
#endif
    std::printf("TRACK cycles=%ld valid=%ld not_track=%ld sequences=%d sequences_lost=%ld solve_ms_median=%.4f solve_ms_p99=%.4f "
                "build_us_mean=%.3f build_us_median=%.2f build_us_p99=%.2f filter_us_median=%.2f cycle_us_median=%.2f "
                "err_mm_median=%.3f err_mm_p99=%.3f err_deg_median=%.3f err_deg_p99=%.3f\n", cycles, valid, not_track, sequences,
                lost_sequences, pct(solve, 0.5), pct(solve, 0.99), mean(build), pct(build, 0.5), pct(build, 0.99), pct(filter, 0.5), pct(cycle, 0.5), pct(emm, 0.5), pct(emm, 0.99), pct(edeg, 0.5), pct(edeg, 0.99));
    print_kernel_stats(core, stdout);
    return 0;
}
