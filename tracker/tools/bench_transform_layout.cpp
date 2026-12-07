// Data layout experiment (DESIGN.md section 15): the transform of the solver's points, points as (x y z) triples against three arrays.
// arm64 only: c++ -O3 -std=c++17 bench_transform_layout.cpp -o bench_transform_layout && ./bench_transform_layout 400
// Both in place, two points per step, as the kernel does it once per iteration.
#include <arm_neon.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct M { float64x2_t r[3][3], t[3]; };
static M load(const double *T) {
    M m;
    for (int i = 0; i < 3; i++) { for (int j = 0; j < 3; j++) m.r[i][j] = vdupq_n_f64(T[i * 4 + j]); m.t[i] = vdupq_n_f64(T[i * 4 + 3]); }
    return m;
}
__attribute__((noinline)) void triples(const double *T, double *p, std::size_t n) {
    const M m = load(T);
    for (std::size_t i = 0; i + 2 <= n; i += 2, p += 6) {
        const float64x2_t a = vld1q_f64(p), b = vld1q_f64(p + 2), c = vld1q_f64(p + 4);
        const float64x2_t x = vcombine_f64(vget_low_f64(a), vget_high_f64(b)), y = vcombine_f64(vget_high_f64(a), vget_low_f64(c)),
                          z = vcombine_f64(vget_low_f64(b), vget_high_f64(c));
        const float64x2_t X = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[0][0], x), m.r[0][1], y), m.r[0][2], z), m.t[0]);
        const float64x2_t Y = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[1][0], x), m.r[1][1], y), m.r[1][2], z), m.t[1]);
        const float64x2_t Z = vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[2][0], x), m.r[2][1], y), m.r[2][2], z), m.t[2]);
        vst1q_f64(p, vcombine_f64(vget_low_f64(X), vget_low_f64(Y)));
        vst1q_f64(p + 2, vcombine_f64(vget_low_f64(Z), vget_high_f64(X)));
        vst1q_f64(p + 4, vcombine_f64(vget_high_f64(Y), vget_high_f64(Z)));
    }
}
__attribute__((noinline)) void arrays(const double *T, double *px, double *py, double *pz, std::size_t n) {
    const M m = load(T);
    for (std::size_t i = 0; i + 2 <= n; i += 2) {
        const float64x2_t x = vld1q_f64(px + i), y = vld1q_f64(py + i), z = vld1q_f64(pz + i);
        vst1q_f64(px + i, vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[0][0], x), m.r[0][1], y), m.r[0][2], z), m.t[0]));
        vst1q_f64(py + i, vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[1][0], x), m.r[1][1], y), m.r[1][2], z), m.t[1]));
        vst1q_f64(pz + i, vaddq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(m.r[2][0], x), m.r[2][1], y), m.r[2][2], z), m.t[2]));
    }
}
int main(int argc, char **argv) {
    const std::size_t n = argc > 1 ? std::size_t(std::atoi(argv[1])) : 400;
    const int reps = 2000000;
    // a rotation by 1e-3 rad about z and its inverse alternately, so the values stay finite
    const double c = 0.9999995, s = 0.001;
    const double A[12] = {c, -s, 0, 1e-4, s, c, 0, -1e-4, 0, 0, 1, 1e-4}, B[12] = {c, s, 0, -1e-4, -s, c, 0, 1e-4, 0, 0, 1, -1e-4};
    std::vector<double> p(3 * n), x(n), y(n), z(n);
    for (std::size_t i = 0; i < n; i++) { x[i] = p[3 * i] = 0.01 * double(i % 17); y[i] = p[3 * i + 1] = 0.02 * double(i % 13); z[i] = p[3 * i + 2] = 0.5; }
    double best[2] = {1e30, 1e30};
    for (int round = 0; round < 7; round++) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) triples(r & 1 ? B : A, p.data(), n);
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; r++) arrays(r & 1 ? B : A, x.data(), y.data(), z.data(), n);
        auto t2 = std::chrono::steady_clock::now();
        best[0] = std::min(best[0], std::chrono::duration<double, std::nano>(t1 - t0).count() / reps);
        best[1] = std::min(best[1], std::chrono::duration<double, std::nano>(t2 - t1).count() / reps);
    }
    std::printf("TRANSFORM n=%zu triples_ns=%.1f arrays_ns=%.1f per_point_ns=%.3f/%.3f check=%.6f/%.6f\n", n, best[0], best[1],
                best[0] / double(n), best[1] / double(n), p[3], x[1]);
}
