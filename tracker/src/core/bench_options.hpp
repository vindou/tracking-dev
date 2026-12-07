// Benchmark tools: the options of DESIGN.md section 15 by short name, and the kernel counters as one line.
#pragma once
#include <cstdio>
#include <string>

#include "config.hpp"
#include "tracker_core.hpp"

namespace trk {

// names: comma-separated list of reuse, cache, lowlevel, simd, anderson, schedule, fastpath, first, earlystop, index, fold.
inline bool apply_bench_options(const std::string& names, TrackerConfig& c, std::string& err) {
    std::size_t a = 0;
    while (a < names.size()) {
        std::size_t b = names.find(',', a);
        if (b == std::string::npos) b = names.size();
        const std::string n = names.substr(a, b - a);
        a = b + 1;
        if (n.empty()) continue;
        if (n == "reuse") c.icp_reuse_stages = true;
        else if (n == "cache") c.icp_cache = true;
        else if (n == "lowlevel") c.icp_lowlevel = true;
        else if (n == "simd") c.icp_simd = true;
        else if (n == "coords") c.icp_list_coords = true;
        else if (n == "gather") c.icp_gather = true;
        else if (n == "sort") c.icp_sort_points = true;
        else if (n == "anderson") c.icp_anderson = true;
        else if (n == "schedule") c.icp_schedule = "by_state";
        else if (n == "fastpath") c.hint_fast_path = true;
        else if (n == "first") c.hint_accept = "first";
        else if (n == "earlystop") c.hint_early_stop = true;
        else if (n == "index") c.scene_index = true;
        else if (n == "fold") c.cloud_fold = true;
        else { err = "unknown option " + n; return false; }
    }
    return true;
}

// One line "KERNEL kind=... key=value ..." per kind of ICP call that occurred (tools/icp_bench.py reads them).
inline void print_kernel_stats(const TrackerCore& core, FILE* f) {
  static const char* kinds[3] = {"track", "search", "hint"};
  for (int kind = 0; kind < 3; kind++) {
    const open3d::pipelines::registration::ICPStats s = core.icp_stats(kind);
    if (!s.calls) continue;
    const double calls = double(s.calls);
    std::fprintf(f, "KERNEL kind=%s calls=%llu us_per_call=%.3f iterations_per_call=%.3f passes_per_call=%.3f searches_per_call=%.2f "
                    "queries=%llu cache_hits=%llu reused_passes=%llu skipped_stages=%llu cancelled=%llu aa_accepted=%llu aa_rejected=%llu aa_screened=%llu "
                    "table_mb=%.2f table_cell_mm=%.3f table_tree_share=%.4f table_first=%.2f table_full=%.2f table_lists=%zu\n",
                 kinds[kind], (unsigned long long)s.calls, double(s.ns) / 1e3 / calls, double(s.iterations) / calls, double(s.passes) / calls,
                 double(s.searches) / calls, (unsigned long long)s.queries, (unsigned long long)s.cache_hits,
                 (unsigned long long)s.reused_passes, (unsigned long long)s.skipped_stages, (unsigned long long)s.cancelled,
                 (unsigned long long)s.aa_accepted, (unsigned long long)s.aa_rejected, (unsigned long long)s.aa_screened, double(core.table().bytes()) / 1e6,
                 core.table().cell() * 1e3, core.table().fallback_share(), core.table().mean_first(), core.table().mean_full(),
                 core.table().lists());
  }
}

}  // namespace trk
