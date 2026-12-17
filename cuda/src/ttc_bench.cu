// tsa_ttc_bench: kinematics + rear-end TTC on the GPU vs the C++ version.
//
//   tsa_ttc_bench tracks.bin [--cell 32] [--frames N] [--warmup 30] [--min-speed v]
//                            [--skip-cpu1] [--no-brute] [--no-double] [--no-float]
//
// Everything gets compared to C++ brute force on all threads (or with
// --no-brute, the C++ grid, which matched brute force wherever both ran). Then
// it runs the C++ grid on 1 and all threads, and the GPU grid in double and
// float. Every event gets matched to a C++ event (same follower and leader,
// smallest TTC within 1 s) and the TTC differences get printed. Times are
// kinematics + TTC per frame, the median over all frames ("late" = the last
// third, to line up with the PET bench).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include <omp.h>

#include "kinematics.hpp"
#include "kinematics_gpu.cuh"
#include "tracks_io.hpp"
#include "ttc.hpp"
#include "ttc_gpu.cuh"

using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string path;
    long frames = -1;
    int warmup = 30;
    double cell = 32.0, min_speed = -1.0;
    bool cpu1 = true, brute = true, gpu_double = true, gpu_float = true;
};

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}
double late(const std::vector<double>& v) { return pct(std::vector<double>(v.begin() + 2 * v.size() / 3, v.end()), 0.5); }

struct Run {
    std::vector<double> ms, kernel_ms;
    std::vector<tsa::TTCEvent> events;
    uint64_t tests = 0;
};

tsa::TTCParams params(const Args& a, double cell) {
    tsa::TTCParams p;
    p.min_speed = a.min_speed;
    p.grid_cell = cell;
    return p;
}

Run run_cpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const Args& a, int threads, double cell) {
    omp_set_num_threads(threads);
    tsa::KinematicsEstimator kin(tsa::KinematicsParams{});
    tsa::TTCDetector ttc(params(a, cell));
    tsa::KinematicState st;
    Run r;
    for (const auto& f : frames) {
        const size_t n = f.end - f.begin;
        const auto t0 = Clock::now();
        kin.update(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], n, st);
        ttc.update(f.t, st.track_id.data(), st.x.data(), st.y.data(), st.vx.data(), st.vy.data(), st.ax.data(),
                   st.ay.data(), st.valid.data(), &tr.cls[f.begin], &tr.w[f.begin], &tr.h[f.begin],
                   &tr.angle[f.begin], n);
        r.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    r.events = ttc.events();
    r.tests = ttc.pair_tests();
    return r;
}

template <typename R>
Run run_gpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const Args& a, int cap, int max_obs) {
    using namespace tsa_gpu;
    tsa::KinematicsParams kp;
    const double t_base = frames.front().t;
    auto step = [&](GpuKinematics<R>& kin, GpuTTC<R>& ttc, const tsa::FrameRange& f) {
        kin.enqueue(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], static_cast<int>(f.end - f.begin));
        ttc.enqueue(f.t, kin, &tr.cls[f.begin], &tr.w[f.begin], &tr.h[f.begin], &tr.angle[f.begin]);
        kin.finish();
        ttc.finish();
    };
    {
        GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
        GpuTTC<R> ttc(max_obs, params(a, a.cell));
        for (int i = 0; i < std::min<int>(a.warmup, static_cast<int>(frames.size())); ++i) step(kin, ttc, frames[i]);
    }
    GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
    GpuTTC<R> ttc(max_obs, params(a, a.cell));
    Run r;
    for (const auto& f : frames) {
        const auto t0 = Clock::now();
        step(kin, ttc, f);
        r.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        r.kernel_ms.push_back(kin.kernel_ms() + ttc.kernel_ms());
    }
    r.events = ttc.events();
    return r;
}

void report(const char* key, const char* label, const Run& r, const Run& ref, bool gpu) {
    size_t matched = 0, missing = 0;
    double max_d = 0;
    std::vector<char> used(r.events.size(), 0);
    for (const auto& e : ref.events) {
        size_t best = r.events.size();
        double best_dt = 1.0;
        for (size_t i = 0; i < r.events.size(); ++i) {
            const auto& g = r.events[i];
            if (used[i] || g.follower != e.follower || g.leader != e.leader) continue;
            const double dt = std::fabs(g.t_start - e.t_start);
            if (dt <= best_dt) { best_dt = dt; best = i; }
        }
        if (best == r.events.size()) {
            if (++missing <= 10)
                std::printf("    missing: F%d -> L%d ttc %.3f at t %.2f\n", e.follower, e.leader, e.ttc, e.t);
            continue;
        }
        used[best] = 1;
        ++matched;
        max_d = std::max(max_d, std::fabs(r.events[best].ttc - e.ttc));
    }
    size_t extra = 0;
    for (size_t i = 0; i < r.events.size(); ++i)
        if (!used[i] && ++extra <= 10)
            std::printf("    extra:   F%d -> L%d ttc %.3f at t %.2f\n", r.events[i].follower, r.events[i].leader,
                        r.events[i].ttc, r.events[i].t);
    if (gpu)
        std::printf("%-11s kernel %9.3f ms (late %9.3f)  end2end %9.3f ms (p95 %9.3f, late %9.3f)\n", label,
                    pct(r.kernel_ms, 0.5), late(r.kernel_ms), pct(r.ms, 0.5), pct(r.ms, 0.95), late(r.ms));
    else
        std::printf("%-11s total  %9.3f ms (p95 %9.3f, late %9.3f)\n", label, pct(r.ms, 0.5), pct(r.ms, 0.95), late(r.ms));
    std::printf("%-11s events %zu: matched %zu, missing %zu, extra %zu, max |dTTC| %.2e s\n", "", r.events.size(),
                matched, missing, extra, max_d);
    std::printf("SUMMARY variant=%s median_ms=%.6f late_ms=%.6f kernel_median_ms=%.6f events=%zu matched=%zu "
                "missing=%zu extra=%zu max_dttc=%.3e\n",
                key, pct(r.ms, 0.5), late(r.ms), gpu ? pct(r.kernel_ms, 0.5) : 0.0, r.events.size(), matched, missing,
                extra, max_d);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a;
        for (int i = 1; i < argc; ++i) {
            std::string s = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing value for " + s); return argv[++i]; };
            if (s == "--cell") a.cell = std::atof(next());
            else if (s == "--frames") a.frames = std::atol(next());
            else if (s == "--warmup") a.warmup = std::atoi(next());
            else if (s == "--min-speed") a.min_speed = std::atof(next());
            else if (s == "--skip-cpu1") a.cpu1 = false;
            else if (s == "--no-brute") a.brute = false;
            else if (s == "--no-double") a.gpu_double = false;
            else if (s == "--no-float") a.gpu_float = false;
            else a.path = s;
        }
        if (a.path.empty()) {
            std::fprintf(stderr, "usage: tsa_ttc_bench tracks.bin [--cell 32] [--frames N] [--warmup 30] "
                                 "[--min-speed v] [--skip-cpu1] [--no-brute] [--no-double] [--no-float]\n");
            return 2;
        }
        const tsa::Tracks tr = tsa::load_tracks_bin(a.path);
        if (!tr.meters) throw std::runtime_error("TTC needs tracks in meters (export with --mpp)");
        auto frames = tsa::frame_ranges(tr);
        if (a.frames > 0 && static_cast<size_t>(a.frames) < frames.size()) frames.resize(a.frames);
        if (a.min_speed < 0) a.min_speed = 2.0;
        int max_obs = 0;
        size_t obs = 0;
        for (const auto& f : frames) {
            max_obs = std::max<int>(max_obs, static_cast<int>(f.end - f.begin));
            obs += f.end - f.begin;
        }
        std::vector<int32_t> ids(tr.track_id);
        std::sort(ids.begin(), ids.end());
        const int cap = static_cast<int>(std::unique(ids.begin(), ids.end()) - ids.begin());

        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        const int nthreads = omp_get_max_threads();
        std::printf("tsa_ttc_bench: %s on %s, %d CPU threads, cell %.1f\n", a.path.c_str(), p.name, nthreads, a.cell);
        std::printf("frames %zu, observations %zu, mean %.1f / max %d vehicles per frame\n", frames.size(), obs,
                    double(obs) / frames.size(), max_obs);
        const std::string nthr = "C++ " + std::to_string(nthreads) + " thr";

        const Run ref = run_cpu(tr, frames, a, nthreads, a.brute ? 0.0 : a.cell);
        std::printf("reference: C++ %s, %zu events, %.3g ordered pairs evaluated per frame\n",
                    a.brute ? "brute force" : "grid", ref.events.size(), double(ref.tests) / frames.size());
        if (a.brute) {
            report("cpuN", (nthr + " brute").c_str(), ref, ref, false);
            const Run g = run_cpu(tr, frames, a, nthreads, a.cell);
            std::printf("-- grid: %.3g ordered pairs evaluated per frame\n", double(g.tests) / frames.size());
            if (a.cpu1) report("cpu1_grid", "C++ 1 thr", run_cpu(tr, frames, a, 1, a.cell), ref, false);
            report("cpuN_grid", nthr.c_str(), g, ref, false);
        } else {
            if (a.cpu1) report("cpu1_grid", "C++ 1 thr", run_cpu(tr, frames, a, 1, a.cell), ref, false);
            report("cpuN_grid", nthr.c_str(), ref, ref, false);
        }
        if (a.gpu_double) report("gpu_double_grid", "GPU double", run_gpu<double>(tr, frames, a, cap, max_obs), ref, true);
        if (a.gpu_float) report("gpu_float_grid", "GPU float", run_gpu<float>(tr, frames, a, cap, max_obs), ref, true);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
