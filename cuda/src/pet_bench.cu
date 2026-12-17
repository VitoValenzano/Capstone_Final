// tsa_pet_bench: kinematics + PET on the GPU vs the C++ version, same frames.
//
//   tsa_pet_bench tracks.bin [--frames N] [--warmup 30] [--history 5] [--min-speed v]
//                            [--skip-cpu1] [--no-float] [--no-double] [--hit-cap N]
//                            [--cell c] [--no-brute]
//
//   --cell c     also run the spatial grid versions (C++ and GPU) with cell size c
//   --no-brute   skip the brute force versions (needed for big N), then the C++
//                grid on all threads is what everything gets compared to
//
// Runs the C++ version (kinematics + PETDetector) with 1 thread and with all
// threads, then the GPU version (GpuKinematics -> GpuPET, data stays on the
// GPU) in double and in float. Every GPU event gets matched to a C++ event
// (same pair, same type, same encounter) and the PET differences get printed.
//
// Times are per frame (median and 95th percentile):
//   cpu       C++ kinematics + PET
//   kernel    just the GPU kinematics + PET kernels (timed with CUDA events)
//   end2end   everything the CPU waits for: slot lookups, upload, kernels,
//             downloading hits, sorting and recording events
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <unordered_set>
#include <vector>

#include <omp.h>

#include "kinematics.hpp"
#include "kinematics_gpu.cuh"
#include "pet.hpp"
#include "pet_gpu.cuh"
#include "tracks_io.hpp"

using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string path;
    long frames = -1;
    int warmup = 30;
    double history = 5.0, min_speed = -1.0, stale = 1.0;
    bool cpu1 = true, gpu_double = true, gpu_float = true, brute = true;
    double cell = 0.0;
    int hit_cap = 1 << 20;
};

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

struct Run {
    std::vector<double> ms, kernel_ms;
    std::vector<tsa::PETEvent> events;
    uint64_t pair_tests = 0;
};

Run run_cpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const Args& a, int threads,
            double cell) {
    omp_set_num_threads(threads);
    tsa::KinematicsParams kp;
    kp.stale_after = a.stale;
    tsa::KinematicsEstimator kin(kp);
    tsa::PETParams pp;
    pp.history_s = a.history;
    pp.min_speed = a.min_speed;
    pp.stale_after = a.stale;
    pp.fps = tr.fps;
    pp.grid_cell = cell;
    tsa::PETDetector pet(pp);
    tsa::KinematicState st;
    Run r;
    for (const auto& f : frames) {
        const size_t n = f.end - f.begin;
        const auto t0 = Clock::now();
        kin.update(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], n, st);
        pet.update(f.t, st.track_id.data(), st.x.data(), st.y.data(), st.vx.data(), st.vy.data(), st.valid.data(), n);
        r.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    r.events = pet.events();
    r.pair_tests = pet.pair_tests();
    return r;
}

template <typename R>
Run run_gpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const Args& a, double cell, int cap,
            int max_obs, int frames_to_run) {
    using namespace tsa_gpu;
    tsa::KinematicsParams kp;
    PETConfig pc;
    pc.history_s = a.history;
    pc.min_speed = a.min_speed;
    pc.grid_cell = cell;
    const double t_base = frames.front().t;
    auto step = [&](GpuKinematics<R>& kin, GpuPET<R>& pet, const tsa::FrameRange& f) {
        kin.enqueue(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], static_cast<int>(f.end - f.begin));
        pet.enqueue(f.t, kin);
        kin.finish();
        pet.finish();
    };
    {   // warm up on a throwaway copy: loads the kernels and gets the clock up
        GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, a.stale, t_base);
        GpuPET<R> pet(cap, max_obs, tr.fps, pc, a.hit_cap);
        for (int i = 0; i < std::min(a.warmup, frames_to_run); ++i) step(kin, pet, frames[i]);
    }
    GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, a.stale, t_base);
    GpuPET<R> pet(cap, max_obs, tr.fps, pc, a.hit_cap);
    Run r;
    for (int i = 0; i < frames_to_run; ++i) {
        const auto t0 = Clock::now();
        step(kin, pet, frames[i]);
        r.ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        r.kernel_ms.push_back(kin.kernel_ms() + pet.kernel_ms());
    }
    r.events = pet.events();
    return r;
}

struct Match {
    size_t matched = 0, missing = 0, extra = 0;
    double max_dpet = 0, max_dpos = 0;
};

// An event matches if it has the same pair and type and was found within 0.5 s
// of the C++ one (encounters of the same pair are at least `history` apart)
Match compare(const std::vector<tsa::PETEvent>& ref, const std::vector<tsa::PETEvent>& got, bool verbose) {
    Match m;
    std::vector<char> used(got.size(), 0);
    for (const auto& e : ref) {
        size_t best = got.size();
        double best_dt = 0.5;
        for (size_t i = 0; i < got.size(); ++i) {
            const auto& g = got[i];
            if (used[i] || g.type != e.type || std::min(g.a, g.b) != std::min(e.a, e.b) ||
                std::max(g.a, g.b) != std::max(e.a, e.b))
                continue;
            const double dt = std::fabs(g.t_detected - e.t_detected);
            if (dt <= best_dt) { best_dt = dt; best = i; }
        }
        if (best == got.size()) {
            ++m.missing;
            if (verbose && m.missing <= 10)
                std::printf("    missing: %d-%d %s pet %.3f at t %.2f\n", e.a, e.b, tsa::conflict_name(e.type), e.pet,
                            e.t_detected);
            continue;
        }
        used[best] = 1;
        ++m.matched;
        m.max_dpet = std::max(m.max_dpet, std::fabs(got[best].pet - e.pet));
        m.max_dpos = std::max(m.max_dpos, std::hypot(got[best].x - e.x, got[best].y - e.y));
    }
    for (size_t i = 0; i < got.size(); ++i)
        if (!used[i]) {
            ++m.extra;
            if (verbose && m.extra <= 10)
                std::printf("    extra:   %d-%d %s pet %.3f at t %.2f\n", got[i].a, got[i].b,
                            tsa::conflict_name(got[i].type), got[i].pet, got[i].t_detected);
        }
    return m;
}

// Median over the last third of frames. On short synthetic runs the history
// is still filling up at the start, so this is the cost once it's full
double late(const std::vector<double>& v) {
    return pct(std::vector<double>(v.begin() + 2 * v.size() / 3, v.end()), 0.5);
}

void report(const char* key, const char* label, const Run& r, const Run& ref, bool gpu) {
    const Match m = compare(ref.events, r.events, true);   // only prints events that didn't match
    if (gpu)
        std::printf("%-11s kernel %9.3f ms (p95 %9.3f, late %9.3f)  end2end %9.3f ms (p95 %9.3f, late %9.3f)\n",
                    label, pct(r.kernel_ms, 0.5), pct(r.kernel_ms, 0.95), late(r.kernel_ms), pct(r.ms, 0.5),
                    pct(r.ms, 0.95), late(r.ms));
    else
        std::printf("%-11s total  %9.3f ms (p95 %9.3f, late %9.3f)\n", label, pct(r.ms, 0.5), pct(r.ms, 0.95),
                    late(r.ms));
    std::printf("%-11s events %zu: matched %zu, missing %zu, extra %zu, max |dPET| %.2e s, max |dpos| %.2e\n", "",
                r.events.size(), m.matched, m.missing, m.extra, m.max_dpet, m.max_dpos);
    std::printf("SUMMARY variant=%s median_ms=%.6f p95_ms=%.6f late_ms=%.6f kernel_median_ms=%.6f "
                "kernel_late_ms=%.6f events=%zu matched=%zu missing=%zu extra=%zu max_dpet=%.3e\n",
                key, pct(r.ms, 0.5), pct(r.ms, 0.95), late(r.ms), gpu ? pct(r.kernel_ms, 0.5) : 0.0,
                gpu ? late(r.kernel_ms) : 0.0, r.events.size(), m.matched, m.missing, m.extra, m.max_dpet);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a;
        for (int i = 1; i < argc; ++i) {
            std::string s = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing value for " + s); return argv[++i]; };
            if (s == "--frames") a.frames = std::atol(next());
            else if (s == "--warmup") a.warmup = std::atoi(next());
            else if (s == "--history") a.history = std::atof(next());
            else if (s == "--min-speed") a.min_speed = std::atof(next());
            else if (s == "--stale") a.stale = std::atof(next());
            else if (s == "--skip-cpu1") a.cpu1 = false;
            else if (s == "--no-double") a.gpu_double = false;
            else if (s == "--no-float") a.gpu_float = false;
            else if (s == "--hit-cap") a.hit_cap = std::atoi(next());
            else if (s == "--cell") a.cell = std::atof(next());
            else if (s == "--no-brute") a.brute = false;
            else a.path = s;
        }
        if (a.path.empty()) {
            std::fprintf(stderr, "usage: tsa_pet_bench tracks.bin [--frames N] [--warmup 30] [--history 5] "
                                 "[--min-speed v] [--skip-cpu1] [--no-double] [--no-float] [--hit-cap N]\n");
            return 2;
        }
        const tsa::Tracks tr = tsa::load_tracks_bin(a.path);
        auto frames = tsa::frame_ranges(tr);
        if (a.frames > 0 && static_cast<size_t>(a.frames) < frames.size()) frames.resize(a.frames);
        if (frames.empty()) throw std::runtime_error("no frames");
        if (a.min_speed < 0) a.min_speed = tr.meters ? 2.0 : 0.0;
        int max_obs = 0;
        size_t obs = 0;
        for (const auto& f : frames) {
            max_obs = std::max<int>(max_obs, static_cast<int>(f.end - f.begin));
            obs += f.end - f.begin;
        }
        const int cap = static_cast<int>(std::unordered_set<int32_t>(tr.track_id.begin(), tr.track_id.end()).size());

        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        const int nthreads = omp_get_max_threads();
        std::printf("tsa_pet_bench: %s on %s, %d CPU threads\n", a.path.c_str(), p.name, nthreads);
        std::printf("frames %zu, observations %zu, mean %.1f / max %d vehicles per frame, history %.1f s, "
                    "min speed %.2f\n",
                    frames.size(), obs, double(obs) / frames.size(), max_obs, a.history, a.min_speed);

        if (!a.brute && a.cell <= 0) throw std::runtime_error("--no-brute needs --cell");
        const std::string nthr = std::to_string(nthreads) + " thr";
        const int nf = static_cast<int>(frames.size());
        // Compare against C++ on all threads, brute force if it runs, otherwise the
        // grid (which matched brute force exactly on every input where both ran)
        const Run ref = run_cpu(tr, frames, a, nthreads, a.brute ? 0.0 : a.cell);
        std::printf("reference: C++ %s, %zu events\n", a.brute ? "brute force" : "grid", ref.events.size());
        if (a.brute) {
            std::printf("-- brute force: %.3g segment pairs tested per frame\n", double(ref.pair_tests) / frames.size());
            if (a.cpu1) report("cpu1", "C++ 1 thr", run_cpu(tr, frames, a, 1, 0.0), ref, false);
            report("cpuN", ("C++ " + nthr).c_str(), ref, ref, false);
            if (a.gpu_double)
                report("gpu_double", "GPU double", run_gpu<double>(tr, frames, a, 0.0, cap, max_obs, nf), ref, true);
            if (a.gpu_float)
                report("gpu_float", "GPU float", run_gpu<float>(tr, frames, a, 0.0, cap, max_obs, nf), ref, true);
        }
        if (a.cell > 0) {
            const Run grid_n = a.brute ? run_cpu(tr, frames, a, nthreads, a.cell) : ref;
            std::printf("-- grid, cell %.2f: %.3g pairs per frame passed the box check and were tested\n", a.cell,
                        double(grid_n.pair_tests) / frames.size());
            if (a.cpu1) report("cpu1_grid", "C++ 1 thr", run_cpu(tr, frames, a, 1, a.cell), ref, false);
            report("cpuN_grid", ("C++ " + nthr).c_str(), grid_n, ref, false);
            if (a.gpu_double)
                report("gpu_double_grid", "GPU double",
                       run_gpu<double>(tr, frames, a, a.cell, cap, max_obs, nf), ref, true);
            if (a.gpu_float)
                report("gpu_float_grid", "GPU float", run_gpu<float>(tr, frames, a, a.cell, cap, max_obs, nf), ref,
                       true);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
