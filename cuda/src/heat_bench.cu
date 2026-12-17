// tsa_heat_bench: kinematics + heatmap on the GPU vs the C++ version.
//
//   tsa_heat_bench tracks.bin [--cell 0.5] [--tau 0] [--frames N] [--warmup 30]
//                             [--skip-cpu1] [--no-double] [--no-float] [--no-scatter] [--no-tiles]
//
// Everything gets compared to the C++ heatmap on all threads (which matches 1
// thread exactly). Every GPU version (atomics and tile ownership, double and
// float) gets compared to it cell by cell at the last frame. Times per frame:
// kinematics + heatmap ("total"), just the heatmap for C++, and the GPU kernel
// time (kinematics + heatmap kernels). Downloading the grid (what the dashboard
// does every few frames) gets timed on its own.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#include <omp.h>

#include "heatmap.hpp"
#include "heatmap_gpu.cuh"
#include "kinematics.hpp"
#include "kinematics_gpu.cuh"
#include "tracks_io.hpp"

using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string path;
    long frames = -1;
    int warmup = 30;
    double cell = 0.5, tau = 0.0;
    bool cpu1 = true, gpu_double = true, gpu_float = true, scatter = true, tiles = true;
};

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Timing { std::vector<double> total, part; };

std::vector<double> run_cpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const tsa::Raster& r,
                            const Args& a, int threads, Timing& tm) {
    omp_set_num_threads(threads);
    tsa::KinematicsEstimator kin(tsa::KinematicsParams{});
    tsa::Heatmap heat(r, a.tau);
    tsa::KinematicState st;
    std::vector<double> speed;
    for (const auto& f : frames) {
        const size_t n = f.end - f.begin;
        const auto t0 = Clock::now();
        kin.update(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], n, st);
        const auto t1 = Clock::now();
        speed.resize(n);
        for (size_t i = 0; i < n; ++i) speed[i] = std::hypot(st.vx[i], st.vy[i]);
        heat.update(f.t, 1.0 / tr.fps, &tr.x[f.begin], &tr.y[f.begin], &tr.w[f.begin], &tr.h[f.begin],
                    &tr.angle[f.begin], &tr.cls[f.begin], speed.data(), st.valid.data(), n);
        tm.part.push_back(ms_since(t1));
        tm.total.push_back(ms_since(t0));
    }
    return heat.values(frames.back().t);
}

template <typename R>
std::vector<double> run_gpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const tsa::Raster& r,
                            const Args& a, tsa_gpu::HeatMode mode, int cap, int max_obs, Timing& tm,
                            double& download_ms) {
    using namespace tsa_gpu;
    tsa::KinematicsParams kp;
    const double t_base = frames.front().t, dt = 1.0 / tr.fps;
    auto step = [&](GpuKinematics<R>& kin, GpuHeatmap<R>& heat, const tsa::FrameRange& f) {
        kin.enqueue(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], static_cast<int>(f.end - f.begin));
        heat.enqueue(f.t, dt, kin, &tr.cls[f.begin], &tr.w[f.begin], &tr.h[f.begin], &tr.angle[f.begin]);
        kin.finish();   // waits for the shared stream
    };
    {
        GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
        GpuHeatmap<R> heat(r, max_obs, mode, a.tau);
        for (int i = 0; i < std::min<int>(a.warmup, static_cast<int>(frames.size())); ++i) step(kin, heat, frames[i]);
    }
    GpuKinematics<R> kin(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
    GpuHeatmap<R> heat(r, max_obs, mode, a.tau);
    for (const auto& f : frames) {
        const auto t0 = Clock::now();
        step(kin, heat, f);
        tm.total.push_back(ms_since(t0));
        tm.part.push_back(kin.kernel_ms() + heat.kernel_ms());
    }
    heat.download(frames.back().t);                    // warm up
    const auto t0 = Clock::now();
    std::vector<double> out = heat.download(frames.back().t);
    download_ms = ms_since(t0);
    return out;
}

const char* kLayer[3] = {"occupancy", "moving", "speed"};

void compare(const char* key, const char* label, const std::vector<double>& got, const std::vector<double>& ref,
             const Timing& tm, bool gpu, double download_ms) {
    const size_t plane = ref.size() / 3;
    std::printf("%-15s total %8.3f ms (p95 %8.3f)  %s %8.3f ms", label, pct(tm.total, 0.5), pct(tm.total, 0.95),
                gpu ? "kernels" : "heatmap", pct(tm.part, 0.5));
    if (gpu) std::printf("  download %.2f ms", download_ms);
    std::printf("\n");
    // max |d| / max: the worst single cell. mass: how far off the layer's total
    // is (area x time). A cell center flipping in or out at a box edge moves the
    // worst cell by a whole frame but barely changes the total
    double rel[3], mass[3];
    bool same[3];
    for (int l = 0; l < 3; ++l) {
        double d = 0, m = 0, sg = 0, sr = 0;
        same[l] = true;
        for (size_t i = l * plane; i < (l + 1) * plane; ++i) {
            d = std::max(d, std::fabs(got[i] - ref[i]));
            m = std::max(m, std::fabs(ref[i]));
            sg += got[i];
            sr += ref[i];
            same[l] = same[l] && got[i] == ref[i];
        }
        rel[l] = m > 0 ? d / m : d;
        mass[l] = sr != 0 ? std::fabs(sg - sr) / std::fabs(sr) : std::fabs(sg);
        std::printf("%15s %-9s max |d| / max %.2e, mass %.1e%s\n", "", kLayer[l], rel[l], mass[l],
                    same[l] ? "  (bit-identical)" : "");
    }
    std::printf("SUMMARY variant=%s median_ms=%.6f p95_ms=%.6f part_median_ms=%.6f download_ms=%.6f rel_occ=%.3e "
                "rel_moving=%.3e rel_speed=%.3e mass_occ=%.3e mass_speed=%.3e same_occ=%d same_moving=%d\n",
                key, pct(tm.total, 0.5), pct(tm.total, 0.95), pct(tm.part, 0.5), download_ms, rel[0], rel[1], rel[2],
                mass[0], mass[2], int(same[0]), int(same[1]));
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args a;
        for (int i = 1; i < argc; ++i) {
            std::string s = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing value for " + s); return argv[++i]; };
            if (s == "--cell") a.cell = std::atof(next());
            else if (s == "--tau") a.tau = std::atof(next());
            else if (s == "--frames") a.frames = std::atol(next());
            else if (s == "--warmup") a.warmup = std::atoi(next());
            else if (s == "--skip-cpu1") a.cpu1 = false;
            else if (s == "--no-double") a.gpu_double = false;
            else if (s == "--no-float") a.gpu_float = false;
            else if (s == "--no-scatter") a.scatter = false;
            else if (s == "--no-tiles") a.tiles = false;
            else a.path = s;
        }
        if (a.path.empty()) {
            std::fprintf(stderr, "usage: tsa_heat_bench tracks.bin [--cell 0.5] [--tau 0] [--frames N] [--warmup 30] "
                                 "[--skip-cpu1] [--no-double] [--no-float] [--no-scatter] [--no-tiles]\n");
            return 2;
        }
        const tsa::Tracks tr = tsa::load_tracks_bin(a.path);
        auto frames = tsa::frame_ranges(tr);
        if (a.frames > 0 && static_cast<size_t>(a.frames) < frames.size()) frames.resize(a.frames);
        const tsa::Raster r = tsa::Raster::covering(tr.x.data(), tr.y.data(), tr.size(), a.cell);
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
        std::printf("tsa_heat_bench: %s on %s, %d CPU threads\n", a.path.c_str(), p.name, nthreads);
        std::printf("frames %zu, mean %.1f / max %d vehicles per frame; raster %d x %d cells of %.2f (%.1f M), tau %.1f\n",
                    frames.size(), double(obs) / frames.size(), max_obs, r.W, r.H, r.cell, r.W * double(r.H) / 1e6,
                    a.tau);

        Timing tref;
        const std::vector<double> ref = run_cpu(tr, frames, r, a, nthreads, tref);
        const std::string nthr = "C++ " + std::to_string(nthreads) + " thr";
        if (a.cpu1) {
            Timing t1;
            const std::vector<double> one = run_cpu(tr, frames, r, a, 1, t1);
            compare("cpu1", "C++ 1 thr", one, ref, t1, false, 0);
        }
        compare("cpuN", nthr.c_str(), ref, ref, tref, false, 0);
        using tsa_gpu::HeatMode;
        auto gpu = [&](auto tag, HeatMode mode, const char* key, const char* label) {
            using R = decltype(tag);
            Timing tm;
            double dl = 0;
            const std::vector<double> got = run_gpu<R>(tr, frames, r, a, mode, cap, max_obs, tm, dl);
            compare(key, label, got, ref, tm, true, dl);
        };
        if (a.gpu_double && a.scatter) gpu(double{}, HeatMode::Scatter, "gpu_double_scatter", "GPU dbl scatter");
        if (a.gpu_double && a.tiles) gpu(double{}, HeatMode::Tiles, "gpu_double_tiles", "GPU dbl tiles");
        if (a.gpu_float && a.scatter) gpu(float{}, HeatMode::Scatter, "gpu_float_scatter", "GPU flt scatter");
        if (a.gpu_float && a.tiles) gpu(float{}, HeatMode::Tiles, "gpu_float_tiles", "GPU flt tiles");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
