// tsa_kin_bench: GPU kinematics vs the C++ version on the same frames.
//
//   tsa_kin_bench tracks.bin [--window 15] [--min-points 5] [--stale 1] [--warmup 100]
//
// Every frame it runs: C++ (double, the one to match), GPU double, GPU float.
// Every GPU result gets compared with the C++ value for the same vehicle, and
// three times get reported per frame:
//   cpu        C++ KinematicsEstimator::update
//   kernel     just the kernel (timed with CUDA events)
//   end2end    slot lookups on the CPU + upload + kernel + download + waiting
// End to end is what a live pipeline pays if the next stage runs on the CPU.
// Kernel only is what it pays once the stages after it stay on the GPU too.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <unordered_set>
#include <vector>

#include "kinematics.hpp"
#include "kinematics_gpu.cuh"
#include "tracks_io.hpp"

using Clock = std::chrono::steady_clock;

namespace {

struct Ref {   // C++ results for every vehicle in every frame, in file order
    std::vector<double> x, y, vx, vy, ax, ay;
    std::vector<uint8_t> valid;
};

double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

struct Err {
    double pos = 0, vel = 0, acc = 0;
    size_t valid_mismatch = 0;
    // Only count errors on valid ones (full window), since those are what PET uses
    double pos_valid = 0, vel_valid = 0, acc_valid = 0;
};

template <typename R>
void run_gpu(const tsa::Tracks& tr, const std::vector<tsa::FrameRange>& frames, const Ref& ref, int cap,
             int max_obs, const tsa::KinematicsParams& kp, int warmup, const char* label) {
    using namespace tsa_gpu;
    const double t_base = frames.empty() ? 0.0 : frames.front().t;

    // Warm up on a throwaway copy: loads the kernel and gets the GPU clock up
    {
        GpuKinematics<R> warm(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
        for (int f = 0; f < std::min<int>(warmup, static_cast<int>(frames.size())); ++f) {
            const auto& fr = frames[f];
            warm.update(fr.t, &tr.track_id[fr.begin], &tr.x[fr.begin], &tr.y[fr.begin],
                        static_cast<int>(fr.end - fr.begin));
        }
    }

    GpuKinematics<R> gpu(cap, max_obs, kp.window, kp.min_points, kp.stale_after, t_base);
    std::vector<double> kern_ms, e2e_ms;
    Err e;
    for (const auto& fr : frames) {
        const int n = static_cast<int>(fr.end - fr.begin);
        const auto t0 = Clock::now();
        gpu.update(fr.t, &tr.track_id[fr.begin], &tr.x[fr.begin], &tr.y[fr.begin], n);
        const auto t1 = Clock::now();
        kern_ms.push_back(gpu.kernel_ms());
        e2e_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        const KinOutput<R> o = gpu.host_out();
        for (int i = 0; i < n; ++i) {
            const size_t r = fr.begin + i;
            const double dp = std::hypot(double(o.x[i]) - ref.x[r], double(o.y[i]) - ref.y[r]);
            const double dv = std::hypot(double(o.vx[i]) - ref.vx[r], double(o.vy[i]) - ref.vy[r]);
            const double da = std::hypot(double(o.ax[i]) - ref.ax[r], double(o.ay[i]) - ref.ay[r]);
            e.pos = std::max(e.pos, dp);
            e.vel = std::max(e.vel, dv);
            e.acc = std::max(e.acc, da);
            if (ref.valid[r]) {
                e.pos_valid = std::max(e.pos_valid, dp);
                e.vel_valid = std::max(e.vel_valid, dv);
                e.acc_valid = std::max(e.acc_valid, da);
            }
            e.valid_mismatch += (o.valid[i] != 0) != (ref.valid[r] != 0);
        }
    }
    std::printf("%-11s kernel %8.4f ms (p95 %8.4f)   end2end %8.4f ms (p95 %8.4f)\n", label, median(kern_ms),
                pct(kern_ms, 0.95), median(e2e_ms), pct(e2e_ms, 0.95));
    std::printf("%-11s max |err| vs C++  all: pos %.2e  vel %.2e  acc %.2e | valid tracks: pos %.2e  vel %.2e  "
                "acc %.2e | valid-flag mismatches %zu\n",
                "", e.pos, e.vel, e.acc, e.pos_valid, e.vel_valid, e.acc_valid, e.valid_mismatch);
    std::printf("SUMMARY variant=%s kernel_median_ms=%.6f e2e_median_ms=%.6f pos_err=%.3e vel_err=%.3e "
                "acc_err=%.3e vel_err_valid=%.3e acc_err_valid=%.3e valid_mismatch=%zu\n",
                sizeof(R) == 8 ? "gpu_double" : "gpu_float", median(kern_ms), median(e2e_ms), e.pos, e.vel, e.acc,
                e.vel_valid, e.acc_valid,
                e.valid_mismatch);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string path;
        tsa::KinematicsParams kp;
        int warmup = 100;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
            if (a == "--window") kp.window = std::atoi(next());
            else if (a == "--min-points") kp.min_points = std::atoi(next());
            else if (a == "--stale") kp.stale_after = std::atof(next());
            else if (a == "--warmup") warmup = std::atoi(next());
            else path = a;
        }
        if (path.empty()) {
            std::fprintf(stderr, "usage: tsa_kin_bench tracks.bin [--window 15] [--min-points 5] [--stale 1] [--warmup 100]\n");
            return 2;
        }

        const tsa::Tracks tr = tsa::load_tracks_bin(path);
        const auto frames = tsa::frame_ranges(tr);
        int max_obs = 0;
        for (const auto& f : frames) max_obs = std::max<int>(max_obs, static_cast<int>(f.end - f.begin));
        // Number of slots: tracks at once can't be more than the number of different IDs
        const int cap = static_cast<int>(std::unordered_set<int32_t>(tr.track_id.begin(), tr.track_id.end()).size());

        // C++ run to compare against (also timed)
        Ref ref;
        for (auto* v : {&ref.x, &ref.y, &ref.vx, &ref.vy, &ref.ax, &ref.ay}) v->resize(tr.size());
        ref.valid.resize(tr.size());
        tsa::KinematicsEstimator cpu(kp);
        tsa::KinematicState st;
        std::vector<double> cpu_ms;
        for (const auto& f : frames) {
            const size_t n = f.end - f.begin;
            const auto t0 = Clock::now();
            cpu.update(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], n, st);
            cpu_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
            for (size_t i = 0; i < n; ++i) {
                const size_t r = f.begin + i;
                ref.x[r] = st.x[i]; ref.y[r] = st.y[i]; ref.vx[r] = st.vx[i]; ref.vy[r] = st.vy[i];
                ref.ax[r] = st.ax[i]; ref.ay[r] = st.ay[i]; ref.valid[r] = st.valid[i];
            }
        }

        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        std::printf("tsa_kin_bench: %s on %s\n", path.c_str(), p.name);
        std::printf("frames %zu, observations %zu, mean %.1f / max %d vehicles per frame, slot capacity %d\n",
                    frames.size(), tr.size(), frames.empty() ? 0.0 : double(tr.size()) / frames.size(), max_obs, cap);
        std::printf("%-11s cpu    %8.4f ms (p95 %8.4f)\n", "C++ double", median(cpu_ms), pct(cpu_ms, 0.95));
        std::printf("SUMMARY variant=cpu cpu_median_ms=%.6f\n", median(cpu_ms));
        run_gpu<double>(tr, frames, ref, cap, max_obs, kp, warmup, "GPU double");
        run_gpu<float>(tr, frames, ref, cap, max_obs, kp, warmup, "GPU float");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
