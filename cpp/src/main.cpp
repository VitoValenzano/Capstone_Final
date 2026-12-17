// tsa_cpu: the C++ version of the analytics (one thread or OpenMP), run frame by frame.
//
//   tsa_cpu tracks.bin [--threads N] [--events-out ev.csv] [--timings-out t.csv]
//           [--window 15] [--min-points 5] [--history 5] [--min-speed 2]
//           [--stale 1] [--keep-rear-end] [--threshold 1.5] [--cell 0] [--quiet]
//   --cell c   PET with a spatial grid of cell size c (same units as positions); 0 = brute force
//   --ttc-events-out f   also run rear-end TTC and write its events
//   --ttc-cell c         TTC with a spatial grid of cell size c; 0 = brute force
//   --heat-out f         also make heatmaps and save them (format: see load_heat_bin in tsa/heatmap.py)
//   --heat-cell c        heatmap cell size (default 0.5, same units as positions)
//   --heat-tau s         how fast the heatmap fades, in seconds; 0 = never fades
//   --heat-tile k        tile size in cells for the threaded heatmap (default 32)
//
// The input is the preprocessed binary file saved by scripts/bench_cpu.py (or
// Tracks.save_bin). It's already border filtered and in meters, so every
// version gets the exact same data.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "heatmap.hpp"
#include "kinematics.hpp"
#include "pet.hpp"
#include "ttc.hpp"
#include "tracks_io.hpp"

using namespace tsa;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string tracks, events_out, timings_out;
    int threads = 1;
    KinematicsParams kin;
    double history = 5.0, stale = 1.0, threshold = 1.5;
    double min_speed = -1.0;   // < 0: pick based on the units
    double cell = 0.0;         // > 0: PET with the spatial grid
    std::string ttc_out;       // non-empty: run TTC too
    double ttc_cell = 0.0;
    std::string heat_out;      // non-empty: build heatmaps too
    double heat_cell = 0.5, heat_tau = 0.0;
    int heat_tile = 32;
    bool keep_rear_end = false, quiet = false;
};

[[noreturn]] void usage() {
    std::fprintf(stderr,
                 "usage: tsa_cpu tracks.bin [--threads N] [--events-out f] [--timings-out f]\n"
                 "       [--window 15] [--min-points 5] [--history 5] [--min-speed 2] [--stale 1]\n"
                 "       [--keep-rear-end] [--threshold 1.5] [--cell 0] [--quiet]\n"
                 "       [--ttc-events-out f] [--ttc-cell 0]\n"
                 "       [--heat-out f] [--heat-cell 0.5] [--heat-tau 0] [--heat-tile 32]\n");
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) usage(); return argv[++i]; };
        if (s == "--threads") a.threads = std::atoi(next());
        else if (s == "--events-out") a.events_out = next();
        else if (s == "--timings-out") a.timings_out = next();
        else if (s == "--window") a.kin.window = std::atoi(next());
        else if (s == "--min-points") a.kin.min_points = std::atoi(next());
        else if (s == "--history") a.history = std::atof(next());
        else if (s == "--min-speed") a.min_speed = std::atof(next());
        else if (s == "--cell") a.cell = std::atof(next());
        else if (s == "--ttc-events-out") a.ttc_out = next();
        else if (s == "--ttc-cell") a.ttc_cell = std::atof(next());
        else if (s == "--heat-out") a.heat_out = next();
        else if (s == "--heat-cell") a.heat_cell = std::atof(next());
        else if (s == "--heat-tau") a.heat_tau = std::atof(next());
        else if (s == "--heat-tile") a.heat_tile = std::atoi(next());
        else if (s == "--stale") a.stale = std::atof(next());
        else if (s == "--threshold") a.threshold = std::atof(next());
        else if (s == "--keep-rear-end") a.keep_rear_end = true;
        else if (s == "--quiet") a.quiet = true;
        else if (!s.empty() && s[0] == '-') usage();
        else a.tracks = s;
    }
    if (a.tracks.empty()) usage();
    a.kin.stale_after = a.stale;
    return a;
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(q * (v.size() - 1) + 0.5));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

double sum(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse(argc, argv);
#ifdef _OPENMP
        if (args.threads > 0) omp_set_num_threads(args.threads);
        const int threads = omp_get_max_threads();
#else
        const int threads = 1;
#endif
        const Tracks tr = load_tracks_bin(args.tracks);
        const auto frames = frame_ranges(tr);
        if (args.min_speed < 0) args.min_speed = tr.meters ? 2.0 : 0.0;

        KinematicsEstimator kin(args.kin);
        PETParams pp;
        pp.history_s = args.history;
        pp.min_speed = args.min_speed;
        pp.grid_cell = args.cell;
        pp.stale_after = args.stale;
        pp.fps = tr.fps;
        pp.keep_rear_end = args.keep_rear_end;
        PETDetector pet(pp);
        const bool do_ttc = !args.ttc_out.empty();
        TTCParams tp;
        tp.min_speed = args.min_speed;
        tp.grid_cell = args.ttc_cell;
        TTCDetector ttc(tp);
        const bool do_heat = !args.heat_out.empty();
        Heatmap heat(do_heat ? Raster::covering(tr.x.data(), tr.y.data(), tr.size(), args.heat_cell) : Raster{},
                     args.heat_tau, tp.pedestrian_class, args.heat_tile);
        std::vector<double> speed;

        KinematicState st;
        std::vector<double> kin_ms, pet_ms, ttc_ms, heat_ms;
        kin_ms.reserve(frames.size());
        pet_ms.reserve(frames.size());

        const auto wall0 = Clock::now();
        for (const FrameRange& f : frames) {
            const size_t n = f.end - f.begin;
            const auto t0 = Clock::now();
            kin.update(f.t, &tr.track_id[f.begin], &tr.x[f.begin], &tr.y[f.begin], n, st);
            const auto t1 = Clock::now();
            pet.update(f.t, st.track_id.data(), st.x.data(), st.y.data(), st.vx.data(), st.vy.data(),
                       st.valid.data(), n);
            const auto t2 = Clock::now();
            if (do_ttc)
                ttc.update(f.t, st.track_id.data(), st.x.data(), st.y.data(), st.vx.data(), st.vy.data(),
                           st.ax.data(), st.ay.data(), st.valid.data(), &tr.cls[f.begin], &tr.w[f.begin],
                           &tr.h[f.begin], &tr.angle[f.begin], n);
            const auto t3 = Clock::now();
            if (do_heat) {
                speed.resize(n);
                for (size_t i = 0; i < n; ++i) speed[i] = std::hypot(st.vx[i], st.vy[i]);
                heat.update(f.t, 1.0 / tr.fps, &tr.x[f.begin], &tr.y[f.begin], &tr.w[f.begin], &tr.h[f.begin],
                            &tr.angle[f.begin], &tr.cls[f.begin], speed.data(), st.valid.data(), n);
            }
            heat_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t3).count());
            kin_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            pet_ms.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
            ttc_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
        }
        const double wall_s = std::chrono::duration<double>(Clock::now() - wall0).count();

        std::vector<double> total(kin_ms.size());
        for (size_t i = 0; i < total.size(); ++i) total[i] = kin_ms[i] + pet_ms[i] + ttc_ms[i] + heat_ms[i];

        const auto& ev = pet.events();
        size_t conflicts = 0;
        for (const auto& e : ev) conflicts += e.pet < args.threshold;

        if (!args.quiet) {
            std::printf("tsa_cpu: %s, threads %d\n", args.tracks.c_str(), threads);
            std::printf("frames %zu, observations %zu, mean vehicles/frame %.1f\n", frames.size(), tr.size(),
                        frames.empty() ? 0.0 : double(tr.size()) / frames.size());
            std::printf("%-12s %10s %8s %8s\n", "stage", "median ms", "p95 ms", "total s");
            std::printf("%-12s %10.3f %8.3f %8.2f\n", "kinematics", percentile(kin_ms, 0.5), percentile(kin_ms, 0.95), sum(kin_ms) / 1e3);
            std::printf("%-12s %10.3f %8.3f %8.2f\n", "pet", percentile(pet_ms, 0.5), percentile(pet_ms, 0.95), sum(pet_ms) / 1e3);
            if (do_ttc)
                std::printf("%-12s %10.3f %8.3f %8.2f\n", "ttc", percentile(ttc_ms, 0.5), percentile(ttc_ms, 0.95), sum(ttc_ms) / 1e3);
            if (do_heat)
                std::printf("%-12s %10.3f %8.3f %8.2f   (raster %d x %d, cell %.2f)\n", "heatmap", percentile(heat_ms, 0.5),
                            percentile(heat_ms, 0.95), sum(heat_ms) / 1e3, heat.raster().W, heat.raster().H, heat.raster().cell);
            std::printf("%-12s %10.3f %8.3f %8.2f\n", "analytics", percentile(total, 0.5), percentile(total, 0.95), sum(total) / 1e3);
            std::printf("segment pair tests: %llu (%.1f M/s)\n", static_cast<unsigned long long>(pet.pair_tests()),
                        pet.pair_tests() / std::max(sum(pet_ms), 1e-9) / 1e3);
            std::printf("PET events: %zu  (conflicts < %.2fs: %zu)\n", ev.size(), args.threshold, conflicts);
            if (do_ttc) {
                size_t tc = 0;
                for (const auto& e : ttc.events()) tc += e.ttc < args.threshold;
                std::printf("TTC events: %zu  (conflicts < %.2fs: %zu), pairs evaluated %llu\n", ttc.events().size(),
                            args.threshold, tc, static_cast<unsigned long long>(ttc.pair_tests()));
            }
        }
        // Summary line in a format scripts can read
        std::printf("SUMMARY threads=%d frames=%zu kin_median_ms=%.6f pet_median_ms=%.6f total_median_ms=%.6f "
                    "kin_total_s=%.6f pet_total_s=%.6f wall_s=%.6f pair_tests=%llu events=%zu "
                    "ttc_median_ms=%.6f ttc_events=%zu heat_median_ms=%.6f\n",
                    threads, frames.size(), percentile(kin_ms, 0.5), percentile(pet_ms, 0.5), percentile(total, 0.5),
                    sum(kin_ms) / 1e3, sum(pet_ms) / 1e3, wall_s,
                    static_cast<unsigned long long>(pet.pair_tests()), ev.size(), percentile(ttc_ms, 0.5),
                    ttc.events().size(), percentile(heat_ms, 0.5));

        if (!args.events_out.empty()) {
            FILE* f = std::fopen(args.events_out.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + args.events_out);
            std::fprintf(f, "a,b,pet,t_a,t_b,x,y,angle_deg,conflict_type,t_detected\n");
            for (const auto& e : ev)
                std::fprintf(f, "%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%s,%.17g\n", e.a, e.b, e.pet, e.t_a,
                             e.t_b, e.x, e.y, e.angle_deg, conflict_name(e.type), e.t_detected);
            std::fclose(f);
        }
        if (do_ttc) {
            FILE* f = std::fopen(args.ttc_out.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + args.ttc_out);
            std::fprintf(f, "follower,leader,ttc,t,x,y,gap,closing,t_start,t_end\n");
            for (const auto& e : ttc.events())
                std::fprintf(f, "%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", e.follower, e.leader, e.ttc,
                             e.t, e.x, e.y, e.gap, e.closing, e.t_start, e.t_end);
            std::fclose(f);
        }
        if (do_heat) {
            // Layers as they look at the last frame (with fading). Header: "TSAH", int32 W, H,
            // float64 x0, y0, cell, tau, t; then float64 [3][H][W] (occupancy, moving, speed)
            const Raster& r = heat.raster();
            const double t_end = frames.empty() ? 0.0 : frames.back().t;
            const std::vector<double> v = heat.values(t_end);
            FILE* f = std::fopen(args.heat_out.c_str(), "wb");
            if (!f) throw std::runtime_error("cannot write " + args.heat_out);
            const int32_t wh[2] = {r.W, r.H};
            const double hdr[5] = {r.x0, r.y0, r.cell, args.heat_tau, t_end};
            std::fwrite("TSAH", 1, 4, f);
            std::fwrite(wh, sizeof(int32_t), 2, f);
            std::fwrite(hdr, sizeof(double), 5, f);
            std::fwrite(v.data(), sizeof(double), v.size(), f);
            std::fclose(f);
        }
        if (!args.timings_out.empty()) {
            FILE* f = std::fopen(args.timings_out.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + args.timings_out);
            std::fprintf(f, "frame,n_obs,kinematics_ms,pet_ms\n");
            for (size_t i = 0; i < frames.size(); ++i)
                std::fprintf(f, "%d,%zu,%.6f,%.6f\n", frames[i].frame, frames[i].end - frames[i].begin, kin_ms[i], pet_ms[i]);
            std::fclose(f);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
