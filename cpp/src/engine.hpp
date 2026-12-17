// The whole analytics pipeline for one frame: kinematics -> PET -> rear-end TTC -> heatmap.
//
// Engine is what the dashboard (through the tsa_native Python module) and
// anything else uses, no matter which backend is behind it:
//   make_cpu_engine  C++ version (OpenMP), cpp/src/engine.cpp
//   make_gpu_engine  CUDA, data stays on the GPU between stages, cuda/src/engine_gpu.cu
// This header has no CUDA types in it, so code that just calls engines can be
// built with the normal C++ compiler.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "heatmap.hpp"
#include "kinematics.hpp"
#include "pet.hpp"
#include "ttc.hpp"

namespace tsa {

struct EngineParams {
    KinematicsParams kin;
    PETParams pet;            // pet.fps and pet.stale_after get used as they are
    TTCParams ttc;
    bool heatmap = true;
    Raster raster;            // heatmap grid (same units as positions)
    double heat_tau = 0.0;    // how fast the heatmap fades, seconds; 0 = never fades
    int threads = 0;          // CPU: OpenMP threads, 0 = all
    int max_obs = 4096;       // GPU: most vehicles in one frame
    int slot_capacity = 16384;  // GPU: most tracks at once
};

// Results of the last update(), one per vehicle in input order, plus timings
struct EngineFrame {
    std::vector<double> vx, vy, ax, ay;
    std::vector<uint8_t> valid;
    double total_ms = 0;      // how long update() took, timed on the CPU
    double kin_ms = 0, pet_ms = 0, ttc_ms = 0, heat_ms = 0;   // CPU: time per stage, GPU: kernel time per stage
};

class Engine {
public:
    virtual ~Engine() = default;
    // One frame. x, y are positions; w, h, angle are the rotated box; cls is the class
    virtual void update(double t, size_t n, const int32_t* ids, const float* x, const float* y, const float* w,
                        const float* h, const float* angle, const int16_t* cls) = 0;
    virtual const EngineFrame& frame() const = 0;
    virtual const std::vector<PETEvent>& pet_events() const = 0;
    virtual const std::vector<TTCEvent>& ttc_events() const = 0;
    // Heatmap layers [3][H][W] (occupancy, moving, speed) at time t, with fading
    virtual std::vector<double> heatmap(double t) = 0;
    virtual const EngineParams& params() const = 0;
    virtual std::string name() const = 0;
};

std::unique_ptr<Engine> make_cpu_engine(const EngineParams& p);
// double_precision = false: float kernels (the fast one), true: double (matches C++)
std::unique_ptr<Engine> make_gpu_engine(const EngineParams& p, bool double_precision);

}  // namespace tsa
