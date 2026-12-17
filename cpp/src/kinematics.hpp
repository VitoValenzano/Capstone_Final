// Smoothing with a curve fit over past frames: position, velocity and
// acceleration for each track. Same as tsa/kinematics.py, which explains why
// it's done this way.
#pragma once

#include <cstdint>
#include <vector>

#include "slot_map.hpp"

namespace tsa {

struct KinematicsParams {
    int    window = 15;        // points per fit
    int    min_points = 5;     // below this the track is "not valid yet"
    double stale_after = 1.0;  // seconds without being seen before a track is dropped
};

// One entry per vehicle in the frame, in the same order as the input
struct KinematicState {
    std::vector<int32_t> track_id;
    std::vector<double>  x, y, vx, vy, ax, ay;
    std::vector<int32_t> n_points;
    std::vector<uint8_t> valid;
    void resize(size_t n);
};

struct FitResult { double x, y, vx, vy, ax, ay; };

// Least squares curve (degree 0..2) through k points, evaluated at t_eval.
// Solved from running sums, with time rescaled to [-1, 0] so the 3x3 system
// doesn't lose precision (this matters once it runs in float on the GPU).
// The order of the points doesn't matter, so ring buffers can be passed in
// as they are.
FitResult fit_local_poly(const double* ts, const double* xs, const double* ys, int k,
                         double t_eval, int degree);

class KinematicsEstimator {
public:
    explicit KinematicsEstimator(KinematicsParams p = {});
    void update(double t, const int32_t* ids, const float* xs, const float* ys, size_t n,
                KinematicState& out);
    size_t n_tracks() const { return slots_.active(); }

private:
    void ensure_capacity();
    void prune(double t);

    KinematicsParams p_;
    SlotMap slots_;
    // Ring buffer of the last `window` points for each slot: point (slot, i) is at slot*window + i
    std::vector<double> ht_, hx_, hy_;
    std::vector<int32_t> next_, count_;   // where to write next and how full it is, per slot
    std::vector<double> last_seen_;
};

}  // namespace tsa
