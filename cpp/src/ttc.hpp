// Rear-end time to collision. Same as tsa/ttc.py: same math, same events
// (that file explains what gets measured and why each rule is there).
//
// Two ways to find pairs, which give the same results:
//   * brute force: every pair of vehicles in the frame, both ways around;
//   * spatial hash grid (grid_cell > 0): each vehicle only looks at vehicles
//     within a radius that's guaranteed to include every pair that could count:
//       r_a = (len_a + wid_a)/2 + max(len + wid)/2 + (speed_a + max speed) * ttc_max
//     (a pair that counts has gap <= closing * ttc_max, closing <= the two
//     speeds added up, and sideways offset <= half the two widths added up).
// Unlike PET there's no history, TTC only looks at the current frame, so the
// grid holds points (one cell per vehicle) instead of segments.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace tsa {

struct TTCParams {
    double ttc_max = 3.0;
    double max_angle = 30.0;       // degrees between the leader's and follower's directions
    double min_speed = 2.0;
    double a_max = 8.0;            // acceleration over this means the track jumped
    double encounter_gap = 1.0;
    int pedestrian_class = 0;
    double grid_cell = 0.0;        // > 0: spatial grid, 0: brute force
};

struct TTCEvent {
    int32_t follower, leader;
    double ttc, t, x, y, gap, closing, t_start, t_end;
};

class TTCDetector {
public:
    explicit TTCDetector(TTCParams p);

    // One frame: smoothed state (x .. valid) and raw boxes (cls, w, h, angle) of
    // the same vehicles, in the same order. Returns how many new events there were
    size_t update(double t, const int32_t* ids, const double* x, const double* y, const double* vx,
                  const double* vy, const double* ax, const double* ay, const uint8_t* valid, const int16_t* cls,
                  const float* w, const float* h, const float* angle, size_t n);

    const std::vector<TTCEvent>& events() const { return events_; }
    uint64_t pair_tests() const { return pair_tests_; }   // how many pairs got checked (each way counts)

private:
    struct Hit { int32_t f, l; double ttc, gap, c; };

    bool eval(int i, int j, double& ttc, double& gap, double& c) const;   // i follows j?
    void test_pair(int a, int b, std::vector<Hit>& out, uint64_t& tests) const;
    void find_brute(std::vector<Hit>& hits);
    void find_grid(std::vector<Hit>& hits);
    void record(double t, const Hit& h);

    TTCParams p_;
    double cos_max_;

    // This frame, one array per field (index = order in the input)
    std::vector<int32_t> id_;
    std::vector<double> x_, y_, vx_, vy_, len_, wid_, ux_, uy_, speed_;
    std::vector<uint8_t> ok_;

    // Grid (one point per vehicle)
    std::vector<int32_t> cx_, cy_, bucket_start_, bucket_fill_, entries_;
    uint32_t mask_ = 0;

    void size_thread_buffers();

    std::vector<std::vector<Hit>> thread_hits_;
    std::vector<uint64_t> thread_tests_;
    std::vector<TTCEvent> events_;
    std::unordered_map<uint64_t, size_t> open_;   // (follower, leader) -> index of its newest event
    uint64_t pair_tests_ = 0;
};

}  // namespace tsa
