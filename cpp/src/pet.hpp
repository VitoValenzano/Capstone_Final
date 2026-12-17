// PET detector that runs frame by frame. Same algorithm as tsa/pet.py (that
// file explains why it works this way), just with the data laid out to be fast
// and easy to move to CUDA.
//
// Layout: each track slot has a ring buffer of its last `history_s` seconds of
// path segments, stored as one array per field (t0[], t1[], x0[], ...). Testing
// a new segment against all the stored ones is then just a straight loop over a
// few arrays, which the compiler can turn into SIMD instructions.
//
// Threads (OpenMP): each new segment in the frame gets tested on its own, so
// the test loop is split across threads. Hits are rare, so each thread just
// collects its own, and then they're sorted and recorded one at a time in the
// same order one thread would have found them. So the output is the same for
// any number of threads.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "slot_map.hpp"

namespace tsa {

enum class ConflictType : uint8_t { RearEnd = 0, LaneChange = 1, Crossing = 2 };
const char* conflict_name(ConflictType c);
ConflictType classify_angle(double angle_deg);

struct PETEvent {
    int32_t a, b;          // a went through the conflict point first
    double  pet, t_a, t_b, x, y, angle_deg;
    ConflictType type;
    double  t_detected;
};

struct PETParams {
    double history_s = 5.0;
    double min_speed = 2.0;
    double stale_after = 1.0;
    double fps = 30.0;     // used to size each track's ring buffer
    bool keep_rear_end = false, keep_lane_change = true, keep_crossing = true;
    // > 0: only test segments that share a cell of a spatial grid with this cell
    // size (same units as positions). 0: brute force, every pair. Same results
    double grid_cell = 0.0;
};

class PETDetector {
public:
    explicit PETDetector(PETParams p);

    // Add one frame of smoothed states. Returns how many new events there were
    size_t update(double t, const int32_t* ids, const double* xs, const double* ys,
                  const double* vxs, const double* vys, const uint8_t* valid, size_t n);

    const std::vector<PETEvent>& events() const { return events_; }
    uint64_t pair_tests() const { return pair_tests_; }   // how many segment pairs got tested so far

private:
    struct Seg { int32_t tid, slot; double t0, t1, x0, y0, x1, y1, vx, vy; };
    struct Hit {
        int32_t k;           // which new segment
        uint64_t order;      // order it was found in, so they can be replayed in the same order
        double s, u;         // where along each segment they cross
        Seg other;
    };
    struct PairKey {
        int32_t lo, hi; uint8_t type;
        bool operator==(const PairKey& o) const { return lo == o.lo && hi == o.hi && type == o.type; }
    };
    struct PairKeyHash {
        size_t operator()(const PairKey& k) const {
            uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.lo)) << 32) ^ static_cast<uint32_t>(k.hi);
            return std::hash<uint64_t>()(h * 31 + k.type);
        }
    };

    void ensure_capacity();
    void find_hits(std::vector<Hit>& hits);
    void find_hits_grid(std::vector<Hit>& hits);
    void build_grid();
    void sort_hits(std::vector<Hit>& hits);
    void process_hit(const Hit& h);
    bool record(const PETEvent& ev);
    void prune(double t);
    bool keep(ConflictType c) const;

    PETParams p_;
    int cap_;                       // most segments a slot can hold
    SlotMap slots_;
    // Segment ring buffers, segment (slot, i) is at slot*cap_ + i
    std::vector<double> t0_, t1_, x0_, y0_, x1_, y1_, vx_, vy_;
    std::vector<int32_t> head_, count_;
    // Last position for each slot (to make the next segment from)
    std::vector<uint8_t> has_last_;
    std::vector<double> last_t_, last_x_, last_y_;

    std::vector<Seg> new_segs_;          // this frame's new segments
    std::vector<int32_t> active_;        // slots that have segments (before this frame's get added)
    void size_thread_buffers();
    std::vector<std::vector<Hit>> thread_hits_;
    std::vector<uint64_t> thread_tests_;

    // Spatial grid of this frame's new segments (only used in grid mode)
    std::vector<double> gminx_, gminy_, gmaxx_, gmaxy_;   // box around each new segment
    std::vector<int32_t> bucket_start_, bucket_fill_, grid_entries_;
    uint32_t grid_mask_ = 0;

    std::vector<PETEvent> events_;
    std::unordered_map<PairKey, size_t, PairKeyHash> pair_event_;   // -> index in events_
    uint64_t pair_tests_ = 0;
};

}  // namespace tsa
