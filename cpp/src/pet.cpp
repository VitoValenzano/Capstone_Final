#include "pet.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tsa {

namespace {
constexpr double kEps = 1e-12;
constexpr double kRearEndMaxDeg = 30.0;
constexpr double kCrossingMinDeg = 85.0;
constexpr double kRadToDeg = 57.29577951308232;

// Segment p0->p1 vs q0->q1. Same math and same [0, 1) ranges as
// intersect_one_to_many() in pet.py.
//
// Skipping the division: almost every test is a miss, and two divisions per
// test were the slowest part of the loop. With s = sn/denom,
//   0 <= s < 1   is the same as   0 <= sn < denom      if denom > 0
//                                 denom < sn <= 0      if denom < 0
// (same for u), so it only has to divide for real hits.
inline bool in_unit(double num, double denom) {
    return denom > 0.0 ? (num >= 0.0 && num < denom) : (num <= 0.0 && num > denom);
}

inline bool intersect(double px0, double py0, double rx, double ry,
                      double qx0, double qy0, double qx1, double qy1, double& s, double& u) {
    const double qx = qx1 - qx0, qy = qy1 - qy0;
    const double denom = rx * qy - ry * qx;
    if (std::fabs(denom) <= kEps) return false;      // parallel, or on the same line
    const double wx = qx0 - px0, wy = qy0 - py0;
    const double sn = wx * qy - wy * qx;
    const double un = wx * ry - wy * rx;
    if (!in_unit(sn, denom) || !in_unit(un, denom)) return false;
    s = sn / denom;
    u = un / denom;
    // Catch the rare case where sn < denom but sn/denom rounds to 1.0, so the
    // result still matches the Python version exactly
    return s < 1.0 && u < 1.0;
}

// Spatial hash grid. Cells are (floor(x/c), floor(y/c)), and a hash squeezes
// those (unlimited) cell coordinates into a table with a power of two buckets.
// Two cells can end up in the same bucket (a collision). That just adds extra
// candidates that the exact checks below throw out, so collisions cost some
// time but never give wrong answers.
inline int32_t cell_of(double v, double inv_cell) { return static_cast<int32_t>(std::floor(v * inv_cell)); }
inline uint32_t cell_hash(int32_t cx, int32_t cy, uint32_t mask) {
    return ((static_cast<uint32_t>(cx) * 73856093u) ^ (static_cast<uint32_t>(cy) * 19349663u)) & mask;
}

inline double angle_between(double ax, double ay, double bx, double by) {
    const double n = std::hypot(ax, ay) * std::hypot(bx, by);
    if (n < kEps) return 0.0;
    const double c = std::clamp((ax * bx + ay * by) / n, -1.0, 1.0);
    return std::acos(c) * kRadToDeg;
}
}  // namespace

const char* conflict_name(ConflictType c) {
    switch (c) {
        case ConflictType::RearEnd: return "rear_end";
        case ConflictType::LaneChange: return "lane_change";
        default: return "crossing";
    }
}

ConflictType classify_angle(double angle_deg) {
    if (angle_deg < kRearEndMaxDeg) return ConflictType::RearEnd;
    if (angle_deg > kCrossingMinDeg) return ConflictType::Crossing;
    return ConflictType::LaneChange;
}

PETDetector::PETDetector(PETParams p) : p_(p) {
    // A track adds at most one segment per frame and segments are kept while
    // t1 >= t - history, so there are never more than floor(history * fps) + 2
    cap_ = static_cast<int>(std::floor(p_.history_s * p_.fps)) + 4;
#ifdef _OPENMP
    thread_hits_.resize(omp_get_max_threads());
#else
    thread_hits_.resize(1);
#endif
    thread_tests_.resize(thread_hits_.size());
}

bool PETDetector::keep(ConflictType c) const {
    switch (c) {
        case ConflictType::RearEnd: return p_.keep_rear_end;
        case ConflictType::LaneChange: return p_.keep_lane_change;
        default: return p_.keep_crossing;
    }
}

void PETDetector::ensure_capacity() {
    const size_t slots = slots_.capacity();
    if (head_.size() >= slots) return;
    const size_t grow = std::max(slots, head_.size() * 2);
    for (auto* v : {&t0_, &t1_, &x0_, &y0_, &x1_, &y1_, &vx_, &vy_}) v->resize(grow * cap_);
    head_.resize(grow, 0);
    count_.resize(grow, 0);
    has_last_.resize(grow, 0);
    last_t_.resize(grow); last_x_.resize(grow); last_y_.resize(grow);
}

size_t PETDetector::update(double t, const int32_t* ids, const double* xs, const double* ys,
                           const double* vxs, const double* vys, const uint8_t* valid, size_t n) {
    // 1. Make this frame's new segments (last position -> current one)
    new_segs_.clear();
    for (size_t i = 0; i < n; ++i) {
        bool created = false;
        const int32_t s = slots_.acquire(ids[i], created);
        ensure_capacity();
        if (created) { head_[s] = 0; count_[s] = 0; has_last_[s] = 0; }

        const bool had = has_last_[s] != 0;
        const double pt = last_t_[s], px = last_x_[s], py = last_y_[s];
        has_last_[s] = 1;
        last_t_[s] = t; last_x_[s] = xs[i]; last_y_[s] = ys[i];
        // Skip if it's the first time we see it, the smoothing isn't ready yet, or it's (almost) stopped
        if (!had || !valid[i] || std::hypot(vxs[i], vys[i]) < p_.min_speed) continue;
        new_segs_.push_back({ids[i], s, pt, t, px, py, xs[i], ys[i], vxs[i], vys[i]});
    }

    // 2. Slots that have history (stored before this frame)
    active_.clear();
    uint64_t stored_total = 0;
    for (size_t s = 0; s < head_.size() && s < slots_.capacity(); ++s)
        if (count_[s] > 0) { active_.push_back(static_cast<int32_t>(s)); stored_total += count_[s]; }

    // 3. Test (on all threads), then record them in a fixed order (one thread)
    std::vector<Hit> hits;
    if (p_.grid_cell > 0) {
        find_hits_grid(hits);              // keeps its own test count
    } else {
        find_hits(hits);
        for (const Seg& g : new_segs_) {   // only counting for the benchmarks
            const int32_t own = g.slot < static_cast<int32_t>(count_.size()) ? count_[g.slot] : 0;
            pair_tests_ += stored_total - own;
        }
        pair_tests_ += new_segs_.size() * (new_segs_.empty() ? 0 : new_segs_.size() - 1) / 2;
    }

    const size_t before = events_.size();
    for (const Hit& h : hits) process_hit(h);
    const size_t created = events_.size() - before;   // (replaced events don't count)

    // 4. Add the new segments to their slots' ring buffers
    for (const Seg& g : new_segs_) {
        const int32_t s = g.slot;
        if (count_[s] == cap_)
            throw std::runtime_error("PET ring buffer overflow: frame timestamps inconsistent with fps=" +
                                     std::to_string(p_.fps));
        const size_t idx = static_cast<size_t>(s) * cap_ + (head_[s] + count_[s]) % cap_;
        t0_[idx] = g.t0; t1_[idx] = g.t1;
        x0_[idx] = g.x0; y0_[idx] = g.y0; x1_[idx] = g.x1; y1_[idx] = g.y1;
        vx_[idx] = g.vx; vy_[idx] = g.vy;
        ++count_[s];
    }

    // 5. Forget old segments and tracks that left
    prune(t);
    return created;
}

// One hit list per OpenMP thread, sized for however many threads there are
// RIGHT NOW. The caller (or a library loaded later, like ultralytics, which
// sets OMP_NUM_THREADS=1) can change it after this object was made
void PETDetector::size_thread_buffers() {
#ifdef _OPENMP
    const size_t n = static_cast<size_t>(omp_get_max_threads());
#else
    const size_t n = 1;
#endif
    if (thread_hits_.size() < n) {
        thread_hits_.resize(n);
        thread_tests_.resize(n);
    }
}

void PETDetector::find_hits(std::vector<Hit>& hits) {
    size_thread_buffers();
    const int K = static_cast<int>(new_segs_.size());
    for (auto& v : thread_hits_) v.clear();

#pragma omp parallel for schedule(dynamic, 8)
    for (int k = 0; k < K; ++k) {
#ifdef _OPENMP
        std::vector<Hit>& out = thread_hits_[omp_get_thread_num()];
#else
        std::vector<Hit>& out = thread_hits_[0];
#endif
        const Seg& g = new_segs_[k];
        const double rx = g.x1 - g.x0, ry = g.y1 - g.y0;
        double s, u;

        // a) against the stored history of every other track
        for (size_t ai = 0; ai < active_.size(); ++ai) {
            const int32_t slot = active_[ai];
            if (slot == g.slot) continue;        // a track can't conflict with itself
            const size_t base = static_cast<size_t>(slot) * cap_;
            const int h = head_[slot], c = count_[slot];
            // The ring buffer is at most two straight runs: [h, h+first) and
            // [0, c-first). Looping over them directly means no modulo (which is
            // an integer division) for every candidate in the busiest loop
            const int first = std::min(c, cap_ - h);
            for (int run = 0; run < 2; ++run) {
                const size_t start = base + (run == 0 ? h : 0);
                const int len = run == 0 ? first : c - first;
                const int order_offset = run == 0 ? 0 : first;
                for (int i = 0; i < len; ++i) {
                    const size_t idx = start + i;
                    if (intersect(g.x0, g.y0, rx, ry, x0_[idx], y0_[idx], x1_[idx], y1_[idx], s, u)) {
                        Seg o{slots_.id_of(slot), slot, t0_[idx], t1_[idx], x0_[idx], y0_[idx],
                              x1_[idx], y1_[idx], vx_[idx], vy_[idx]};
                        out.push_back({k, (static_cast<uint64_t>(ai) << 24) | static_cast<uint64_t>(i + order_offset),
                                       s, u, o});
                    }
                }
            }
        }
        // b) against the new segments before this one in this frame (each pair once)
        for (int j = 0; j < k; ++j) {
            const Seg& o = new_segs_[j];
            if (o.slot == g.slot) continue;
            if (intersect(g.x0, g.y0, rx, ry, o.x0, o.y0, o.x1, o.y1, s, u))
                out.push_back({k, (uint64_t(1) << 62) + static_cast<uint64_t>(j), s, u, o});
        }
    }

    sort_hits(hits);
}

void PETDetector::sort_hits(std::vector<Hit>& hits) {
    for (auto& v : thread_hits_) hits.insert(hits.end(), v.begin(), v.end());
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
        return a.k != b.k ? a.k < b.k : a.order < b.order;
    });
    // The grid can report a pair twice when one segment covers two cells that
    // land in the same bucket. The copies are identical so just keep one
    hits.erase(std::unique(hits.begin(), hits.end(),
                           [](const Hit& a, const Hit& b) { return a.k == b.k && a.order == b.order; }),
               hits.end());
}

// ---- spatial grid ------------------------------------------------------------
// The grid is made from this frame's NEW segments (only a few) and every STORED
// segment (history, about 150x more) looks itself up in it. Rebuilding a grid
// of the big set every frame would take longer than just going through it once.
//
// Why it never misses a pair: two segments that cross share a point, so the
// boxes around them overlap and that point is in a cell both boxes cover. Each
// new segment goes into every cell its box covers, and each stored segment
// checks every cell its box covers, so every crossing pair meets in at least
// one cell. To test each pair only once, a pair only gets tested in ONE cell:
// the one with the lower-left corner of where the two boxes overlap. That
// corner is inside both boxes, so both segments cover its cell.
void PETDetector::build_grid() {
    const size_t K = new_segs_.size();
    const double inv = 1.0 / p_.grid_cell;
    uint32_t T = 1024;
    while (T < 4 * K) T <<= 1;
    grid_mask_ = T - 1;
    gminx_.resize(K); gminy_.resize(K); gmaxx_.resize(K); gmaxy_.resize(K);
    bucket_start_.assign(size_t(T) + 1, 0);
    // Sort by bucket with a counting sort: count, prefix sum, fill
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t k = 0; k < K; ++k) {
            const Seg& g = new_segs_[k];
            if (pass == 0) {
                gminx_[k] = std::min(g.x0, g.x1); gmaxx_[k] = std::max(g.x0, g.x1);
                gminy_[k] = std::min(g.y0, g.y1); gmaxy_[k] = std::max(g.y0, g.y1);
            }
            const int32_t cx0 = cell_of(gminx_[k], inv), cx1 = cell_of(gmaxx_[k], inv);
            const int32_t cy0 = cell_of(gminy_[k], inv), cy1 = cell_of(gmaxy_[k], inv);
            for (int32_t cy = cy0; cy <= cy1; ++cy)
                for (int32_t cx = cx0; cx <= cx1; ++cx) {
                    const uint32_t h = cell_hash(cx, cy, grid_mask_);
                    if (pass == 0) ++bucket_start_[h + 1];
                    else grid_entries_[bucket_fill_[h]++] = static_cast<int32_t>(k);
                }
        }
        if (pass == 0) {
            for (uint32_t h = 0; h < T; ++h) bucket_start_[h + 1] += bucket_start_[h];
            grid_entries_.resize(bucket_start_[T]);
            bucket_fill_.assign(bucket_start_.begin(), bucket_start_.end() - 1);
        }
    }
}

void PETDetector::find_hits_grid(std::vector<Hit>& hits) {
    size_thread_buffers();
    build_grid();
    const double inv = 1.0 / p_.grid_cell;
    for (auto& v : thread_hits_) v.clear();
    for (auto& c : thread_tests_) c = 0;
    const int A = static_cast<int>(active_.size());
    const int K = static_cast<int>(new_segs_.size());

    // Go through segment q's cells and test it against the new segments in them.
    // k_min: only new segments with index > k_min (for new vs new pairs, j < k)
    auto query = [&](double qx0, double qy0, double qx1, double qy1, int32_t qslot, int k_min, uint64_t order_base,
                     uint64_t order, const Seg& qseg, std::vector<Hit>& out, uint64_t& tests) {
        const double qminx = std::min(qx0, qx1), qmaxx = std::max(qx0, qx1);
        const double qminy = std::min(qy0, qy1), qmaxy = std::max(qy0, qy1);
        const int32_t cx0 = cell_of(qminx, inv), cx1 = cell_of(qmaxx, inv);
        const int32_t cy0 = cell_of(qminy, inv), cy1 = cell_of(qmaxy, inv);
        for (int32_t cy = cy0; cy <= cy1; ++cy)
            for (int32_t cx = cx0; cx <= cx1; ++cx) {
                const uint32_t h = cell_hash(cx, cy, grid_mask_);
                for (int32_t e = bucket_start_[h]; e < bucket_start_[h + 1]; ++e) {
                    const int k = grid_entries_[e];
                    if (k <= k_min) continue;
                    const Seg& g = new_segs_[k];
                    if (g.slot == qslot) continue;
                    // Boxes have to overlap (quick way to throw out collisions and neighbors)
                    if (gminx_[k] > qmaxx || qminx > gmaxx_[k] || gminy_[k] > qmaxy || qminy > gmaxy_[k]) continue;
                    // Only test the pair in the cell with the overlap's lower-left corner
                    if (cell_of(std::max(gminx_[k], qminx), inv) != cx || cell_of(std::max(gminy_[k], qminy), inv) != cy)
                        continue;
                    ++tests;
                    double s, u;
                    if (intersect(g.x0, g.y0, g.x1 - g.x0, g.y1 - g.y0, qx0, qy0, qx1, qy1, s, u))
                        out.push_back({k, order_base + order, s, u, qseg});
                }
            }
    };

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tn = omp_get_thread_num();
#else
        const int tn = 0;
#endif
        std::vector<Hit>& out = thread_hits_[tn];
        uint64_t& tests = thread_tests_[tn];
        // a) stored segments of every track
#pragma omp for schedule(dynamic, 16) nowait
        for (int ai = 0; ai < A; ++ai) {
            const int32_t slot = active_[ai];
            const size_t base = static_cast<size_t>(slot) * cap_;
            const int hd = head_[slot], c = count_[slot];
            const int first = std::min(c, cap_ - hd);
            const int32_t tid = slots_.id_of(slot);
            for (int run = 0; run < 2; ++run) {
                const size_t start = base + (run == 0 ? hd : 0);
                const int len = run == 0 ? first : c - first;
                const int order_offset = run == 0 ? 0 : first;
                for (int i = 0; i < len; ++i) {
                    const size_t idx = start + i;
                    const Seg q{tid, slot, t0_[idx], t1_[idx], x0_[idx], y0_[idx], x1_[idx], y1_[idx], vx_[idx], vy_[idx]};
                    query(q.x0, q.y0, q.x1, q.y1, slot, -1, static_cast<uint64_t>(ai) << 24,
                          static_cast<uint64_t>(i + order_offset), q, out, tests);
                }
            }
        }
        // b) this frame's new segments against the ones after them (pairs j < k)
#pragma omp for schedule(dynamic, 64)
        for (int j = 0; j < K; ++j) {
            const Seg& o = new_segs_[j];
            query(o.x0, o.y0, o.x1, o.y1, o.slot, j, uint64_t(1) << 62, static_cast<uint64_t>(j), o, out, tests);
        }
    }
    for (uint64_t c : thread_tests_) pair_tests_ += c;
    sort_hits(hits);
}

void PETDetector::process_hit(const Hit& h) {
    const Seg& g = new_segs_[h.k];
    const Seg& o = h.other;
    const double t_self = g.t0 + h.s * (g.t1 - g.t0);
    const double t_other = o.t0 + h.u * (o.t1 - o.t0);
    const double angle = angle_between(g.vx, g.vy, o.vx, o.vy);
    const ConflictType type = classify_angle(angle);
    if (!keep(type)) return;

    PETEvent ev;
    const bool self_first = t_self <= t_other;
    ev.a = self_first ? g.tid : o.tid;
    ev.b = self_first ? o.tid : g.tid;
    ev.pet = std::fabs(t_self - t_other);
    ev.t_a = std::min(t_self, t_other);
    ev.t_b = std::max(t_self, t_other);
    ev.x = g.x0 + h.s * (g.x1 - g.x0);
    ev.y = g.y0 + h.s * (g.y1 - g.y0);
    ev.angle_deg = angle;
    ev.type = type;
    ev.t_detected = ev.t_b;
    record(ev);
}

bool PETDetector::record(const PETEvent& ev) {
    // One event per (pair, type, encounter), the closest call (smallest PET) wins
    const PairKey key{std::min(ev.a, ev.b), std::max(ev.a, ev.b), static_cast<uint8_t>(ev.type)};
    auto it = pair_event_.find(key);
    if (it != pair_event_.end()) {
        PETEvent& old = events_[it->second];
        if (ev.t_detected - old.t_detected <= p_.history_s) {
            if (ev.pet < old.pet) old = ev;
            return false;
        }
    }
    events_.push_back(ev);
    pair_event_[key] = events_.size() - 1;
    return true;
}

void PETDetector::prune(double t) {
    const double horizon = t - p_.history_s;
    for (size_t s = 0; s < slots_.capacity(); ++s) {
        const int32_t slot = static_cast<int32_t>(s);
        if (slots_.id_of(slot) < 0) continue;
        while (count_[s] > 0 && t1_[s * cap_ + head_[s]] < horizon) {
            head_[s] = (head_[s] + 1) % cap_;
            --count_[s];
        }
        if (has_last_[s] && t - last_t_[s] > p_.stale_after) has_last_[s] = 0;
        // Segments stick around after the track is gone, since other vehicles
        // can still cross where it went. The slot is only freed once both are gone
        if (!has_last_[s] && count_[s] == 0) slots_.release(slot);
    }
}

}  // namespace tsa
