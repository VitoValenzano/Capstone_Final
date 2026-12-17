#include "ttc.hpp"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tsa {

namespace {
constexpr double kPi = 3.14159265358979323846;
inline int32_t cell_of(double v, double inv) { return static_cast<int32_t>(std::floor(v * inv)); }
inline uint32_t cell_hash(int32_t cx, int32_t cy, uint32_t mask) {
    return ((static_cast<uint32_t>(cx) * 73856093u) ^ (static_cast<uint32_t>(cy) * 19349663u)) & mask;
}
inline uint64_t pair_key(int32_t f, int32_t l) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(f)) << 32) | static_cast<uint32_t>(l);
}
}  // namespace

TTCDetector::TTCDetector(TTCParams p) : p_(p) {
    cos_max_ = std::cos(p_.max_angle * (kPi / 180.0));
#ifdef _OPENMP
    thread_hits_.resize(omp_get_max_threads());
#else
    thread_hits_.resize(1);
#endif
    thread_tests_.resize(thread_hits_.size());
}

// Same rules, and the math in the same order, as pair_ttc() in tsa/ttc.py
bool TTCDetector::eval(int i, int j, double& ttc, double& gap, double& c) const {
    if (!ok_[i] || !ok_[j]) return false;
    const double sf = speed_[i], sl = speed_[j];
    if (!(sf >= p_.min_speed)) return false;
    const double hx = vx_[i] / sf, hy = vy_[i] / sf;
    const double px = x_[j] - x_[i], py = y_[j] - y_[i];
    const double lon = px * hx + py * hy;
    if (!(lon > 0)) return false;
    gap = lon - 0.5 * (len_[i] + len_[j]);
    if (!(gap >= 0)) return false;
    const double half_w = 0.5 * (wid_[i] + wid_[j]);
    if (!(std::fabs(px * hy - py * hx) <= half_w)) return false;
    if (!(std::fabs(px * uy_[j] - py * ux_[j]) <= half_w)) return false;
    c = (vx_[i] - vx_[j]) * hx + (vy_[i] - vy_[j]) * hy;
    if (!(c > 0)) return false;
    ttc = gap / c;
    if (!(ttc <= p_.ttc_max)) return false;
    if (sl < p_.min_speed) return true;   // stopped leader, so a queue
    const double cos_ang = (vx_[i] * vx_[j] + vy_[i] * vy_[j]) / (sf * sl);
    return cos_ang > cos_max_;
}

// Pair {a, b}, either one can be the follower
void TTCDetector::test_pair(int a, int b, std::vector<Hit>& out, uint64_t& tests) const {
    double ttc, gap, c;
    tests += 2;
    if (eval(a, b, ttc, gap, c)) out.push_back({a, b, ttc, gap, c});
    if (eval(b, a, ttc, gap, c)) out.push_back({b, a, ttc, gap, c});
}

size_t TTCDetector::update(double t, const int32_t* ids, const double* x, const double* y, const double* vx,
                           const double* vy, const double* ax, const double* ay, const uint8_t* valid,
                           const int16_t* cls, const float* w, const float* h, const float* angle, size_t n) {
    id_.assign(ids, ids + n);
    x_.assign(x, x + n); y_.assign(y, y + n); vx_.assign(vx, vx + n); vy_.assign(vy, vy + n);
    len_.resize(n); wid_.resize(n); ux_.resize(n); uy_.resize(n); speed_.resize(n); ok_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        // box_geometry(): YOLO's rotated boxes measure w along `angle`
        const double wi = w[i], hi = h[i];
        const bool along_w = wi >= hi;
        const double a = along_w ? double(angle[i]) : double(angle[i]) + kPi / 2;
        len_[i] = along_w ? wi : hi;
        wid_[i] = along_w ? hi : wi;
        ux_[i] = std::cos(a);
        uy_[i] = std::sin(a);
        speed_[i] = std::hypot(vx[i], vy[i]);
        ok_[i] = valid[i] && cls[i] != p_.pedestrian_class && std::hypot(ax[i], ay[i]) <= p_.a_max;
    }

    std::vector<Hit> hits;
    if (p_.grid_cell > 0) find_grid(hits);
    else find_brute(hits);
    // Put them in a fixed order (threads finish in any order): by follower, then leader
    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.f != b.f ? a.f < b.f : a.l < b.l; });
    const size_t before = events_.size();
    for (const Hit& hh : hits) record(t, hh);
    return events_.size() - before;
}

// One hit list per OpenMP thread, sized for however many threads there are
// RIGHT NOW. The caller (or a library loaded later, like ultralytics, which
// sets OMP_NUM_THREADS=1) can change it after this object was made
void TTCDetector::size_thread_buffers() {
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

void TTCDetector::find_brute(std::vector<Hit>& hits) {
    size_thread_buffers();
    const int n = static_cast<int>(id_.size());
    for (auto& v : thread_hits_) v.clear();
    for (auto& c : thread_tests_) c = 0;
#pragma omp parallel for schedule(dynamic, 16)
    for (int a = 0; a < n; ++a) {
#ifdef _OPENMP
        const int tn = omp_get_thread_num();
#else
        const int tn = 0;
#endif
        for (int b = a + 1; b < n; ++b) test_pair(a, b, thread_hits_[tn], thread_tests_[tn]);
    }
    for (auto& v : thread_hits_) hits.insert(hits.end(), v.begin(), v.end());
    for (uint64_t c : thread_tests_) pair_tests_ += c;
}

void TTCDetector::find_grid(std::vector<Hit>& hits) {
    size_thread_buffers();
    const int n = static_cast<int>(id_.size());
    const double inv = 1.0 / p_.grid_cell;
    // Biggest values in the whole frame, for the search radius
    double vmax = 0, dmax = 0;
    for (int i = 0; i < n; ++i)
        if (ok_[i]) { vmax = std::max(vmax, speed_[i]); dmax = std::max(dmax, len_[i] + wid_[i]); }

    // Counting sort of the vehicles that can count into hash buckets (one cell each)
    uint32_t T = 1024;
    while (T < 2u * static_cast<uint32_t>(n)) T <<= 1;
    mask_ = T - 1;
    cx_.resize(n); cy_.resize(n);
    bucket_start_.assign(size_t(T) + 1, 0);
    for (int i = 0; i < n; ++i) {
        if (!ok_[i]) continue;
        cx_[i] = cell_of(x_[i], inv);
        cy_[i] = cell_of(y_[i], inv);
        ++bucket_start_[cell_hash(cx_[i], cy_[i], mask_) + 1];
    }
    for (uint32_t b = 0; b < T; ++b) bucket_start_[b + 1] += bucket_start_[b];
    entries_.resize(bucket_start_[T]);
    bucket_fill_.assign(bucket_start_.begin(), bucket_start_.end() - 1);
    for (int i = 0; i < n; ++i)
        if (ok_[i]) entries_[bucket_fill_[cell_hash(cx_[i], cy_[i], mask_)]++] = i;

    for (auto& v : thread_hits_) v.clear();
    for (auto& c : thread_tests_) c = 0;
#pragma omp parallel for schedule(dynamic, 64)
    for (int a = 0; a < n; ++a) {
        if (!ok_[a]) continue;
#ifdef _OPENMP
        const int tn = omp_get_thread_num();
#else
        const int tn = 0;
#endif
        const double r = 0.5 * (len_[a] + wid_[a]) + 0.5 * dmax + (speed_[a] + vmax) * p_.ttc_max + 1e-6;
        const int32_t x0 = cell_of(x_[a] - r, inv), x1 = cell_of(x_[a] + r, inv);
        const int32_t y0 = cell_of(y_[a] - r, inv), y1 = cell_of(y_[a] + r, inv);
        for (int32_t cy = y0; cy <= y1; ++cy)
            for (int32_t cx = x0; cx <= x1; ++cx) {
                const uint32_t hb = cell_hash(cx, cy, mask_);
                for (int32_t e = bucket_start_[hb]; e < bucket_start_[hb + 1]; ++e) {
                    const int b = entries_[e];
                    if (b <= a) continue;                            // each pair only once
                    if (cx_[b] != cx || cy_[b] != cy) continue;      // a different cell in the same bucket
                    test_pair(a, b, thread_hits_[tn], thread_tests_[tn]);
                }
            }
    }
    for (auto& v : thread_hits_) hits.insert(hits.end(), v.begin(), v.end());
    for (uint64_t c : thread_tests_) pair_tests_ += c;
}

void TTCDetector::record(double t, const Hit& h) {
    const int32_t f = id_[h.f], l = id_[h.l];
    auto it = open_.find(pair_key(f, l));
    if (it != open_.end()) {
        TTCEvent& ev = events_[it->second];
        if (t - ev.t_end <= p_.encounter_gap) {
            ev.t_end = t;
            if (h.ttc < ev.ttc) {
                ev.ttc = h.ttc; ev.t = t; ev.x = x_[h.f]; ev.y = y_[h.f]; ev.gap = h.gap; ev.closing = h.c;
            }
            return;
        }
    }
    events_.push_back({f, l, h.ttc, t, x_[h.f], y_[h.f], h.gap, h.c, t, t});
    open_[pair_key(f, l)] = events_.size() - 1;
}

}  // namespace tsa
