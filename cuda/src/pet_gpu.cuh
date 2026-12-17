// GPU PET: either brute force (every pair of path segments gets tested,
// kernel 3) or a spatial hash grid (kernels 3a-3c, see GRID below).
// Same algorithm and results as tsa/pet.py and cpp/src/pet.cpp, so this file is
// about how it fits on the GPU. It runs right after the kinematics kernel on
// the same stream and reads the kinematics results straight from GPU memory.
// Nothing goes back to the CPU except the (rare) hits.
//
// DESIGN CHOICES
//
// 1. Segments are stored by FRAME, not by track.
//    The C++ version keeps a ring buffer per track. But every segment from one
//    frame ends at the same time (t1 = that frame's time), and segments only
//    get forgotten based on time (t1 < now - history). So all of a frame's
//    segments expire together, and the store can just be a ring of frames:
//        segment (frame f, index i)  is at  f * M + i        (M = max vehicles per frame)
//    Because of that:
//      * removing old segments is just bumping one number on the CPU (move the
//        oldest frame forward). No looping over tracks, nothing on the GPU;
//      * the live segments are one continuous range of frames, so the test
//        kernel can find its segment from one flat thread index;
//      * a track leaving doesn't matter. Its segments stay until they expire,
//        same as C++ (other vehicles can still cross where it went).
//    Pairs from the same track get skipped by comparing track IDs, which each
//    segment stores (slots get reused but IDs don't, so slots won't work here).
//
// 2. Making this frame's segments = work per vehicle + STREAM COMPACTION (squeezing
//    the kept ones together into one list).
//    Each vehicle makes a segment (last position -> current one) only if it's
//    moving fast enough and its kinematics are valid. Kernel 1 decides that for
//    each vehicle (one thread each) and writes a 0/1 flag. A prefix sum of the
//    flags (CUB's DeviceScan) gives each kept segment its spot in the output,
//    and kernel 2 copies the kept ones into the frame's row of the ring.
//    Why a scan and not atomicAdd on a counter? atomicAdd hands out spots in
//    whatever order the threads get there, so the segment numbers would change
//    from run to run. The scan keeps the input order, which is also the order
//    C++ uses, so segment k here is segment k there. The segment count stays on
//    the GPU (the test kernel reads it from GPU memory), so the CPU never has
//    to wait for it.
//
// 3. The pair test is TILED through shared memory (the standard "N-body"
//    pattern). The launch is (stored segments) x (tiles of new segments):
//      * each block first loads TILE of this frame's new segments into shared
//        memory, one per thread, then waits for the whole block (__syncthreads);
//      * then each thread holds one stored segment in registers and tests it
//        against all TILE new segments in shared memory.
//    So each segment in global memory gets read once per block instead of once
//    per pair. All threads in a warp read the same shared memory value at the
//    same time (a broadcast), so they don't get in each other's way.
//    New vs new pairs in the current frame use the same code: the current frame
//    is just part of the "stored" range, with the extra rule j < k so each pair
//    only gets tested once (same as C++).
//    The test loop only reads x0, y0, x1, y1 and the track ID of each segment
//    (one array each); times and velocities only get read for hits.
//
// 4. Hits are rare, so they just get added to a list in global memory with
//    atomicAdd. The order there is random, so the CPU sorts them by (new
//    segment, frame, index) before removing duplicates, which makes the output
//    the same every run. Each hit gets turned into a full event on the GPU
//    (times, angle, type), and conflict types that aren't wanted get dropped
//    there. One download brings back the hit count plus the first kPrefetch
//    hits, and there's only a second copy if there are more.
//
// 5. Precision. The double version has to find the same hits as C++, so its
//    intersection test doesn't allow fused multiply-add. By default nvcc turns
//    a*b - c*d into one FMA instruction, which rounds differently from the CPU,
//    and that's enough to flip a segment that just barely touches another one.
//    __dmul_rn() is a multiply the compiler isn't allowed to merge. The float
//    version allows FMA (it's faster and, if anything, more accurate).
//    All the time math is in double with the real timestamps, same as C++, so
//    deciding when a frame expires (t1 < now - history) can never differ.
#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cub/cub.cuh>

#include "kinematics_gpu.cuh"
#include "pet.hpp"

namespace tsa_gpu {

constexpr int kPetTile = 128;     // new segments per shared memory tile (= block size)
constexpr int kPrefetch = 64;     // hits that get downloaded along with the count

struct PETConfig {
    double history_s = 5.0;
    double min_speed = 2.0;
    bool keep_rear_end = false, keep_lane_change = true, keep_crossing = true;
    double grid_cell = 0.0;       // > 0: spatial hash grid (see GRID below), 0: brute force
    int grid_entries_per_obs = 16;  // size of the grid: average cells covered per new segment
};

struct GpuPETHit {                // one hit, already turned into an event
    int32_t k;                    // new segment (this frame)
    int32_t age;                  // which live frame the other segment is in (0 = oldest)
    int32_t j;                    // index of the other segment in its frame
    int32_t a, b, type;
    double pet, t_a, t_b, x, y, angle;
};

template <typename R>
struct SegStore {                 // ring of frames, segment (f, i) is at f*M + i
    R *x0, *y0, *x1, *y1, *vx, *vy;
    double* t0;
    int32_t* tid;
    int32_t* count;               // per ring frame: how many segments
    double* t1;                   // per ring frame: the frame's time
    int M;
};

template <typename R>
struct SegTmp {                   // possible segment for each vehicle, before compaction
    R *x0, *y0, *x1, *y1, *vx, *vy;
    double* t0;
    int32_t* tid;
    int32_t *flag, *pos;
};

template <typename R>
struct PetSlots {                 // last position of each track slot
    double* last_t;
    R *last_x, *last_y;
    uint8_t* has_last;
};

// ---- GPU helper functions ---------------------------------------------------

template <typename R> __device__ __forceinline__ R mul_nofma(R a, R b);
template <> __device__ __forceinline__ double mul_nofma<double>(double a, double b) { return __dmul_rn(a, b); }
template <> __device__ __forceinline__ float mul_nofma<float>(float a, float b) { return a * b; }

template <typename R>
__device__ __forceinline__ bool in_unit(R num, R denom) {
    return denom > R(0) ? (num >= R(0) && num < denom) : (num <= R(0) && num > denom);
}

// Segment p0 -> p0 + r  vs  q0 -> q1. Same math as intersect() in pet.cpp
template <typename R>
__device__ __forceinline__ bool seg_intersect(R px0, R py0, R rx, R ry, R qx0, R qy0, R qx1, R qy1, R& s, R& u) {
    const R qx = qx1 - qx0, qy = qy1 - qy0;
    const R denom = mul_nofma(rx, qy) - mul_nofma(ry, qx);
    if (fabs(denom) <= R(1e-12)) return false;
    const R wx = qx0 - px0, wy = qy0 - py0;
    const R sn = mul_nofma(wx, qy) - mul_nofma(wy, qx);
    const R un = mul_nofma(wx, ry) - mul_nofma(wy, rx);
    if (!in_unit(sn, denom) || !in_unit(un, denom)) return false;
    s = sn / denom;
    u = un / denom;
    return s < R(1) && u < R(1);
}

__device__ __forceinline__ double angle_between(double ax, double ay, double bx, double by) {
    const double n = hypot(ax, ay) * hypot(bx, by);
    if (n < 1e-12) return 0.0;
    const double c = fmin(fmax((ax * bx + ay * by) / n, -1.0), 1.0);
    return acos(c) * 57.29577951308232;
}

// Turn a crossing into an event (in double, like process_hit() in pet.cpp) and
// add it to the hit list. p = new segment k of the current frame, q = segment j
// of ring frame f. Doesn't get called much, only for real crossings
template <typename R>
__device__ void emit_hit(const SegStore<R>& S, int cur, int f, int k, int j, int age, R s, R u, R px0, R py0,
                         R prx, R pry, int32_t ptid, int32_t qtid, unsigned keep_mask, GpuPETHit* hits,
                         int* hit_count, int hit_cap) {
    const size_t p = static_cast<size_t>(cur) * S.M + k;
    const size_t q = static_cast<size_t>(f) * S.M + j;
    const double sd = s, ud = u;
    const double t_self = S.t0[p] + sd * (S.t1[cur] - S.t0[p]);
    const double t_other = S.t0[q] + ud * (S.t1[f] - S.t0[q]);
    const double angle = angle_between(S.vx[p], S.vy[p], S.vx[q], S.vy[q]);
    const int type = angle < 30.0 ? 0 : (angle > 85.0 ? 2 : 1);   // rear_end / lane_change / crossing
    if (!((keep_mask >> type) & 1u)) return;
    const int slot = atomicAdd(hit_count, 1);
    if (slot >= hit_cap) return;                     // the CPU sees count > capacity and knows
    const bool self_first = t_self <= t_other;
    GpuPETHit h;
    h.k = k; h.age = age; h.j = j;
    h.a = self_first ? ptid : qtid;
    h.b = self_first ? qtid : ptid;
    h.type = type;
    h.pet = fabs(t_self - t_other);
    h.t_a = fmin(t_self, t_other);
    h.t_b = fmax(t_self, t_other);
    h.x = double(px0) + sd * double(prx);
    h.y = double(py0) + sd * double(pry);
    h.angle = angle;
    hits[slot] = h;
}

// ---- kernel 1: one thread per vehicle, decide if it makes a segment ----------

template <typename R>
__global__ void pet_build_kernel(int n, double t, KinInput in, KinOutput<R> kin, PetSlots<R> st,
                                 R min_speed, SegTmp<R> tmp) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = in.slot[i];                        // each slot shows up once per frame, so no races
    if (in.created[i]) st.has_last[s] = 0;
    const bool had = st.has_last[s] != 0;
    const double pt = st.last_t[s];
    const R px = st.last_x[s], py = st.last_y[s];
    const R x = kin.x[i], y = kin.y[i], vx = kin.vx[i], vy = kin.vy[i];
    st.has_last[s] = 1;
    st.last_t[s] = t;
    st.last_x[s] = x;
    st.last_y[s] = y;
    // Skip if it's the first time we see it, the smoothing isn't ready, or it's (almost) stopped
    const bool keep = had && kin.valid[i] && !(hypot(vx, vy) < min_speed);
    tmp.flag[i] = keep ? 1 : 0;
    tmp.t0[i] = pt;
    tmp.x0[i] = px; tmp.y0[i] = py; tmp.x1[i] = x; tmp.y1[i] = y;
    tmp.vx[i] = vx; tmp.vy[i] = vy;
    tmp.tid[i] = in.id[i];
}

// ---- kernel 2: copy the kept segments into the current ring frame -------------

template <typename R>
__global__ void pet_scatter_kernel(int n, int cur, double t, SegTmp<R> tmp, SegStore<R> S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i == n - 1) {                                // the last thread knows the total
        S.count[cur] = tmp.pos[i] + tmp.flag[i];
        S.t1[cur] = t;
    }
    if (!tmp.flag[i]) return;
    const size_t o = static_cast<size_t>(cur) * S.M + tmp.pos[i];
    S.x0[o] = tmp.x0[i]; S.y0[o] = tmp.y0[i]; S.x1[o] = tmp.x1[i]; S.y1[o] = tmp.y1[i];
    S.vx[o] = tmp.vx[i]; S.vy[o] = tmp.vy[i];
    S.t0[o] = tmp.t0[i];
    S.tid[o] = tmp.tid[i];
}

// ---- kernel 3: tiled test of every pair ----------------------------------------
// blockIdx.y picks a tile of new segments, blockIdx.x a range of stored ones

template <typename R>
__global__ void __launch_bounds__(kPetTile)
pet_test_kernel(SegStore<R> S, int F, int head, int L, int cur, unsigned keep_mask,
                GpuPETHit* hits, int* hit_count, int hit_cap) {
    __shared__ R sx0[kPetTile], sy0[kPetTile], srx[kPetTile], sry[kPetTile];
    __shared__ int32_t stid[kPetTile];

    const int K = S.count[cur];                      // new segments this frame
    const int k0 = blockIdx.y * kPetTile;
    if (k0 >= K) return;                             // the whole block leaves together, so this is safe

    // Load the tile of new segments (one per thread)
    const int kt = k0 + threadIdx.x;
    if (kt < K) {
        const size_t o = static_cast<size_t>(cur) * S.M + kt;
        const R x0 = S.x0[o], y0 = S.y0[o];
        sx0[threadIdx.x] = x0;
        sy0[threadIdx.x] = y0;
        srx[threadIdx.x] = S.x1[o] - x0;
        sry[threadIdx.x] = S.y1[o] - y0;
        stid[threadIdx.x] = S.tid[o];
    }
    __syncthreads();                                 // every thread gets here

    // This thread's stored segment, numbered across all L live frames
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int age = static_cast<int>(g / S.M);
    const int j = static_cast<int>(g - static_cast<long long>(age) * S.M);
    if (age >= L) return;
    const int f = (head + age) % F;
    if (j >= S.count[f]) return;
    const size_t q = static_cast<size_t>(f) * S.M + j;
    const R qx0 = S.x0[q], qy0 = S.y0[q], qx1 = S.x1[q], qy1 = S.y1[q];
    const int32_t qtid = S.tid[q];
    const bool same_frame = (f == cur);

    const int kn = min(kPetTile, K - k0);
    for (int tt = 0; tt < kn; ++tt) {
        const int k = k0 + tt;
        if (stid[tt] == qtid) continue;              // a track can't conflict with itself
        if (same_frame && j >= k) continue;          // new vs new: each pair once (j < k)
        R s, u;
        if (!seg_intersect(sx0[tt], sy0[tt], srx[tt], sry[tt], qx0, qy0, qx1, qy1, s, u)) continue;

        emit_hit(S, cur, f, k, j, age, s, u, sx0[tt], sy0[tt], srx[tt], sry[tt], stid[tt], qtid, keep_mask, hits,
                 hit_count, hit_cap);
    }
}

// ---- GRID: kernels 3a-3c, the spatial grid version of kernel 3 --------------------
//
// Same idea as the C++ grid (find_hits_grid in pet.cpp explains why it never misses a pair):
//   * the grid is made from this frame's NEW segments only (a few); every STORED
//     segment (about 150x more) goes through once and looks itself up in it;
//   * each new segment goes into every cell its box covers, a stored segment
//     checks every cell its box covers, and a pair only gets tested in the cell
//     with the lower-left corner of where the two boxes overlap -> exactly once.
// What's different on the GPU:
//   * Building it is a counting sort by bucket, using atomics: (a) count how
//     many go in each bucket with atomicAdd, (b) a prefix sum of the counts
//     (CUB) says where each bucket starts, (c) each segment grabs its spots with
//     atomicAdd on a per-bucket counter. The order inside a bucket depends on
//     which thread gets there first, but that's fine: every candidate in a
//     bucket gets checked, so the hits (and the output after the CPU sorts
//     them) don't depend on it.
//   * The bucket table has a fixed size (a power of two) and a fixed number of
//     entries, made once at the start. If it runs out of room a flag gets set on
//     the GPU, and the CPU checks it along with the hit count it downloads
//     anyway, so the CPU never has to wait for the total before launching the
//     next kernel.

__device__ __forceinline__ uint32_t cell_hash(int32_t cx, int32_t cy, uint32_t mask) {
    return ((static_cast<uint32_t>(cx) * 73856093u) ^ (static_cast<uint32_t>(cy) * 19349663u)) & mask;
}
template <typename R>
__device__ __forceinline__ int32_t cell_of(R v, R inv) { return static_cast<int32_t>(floor(v * inv)); }

template <typename R>
struct GridDev {
    R *minx, *miny, *maxx, *maxy;     // box around each new segment
    int32_t *count, *start, *cursor;  // per bucket
    int32_t* entries;                 // new segment numbers, grouped by bucket
    int entry_cap;
    uint32_t mask;
    R inv_cell;
};

// 3a: box around each new segment, count its cells per bucket
template <typename R>
__global__ void grid_count_kernel(SegStore<R> S, int cur, GridDev<R> G) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= S.count[cur]) return;
    const size_t o = static_cast<size_t>(cur) * S.M + k;
    const R minx = fmin(S.x0[o], S.x1[o]), maxx = fmax(S.x0[o], S.x1[o]);
    const R miny = fmin(S.y0[o], S.y1[o]), maxy = fmax(S.y0[o], S.y1[o]);
    G.minx[k] = minx; G.maxx[k] = maxx; G.miny[k] = miny; G.maxy[k] = maxy;
    const int32_t cx0 = cell_of(minx, G.inv_cell), cx1 = cell_of(maxx, G.inv_cell);
    const int32_t cy0 = cell_of(miny, G.inv_cell), cy1 = cell_of(maxy, G.inv_cell);
    for (int32_t cy = cy0; cy <= cy1; ++cy)
        for (int32_t cx = cx0; cx <= cx1; ++cx) atomicAdd(&G.count[cell_hash(cx, cy, G.mask)], 1);
}

// 3b: put each new segment in its buckets (start[] = prefix sum of count[])
template <typename R>
__global__ void grid_fill_kernel(SegStore<R> S, int cur, GridDev<R> G, int* overflow) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= S.count[cur]) return;
    const int32_t cx0 = cell_of(G.minx[k], G.inv_cell), cx1 = cell_of(G.maxx[k], G.inv_cell);
    const int32_t cy0 = cell_of(G.miny[k], G.inv_cell), cy1 = cell_of(G.maxy[k], G.inv_cell);
    for (int32_t cy = cy0; cy <= cy1; ++cy)
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            const uint32_t h = cell_hash(cx, cy, G.mask);
            const int pos = G.start[h] + atomicAdd(&G.cursor[h], 1);
            if (pos < G.entry_cap) G.entries[pos] = k;
            else *overflow = 1;
        }
}

// 3c: one thread per stored segment (numbered the same as kernel 3), checking its cells
template <typename R>
__global__ void __launch_bounds__(kPetTile)
grid_query_kernel(SegStore<R> S, GridDev<R> G, int F, int head, int L, int cur, unsigned keep_mask,
                  GpuPETHit* hits, int* hit_count, int hit_cap) {
    const long long g = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int age = static_cast<int>(g / S.M);
    const int j = static_cast<int>(g - static_cast<long long>(age) * S.M);
    if (age >= L) return;
    const int f = (head + age) % F;
    if (j >= S.count[f]) return;
    const size_t q = static_cast<size_t>(f) * S.M + j;
    const R qx0 = S.x0[q], qy0 = S.y0[q], qx1 = S.x1[q], qy1 = S.y1[q];
    const int32_t qtid = S.tid[q];
    const bool same_frame = (f == cur);
    const R qminx = fmin(qx0, qx1), qmaxx = fmax(qx0, qx1);
    const R qminy = fmin(qy0, qy1), qmaxy = fmax(qy0, qy1);
    const int32_t cx0 = cell_of(qminx, G.inv_cell), cx1 = cell_of(qmaxx, G.inv_cell);
    const int32_t cy0 = cell_of(qminy, G.inv_cell), cy1 = cell_of(qmaxy, G.inv_cell);
    for (int32_t cy = cy0; cy <= cy1; ++cy)
        for (int32_t cx = cx0; cx <= cx1; ++cx) {
            const uint32_t h = cell_hash(cx, cy, G.mask);
            const int e0 = G.start[h], e1 = min(e0 + G.count[h], G.entry_cap);
            for (int e = e0; e < e1; ++e) {
                const int k = G.entries[e];
                if (same_frame && j >= k) continue;          // new vs new: only pairs j < k
                const R gminx = G.minx[k], gmaxx = G.maxx[k], gminy = G.miny[k], gmaxy = G.maxy[k];
                if (gminx > qmaxx || qminx > gmaxx || gminy > qmaxy || qminy > gmaxy) continue;
                if (cell_of(fmax(gminx, qminx), G.inv_cell) != cx || cell_of(fmax(gminy, qminy), G.inv_cell) != cy)
                    continue;                                // gets tested in a different cell
                const size_t p = static_cast<size_t>(cur) * S.M + k;
                const int32_t ptid = S.tid[p];
                if (ptid == qtid) continue;                  // a track can't conflict with itself
                const R px0 = S.x0[p], py0 = S.y0[p], prx = S.x1[p] - px0, pry = S.y1[p] - py0;
                R s, u;
                if (seg_intersect(px0, py0, prx, pry, qx0, qy0, qx1, qy1, s, u))
                    emit_hit(S, cur, f, k, j, age, s, u, px0, py0, prx, pry, ptid, qtid, keep_mask, hits, hit_count,
                             hit_cap);
            }
        }
}

// ---- CPU side ---------------------------------------------------------------------

template <typename R>
class GpuPET {
public:
    // slot_capacity / max_obs have to match the GpuKinematics this runs after
    GpuPET(int slot_capacity, int max_obs, double fps, PETConfig cfg, int hit_capacity = 1 << 20)
        : cfg_(cfg), M_(max_obs), hit_cap_(hit_capacity) {
        F_ = static_cast<int>(std::floor(cfg.history_s * fps)) + 4;   // live frames, same limit as C++
        frame_t_.assign(F_, 0.0);
        const size_t ring = static_cast<size_t>(F_) * M_;
        alloc(S_.x0, ring); alloc(S_.y0, ring); alloc(S_.x1, ring); alloc(S_.y1, ring);
        alloc(S_.vx, ring); alloc(S_.vy, ring); alloc(S_.t0, ring); alloc(S_.tid, ring);
        alloc(S_.count, F_); alloc(S_.t1, F_);
        CUDA_CHECK(cudaMemset(S_.count, 0, F_ * sizeof(int32_t)));
        S_.M = M_;
        alloc(tmp_.x0, M_); alloc(tmp_.y0, M_); alloc(tmp_.x1, M_); alloc(tmp_.y1, M_);
        alloc(tmp_.vx, M_); alloc(tmp_.vy, M_); alloc(tmp_.t0, M_); alloc(tmp_.tid, M_);
        alloc(tmp_.flag, M_); alloc(tmp_.pos, M_);
        alloc(st_.last_t, slot_capacity); alloc(st_.last_x, slot_capacity); alloc(st_.last_y, slot_capacity);
        alloc(st_.has_last, slot_capacity);
        CUDA_CHECK(cudaMemset(st_.has_last, 0, slot_capacity));
        // Scratch memory for CUB's scan: ask CUB how much it needs for the biggest frame
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, tmp_.flag, tmp_.pos, M_));
        if (cfg.grid_cell > 0) {
            uint32_t T = 1024;
            while (T < 4u * static_cast<uint32_t>(M_)) T <<= 1;
            T_ = static_cast<int>(T);
            G_.mask = T - 1;
            G_.inv_cell = static_cast<R>(1.0 / cfg.grid_cell);
            G_.entry_cap = std::max(1, M_ * cfg.grid_entries_per_obs);
            alloc(G_.minx, M_); alloc(G_.miny, M_); alloc(G_.maxx, M_); alloc(G_.maxy, M_);
            alloc(G_.count, T_); alloc(G_.start, T_); alloc(G_.cursor, T_);
            alloc(G_.entries, G_.entry_cap);
            size_t b = 0;
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, b, G_.count, G_.start, T_));
            scan_bytes_ = std::max(scan_bytes_, b);
        }
        CUDA_CHECK(cudaMalloc(&scan_tmp_, std::max<size_t>(scan_bytes_, 1)));
        // Hit buffer: [count | pad | hits...], the first part gets downloaded every frame
        CUDA_CHECK(cudaMalloc(&hit_buf_, kHitOffset + sizeof(GpuPETHit) * size_t(hit_cap_)));
        CUDA_CHECK(cudaMallocHost(&hit_host_, kHitOffset + sizeof(GpuPETHit) * size_t(hit_cap_)));
        CUDA_CHECK(cudaEventCreate(&ev0_));
        CUDA_CHECK(cudaEventCreate(&ev1_));
        keep_mask_ = (cfg.keep_rear_end ? 1u : 0u) | (cfg.keep_lane_change ? 2u : 0u) | (cfg.keep_crossing ? 4u : 0u);
    }
    ~GpuPET() {
        for (void* p : owned_) cudaFree(p);
        cudaFree(scan_tmp_); cudaFree(hit_buf_); cudaFreeHost(hit_host_);
        cudaEventDestroy(ev0_); cudaEventDestroy(ev1_);
    }
    GpuPET(const GpuPET&) = delete;
    GpuPET& operator=(const GpuPET&) = delete;

    // Queue this frame's PET work on the kinematics stream, after the kinematics kernel
    void enqueue(double t, const GpuKinematics<R>& kin) {
        cudaStream_t stream = kin.stream();
        const int n = kin.n();
        if (L_ + 1 > F_) throw std::runtime_error("PET frame ring overflow: timestamps inconsistent with fps");
        const int cur = (head_ + L_) % F_;
        const double tr = t;
        frame_t_[cur] = tr;

        CUDA_CHECK(cudaEventRecord(ev0_, stream));
        CUDA_CHECK(cudaMemsetAsync(hit_buf_, 0, 2 * sizeof(int), stream));   // hit count, overflow flag
        if (n > 0) {
            const int block = 128, grid = (n + block - 1) / block;
            pet_build_kernel<R><<<grid, block, 0, stream>>>(n, tr, kin.device_in(), kin.device_out(), st_,
                                                            static_cast<R>(cfg_.min_speed), tmp_);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan_tmp_, scan_bytes_, tmp_.flag, tmp_.pos, n, stream));
            pet_scatter_kernel<R><<<grid, block, 0, stream>>>(n, cur, tr, tmp_, S_);
            CUDA_CHECK(cudaGetLastError());
            // Live frames for the test: the stored ones plus the current one
            const int L = L_ + 1;
            const long long stored_threads = static_cast<long long>(L) * M_;
            const unsigned sblocks = static_cast<unsigned>((stored_threads + kPetTile - 1) / kPetTile);
            int* hit_count = reinterpret_cast<int*>(hit_buf_);
            if (cfg_.grid_cell > 0) {
                CUDA_CHECK(cudaMemsetAsync(G_.count, 0, T_ * sizeof(int32_t), stream));
                CUDA_CHECK(cudaMemsetAsync(G_.cursor, 0, T_ * sizeof(int32_t), stream));
                grid_count_kernel<R><<<grid, block, 0, stream>>>(S_, cur, G_);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan_tmp_, scan_bytes_, G_.count, G_.start, T_, stream));
                grid_fill_kernel<R><<<grid, block, 0, stream>>>(S_, cur, G_, hit_count + 1);
                CUDA_CHECK(cudaGetLastError());
                grid_query_kernel<R><<<sblocks, kPetTile, 0, stream>>>(S_, G_, F_, head_, L, cur, keep_mask_,
                                                                       hits_dev(), hit_count, hit_cap_);
            } else {
                const dim3 tgrid(sblocks, static_cast<unsigned>((n + kPetTile - 1) / kPetTile));
                pet_test_kernel<R><<<tgrid, kPetTile, 0, stream>>>(S_, F_, head_, L, cur, keep_mask_, hits_dev(),
                                                                   hit_count, hit_cap_);
            }
            CUDA_CHECK(cudaGetLastError());
        } else {
            CUDA_CHECK(cudaMemsetAsync(S_.count + cur, 0, sizeof(int32_t), stream));
        }
        CUDA_CHECK(cudaEventRecord(ev1_, stream));
        // Count + first hits in one copy, finish() gets the rest if needed
        CUDA_CHECK(cudaMemcpyAsync(hit_host_, hit_buf_, kHitOffset + sizeof(GpuPETHit) * kPrefetch,
                                   cudaMemcpyDeviceToHost, stream));
        stream_ = stream;

        // Bookkeeping on the CPU: add the frame, then forget frames older than the history
        ++L_;
        while (L_ > 0 && frame_t_[head_] < tr - cfg_.history_s) {
            head_ = (head_ + 1) % F_;
            --L_;
        }
    }

    // Call after waiting for the stream (like GpuKinematics::finish()).
    // Downloads any leftover hits and records events. Returns how many new events there were
    size_t finish() {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_, ev0_, ev1_));
        const int count = *reinterpret_cast<int*>(hit_host_);
        if (reinterpret_cast<int*>(hit_host_)[1])
            throw std::runtime_error("PET grid entry capacity exceeded; raise grid_entries_per_obs or the cell size");
        if (count > hit_cap_)
            throw std::runtime_error("PET hit buffer overflow (" + std::to_string(count) + " hits); raise hit_capacity");
        if (count > kPrefetch) {
            CUDA_CHECK(cudaMemcpyAsync(hit_host_ + kHitOffset + sizeof(GpuPETHit) * kPrefetch,
                                       hit_buf_ + kHitOffset + sizeof(GpuPETHit) * kPrefetch,
                                       sizeof(GpuPETHit) * size_t(count - kPrefetch), cudaMemcpyDeviceToHost,
                                       stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        GpuPETHit* h = reinterpret_cast<GpuPETHit*>(hit_host_ + kHitOffset);
        std::sort(h, h + count, [](const GpuPETHit& a, const GpuPETHit& b) {
            if (a.k != b.k) return a.k < b.k;
            if (a.age != b.age) return a.age < b.age;
            return a.j < b.j;
        });
        const size_t before = events_.size();
        for (int i = 0; i < count; ++i) {
            // The grid can report a pair twice (a segment covering two cells that
            // land in the same bucket). The copies are identical so keep one
            if (i > 0 && h[i].k == h[i - 1].k && h[i].age == h[i - 1].age && h[i].j == h[i - 1].j) continue;
            record(h[i]);
        }
        hits_total_ += count;
        return events_.size() - before;
    }

    const std::vector<tsa::PETEvent>& events() const { return events_; }
    float kernel_ms() const { return kernel_ms_; }
    uint64_t hits_total() const { return hits_total_; }

private:
    static constexpr size_t kHitOffset = 16;

    template <typename T>
    void alloc(T*& p, size_t n) {
        CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
        owned_.push_back(p);
    }
    GpuPETHit* hits_dev() const { return reinterpret_cast<GpuPETHit*>(hit_buf_ + kHitOffset); }

    // One event per (pair, type, encounter), the closest call (smallest PET) wins.
    // Same rule as PETDetector::record() in pet.cpp
    void record(const GpuPETHit& h) {
        tsa::PETEvent ev;
        ev.a = h.a; ev.b = h.b;
        ev.pet = h.pet; ev.t_a = h.t_a; ev.t_b = h.t_b;
        ev.x = h.x; ev.y = h.y; ev.angle_deg = h.angle;
        ev.type = static_cast<tsa::ConflictType>(h.type);
        ev.t_detected = ev.t_b;
        const Key key{std::min(ev.a, ev.b), std::max(ev.a, ev.b), h.type};
        auto it = pair_event_.find(key);
        if (it != pair_event_.end()) {
            tsa::PETEvent& old = events_[it->second];
            if (ev.t_detected - old.t_detected <= cfg_.history_s) {
                if (ev.pet < old.pet) old = ev;
                return;
            }
        }
        events_.push_back(ev);
        pair_event_[key] = events_.size() - 1;
    }

    struct Key {
        int32_t lo, hi, type;
        bool operator==(const Key& o) const { return lo == o.lo && hi == o.hi && type == o.type; }
    };
    struct KeyHash {
        size_t operator()(const Key& k) const {
            const uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(k.lo)) << 32) ^ static_cast<uint32_t>(k.hi);
            return std::hash<uint64_t>()(h * 31 + static_cast<uint64_t>(k.type));
        }
    };

    PETConfig cfg_;
    int M_, F_;
    int hit_cap_;
    unsigned keep_mask_ = 0;
    int head_ = 0, L_ = 0;                 // live ring frames: [head_, head_ + L_)
    std::vector<double> frame_t_;          // CPU copy of each ring frame's time

    SegStore<R> S_{};
    GridDev<R> G_{};
    int T_ = 0;                            // grid buckets
    SegTmp<R> tmp_{};
    PetSlots<R> st_{};
    std::vector<void*> owned_;
    void* scan_tmp_ = nullptr;
    size_t scan_bytes_ = 0;
    uint8_t *hit_buf_ = nullptr, *hit_host_ = nullptr;
    cudaStream_t stream_{};
    cudaEvent_t ev0_{}, ev1_{};
    float kernel_ms_ = 0.f;
    uint64_t hits_total_ = 0;

    std::vector<tsa::PETEvent> events_;
    std::unordered_map<Key, size_t, KeyHash> pair_event_;
};

}  // namespace tsa_gpu
