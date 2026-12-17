// GPU rear-end time to collision with a spatial hash grid. Same math and
// events as tsa/ttc.py and cpp/src/ttc.cpp (ttc.py explains each rule), so this
// file is about how it fits on the GPU. It runs after the kinematics kernel on
// the same stream and reads its results straight from GPU memory.
//
// DESIGN CHOICES
//
// 1. A grid of POINTS, rebuilt every frame. TTC only uses the current frame,
//    so each vehicle is in exactly one cell. It's the same counting sort as the
//    PET grid (atomicAdd count -> CUB prefix sum -> atomicAdd counter), but with
//    one entry per vehicle the number of entries is just max_obs, so it can't
//    run out of room.
//
// 2. A search radius that's guaranteed to be big enough, worked out ON the GPU.
//    A pair that counts has gap <= closing * ttc_max, closing <= the two speeds
//    added up, and sideways offset <= half the two widths added up, so vehicle
//    a only has to look within
//        r_a = (len_a + wid_a)/2 + max(len + wid)/2 + (speed_a + max speed) * ttc_max.
//    The two maximums over the whole frame come from every thread doing an
//    atomicMax on them. atomicMax only works on integers, but for floats that
//    aren't negative, reading the bits as an unsigned integer sorts the same way
//    as the actual value, so __float_as_uint / __double_as_longlong make it work
//    for floats too. The CPU never sees the maximums, the next kernel reads them
//    from GPU memory, so nothing has to go back and forth.
//
// 3. One thread per vehicle a. It goes through the cells in its radius and
//    tests each vehicle b > a it finds there, both ways around (a follows b, b
//    follows a), so every pair gets tested once. A vehicle is only in one cell,
//    but two cells in the search square can land in the same bucket, so a
//    candidate only counts in its own cell. That way there are no duplicates.
//    Unlike the PET test there's no shared memory tiling here. Each thread reads
//    a different, small area, so there's nothing for the threads to share, and
//    the arrays are small enough to stay in the GPU's L2 cache anyway.
//
// 4. The double version makes the same decisions as C++: multiplies aren't
//    merged into FMA (mul_nofma, see pet_gpu.cuh), and the math is in the same
//    order as eval() in ttc.cpp.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <cub/cub.cuh>

#include "kinematics_gpu.cuh"
#include "pet_gpu.cuh"   // mul_nofma, cell_hash, cell_of, CUDA_CHECK
#include "ttc.hpp"

namespace tsa_gpu {

struct GpuTTCHit {
    int32_t fi, li;              // follower / leader index in this frame (for sorting)
    int32_t f, l;                // track IDs
    double ttc, gap, c, x, y;
};

template <typename R>
struct TTCVeh {                  // for each vehicle in the current frame
    R *len, *wid, *ux, *uy, *speed;
    uint8_t* ok;
    int32_t *cx, *cy;
};

template <typename R>
struct TTCGrid {
    int32_t *count, *start, *cursor, *entries;
    uint32_t mask;
    R inv_cell;
    R* maxima;                   // [0] = max speed, [1] = max (len + wid), over vehicles that can count
};

__device__ __forceinline__ void atomic_max_nonneg(float* a, float v) {
    atomicMax(reinterpret_cast<unsigned int*>(a), __float_as_uint(v));
}
__device__ __forceinline__ void atomic_max_nonneg(double* a, double v) {
    atomicMax(reinterpret_cast<unsigned long long*>(a), static_cast<unsigned long long>(__double_as_longlong(v)));
}

struct TTCBoxes {                // this frame's raw boxes (uploaded)
    const float *w, *h, *angle;
    const int16_t* cls;
};

// Kernel 1: for each vehicle: box, whether it can count, its cell, bucket count, frame maximums
template <typename R>
__global__ void ttc_prep_kernel(int n, KinOutput<R> kin, TTCBoxes box, TTCVeh<R> V, TTCGrid<R> G, R a_max,
                                int pedestrian_class) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const R w = box.w[i], h = box.h[i];
    const bool along_w = w >= h;
    const double a = along_w ? double(box.angle[i]) : double(box.angle[i]) + 3.14159265358979323846 / 2;
    const R len = along_w ? w : h, wid = along_w ? h : w;
    V.len[i] = len; V.wid[i] = wid;
    V.ux[i] = static_cast<R>(cos(a)); V.uy[i] = static_cast<R>(sin(a));
    const R speed = hypot(kin.vx[i], kin.vy[i]);
    V.speed[i] = speed;
    const bool ok = kin.valid[i] && box.cls[i] != pedestrian_class && hypot(kin.ax[i], kin.ay[i]) <= a_max;
    V.ok[i] = ok;
    if (!ok) return;
    const int32_t cx = cell_of(kin.x[i], G.inv_cell), cy = cell_of(kin.y[i], G.inv_cell);
    V.cx[i] = cx; V.cy[i] = cy;
    atomicAdd(&G.count[cell_hash(cx, cy, G.mask)], 1);
    atomic_max_nonneg(&G.maxima[0], speed);
    atomic_max_nonneg(&G.maxima[1], len + wid);
}

// Kernel 2: put each vehicle that can count in its bucket
template <typename R>
__global__ void ttc_fill_kernel(int n, TTCVeh<R> V, TTCGrid<R> G) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !V.ok[i]) return;
    const uint32_t h = cell_hash(V.cx[i], V.cy[i], G.mask);
    G.entries[G.start[h] + atomicAdd(&G.cursor[h], 1)] = i;
}

// Is vehicle i following vehicle j? Math in the same order as eval() in ttc.cpp
template <typename R>
__device__ bool ttc_eval(int i, int j, const KinOutput<R>& K, const TTCVeh<R>& V, R min_speed, R ttc_max,
                         R cos_max, R& ttc, R& gap, R& c) {
    const R sf = V.speed[i], sl = V.speed[j];
    if (!(sf >= min_speed)) return false;
    const R hx = K.vx[i] / sf, hy = K.vy[i] / sf;
    const R px = K.x[j] - K.x[i], py = K.y[j] - K.y[i];
    const R lon = mul_nofma(px, hx) + mul_nofma(py, hy);
    if (!(lon > R(0))) return false;
    gap = lon - R(0.5) * (V.len[i] + V.len[j]);
    if (!(gap >= R(0))) return false;
    const R half_w = R(0.5) * (V.wid[i] + V.wid[j]);
    if (!(fabs(mul_nofma(px, hy) - mul_nofma(py, hx)) <= half_w)) return false;
    if (!(fabs(mul_nofma(px, V.uy[j]) - mul_nofma(py, V.ux[j])) <= half_w)) return false;
    c = mul_nofma(K.vx[i] - K.vx[j], hx) + mul_nofma(K.vy[i] - K.vy[j], hy);
    if (!(c > R(0))) return false;
    ttc = gap / c;
    if (!(ttc <= ttc_max)) return false;
    if (sl < min_speed) return true;
    const R cos_ang = (mul_nofma(K.vx[i], K.vx[j]) + mul_nofma(K.vy[i], K.vy[j])) / (sf * sl);
    return cos_ang > cos_max;
}

template <typename R>
__device__ void ttc_emit(int f, int l, R ttc, R gap, R c, const KinOutput<R>& K, const int32_t* ids,
                         GpuTTCHit* hits, int* hit_count, int hit_cap) {
    const int slot = atomicAdd(hit_count, 1);
    if (slot >= hit_cap) return;
    hits[slot] = {f, l, ids[f], ids[l], double(ttc), double(gap), double(c), double(K.x[f]), double(K.y[f])};
}

// Kernel 3: one thread per vehicle a that can count, going over the cells in its radius
template <typename R>
__global__ void ttc_query_kernel(int n, KinOutput<R> K, const int32_t* ids, TTCVeh<R> V, TTCGrid<R> G,
                                 R min_speed, R ttc_max, R cos_max, GpuTTCHit* hits, int* hit_count, int hit_cap) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n || !V.ok[a]) return;
    const R vmax = G.maxima[0], dmax = G.maxima[1];
    const R r = R(0.5) * (V.len[a] + V.wid[a]) + R(0.5) * dmax + (V.speed[a] + vmax) * ttc_max + R(1e-3);
    const R xa = K.x[a], ya = K.y[a];
    const int32_t x0 = cell_of(xa - r, G.inv_cell), x1 = cell_of(xa + r, G.inv_cell);
    const int32_t y0 = cell_of(ya - r, G.inv_cell), y1 = cell_of(ya + r, G.inv_cell);
    for (int32_t cy = y0; cy <= y1; ++cy)
        for (int32_t cx = x0; cx <= x1; ++cx) {
            const uint32_t hb = cell_hash(cx, cy, G.mask);
            const int e0 = G.start[hb], e1 = e0 + G.count[hb];
            for (int e = e0; e < e1; ++e) {
                const int b = G.entries[e];
                if (b <= a || V.cx[b] != cx || V.cy[b] != cy) continue;
                R ttc, gap, c;
                if (ttc_eval(a, b, K, V, min_speed, ttc_max, cos_max, ttc, gap, c))
                    ttc_emit(a, b, ttc, gap, c, K, ids, hits, hit_count, hit_cap);
                if (ttc_eval(b, a, K, V, min_speed, ttc_max, cos_max, ttc, gap, c))
                    ttc_emit(b, a, ttc, gap, c, K, ids, hits, hit_count, hit_cap);
            }
        }
}

template <typename R>
class GpuTTC {
public:
    GpuTTC(int max_obs, tsa::TTCParams p, int hit_capacity = 1 << 18)
        : p_(p), M_(max_obs), hit_cap_(hit_capacity) {
        if (!(p.grid_cell > 0)) throw std::runtime_error("GpuTTC needs grid_cell > 0");
        uint32_t T = 1024;
        while (T < 2u * static_cast<uint32_t>(M_)) T <<= 1;
        T_ = static_cast<int>(T);
        G_.mask = T - 1;
        G_.inv_cell = static_cast<R>(1.0 / p.grid_cell);
        alloc(V_.len, M_); alloc(V_.wid, M_); alloc(V_.ux, M_); alloc(V_.uy, M_); alloc(V_.speed, M_);
        alloc(V_.ok, M_); alloc(V_.cx, M_); alloc(V_.cy, M_);
        alloc(G_.count, T_); alloc(G_.start, T_); alloc(G_.cursor, T_); alloc(G_.entries, M_); alloc(G_.maxima, 2);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes_, G_.count, G_.start, T_));
        CUDA_CHECK(cudaMalloc(&scan_tmp_, std::max<size_t>(scan_bytes_, 1)));
        // Boxes upload: w | h | angle (float) | cls (int16) = 14 bytes per vehicle
        box_bytes_ = size_t(M_) * 14;
        CUDA_CHECK(cudaMallocHost(&box_host_, box_bytes_));
        CUDA_CHECK(cudaMalloc(&box_dev_, box_bytes_));
        CUDA_CHECK(cudaMalloc(&hit_buf_, kHitOffset + sizeof(GpuTTCHit) * size_t(hit_cap_)));
        CUDA_CHECK(cudaMallocHost(&hit_host_, kHitOffset + sizeof(GpuTTCHit) * size_t(hit_cap_)));
        CUDA_CHECK(cudaEventCreate(&ev0_));
        CUDA_CHECK(cudaEventCreate(&ev1_));
    }
    ~GpuTTC() {
        for (void* q : owned_) cudaFree(q);
        cudaFree(scan_tmp_); cudaFree(box_dev_); cudaFreeHost(box_host_);
        cudaFree(hit_buf_); cudaFreeHost(hit_host_);
        cudaEventDestroy(ev0_); cudaEventDestroy(ev1_);
    }
    GpuTTC(const GpuTTC&) = delete;
    GpuTTC& operator=(const GpuTTC&) = delete;

    // Queue this frame on the kinematics stream (after its kernel). cls..angle are
    // the frame's raw boxes, in the same order they were given to kinematics
    void enqueue(double t, const GpuKinematics<R>& kin, const int16_t* cls, const float* w, const float* h,
                 const float* angle) {
        stream_ = kin.stream();
        n_ = kin.n();
        t_ = t;
        const size_t n = size_t(n_);
        std::memcpy(box_host_, w, 4 * n);
        std::memcpy(box_host_ + 4 * n, h, 4 * n);
        std::memcpy(box_host_ + 8 * n, angle, 4 * n);
        std::memcpy(box_host_ + 12 * n, cls, 2 * n);
        CUDA_CHECK(cudaEventRecord(ev0_, stream_));
        CUDA_CHECK(cudaMemsetAsync(hit_buf_, 0, sizeof(int), stream_));
        if (n_ > 1) {
            CUDA_CHECK(cudaMemcpyAsync(box_dev_, box_host_, 14 * n, cudaMemcpyHostToDevice, stream_));
            const TTCBoxes box{reinterpret_cast<const float*>(box_dev_), reinterpret_cast<const float*>(box_dev_ + 4 * n),
                               reinterpret_cast<const float*>(box_dev_ + 8 * n),
                               reinterpret_cast<const int16_t*>(box_dev_ + 12 * n)};
            CUDA_CHECK(cudaMemsetAsync(G_.count, 0, T_ * sizeof(int32_t), stream_));
            CUDA_CHECK(cudaMemsetAsync(G_.cursor, 0, T_ * sizeof(int32_t), stream_));
            CUDA_CHECK(cudaMemsetAsync(G_.maxima, 0, 2 * sizeof(R), stream_));   // all 0 bits = 0.0
            const int block = 128, grid = (n_ + block - 1) / block;
            const KinOutput<R> K = kin.device_out();
            ttc_prep_kernel<R><<<grid, block, 0, stream_>>>(n_, K, box, V_, G_, static_cast<R>(p_.a_max),
                                                            p_.pedestrian_class);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scan_tmp_, scan_bytes_, G_.count, G_.start, T_, stream_));
            ttc_fill_kernel<R><<<grid, block, 0, stream_>>>(n_, V_, G_);
            CUDA_CHECK(cudaGetLastError());
            const R cos_max = static_cast<R>(std::cos(p_.max_angle * (3.14159265358979323846 / 180.0)));
            ttc_query_kernel<R><<<grid, block, 0, stream_>>>(n_, K, kin.device_in().id, V_, G_,
                                                             static_cast<R>(p_.min_speed), static_cast<R>(p_.ttc_max),
                                                             cos_max, hits_dev(), reinterpret_cast<int*>(hit_buf_),
                                                             hit_cap_);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(ev1_, stream_));
        CUDA_CHECK(cudaMemcpyAsync(hit_host_, hit_buf_, kHitOffset + sizeof(GpuTTCHit) * kPrefetch,
                                   cudaMemcpyDeviceToHost, stream_));
    }

    size_t finish() {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_, ev0_, ev1_));
        const int count = *reinterpret_cast<int*>(hit_host_);
        if (count > hit_cap_) throw std::runtime_error("TTC hit buffer overflow; raise hit_capacity");
        if (count > kPrefetch) {
            CUDA_CHECK(cudaMemcpyAsync(hit_host_ + kHitOffset + sizeof(GpuTTCHit) * kPrefetch,
                                       hit_buf_ + kHitOffset + sizeof(GpuTTCHit) * kPrefetch,
                                       sizeof(GpuTTCHit) * size_t(count - kPrefetch), cudaMemcpyDeviceToHost,
                                       stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        GpuTTCHit* h = reinterpret_cast<GpuTTCHit*>(hit_host_ + kHitOffset);
        std::sort(h, h + count, [](const GpuTTCHit& a, const GpuTTCHit& b) {
            return a.fi != b.fi ? a.fi < b.fi : a.li < b.li;
        });
        const size_t before = events_.size();
        for (int i = 0; i < count; ++i) record(h[i]);
        return events_.size() - before;
    }

    const std::vector<tsa::TTCEvent>& events() const { return events_; }
    float kernel_ms() const { return kernel_ms_; }

private:
    static constexpr size_t kHitOffset = 16;
    template <typename T>
    void alloc(T*& q, size_t n) {
        CUDA_CHECK(cudaMalloc(&q, std::max<size_t>(n, 1) * sizeof(T)));
        owned_.push_back(q);
    }
    GpuTTCHit* hits_dev() const { return reinterpret_cast<GpuTTCHit*>(hit_buf_ + kHitOffset); }

    // Same as TTCDetector::record() in ttc.cpp
    void record(const GpuTTCHit& h) {
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(h.f)) << 32) | static_cast<uint32_t>(h.l);
        auto it = open_.find(key);
        if (it != open_.end()) {
            tsa::TTCEvent& ev = events_[it->second];
            if (t_ - ev.t_end <= p_.encounter_gap) {
                ev.t_end = t_;
                if (h.ttc < ev.ttc) { ev.ttc = h.ttc; ev.t = t_; ev.x = h.x; ev.y = h.y; ev.gap = h.gap; ev.closing = h.c; }
                return;
            }
        }
        events_.push_back({h.f, h.l, h.ttc, t_, h.x, h.y, h.gap, h.c, t_, t_});
        open_[key] = events_.size() - 1;
    }

    tsa::TTCParams p_;
    int M_, T_ = 0, hit_cap_, n_ = 0;
    double t_ = 0;
    TTCVeh<R> V_{};
    TTCGrid<R> G_{};
    std::vector<void*> owned_;
    void* scan_tmp_ = nullptr;
    size_t scan_bytes_ = 0, box_bytes_ = 0;
    uint8_t *box_host_ = nullptr, *box_dev_ = nullptr, *hit_buf_ = nullptr, *hit_host_ = nullptr;
    cudaStream_t stream_{};
    cudaEvent_t ev0_{}, ev1_{};
    float kernel_ms_ = 0.f;
    std::vector<tsa::TTCEvent> events_;
    std::unordered_map<uint64_t, size_t> open_;
};

}  // namespace tsa_gpu
