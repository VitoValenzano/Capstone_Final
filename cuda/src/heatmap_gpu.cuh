// GPU heatmaps. Same grids as tsa/heatmap.py and cpp/src/heatmap.cpp (heatmap.py
// explains the layers, the cell center rule and the fading trick). Runs after
// the kinematics kernel on the same stream and reads its results (raw
// positions, smoothed velocity, valid flag) straight from GPU memory.
//
// There are two versions that make the same grid, to compare the two usual
// ways of handling "lots of threads writing to one shared array":
//
// A. ATOMICS straight into global memory (HeatMode::Scatter).
//    One warp per vehicle. Its 32 threads go through the cells of the box around
//    the vehicle (neighboring threads -> neighboring cells in a row, so a warp's
//    writes are mostly next to each other) and atomicAdd into every covered
//    cell. Two vehicles can cover the same cell, so the atomics are needed.
//    It's simple and doesn't need any sorting, but every covered cell costs 1-3
//    atomic updates, and vehicles that overlap (like in a queue) fight over
//    the same cells.
//
// B. TILE OWNERSHIP (HeatMode::Tiles). The textbook trick for histograms is to
//    give each block its own private copy in shared memory and merge the copies
//    with atomics at the end. This goes a step further: the grid is cut into
//    32 x 32 cell tiles and each tile is OWNED by one block for the frame. Each
//    thread owns 4 cells and keeps them in registers. The vehicles listed for
//    the tile get loaded through shared memory, every thread adds their
//    contributions to its cells, and then writes each cell back once. So there
//    are no atomics on the grid at all, and each cell is read and written once
//    per frame.
//    It needs the vehicles sorted into tiles first (kernels 1-3 below):
//      1. prep: each vehicle's box, then atomicAdd a count on every tile its box
//         touches. Whichever vehicle takes a tile's count from 0 to 1 adds the
//         tile to the ACTIVE list, so the frame only ever looks at tiles that
//         have traffic.
//      2. alloc: each active tile reserves its piece of the entry array with one
//         atomicAdd on a shared counter. Normally you'd do a prefix sum over ALL
//         tiles here, but the grid can have millions of tiles and only a few
//         thousand have anything in them, and a prefix sum would touch all of them.
//      3. fill: each vehicle writes its index into the pieces of its tiles.
//      4. paint: a fixed set of blocks loops over the active list (the list's
//         length is read on the GPU, so the CPU doesn't need it to size the
//         launch). A thread only loads one of its cells when a vehicle first
//         covers it, and only stores the cells it changed. When a block finishes
//         a tile it resets that tile's counters, so nothing has to be cleared
//         for the next frame (no memset over every tile).
//
// Same results every run? Within one frame every vehicle adds the SAME value
// dt*gain to occupancy and moving, so those sums don't depend on the order
// things get added in, and both layers match C++ exactly in double, in both
// versions. The speed layer adds different values, so its last few digits
// depend on the order (atomics in A, the entry order in B) and on the GPU
// kinematics (1e-10 off from C++).
//
// Double version: multiplies aren't merged into FMA (__dmul_rn) so the inside
// test and the box around the vehicle round exactly like C++.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "heatmap.hpp"
#include "kinematics_gpu.cuh"
#include "pet_gpu.cuh"   // mul_nofma, CUDA_CHECK

namespace tsa_gpu {

enum class HeatMode { Scatter, Tiles };

constexpr int kHeatTile = 32;                                  // cells per tile side
constexpr int kHeatThreads = 256;                              // threads per paint block
constexpr int kHeatRows = kHeatTile * kHeatTile / kHeatThreads;  // cells per thread (4)

struct HeatBoxes {               // this frame's raw boxes (uploaded)
    const float *w, *h, *angle;
    const int16_t* cls;
};

template <typename R>
struct HeatVeh {                 // for each vehicle in the current frame
    R *x, *y, *hl, *hw, *ux, *uy, *speed;
    int32_t *ix0, *ix1, *iy0, *iy1;   // cells the box around it covers; ix0 > ix1 = not painted
    uint8_t* valid;
};

template <typename R>
struct HeatRaster {
    R* layer;                    // [3][H][W]: occupancy, moving, speed
    int W, H;
    R x0, y0, cell;
};

struct HeatTiles {
    int32_t *count, *cursor, *start, *active, *entries;
    int32_t* counters;           // [0] active tiles, [1] entries used, [2] ran out of room flag
    int tiles_x, entry_cap;
};

// Kernel 1: each vehicle's box + the box around it (same math as Heatmap::update in heatmap.cpp)
template <typename R>
__global__ void heat_prep_kernel(int n, KinInput in, KinOutput<R> kin, HeatBoxes box, HeatVeh<R> V,
                                 HeatRaster<R> ras, HeatTiles T, int pedestrian_class, bool bin) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    V.ix0[i] = 1; V.ix1[i] = 0;                         // "not painted" unless set below
    if (box.cls[i] == pedestrian_class) return;
    const R w = box.w[i], h = box.h[i];
    const bool along_w = w >= h;
    const double a = along_w ? double(box.angle[i]) : double(box.angle[i]) + 3.14159265358979323846 / 2;
    const R hl = R(0.5) * (along_w ? w : h), hw = R(0.5) * (along_w ? h : w);
    const R ux = static_cast<R>(cos(a)), uy = static_cast<R>(sin(a));
    const R x = in.x[i], y = in.y[i];
    const R ex = mul_nofma(hl, R(fabs(ux))) + mul_nofma(hw, R(fabs(uy)));
    const R ey = mul_nofma(hl, R(fabs(uy))) + mul_nofma(hw, R(fabs(ux)));
    const int ix0 = max(0, static_cast<int>(floor((x - ex - ras.x0) / ras.cell)));
    const int ix1 = min(ras.W - 1, static_cast<int>(floor((x + ex - ras.x0) / ras.cell)));
    const int iy0 = max(0, static_cast<int>(floor((y - ey - ras.y0) / ras.cell)));
    const int iy1 = min(ras.H - 1, static_cast<int>(floor((y + ey - ras.y0) / ras.cell)));
    if (ix0 > ix1 || iy0 > iy1) return;
    V.x[i] = x; V.y[i] = y; V.hl[i] = hl; V.hw[i] = hw; V.ux[i] = ux; V.uy[i] = uy;
    V.speed[i] = hypot(kin.vx[i], kin.vy[i]);
    V.valid[i] = kin.valid[i];
    V.ix0[i] = ix0; V.ix1[i] = ix1; V.iy0[i] = iy0; V.iy1[i] = iy1;
    if (!bin) return;
    for (int ty = iy0 / kHeatTile; ty <= iy1 / kHeatTile; ++ty)
        for (int tx = ix0 / kHeatTile; tx <= ix1 / kHeatTile; ++tx) {
            const int tt = ty * T.tiles_x + tx;
            if (atomicAdd(&T.count[tt], 1) == 0) T.active[atomicAdd(&T.counters[0], 1)] = tt;
        }
}

// Is the center of cell (ix, iy) inside vehicle k's box? a = along it, b = across it
template <typename R>
__device__ __forceinline__ bool heat_inside(R cx, R cy, R x, R y, R hl, R hw, R ux, R uy) {
    const R dx = cx - x, dy = cy - y;
    const R a = mul_nofma(dx, ux) + mul_nofma(dy, uy);
    const R b = mul_nofma(dy, ux) - mul_nofma(dx, uy);
    return fabs(a) <= hl && fabs(b) <= hw;
}
template <typename R>
__device__ __forceinline__ R heat_center(R origin, int i, R cell) {
    return origin + mul_nofma(R(i) + R(0.5), cell);
}

// A. One warp per vehicle, atomics into the grid
template <typename R>
__global__ void heat_scatter_kernel(int n, HeatVeh<R> V, HeatRaster<R> ras, R wgt) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (k >= n) return;
    const int ix0 = V.ix0[k], ix1 = V.ix1[k], iy0 = V.iy0[k], iy1 = V.iy1[k];
    if (ix0 > ix1) return;
    const R x = V.x[k], y = V.y[k], hl = V.hl[k], hw = V.hw[k], ux = V.ux[k], uy = V.uy[k];
    const bool valid = V.valid[k];
    const R ws = mul_nofma(wgt, V.speed[k]);
    const int nx = ix1 - ix0 + 1, cells = nx * (iy1 - iy0 + 1);
    const size_t plane = size_t(ras.W) * ras.H;
    for (int c = lane; c < cells; c += 32) {
        const int ix = ix0 + c % nx, iy = iy0 + c / nx;
        if (!heat_inside(heat_center(ras.x0, ix, ras.cell), heat_center(ras.y0, iy, ras.cell), x, y, hl, hw, ux, uy))
            continue;
        const size_t q = size_t(iy) * ras.W + ix;
        atomicAdd(&ras.layer[q], wgt);
        if (valid) {
            atomicAdd(&ras.layer[plane + q], wgt);
            atomicAdd(&ras.layer[2 * plane + q], ws);
        }
    }
}

// B2. Each active tile reserves its piece of the entry array
__global__ void heat_alloc_kernel(HeatTiles T) {
    const int na = T.counters[0];
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < na; a += gridDim.x * blockDim.x) {
        const int tt = T.active[a];
        T.start[tt] = atomicAdd(&T.counters[1], T.count[tt]);
    }
}

// B3. Each vehicle adds itself to its tiles' lists
template <typename R>
__global__ void heat_fill_kernel(int n, HeatVeh<R> V, HeatTiles T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || V.ix0[i] > V.ix1[i]) return;
    for (int ty = V.iy0[i] / kHeatTile; ty <= V.iy1[i] / kHeatTile; ++ty)
        for (int tx = V.ix0[i] / kHeatTile; tx <= V.ix1[i] / kHeatTile; ++tx) {
            const int tt = ty * T.tiles_x + tx;
            const int pos = T.start[tt] + atomicAdd(&T.cursor[tt], 1);
            if (pos < T.entry_cap) T.entries[pos] = i;
            else T.counters[2] = 1;
        }
}

// B4. A fixed set of blocks, one tile at a time; each thread owns 4 cells of a column
template <typename R>
__global__ void __launch_bounds__(kHeatThreads) heat_tile_kernel(HeatVeh<R> V, HeatRaster<R> ras, HeatTiles T, R wgt) {
    __shared__ R s_x[kHeatThreads], s_y[kHeatThreads], s_hl[kHeatThreads], s_hw[kHeatThreads];
    __shared__ R s_ux[kHeatThreads], s_uy[kHeatThreads], s_ws[kHeatThreads];
    __shared__ int s_ix0[kHeatThreads], s_ix1[kHeatThreads], s_iy0[kHeatThreads], s_iy1[kHeatThreads];
    __shared__ uint8_t s_valid[kHeatThreads];
    const int tid = threadIdx.x;
    const int na = T.counters[0];
    const size_t plane = size_t(ras.W) * ras.H;
    for (int a = blockIdx.x; a < na; a += gridDim.x) {
        const int tt = T.active[a];
        const int ix = (tt % T.tiles_x) * kHeatTile + (tid % kHeatTile);
        const int iyb = (tt / T.tiles_x) * kHeatTile + tid / kHeatTile;     // rows iyb + 8r
        const R cx = heat_center(ras.x0, ix, ras.cell);
        // A cell only gets loaded the first time it's hit and only gets stored
        // if it was hit. With light traffic most cells in an active tile never
        // get covered, and reading + writing all of them would take longer
        // than the painting itself
        R occ[kHeatRows], mov[kHeatRows], spd[kHeatRows];
        bool hit[kHeatRows];
#pragma unroll
        for (int r = 0; r < kHeatRows; ++r) hit[r] = false;
        const int begin = T.start[tt];
        const int cnt = max(0, min(T.count[tt], T.entry_cap - begin));
        for (int base = 0; base < cnt; base += kHeatThreads) {
            __syncthreads();                                 // wait until everyone's done with the last chunk
            if (base + tid < cnt) {
                const int k = T.entries[begin + base + tid];
                s_x[tid] = V.x[k]; s_y[tid] = V.y[k]; s_hl[tid] = V.hl[k]; s_hw[tid] = V.hw[k];
                s_ux[tid] = V.ux[k]; s_uy[tid] = V.uy[k]; s_ws[tid] = mul_nofma(wgt, V.speed[k]);
                s_ix0[tid] = V.ix0[k]; s_ix1[tid] = V.ix1[k]; s_iy0[tid] = V.iy0[k]; s_iy1[tid] = V.iy1[k];
                s_valid[tid] = V.valid[k];
            }
            __syncthreads();
            const int m = min(kHeatThreads, cnt - base);
            for (int j = 0; j < m; ++j) {
                if (ix < s_ix0[j] || ix > s_ix1[j]) continue;   // same j for the whole block, so it's one shared read
#pragma unroll
                for (int r = 0; r < kHeatRows; ++r) {
                    const int iy = iyb + r * (kHeatThreads / kHeatTile);
                    if (iy < s_iy0[j] || iy > s_iy1[j]) continue;
                    if (!heat_inside(cx, heat_center(ras.y0, iy, ras.cell), s_x[j], s_y[j], s_hl[j], s_hw[j], s_ux[j],
                                     s_uy[j]))
                        continue;
                    if (!hit[r]) {
                        hit[r] = true;
                        const size_t q = size_t(iy) * ras.W + ix;
                        occ[r] = ras.layer[q]; mov[r] = ras.layer[plane + q]; spd[r] = ras.layer[2 * plane + q];
                    }
                    occ[r] += wgt;
                    if (s_valid[j]) { mov[r] += wgt; spd[r] += s_ws[j]; }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < kHeatRows; ++r) {
            const int iy = iyb + r * (kHeatThreads / kHeatTile);
            if (!hit[r]) continue;   // if it was hit then ix < W and iy < H (it's inside the box's clamped range)
            const size_t q = size_t(iy) * ras.W + ix;
            ras.layer[q] = occ[r];
            ras.layer[plane + q] = mov[r];
            ras.layer[2 * plane + q] = spd[r];
        }
        __syncthreads();                                     // wait until everyone has read count/start
        if (tid == 0) { T.count[tt] = 0; T.cursor[tt] = 0; }  // clean up for the next frame
    }
}

template <typename R>
__global__ void heat_scale_kernel(R* layer, size_t n, R s) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        layer[i] *= s;
}

template <typename R>
class GpuHeatmap {
public:
    GpuHeatmap(tsa::Raster r, int max_obs, HeatMode mode, double tau = 0.0, int pedestrian_class = 0,
               int entries_per_obs = 16)
        : r_(r), mode_(mode), tau_(tau), ped_(pedestrian_class), M_(max_obs) {
        cells_ = size_t(3) * r.W * r.H;
        CUDA_CHECK(cudaMalloc(&layer_, cells_ * sizeof(R)));
        CUDA_CHECK(cudaMemset(layer_, 0, cells_ * sizeof(R)));
        alloc(V_.x, M_); alloc(V_.y, M_); alloc(V_.hl, M_); alloc(V_.hw, M_); alloc(V_.ux, M_); alloc(V_.uy, M_);
        alloc(V_.speed, M_); alloc(V_.ix0, M_); alloc(V_.ix1, M_); alloc(V_.iy0, M_); alloc(V_.iy1, M_);
        alloc(V_.valid, M_);
        T_.tiles_x = (r.W + kHeatTile - 1) / kHeatTile;
        const size_t tiles = size_t(T_.tiles_x) * ((r.H + kHeatTile - 1) / kHeatTile);
        T_.entry_cap = std::max(1, max_obs * entries_per_obs);
        if (mode_ == HeatMode::Tiles) {
            alloc(T_.count, tiles); alloc(T_.cursor, tiles); alloc(T_.start, tiles);
            alloc(T_.active, tiles);
            alloc(T_.entries, T_.entry_cap);
            CUDA_CHECK(cudaMemset(T_.count, 0, tiles * sizeof(int32_t)));    // just once, tiles clean up after themselves
            CUDA_CHECK(cudaMemset(T_.cursor, 0, tiles * sizeof(int32_t)));
        }
        alloc(T_.counters, 4);
        CUDA_CHECK(cudaMemset(T_.counters, 0, 4 * sizeof(int32_t)));
        box_bytes_ = size_t(std::max(M_, 1)) * 14;
        CUDA_CHECK(cudaMallocHost(&box_host_, box_bytes_));
        CUDA_CHECK(cudaMalloc(&box_dev_, box_bytes_));
        CUDA_CHECK(cudaEventCreate(&ev0_));
        CUDA_CHECK(cudaEventCreate(&ev1_));
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        paint_blocks_ = sms * 6;   // about 6 blocks of 256 threads per SM (the GPU's cores), and they stay running
    }
    ~GpuHeatmap() {
        for (void* q : owned_) cudaFree(q);
        cudaFree(layer_); cudaFree(box_dev_); cudaFreeHost(box_host_);
        cudaEventDestroy(ev0_); cudaEventDestroy(ev1_);
    }
    GpuHeatmap(const GpuHeatmap&) = delete;
    GpuHeatmap& operator=(const GpuHeatmap&) = delete;

    // Queue this frame on the kinematics stream. cls..angle are the raw boxes, same order as kinematics
    void enqueue(double t, double dt, const GpuKinematics<R>& kin, const int16_t* cls, const float* w, const float* h,
                 const float* angle) {
        stream_ = kin.stream();
        const int n = kin.n();
        const double g = gain(t);                // might queue a rescale of the grid first
        CUDA_CHECK(cudaEventRecord(ev0_, stream_));
        if (n > 0) {
            const size_t nn = size_t(n);
            std::memcpy(box_host_, w, 4 * nn);
            std::memcpy(box_host_ + 4 * nn, h, 4 * nn);
            std::memcpy(box_host_ + 8 * nn, angle, 4 * nn);
            std::memcpy(box_host_ + 12 * nn, cls, 2 * nn);
            CUDA_CHECK(cudaMemcpyAsync(box_dev_, box_host_, 14 * nn, cudaMemcpyHostToDevice, stream_));
            const HeatBoxes box{reinterpret_cast<const float*>(box_dev_), reinterpret_cast<const float*>(box_dev_ + 4 * nn),
                               reinterpret_cast<const float*>(box_dev_ + 8 * nn),
                               reinterpret_cast<const int16_t*>(box_dev_ + 12 * nn)};
            const HeatRaster<R> ras = raster_dev();
            const R wgt = static_cast<R>(dt * g);
            const bool tiles = mode_ == HeatMode::Tiles;
            if (tiles) CUDA_CHECK(cudaMemsetAsync(T_.counters, 0, 2 * sizeof(int32_t), stream_));
            const int block = 128, grid = (n + block - 1) / block;
            heat_prep_kernel<R><<<grid, block, 0, stream_>>>(n, kin.device_in(), kin.device_out(), box, V_, ras, T_,
                                                             ped_, tiles);
            CUDA_CHECK(cudaGetLastError());
            if (!tiles) {
                heat_scatter_kernel<R><<<(n * 32 + 255) / 256, 256, 0, stream_>>>(n, V_, ras, wgt);
            } else {
                heat_alloc_kernel<<<64, 256, 0, stream_>>>(T_);
                CUDA_CHECK(cudaGetLastError());
                heat_fill_kernel<R><<<grid, block, 0, stream_>>>(n, V_, T_);
                CUDA_CHECK(cudaGetLastError());
                heat_tile_kernel<R><<<paint_blocks_, kHeatThreads, 0, stream_>>>(V_, ras, T_, wgt);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaEventRecord(ev1_, stream_));
    }

    // After waiting for the stream (the caller's kinematics finish())
    float kernel_ms() const {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0_, ev1_));
        return ms;
    }

    // Copy the grid back to the CPU with fading applied at time t (what the
    // dashboard does every few frames). Throws if the tile entry array ever ran out of room
    std::vector<double> download(double t) {
        std::vector<R> tmp(cells_);
        int32_t flags[4];
        CUDA_CHECK(cudaMemcpyAsync(tmp.data(), layer_, cells_ * sizeof(R), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(flags, T_.counters, sizeof(flags), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (flags[2]) throw std::runtime_error("heatmap tile entries overflowed; raise entries_per_obs");
        const double s = (tau_ > 0 && have_ref_) ? std::exp(-(t - t_ref_) / tau_) : 1.0;
        std::vector<double> out(cells_);
        for (size_t i = 0; i < cells_; ++i) out[i] = double(tmp[i]) * s;
        return out;
    }
    const tsa::Raster& raster() const { return r_; }

private:
    template <typename T>
    void alloc(T*& q, size_t n) {
        CUDA_CHECK(cudaMalloc(&q, std::max<size_t>(n, 1) * sizeof(T)));
        owned_.push_back(q);
    }
    HeatRaster<R> raster_dev() const {
        return {layer_, r_.W, r_.H, static_cast<R>(r_.x0), static_cast<R>(r_.y0), static_cast<R>(r_.cell)};
    }
    // Same rule as Heatmap::gain in heatmap.cpp, but the rescale runs on the GPU
    double gain(double t) {
        if (tau_ <= 0) return 1.0;
        if (!have_ref_) { have_ref_ = true; t_ref_ = t; }
        double g = std::exp((t - t_ref_) / tau_);
        if (g > tsa::kHeatRenorm) {
            heat_scale_kernel<R><<<256, 256, 0, stream_>>>(layer_, cells_, static_cast<R>(1.0 / g));
            CUDA_CHECK(cudaGetLastError());
            t_ref_ = t;
            g = 1.0;
        }
        return g;
    }

    tsa::Raster r_;
    HeatMode mode_;
    double tau_;
    int ped_, M_, paint_blocks_ = 0;
    size_t cells_ = 0, box_bytes_ = 0;
    bool have_ref_ = false;
    double t_ref_ = 0;
    R* layer_ = nullptr;
    HeatVeh<R> V_{};
    HeatTiles T_{};
    std::vector<void*> owned_;
    uint8_t *box_host_ = nullptr, *box_dev_ = nullptr;
    cudaStream_t stream_{};
    cudaEvent_t ev0_{}, ev1_{};
};

}  // namespace tsa_gpu
