// GPU kinematics: fit a curve over each track's past positions, one thread per vehicle.
//
// Same math as tsa/kinematics.py and cpp/src/kinematics.cpp. This is the first
// kernel, so the design choices are spelled out here:
//
// 1. WHO DOES WHAT. Tracker IDs have big gaps and keep growing, so the CPU
//    keeps the ID -> slot lookup table (cheap, one lookup per vehicle) and only
//    sends the small slot numbers to the GPU. The GPU does the math. You could
//    make a hash table on the GPU, but at these sizes it wouldn't help.
//
// 2. ONE THREAD PER VEHICLE. Each vehicle shows up at most once per frame, so
//    each thread is the only one touching its slot's history. That means no
//    atomics and no race conditions. (The CPU checks the "at most once" part.)
//
// 3. HISTORY STORED BY SAMPLE, NOT BY VEHICLE. Each slot keeps its last W
//    positions. The obvious way, [slot*W + k], makes thread j read address
//    j*W + k, so neighboring threads are W values apart and one warp (32
//    threads) has to read 32 separate chunks of memory. Storing it as
//    [k*capacity + slot] puts position k of neighboring slots next to each
//    other, so a warp's reads get combined into one (coalesced) as long as its
//    threads have nearby slots, which they mostly do since slots are small
//    numbers that get reused. The catch is the number of slots has to be
//    picked up front.
//
// 4. FLOAT WITHOUT LOSING PRECISION. Gaming GPUs run double precision 64x
//    slower than float, so the kernel is a template and normally uses float.
//    A few tricks keep float accurate:
//      * time is fit as tau = (t - t_now)/T, which goes from -1 to 0;
//      * positions are shifted so the newest one is at 0 before summing. On a
//        10 km synthetic map x is around 10,000 m, and sums of tau^k * x would
//        lose almost all their decimals in float. Fitting x - x_newest (a few
//        meters) avoids that, and the offset gets added back at the end;
//      * timestamps stay in double. A float holding t = 240 s can only tell
//        times about 15 us apart, and the fit subtracts timestamps that are
//        33 ms apart, so the error would keep growing the longer the video
//        runs (hours of video would visibly mess up the speeds). Only the
//        subtraction t_k - t_now is done in double (W of them per thread, so
//        it doesn't matter that double is slow), and the small result gets
//        converted to float. This is called "mixed precision".
//    The double version is there to show the logic matches the CPU exactly
//    (other than rounding). The float version shows what using float costs.
//
// 5. ONE UPLOAD, ONE KERNEL, ONE DOWNLOAD PER FRAME. With about 30 vehicles a
//    frame is only a few hundred bytes, and every cudaMemcpy has a fixed cost
//    of about 5-10 us. So the frame's inputs get packed into one buffer (one
//    copy), and the outputs too. That buffer is pinned memory, which the GPU
//    can copy from directly without an extra copy in between, and which is
//    needed for asynchronous copies anyway.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "slot_map.hpp"

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess)                                                          \
            throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(err_) + \
                                     " at " __FILE__ ":" + std::to_string(__LINE__) + ": " + \
                                     cudaGetErrorString(err_));                           \
    } while (0)

namespace tsa_gpu {

template <typename R>
struct KinHistory {            // on the GPU, stored by sample: (k, slot) is at k*cap + slot
    double* t;                 // always double, see note 4
    R* x;
    R* y;
    int32_t* next;             // per slot: where to write next in the ring buffer
    int32_t* count;            // per slot: how many positions it has (<= W)
    int cap;                   // number of slots
};

struct KinInput {              // on the GPU, one entry per vehicle in the frame
    const int32_t* slot;
    const float* x;
    const float* y;
    const int32_t* id;         // tracker ID (not used here, but later stages need it)
    const uint8_t* created;    // 1 = slot was just given out, so clear its history
};

template <typename R>
struct KinOutput {             // on the GPU, one entry per vehicle, in input order
    R *x, *y, *vx, *vy, *ax, *ay;
    uint8_t* valid;
};

template <typename R>
__global__ void kinematics_kernel(int n, double t_now, KinInput in, KinHistory<R> h, KinOutput<R> out,
                                  int W, int min_points) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int s = in.slot[i];
    const size_t cap = static_cast<size_t>(h.cap);
    int nxt = in.created[i] ? 0 : h.next[s];
    int cnt = in.created[i] ? 0 : h.count[s];

    // Add this frame's position to the slot's ring buffer
    const R x_new = static_cast<R>(in.x[i]);
    const R y_new = static_cast<R>(in.y[i]);
    h.t[nxt * cap + s] = t_now;
    h.x[nxt * cap + s] = x_new;
    h.y[nxt * cap + s] = y_new;
    nxt = (nxt + 1) % W;
    cnt = min(cnt + 1, W);
    h.next[s] = nxt;
    h.count[s] = cnt;

    // Same simpler-curve fallback as the CPU versions
    const int degree = cnt >= min_points ? 2 : (cnt >= 2 ? 1 : 0);

    // Rescale time so tau goes from -1 to 0. Timestamps only go up, so the
    // oldest one is at the write position once the ring is full, or at 0 if
    // not. No searching needed
    const double t_min = h.t[(cnt == W ? nxt : 0) * cap + s];
    const R invT = static_cast<R>(1.0 / fmax(t_now - t_min, 1e-9));

    // Running sums, with positions shifted so the newest one is at 0
    R S0 = 0, S1 = 0, S2 = 0, S3 = 0, S4 = 0, X0 = 0, X1 = 0, X2 = 0, Y0 = 0, Y1 = 0, Y2 = 0;
    for (int k = 0; k < cnt; ++k) {
        const R tau = static_cast<R>(h.t[k * cap + s] - t_now) * invT;   // subtract in double, then convert
        const R dx = h.x[k * cap + s] - x_new;
        const R dy = h.y[k * cap + s] - y_new;
        const R tau2 = tau * tau;
        S0 += R(1); S1 += tau; S2 += tau2; S3 += tau2 * tau; S4 += tau2 * tau2;
        X0 += dx; X1 += tau * dx; X2 += tau2 * dx;
        Y0 += dy; Y1 += tau * dy; Y2 += tau2 * dy;
    }

    R px = 0, py = 0, vx = 0, vy = 0, ax = 0, ay = 0;
    if (degree == 0) {
        px = X0 / S0;
        py = Y0 / S0;
    } else if (degree == 1) {
        const R det = S0 * S2 - S1 * S1;
        px = (X0 * S2 - S1 * X1) / det;
        py = (Y0 * S2 - S1 * Y1) / det;
        vx = (S0 * X1 - S1 * X0) / det * invT;
        vy = (S0 * Y1 - S1 * Y0) / det * invT;
    } else {
        // Symmetric 3x3 [S0 S1 S2; S1 S2 S3; S2 S3 S4], inverted with the cofactor
        // formula. The same inverse works for both x and y
        const R c00 = S2 * S4 - S3 * S3, c01 = S2 * S3 - S1 * S4, c02 = S1 * S3 - S2 * S2;
        const R c11 = S0 * S4 - S2 * S2, c12 = S1 * S2 - S0 * S3, c22 = S0 * S2 - S1 * S1;
        const R inv_det = R(1) / (S0 * c00 + S1 * c01 + S2 * c02);
        px = (c00 * X0 + c01 * X1 + c02 * X2) * inv_det;
        py = (c00 * Y0 + c01 * Y1 + c02 * Y2) * inv_det;
        vx = (c01 * X0 + c11 * X1 + c12 * X2) * inv_det * invT;
        vy = (c01 * Y0 + c11 * Y1 + c12 * Y2) * inv_det * invT;
        ax = R(2) * (c02 * X0 + c12 * X1 + c22 * X2) * inv_det * invT * invT;
        ay = R(2) * (c02 * Y0 + c12 * Y1 + c22 * Y2) * inv_det * invT * invT;
    }

    // Coalesced writes: thread i writes spot i of each output array
    out.x[i] = x_new + px;
    out.y[i] = y_new + py;
    out.vx[i] = vx;
    out.vy[i] = vy;
    out.ax[i] = ax;
    out.ay[i] = ay;
    out.valid[i] = cnt >= min_points;
}

// CPU side: slot lookups, packed copies, launching the kernel, removing old tracks
template <typename R>
class GpuKinematics {
public:
    GpuKinematics(int slot_capacity, int max_obs, int window = 15, int min_points = 5,
                  double stale_after = 1.0, double t_base = 0.0)
        : cap_(slot_capacity), max_obs_(max_obs), W_(window), min_points_(min_points),
          stale_after_(stale_after), t_base_(t_base), last_seen_(slot_capacity, 0.0),
          seen_frame_(slot_capacity, -1) {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUDA_CHECK(cudaEventCreate(&ev0_));
        CUDA_CHECK(cudaEventCreate(&ev1_));
        const size_t hist = static_cast<size_t>(cap_) * W_;
        CUDA_CHECK(cudaMalloc(&h_.t, hist * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&h_.x, hist * sizeof(R)));
        CUDA_CHECK(cudaMalloc(&h_.y, hist * sizeof(R)));
        CUDA_CHECK(cudaMalloc(&h_.next, cap_ * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&h_.count, cap_ * sizeof(int32_t)));
        h_.cap = cap_;
        // Packed input: slot[n] | x[n] | y[n] | id[n] | created[n]  (17 bytes per vehicle)
        in_bytes_ = static_cast<size_t>(max_obs_) * 17;
        // Packed output: x|y|vx|vy|ax|ay (6 R each) | valid[n]
        out_bytes_ = static_cast<size_t>(max_obs_) * (6 * sizeof(R) + 1);
        CUDA_CHECK(cudaMallocHost(&in_host_, in_bytes_));    // pinned
        CUDA_CHECK(cudaMallocHost(&out_host_, out_bytes_));  // pinned
        CUDA_CHECK(cudaMalloc(&in_dev_, in_bytes_));
        CUDA_CHECK(cudaMalloc(&out_dev_, out_bytes_));
    }

    ~GpuKinematics() {
        cudaFree(h_.t); cudaFree(h_.x); cudaFree(h_.y); cudaFree(h_.next); cudaFree(h_.count);
        cudaFreeHost(in_host_); cudaFreeHost(out_host_);
        cudaFree(in_dev_); cudaFree(out_dev_);
        cudaEventDestroy(ev0_); cudaEventDestroy(ev1_);
        cudaStreamDestroy(stream_);
    }
    GpuKinematics(const GpuKinematics&) = delete;
    GpuKinematics& operator=(const GpuKinematics&) = delete;

    // Process one frame and wait for it. After it returns, the host_* functions have the results
    void update(double t, const int32_t* ids, const float* xs, const float* ys, int n) {
        enqueue(t, ids, xs, ys, n);
        download();
        finish();
    }

    // update() split into its three steps, for pipelines that keep results on the GPU:
    //   enqueue   slot lookups on the CPU, upload, launch the kernel (doesn't wait)
    //   download  queue up copying the outputs back to the CPU (optional)
    //   finish    wait for the stream and read the kernel's timer
    // Later stages (PET) launch their kernels on stream() between enqueue and
    // finish, reading device_in()/device_out() straight from GPU memory, so
    // nothing has to go back to the CPU and up again
    void enqueue(double t, const int32_t* ids, const float* xs, const float* ys, int n) {
        if (n > max_obs_) throw std::runtime_error("frame larger than max_obs");
        ++frame_no_;
        n_ = n;
        // CPU: look up the slots and pack the inputs into the pinned buffer
        int32_t* slot = reinterpret_cast<int32_t*>(in_host_);
        float* px = reinterpret_cast<float*>(in_host_ + 4 * size_t(n));
        float* py = reinterpret_cast<float*>(in_host_ + 8 * size_t(n));
        int32_t* pid = reinterpret_cast<int32_t*>(in_host_ + 12 * size_t(n));
        uint8_t* created = in_host_ + 16 * size_t(n);
        for (int i = 0; i < n; ++i) {
            bool fresh = false;
            const int32_t s = slots_.acquire(ids[i], fresh);
            if (s >= cap_) throw std::runtime_error("slot capacity exceeded; raise it");
            if (seen_frame_[s] == frame_no_)
                throw std::runtime_error("track id appears twice in one frame");
            seen_frame_[s] = frame_no_;
            slot[i] = s;
            px[i] = xs[i];
            py[i] = ys[i];
            pid[i] = ids[i];
            created[i] = fresh ? 1 : 0;
            last_seen_[s] = t;
        }
        launched_ = n > 0;
        if (launched_) {
            const size_t in_used = 17 * size_t(n);
            CUDA_CHECK(cudaMemcpyAsync(in_dev_, in_host_, in_used, cudaMemcpyHostToDevice, stream_));
            const int block = 128;
            const int grid = (n + block - 1) / block;
            CUDA_CHECK(cudaEventRecord(ev0_, stream_));
            kinematics_kernel<R><<<grid, block, 0, stream_>>>(n, t - t_base_, device_in(), h_, device_out(),
                                                              W_, min_points_);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1_, stream_));
        }
        // Bookkeeping on the CPU only, the GPU already has this frame's slots
        prune(t);
    }

    void download() {
        if (launched_)
            CUDA_CHECK(cudaMemcpyAsync(out_host_, out_dev_, (6 * sizeof(R) + 1) * size_t(n_),
                                       cudaMemcpyDeviceToHost, stream_));
    }

    void finish() {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        kernel_ms_ = 0.f;
        if (launched_) CUDA_CHECK(cudaEventElapsedTime(&kernel_ms_, ev0_, ev1_));
    }

    int n() const { return n_; }
    int slot_capacity() const { return cap_; }
    cudaStream_t stream() const { return stream_; }
    float kernel_ms() const { return kernel_ms_; }
    KinOutput<R> host_out() const { return layout_out(out_host_, n_); }
    // This frame's inputs/results in GPU memory (for the kernels that run next, like PET)
    KinOutput<R> device_out() const { return layout_out(out_dev_, n_); }
    KinInput device_in() const {
        const size_t n = static_cast<size_t>(n_);
        return {reinterpret_cast<const int32_t*>(in_dev_), reinterpret_cast<const float*>(in_dev_ + 4 * n),
                reinterpret_cast<const float*>(in_dev_ + 8 * n), reinterpret_cast<const int32_t*>(in_dev_ + 12 * n),
                in_dev_ + 16 * n};
    }

private:
    static KinOutput<R> layout_out(uint8_t* base, int n) {
        R* r = reinterpret_cast<R*>(base);
        return {r, r + n, r + 2 * n, r + 3 * n, r + 4 * n, r + 5 * n,
                base + 6 * sizeof(R) * size_t(n)};
    }

    void prune(double t) {
        for (size_t s = 0; s < slots_.capacity(); ++s) {
            const int32_t slot = static_cast<int32_t>(s);
            if (slots_.id_of(slot) >= 0 && t - last_seen_[s] > stale_after_) slots_.release(slot);
        }
    }

    int cap_, max_obs_, W_, min_points_;
    double stale_after_, t_base_;
    tsa::SlotMap slots_;
    std::vector<double> last_seen_;
    std::vector<int64_t> seen_frame_;
    int64_t frame_no_ = 0;
    int n_ = 0;
    bool launched_ = false;

    KinHistory<R> h_{};
    uint8_t *in_host_ = nullptr, *out_host_ = nullptr, *in_dev_ = nullptr, *out_dev_ = nullptr;
    size_t in_bytes_ = 0, out_bytes_ = 0;
    cudaStream_t stream_{};
    cudaEvent_t ev0_{}, ev1_{};
    float kernel_ms_ = 0.f;
};

}  // namespace tsa_gpu
