// Quick test that the CUDA setup works: prints the GPU info, runs a kernel,
// checks the result against the CPU and times it with CUDA events.
//
// The kernel is SAXPY (y = a*x + y), basically the "hello world" of CUDA:
//   * one thread per element, and neighboring threads touch neighboring
//     elements, so the reads and writes get combined (coalesced);
//   * the loop steps by the total number of threads (a "grid-stride loop"),
//     so a fixed number of threads can cover any n.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                             \
    do {                                                                             \
        cudaError_t err_ = (call);                                                   \
        if (err_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_), \
                         __FILE__, __LINE__, cudaGetErrorString(err_));             \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
        y[i] = a * x[i] + y[i];
}

int main() {
    int dev = 0;
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    int rt = 0, drv = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    std::printf("device: %s, compute %d.%d, %d SMs, %.1f GB, L2 %d KB, shared/block %zu KB\n", p.name, p.major,
                p.minor, p.multiProcessorCount, p.totalGlobalMem / 1e9, p.l2CacheSize / 1024,
                p.sharedMemPerBlock / 1024);
    std::printf("CUDA runtime %d.%d, driver supports %d.%d\n", rt / 1000, (rt % 1000) / 10, drv / 1000,
                (drv % 1000) / 10);

    const int n = 1 << 24;   // 16M floats = 64 MB per array
    const float a = 2.5f;
    std::vector<float> hx(n), hy(n);
    for (int i = 0; i < n; ++i) { hx[i] = 0.001f * (i % 1000); hy[i] = 1.0f - 0.0005f * (i % 2000); }

    float *dx = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    const int block = 256;
    const int grid = 4 * p.multiProcessorCount * (p.maxThreadsPerMultiProcessor / block);
    saxpy<<<grid, block>>>(n, a, dx, dy);   // warm-up (the first launch is slow since it loads the kernel)
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0));
    saxpy<<<grid, block>>>(n, a, dx, dy);
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaGetLastError());
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));

    std::vector<float> out(n);
    CUDA_CHECK(cudaMemcpy(out.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    double max_err = 0;
    for (int i = 0; i < n; ++i) max_err = std::fmax(max_err, std::fabs(out[i] - (a * hx[i] + hy[i])));

    // SAXPY moves 12 bytes per element (read x, read y, write y)
    std::printf("saxpy n=%d: %.3f ms, %.0f GB/s effective, max error %.2e -> %s\n", n, ms,
                12.0 * n / (ms * 1e-3) / 1e9, max_err, max_err < 1e-5 ? "OK" : "FAIL");
    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dy));
    return max_err < 1e-5 ? 0 : 1;
}
