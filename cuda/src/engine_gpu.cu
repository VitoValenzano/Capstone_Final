// The GPU version of tsa::Engine (cpp/src/engine.hpp): the four GPU stages
// chained together on one CUDA stream. Each frame the CPU uploads the vehicles
// once (for kinematics) and the boxes (for TTC and heatmap), and every stage
// after that reads the kinematics results right where they are in GPU memory.
// The only things that come back each frame are the velocities (for drawing)
// and the small PET/TTC hit lists. The heatmap stays on the GPU until heatmap()
// gets called, which the dashboard does every few frames.
#include <chrono>
#include <cmath>
#include <memory>
#include <optional>

#include "engine.hpp"
#include "heatmap_gpu.cuh"
#include "kinematics_gpu.cuh"
#include "pet_gpu.cuh"
#include "ttc_gpu.cuh"

namespace tsa {

namespace {

using Clock = std::chrono::steady_clock;

template <typename R>
class GpuEngine final : public Engine {
public:
    explicit GpuEngine(const EngineParams& p) : p_(p) {
        if (!(p_.ttc.grid_cell > 0)) p_.ttc.grid_cell = 32.0;   // the GPU TTC always uses its grid
        tsa_gpu::PETConfig c;
        c.history_s = p_.pet.history_s;
        c.min_speed = p_.pet.min_speed;
        c.keep_rear_end = p_.pet.keep_rear_end;
        c.keep_lane_change = p_.pet.keep_lane_change;
        c.keep_crossing = p_.pet.keep_crossing;
        c.grid_cell = p_.pet.grid_cell;
        pet_cfg_ = c;
    }

    void update(double t, size_t n, const int32_t* ids, const float* x, const float* y, const float* w,
                const float* h, const float* angle, const int16_t* cls) override {
        const auto t0 = Clock::now();
        if (!kin_) {   // kinematics times are measured from the first frame (for float precision)
            kin_.emplace(p_.slot_capacity, p_.max_obs, p_.kin.window, p_.kin.min_points, p_.kin.stale_after, t);
            pet_ = std::make_unique<tsa_gpu::GpuPET<R>>(p_.slot_capacity, p_.max_obs, p_.pet.fps, pet_cfg_);
            ttc_ = std::make_unique<tsa_gpu::GpuTTC<R>>(p_.max_obs, p_.ttc);
            if (p_.heatmap)
                heat_ = std::make_unique<tsa_gpu::GpuHeatmap<R>>(p_.raster, p_.max_obs, tsa_gpu::HeatMode::Scatter,
                                                                 p_.heat_tau, p_.ttc.pedestrian_class);
        }
        const int nn = static_cast<int>(n);
        kin_->enqueue(t, ids, x, y, nn);
        pet_->enqueue(t, *kin_);
        ttc_->enqueue(t, *kin_, cls, w, h, angle);
        if (heat_) heat_->enqueue(t, 1.0 / p_.pet.fps, *kin_, cls, w, h, angle);
        kin_->download();
        kin_->finish();            // waits for everything on the stream
        pet_->finish();            // turn this frame's hits into events
        ttc_->finish();
        const tsa_gpu::KinOutput<R> o = kin_->host_out();
        f_.vx.resize(n); f_.vy.resize(n); f_.ax.resize(n); f_.ay.resize(n); f_.valid.resize(n);
        for (size_t i = 0; i < n; ++i) {
            f_.vx[i] = o.vx[i]; f_.vy[i] = o.vy[i]; f_.ax[i] = o.ax[i]; f_.ay[i] = o.ay[i]; f_.valid[i] = o.valid[i];
        }
        f_.kin_ms = kin_->kernel_ms();
        f_.pet_ms = pet_->kernel_ms();
        f_.ttc_ms = ttc_->kernel_ms();
        f_.heat_ms = heat_ ? heat_->kernel_ms() : 0.0;
        f_.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    const EngineFrame& frame() const override { return f_; }
    const std::vector<PETEvent>& pet_events() const override { return pet_ ? pet_->events() : no_pet_; }
    const std::vector<TTCEvent>& ttc_events() const override { return ttc_ ? ttc_->events() : no_ttc_; }
    std::vector<double> heatmap(double t) override {
        if (!heat_) return std::vector<double>(size_t(3) * p_.raster.W * p_.raster.H, 0.0);
        return heat_->download(t);
    }
    const EngineParams& params() const override { return p_; }
    std::string name() const override { return sizeof(R) == 8 ? "gpu_double" : "gpu_float"; }

private:
    EngineParams p_;
    tsa_gpu::PETConfig pet_cfg_;
    std::optional<tsa_gpu::GpuKinematics<R>> kin_;
    std::unique_ptr<tsa_gpu::GpuPET<R>> pet_;
    std::unique_ptr<tsa_gpu::GpuTTC<R>> ttc_;
    std::unique_ptr<tsa_gpu::GpuHeatmap<R>> heat_;
    EngineFrame f_;
    std::vector<PETEvent> no_pet_;
    std::vector<TTCEvent> no_ttc_;
};

}  // namespace

std::unique_ptr<Engine> make_gpu_engine(const EngineParams& p, bool double_precision) {
    if (double_precision) return std::make_unique<GpuEngine<double>>(p);
    return std::make_unique<GpuEngine<float>>(p);
}

}  // namespace tsa
