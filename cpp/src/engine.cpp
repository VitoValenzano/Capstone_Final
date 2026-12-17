#include "engine.hpp"

#include <chrono>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tsa {

namespace {

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

class CpuEngine final : public Engine {
public:
    explicit CpuEngine(const EngineParams& p)
        : p_(p), kin_(p.kin), pet_(p.pet), ttc_(p.ttc), heat_(p.raster, p.heat_tau, p.ttc.pedestrian_class) {}

    void update(double t, size_t n, const int32_t* ids, const float* x, const float* y, const float* w,
                const float* h, const float* angle, const int16_t* cls) override {
#ifdef _OPENMP
        // OpenMP's thread count is one setting for the whole process, so set it
        // every frame, even for "all" (0). Otherwise a 1-thread engine made
        // earlier (or OMP_NUM_THREADS=1 from importing something like
        // ultralytics) would leave this engine stuck on 1 thread
        omp_set_num_threads(p_.threads > 0 ? p_.threads : omp_get_num_procs());
#endif
        const auto t0 = Clock::now();
        kin_.update(t, ids, x, y, n, st_);
        const auto t1 = Clock::now();
        pet_.update(t, st_.track_id.data(), st_.x.data(), st_.y.data(), st_.vx.data(), st_.vy.data(),
                    st_.valid.data(), n);
        const auto t2 = Clock::now();
        ttc_.update(t, st_.track_id.data(), st_.x.data(), st_.y.data(), st_.vx.data(), st_.vy.data(), st_.ax.data(),
                    st_.ay.data(), st_.valid.data(), cls, w, h, angle, n);
        const auto t3 = Clock::now();
        if (p_.heatmap) {
            speed_.resize(n);
            for (size_t i = 0; i < n; ++i) speed_[i] = std::hypot(st_.vx[i], st_.vy[i]);
            heat_.update(t, 1.0 / p_.pet.fps, x, y, w, h, angle, cls, speed_.data(), st_.valid.data(), n);
        }
        const auto t4 = Clock::now();
        f_.vx.assign(st_.vx.begin(), st_.vx.begin() + n);
        f_.vy.assign(st_.vy.begin(), st_.vy.begin() + n);
        f_.ax.assign(st_.ax.begin(), st_.ax.begin() + n);
        f_.ay.assign(st_.ay.begin(), st_.ay.begin() + n);
        f_.valid.assign(st_.valid.begin(), st_.valid.begin() + n);
        f_.kin_ms = ms(t0, t1);
        f_.pet_ms = ms(t1, t2);
        f_.ttc_ms = ms(t2, t3);
        f_.heat_ms = ms(t3, t4);
        f_.total_ms = ms(t0, Clock::now());
    }
    const EngineFrame& frame() const override { return f_; }
    const std::vector<PETEvent>& pet_events() const override { return pet_.events(); }
    const std::vector<TTCEvent>& ttc_events() const override { return ttc_.events(); }
    std::vector<double> heatmap(double t) override { return heat_.values(t); }
    const EngineParams& params() const override { return p_; }
    std::string name() const override { return "cpu"; }

private:
    EngineParams p_;
    KinematicsEstimator kin_;
    PETDetector pet_;
    TTCDetector ttc_;
    Heatmap heat_;
    KinematicState st_;
    std::vector<double> speed_;
    EngineFrame f_;
};

}  // namespace

std::unique_ptr<Engine> make_cpu_engine(const EngineParams& p) { return std::make_unique<CpuEngine>(p); }

}  // namespace tsa
