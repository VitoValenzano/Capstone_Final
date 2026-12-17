// tsa_native: lets Python use the C++ and CUDA engines (cpp/src/engine.hpp).
//
//   import tsa_native
//   eng = tsa_native.Engine("gpu", raster=(x0, y0, cell, W, H), fps=30, ...)
//   eng.update(t, ids, x, y, w, h, angle, cls)      # numpy arrays, one frame
//   eng.frame()            -> dict: vx vy ax ay valid (arrays), timings (ms)
//   eng.pet_events(start)  -> dict of arrays, events from index `start` on
//   eng.ttc_events(start)  -> same for TTC
//   eng.ttc_events(index=ix) -> the TTC events at these indexes (an encounter
//                               stays open, and keeps changing, until it goes
//                               encounter_gap seconds without a hit)
//   eng.heatmap(t)         -> float64 array [3, H, W]
//
// Built with the normal C++ compiler (there's no CUDA in this file). It gets to
// the GPU engine through make_gpu_engine().
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <stdexcept>
#include <string>

#include "engine.hpp"

namespace py = pybind11;

namespace {

template <typename T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> to_np(const std::vector<T>& v) {
    py::array_t<T> a(v.size());
    if (!v.empty()) std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

class PyEngine {
public:
    PyEngine(const std::string& backend, py::tuple raster, double fps, double heat_tau, bool heatmap,
             double pet_cell, double ttc_cell, double history, double min_speed, bool keep_rear_end, int threads,
             int max_obs, int slot_capacity, int window, int min_points, double stale_after) {
        tsa::EngineParams p;
        p.kin.window = window;
        p.kin.min_points = min_points;
        p.kin.stale_after = stale_after;
        p.pet.history_s = history;
        p.pet.min_speed = min_speed;
        p.pet.stale_after = stale_after;
        p.pet.fps = fps;
        p.pet.keep_rear_end = keep_rear_end;
        p.pet.grid_cell = pet_cell;
        p.ttc.min_speed = min_speed;
        p.ttc.grid_cell = ttc_cell;
        p.heatmap = heatmap;
        if (raster.size() != 5) throw std::invalid_argument("raster = (x0, y0, cell, W, H)");
        p.raster.x0 = raster[0].cast<double>();
        p.raster.y0 = raster[1].cast<double>();
        p.raster.cell = raster[2].cast<double>();
        p.raster.W = raster[3].cast<int>();
        p.raster.H = raster[4].cast<int>();
        p.heat_tau = heat_tau;
        p.threads = threads;
        p.max_obs = max_obs;
        p.slot_capacity = slot_capacity;
        if (backend == "cpu") e_ = tsa::make_cpu_engine(p);
        else if (backend == "gpu" || backend == "gpu_float") e_ = tsa::make_gpu_engine(p, false);
        else if (backend == "gpu_double") e_ = tsa::make_gpu_engine(p, true);
        else throw std::invalid_argument("backend must be cpu, gpu, gpu_float or gpu_double");
    }

    void update(double t, Arr<int32_t> ids, Arr<float> x, Arr<float> y, Arr<float> w, Arr<float> h, Arr<float> angle,
                Arr<int16_t> cls) {
        const size_t n = static_cast<size_t>(ids.size());
        for (auto* a : {&x, &y, &w, &h, &angle})
            if (static_cast<size_t>(a->size()) != n) throw std::invalid_argument("arrays must have the same length");
        if (static_cast<size_t>(cls.size()) != n) throw std::invalid_argument("arrays must have the same length");
        py::gil_scoped_release release;   // let go of Python's lock (the GIL) while the frame runs
        e_->update(t, n, ids.data(), x.data(), y.data(), w.data(), h.data(), angle.data(), cls.data());
    }

    py::dict frame() const {
        const tsa::EngineFrame& f = e_->frame();
        py::dict d;
        d["vx"] = to_np(f.vx); d["vy"] = to_np(f.vy); d["ax"] = to_np(f.ax); d["ay"] = to_np(f.ay);
        auto valid = to_np(f.valid);
        d["valid"] = valid.attr("astype")("bool");
        d["total_ms"] = f.total_ms; d["kin_ms"] = f.kin_ms; d["pet_ms"] = f.pet_ms;
        d["ttc_ms"] = f.ttc_ms; d["heat_ms"] = f.heat_ms;
        return d;
    }

    py::dict pet_events(size_t start) const {
        const auto& ev = e_->pet_events();
        const size_t n = start < ev.size() ? ev.size() - start : 0;
        std::vector<int32_t> a(n), b(n), type(n);
        std::vector<double> pet(n), t_a(n), t_b(n), x(n), y(n), angle(n), t_det(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& e = ev[start + i];
            a[i] = e.a; b[i] = e.b; pet[i] = e.pet; t_a[i] = e.t_a; t_b[i] = e.t_b; x[i] = e.x; y[i] = e.y;
            angle[i] = e.angle_deg; type[i] = static_cast<int32_t>(e.type); t_det[i] = e.t_detected;
        }
        py::dict d;
        d["a"] = to_np(a); d["b"] = to_np(b); d["pet"] = to_np(pet); d["t_a"] = to_np(t_a); d["t_b"] = to_np(t_b);
        d["x"] = to_np(x); d["y"] = to_np(y); d["angle_deg"] = to_np(angle); d["t_detected"] = to_np(t_det);
        py::list names;
        for (size_t i = 0; i < n; ++i) names.append(tsa::conflict_name(ev[start + i].type));
        d["conflict_type"] = names;
        d["total"] = ev.size();
        return d;
    }

    py::dict ttc_events(size_t start, py::object index) const {
        const auto& ev = e_->ttc_events();
        std::vector<int64_t> ix;
        if (index.is_none()) {
            for (size_t i = start; i < ev.size(); ++i) ix.push_back(static_cast<int64_t>(i));
        } else {
            const auto a = index.cast<Arr<int64_t>>();
            ix.assign(a.data(), a.data() + a.size());
            for (const int64_t i : ix)
                if (i < 0 || static_cast<size_t>(i) >= ev.size()) throw std::out_of_range("ttc event index");
        }
        const size_t n = ix.size();
        std::vector<int32_t> f(n), l(n);
        std::vector<double> ttc(n), t(n), x(n), y(n), gap(n), closing(n), t0(n), t1(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& e = ev[static_cast<size_t>(ix[i])];
            f[i] = e.follower; l[i] = e.leader; ttc[i] = e.ttc; t[i] = e.t; x[i] = e.x; y[i] = e.y;
            gap[i] = e.gap; closing[i] = e.closing; t0[i] = e.t_start; t1[i] = e.t_end;
        }
        py::dict d;
        d["follower"] = to_np(f); d["leader"] = to_np(l); d["ttc"] = to_np(ttc); d["t"] = to_np(t);
        d["x"] = to_np(x); d["y"] = to_np(y); d["gap"] = to_np(gap); d["closing"] = to_np(closing);
        d["t_start"] = to_np(t0); d["t_end"] = to_np(t1);
        d["total"] = ev.size();
        return d;
    }

    py::array_t<double> heatmap(double t) {
        std::vector<double> v;
        {
            py::gil_scoped_release release;
            v = e_->heatmap(t);
        }
        const auto& r = e_->params().raster;
        py::array_t<double> a({size_t(3), size_t(r.H), size_t(r.W)});
        std::copy(v.begin(), v.end(), a.mutable_data());
        return a;
    }

    std::string name() const { return e_->name(); }

private:
    std::unique_ptr<tsa::Engine> e_;
};

}  // namespace

PYBIND11_MODULE(tsa_native, m) {
    m.doc() = "C++ and CUDA traffic-safety analytics engines (kinematics, PET, TTC, heatmap)";
    py::class_<PyEngine>(m, "Engine")
        .def(py::init<const std::string&, py::tuple, double, double, bool, double, double, double, double, bool, int,
                      int, int, int, int, double>(),
             py::arg("backend"), py::arg("raster"), py::arg("fps") = 30.0, py::arg("heat_tau") = 0.0,
             py::arg("heatmap") = true, py::arg("pet_cell") = 4.0, py::arg("ttc_cell") = 32.0,
             py::arg("history") = 5.0, py::arg("min_speed") = 2.0, py::arg("keep_rear_end") = false,
             py::arg("threads") = 0, py::arg("max_obs") = 4096, py::arg("slot_capacity") = 16384,
             py::arg("window") = 15, py::arg("min_points") = 5, py::arg("stale_after") = 1.0)
        .def("update", &PyEngine::update, py::arg("t"), py::arg("ids"), py::arg("x"), py::arg("y"), py::arg("w"),
             py::arg("h"), py::arg("angle"), py::arg("cls"))
        .def("frame", &PyEngine::frame)
        .def("pet_events", &PyEngine::pet_events, py::arg("start") = 0)
        .def("ttc_events", &PyEngine::ttc_events, py::arg("start") = 0, py::arg("index") = py::none())
        .def("heatmap", &PyEngine::heatmap, py::arg("t"))
        .def_property_readonly("name", &PyEngine::name);
}
