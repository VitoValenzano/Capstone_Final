#include "heatmap.hpp"

#include <algorithm>
#include <cmath>

namespace tsa {

namespace {
constexpr double kPi = 3.14159265358979323846;
}

Raster Raster::covering(const float* x, const float* y, size_t n, double cell, double margin) {
    double xmin = x[0], xmax = x[0], ymin = y[0], ymax = y[0];
    for (size_t i = 1; i < n; ++i) {
        xmin = std::min(xmin, double(x[i])); xmax = std::max(xmax, double(x[i]));
        ymin = std::min(ymin, double(y[i])); ymax = std::max(ymax, double(y[i]));
    }
    Raster r;
    r.cell = cell;
    r.x0 = xmin - margin;
    r.y0 = ymin - margin;
    r.W = std::max(1, static_cast<int>(std::ceil((xmax + margin - r.x0) / cell)));
    r.H = std::max(1, static_cast<int>(std::ceil((ymax + margin - r.y0) / cell)));
    return r;
}

Heatmap::Heatmap(Raster r, double tau, int pedestrian_class, int tile)
    : r_(r), tau_(tau), ped_(pedestrian_class), tile_(tile) {
    tiles_x_ = (r_.W + tile_ - 1) / tile_;
    tiles_y_ = (r_.H + tile_ - 1) / tile_;
    layers_.assign(size_t(3) * r_.W * r_.H, 0.0);
}

double Heatmap::gain(double t) {
    if (tau_ <= 0) return 1.0;
    if (!have_ref_) { have_ref_ = true; t_ref_ = t; }
    double g = std::exp((t - t_ref_) / tau_);
    if (g > kHeatRenorm) {
        const double s = 1.0 / g;
        for (double& v : layers_) v *= s;
        t_ref_ = t;
        g = 1.0;
    }
    return g;
}

std::vector<double> Heatmap::values(double t) const {
    std::vector<double> v(layers_);
    if (tau_ > 0 && have_ref_) {
        const double s = std::exp(-(t - t_ref_) / tau_);
        for (double& e : v) e *= s;
    }
    return v;
}

// Paint vehicle v into the cells [cx0, cx1] x [cy0, cy1]. Same math as
// Heatmap.update() in tsa/heatmap.py
void Heatmap::paint(const Veh& v, int cx0, int cx1, int cy0, int cy1, double wgt) {
    const size_t plane = size_t(r_.W) * r_.H;
    double* occ = layers_.data();
    double* mov = occ + plane;
    double* spd = mov + plane;
    for (int iy = cy0; iy <= cy1; ++iy) {
        const double dy = (r_.y0 + (iy + 0.5) * r_.cell) - v.y;
        for (int ix = cx0; ix <= cx1; ++ix) {
            const double dx = (r_.x0 + (ix + 0.5) * r_.cell) - v.x;
            const double a = dx * v.ux + dy * v.uy;
            const double b = dy * v.ux - dx * v.uy;
            if (!(std::fabs(a) <= v.hl && std::fabs(b) <= v.hw)) continue;
            const size_t k = size_t(iy) * r_.W + ix;
            occ[k] += wgt;
            if (v.valid) {
                mov[k] += wgt;
                spd[k] += wgt * v.speed;
            }
        }
    }
}

void Heatmap::update(double t, double dt, const float* x, const float* y, const float* w, const float* h,
                     const float* angle, const int16_t* cls, const double* speed, const uint8_t* valid, size_t n) {
    const double wgt = dt * gain(t);
    // 1. Each vehicle's box and which cells it could cover (box_geometry() + a box around it)
    veh_.clear();
    for (size_t i = 0; i < n; ++i) {
        if (cls[i] == ped_) continue;
        Veh v;
        const double wi = w[i], hi = h[i];
        const bool along_w = wi >= hi;
        const double a = along_w ? double(angle[i]) : double(angle[i]) + kPi / 2;
        v.hl = 0.5 * (along_w ? wi : hi);
        v.hw = 0.5 * (along_w ? hi : wi);
        v.ux = std::cos(a);
        v.uy = std::sin(a);
        v.x = x[i];
        v.y = y[i];
        v.speed = speed[i];
        v.valid = valid[i] != 0;
        const double ex = v.hl * std::fabs(v.ux) + v.hw * std::fabs(v.uy);
        const double ey = v.hl * std::fabs(v.uy) + v.hw * std::fabs(v.ux);
        v.ix0 = std::max(0, static_cast<int>(std::floor((v.x - ex - r_.x0) / r_.cell)));
        v.ix1 = std::min(r_.W - 1, static_cast<int>(std::floor((v.x + ex - r_.x0) / r_.cell)));
        v.iy0 = std::max(0, static_cast<int>(std::floor((v.y - ey - r_.y0) / r_.cell)));
        v.iy1 = std::min(r_.H - 1, static_cast<int>(std::floor((v.y + ey - r_.y0) / r_.cell)));
        if (v.ix0 > v.ix1 || v.iy0 > v.iy1) continue;
        veh_.push_back(v);
    }
    // 2. Counting sort of vehicles into the tiles their boxes touch (keeps vehicle order)
    const int T = tiles_x_ * tiles_y_;
    tile_start_.assign(size_t(T) + 1, 0);
    for (int pass = 0; pass < 2; ++pass) {
        for (int k = 0; k < static_cast<int>(veh_.size()); ++k) {
            const Veh& v = veh_[k];
            for (int ty = v.iy0 / tile_; ty <= v.iy1 / tile_; ++ty)
                for (int tx = v.ix0 / tile_; tx <= v.ix1 / tile_; ++tx) {
                    const int tt = ty * tiles_x_ + tx;
                    if (pass == 0) ++tile_start_[tt + 1];
                    else entries_[tile_fill_[tt]++] = k;
                }
        }
        if (pass == 0) {
            for (int tt = 0; tt < T; ++tt) tile_start_[tt + 1] += tile_start_[tt];
            entries_.resize(tile_start_[T]);
            tile_fill_.assign(tile_start_.begin(), tile_start_.end() - 1);
        }
    }
    active_tiles_.clear();
    for (int tt = 0; tt < T; ++tt)
        if (tile_start_[tt + 1] > tile_start_[tt]) active_tiles_.push_back(tt);

    // 3. Each thread owns whole tiles, so no two threads ever write the same cell
    const int A = static_cast<int>(active_tiles_.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int ai = 0; ai < A; ++ai) {
        const int tt = active_tiles_[ai];
        const int tx = tt % tiles_x_, ty = tt / tiles_x_;
        const int gx0 = tx * tile_, gx1 = std::min(r_.W - 1, gx0 + tile_ - 1);
        const int gy0 = ty * tile_, gy1 = std::min(r_.H - 1, gy0 + tile_ - 1);
        for (int e = tile_start_[tt]; e < tile_start_[tt + 1]; ++e) {
            const Veh& v = veh_[entries_[e]];
            paint(v, std::max(v.ix0, gx0), std::min(v.ix1, gx1), std::max(v.iy0, gy0), std::min(v.iy1, gy1), wgt);
        }
    }
}

}  // namespace tsa
