// Heatmaps. Same as tsa/heatmap.py, same grids (that file explains the layers,
// the cell center rule and the trick for fading over time).
//
// Threads: each thread OWNS whole tiles instead of using atomics. The grid is
// cut into square tiles of `tile` x `tile` cells. Each frame, every vehicle
// gets listed in the tiles its box touches (counting sort, one thread, in
// vehicle order), and then threads take whole tiles. A tile only belongs to one
// thread, so its cells get written without atomics or locks, and every cell
// adds up its vehicles in vehicle order. So the result is the same for any
// number of threads, and the same as the Python version.
#pragma once

#include <cstdint>
#include <vector>

namespace tsa {

struct Raster {
    double x0 = 0, y0 = 0, cell = 1;
    int W = 1, H = 1;
    // Smallest grid that covers all the positions plus a margin (same as Raster.covering in Python)
    static Raster covering(const float* x, const float* y, size_t n, double cell, double margin = 5.0);
};

constexpr double kHeatRenorm = 1e4;

class Heatmap {
public:
    explicit Heatmap(Raster r, double tau = 0.0, int pedestrian_class = 0, int tile = 32);

    // One frame: the raw box centers and boxes, plus the smoothed speed and valid
    // flag of the same vehicles, in the same order
    void update(double t, double dt, const float* x, const float* y, const float* w, const float* h,
                const float* angle, const int16_t* cls, const double* speed, const uint8_t* valid, size_t n);

    // Weight for things added at time t, rescales the grid when needed
    double gain(double t);
    const Raster& raster() const { return r_; }
    const std::vector<double>& layers() const { return layers_; }   // [3][H][W], without fading
    std::vector<double> values(double t) const;                       // with fading

private:
    struct Veh { double x, y, hl, hw, ux, uy, speed; int ix0, ix1, iy0, iy1; bool valid; };
    void paint(const Veh& v, int cx0, int cx1, int cy0, int cy1, double wgt);

    Raster r_;
    double tau_;
    int ped_, tile_, tiles_x_, tiles_y_;
    bool have_ref_ = false;
    double t_ref_ = 0;
    std::vector<double> layers_;
    std::vector<Veh> veh_;
    std::vector<int32_t> tile_start_, tile_fill_, entries_, active_tiles_;
};

}  // namespace tsa
