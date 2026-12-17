#include "kinematics.hpp"

#include <algorithm>
#include <cmath>

namespace tsa {

void KinematicState::resize(size_t n) {
    track_id.resize(n);
    x.resize(n); y.resize(n); vx.resize(n); vy.resize(n); ax.resize(n); ay.resize(n);
    n_points.resize(n);
    valid.resize(n);
}

FitResult fit_local_poly(const double* ts, const double* xs, const double* ys, int k,
                         double t_eval, int degree) {
    FitResult r{0, 0, 0, 0, 0, 0};
    if (k <= 0) return r;

    // Rescale time so the window goes from tau = -1 to 0
    double t_min = ts[0];
    for (int i = 1; i < k; ++i) t_min = std::min(t_min, ts[i]);
    const double T = std::max(t_eval - t_min, 1e-9);

    // Running sums: S[j] = sum tau^j (j = 0..4), Bx[j] = sum tau^j * x (j = 0..2)
    double S[5] = {0, 0, 0, 0, 0}, Bx[3] = {0, 0, 0}, By[3] = {0, 0, 0};
    for (int i = 0; i < k; ++i) {
        const double tau = (ts[i] - t_eval) / T;
        const double p[5] = {1.0, tau, tau * tau, tau * tau * tau, tau * tau * tau * tau};
        for (int j = 0; j < 5; ++j) S[j] += p[j];
        for (int j = 0; j < 3; ++j) { Bx[j] += p[j] * xs[i]; By[j] += p[j] * ys[i]; }
    }

    if (degree == 0) {
        r.x = Bx[0] / S[0];
        r.y = By[0] / S[0];
        return r;
    }
    if (degree == 1) {
        // [S0 S1; S1 S2] [a; b] = [B0; B1]
        const double det = S[0] * S[2] - S[1] * S[1];
        r.x  = (Bx[0] * S[2] - S[1] * Bx[1]) / det;
        r.y  = (By[0] * S[2] - S[1] * By[1]) / det;
        r.vx = (S[0] * Bx[1] - S[1] * Bx[0]) / det / T;
        r.vy = (S[0] * By[1] - S[1] * By[0]) / det / T;
        return r;
    }
    // degree 2: G = [S0 S1 S2; S1 S2 S3; S2 S3 S4] (symmetric). Inverted with
    // the cofactor formula, and the same inverse works for both x and y
    const double a = S[0], b = S[1], c = S[2], d = S[3], e = S[4];
    const double c00 = c * e - d * d, c01 = c * d - b * e, c02 = b * d - c * c;
    const double c11 = a * e - c * c, c12 = b * c - a * d, c22 = a * c - b * b;
    const double det = a * c00 + b * c01 + c * c02;
    auto solve = [&](const double* B, double& p0, double& p1, double& p2) {
        p0 = (c00 * B[0] + c01 * B[1] + c02 * B[2]) / det;
        p1 = (c01 * B[0] + c11 * B[1] + c12 * B[2]) / det;
        p2 = (c02 * B[0] + c12 * B[1] + c22 * B[2]) / det;
    };
    double x0, x1, x2, y0, y1, y2;
    solve(Bx, x0, x1, x2);
    solve(By, y0, y1, y2);
    // Undo the time rescaling: d/dt = (1/T) d/dtau
    r.x = x0;            r.y = y0;
    r.vx = x1 / T;       r.vy = y1 / T;
    r.ax = 2 * x2 / (T * T);
    r.ay = 2 * y2 / (T * T);
    return r;
}

KinematicsEstimator::KinematicsEstimator(KinematicsParams p) : p_(p) {}

void KinematicsEstimator::ensure_capacity() {
    const size_t slots = slots_.capacity();
    if (next_.size() >= slots) return;
    const size_t grow = std::max(slots, next_.size() * 2);   // double the size so it doesn't grow every time
    ht_.resize(grow * p_.window);
    hx_.resize(grow * p_.window);
    hy_.resize(grow * p_.window);
    next_.resize(grow, 0);
    count_.resize(grow, 0);
    last_seen_.resize(grow, 0.0);
}

void KinematicsEstimator::update(double t, const int32_t* ids, const float* xs, const float* ys,
                                 size_t n, KinematicState& out) {
    out.resize(n);
    const int W = p_.window;
    for (size_t i = 0; i < n; ++i) {
        bool created = false;
        const int32_t s = slots_.acquire(ids[i], created);
        ensure_capacity();
        if (created) { next_[s] = 0; count_[s] = 0; }

        const size_t base = static_cast<size_t>(s) * W;
        ht_[base + next_[s]] = t;
        hx_[base + next_[s]] = xs[i];
        hy_[base + next_[s]] = ys[i];
        next_[s] = (next_[s] + 1) % W;
        count_[s] = std::min(count_[s] + 1, W);
        last_seen_[s] = t;

        const int k = count_[s];
        // Same as the Python version: use a simpler curve until there are enough points
        const int degree = k >= p_.min_points ? 2 : (k >= 2 ? 1 : 0);
        const FitResult f = fit_local_poly(&ht_[base], &hx_[base], &hy_[base], k, t, degree);

        out.track_id[i] = ids[i];
        out.x[i] = f.x;   out.y[i] = f.y;
        out.vx[i] = f.vx; out.vy[i] = f.vy;
        out.ax[i] = f.ax; out.ay[i] = f.ay;
        out.n_points[i] = k;
        out.valid[i] = k >= p_.min_points;
    }
    prune(t);
}

void KinematicsEstimator::prune(double t) {
    for (size_t s = 0; s < slots_.capacity(); ++s) {
        if (slots_.id_of(static_cast<int32_t>(s)) >= 0 && t - last_seen_[s] > p_.stale_after)
            slots_.release(static_cast<int32_t>(s));
    }
}

}  // namespace tsa
