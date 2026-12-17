"""Smoothing and velocity/acceleration from noisy track positions.

Why not just take the difference between positions? Every derivative makes the
noise about 1/dt bigger. At 30 fps, 0.1 m of box jitter turns into about 3 m/s
of fake speed and 90 m/s^2 of fake acceleration, which ruins every safety
metric after it.

How it works: for each track, fit a curve  p(tau) = a + b*tau + c*tau^2  to
its last `window` positions (least squares), with tau = t_obs - t_now. At
tau = 0 that gives
    smoothed position = a,  velocity = b,  acceleration = 2c.
With evenly spaced frames this is a one-sided Savitzky-Golay filter. It uses
the real timestamps instead of assuming even spacing, because trackers drop
frames (something blocks the car, a missed detection) and a fixed filter would
get the derivative wrong when that happens.

Why only look at past frames? A window centered on the current frame is less
noisy, but it needs future frames, which means half a window of delay. For a
live dashboard I'd rather have the extra noise. `window` trades noise for lag.

On the GPU this is one thread per track. The fit only needs the sums
sum(tau^k) for k=0..4 and sum(tau^k * x), sum(tau^k * y) for k=0..2, so each
thread solves a small 3x3 system.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class KinematicState:
    """Output for one frame, one entry per track seen this frame (same order as the input)."""
    track_id: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    ax: np.ndarray
    ay: np.ndarray
    n_points: np.ndarray   # how many points went into the fit
    valid: np.ndarray      # True once there are enough points for the curve fit

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vx, self.vy)


def fit_local_poly(ts: np.ndarray, xs: np.ndarray, ys: np.ndarray, t_eval: float, degree: int):
    """Least squares polynomial fit, evaluated at t_eval.

    Returns (x, y, vx, vy, ax, ay).
    """
    tau = ts - t_eval
    A = np.vander(tau, degree + 1, increasing=True)          # columns: 1, tau, tau^2
    coef, *_ = np.linalg.lstsq(A, np.column_stack((xs, ys)), rcond=None)
    x, y = coef[0]
    vx, vy = coef[1] if degree >= 1 else (0.0, 0.0)
    ax, ay = 2.0 * coef[2] if degree >= 2 else (0.0, 0.0)
    return x, y, vx, vy, ax, ay


class KinematicsEstimator:
    """Runs frame by frame: call update() once per frame with that frame's tracks."""

    def __init__(self, window: int = 15, min_points: int = 5, stale_after: float = 1.0):
        if min_points < 3:
            raise ValueError("a quadratic fit needs at least 3 points")
        self.window = window
        self.min_points = min_points
        self.stale_after = stale_after
        self._hist: dict[int, deque] = {}
        self._last_seen: dict[int, float] = {}

    @property
    def n_tracks(self) -> int:
        return len(self._hist)

    def update(self, t: float, track_ids, xs, ys) -> KinematicState:
        n = len(track_ids)
        out = {k: np.zeros(n) for k in ("x", "y", "vx", "vy", "ax", "ay")}
        n_points = np.zeros(n, dtype=np.int32)

        for i, (tid, x, y) in enumerate(zip(track_ids, xs, ys)):
            tid = int(tid)
            h = self._hist.get(tid)
            if h is None:
                h = self._hist[tid] = deque(maxlen=self.window)
            h.append((t, float(x), float(y)))
            self._last_seen[tid] = t

            arr = np.asarray(h)
            k = len(arr)
            # Not enough points yet: use a simpler fit so the track still has
            # some position/velocity, but mark it as not valid
            degree = 2 if k >= self.min_points else (1 if k >= 2 else 0)
            vals = fit_local_poly(arr[:, 0], arr[:, 1], arr[:, 2], t, degree)
            for key, v in zip(("x", "y", "vx", "vy", "ax", "ay"), vals):
                out[key][i] = v
            n_points[i] = k

        self._prune(t)
        return KinematicState(track_id=np.asarray(track_ids, dtype=np.int32), n_points=n_points,
                              valid=n_points >= self.min_points, **out)

    def _prune(self, t: float) -> None:
        # Forget tracks that left. Without this they'd be kept and processed
        # forever, which is the main reason the old dashboard got slower over time
        for tid in [k for k, ts in self._last_seen.items() if t - ts > self.stale_after]:
            del self._hist[tid]
            del self._last_seen[tid]
