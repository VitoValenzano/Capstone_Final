"""Heatmaps of where vehicles spend time and how fast they move there.

Every frame, each road vehicle's rotated box gets "painted" onto a fixed grid of
square cells (in meters). A cell counts as covered if its CENTER is inside the
box, and then it gets the frame time dt added. That works well as long as the
cells are a lot smaller than a car is wide (0.25-0.5 m at an intersection). For
city-sized maps with cells of several meters it would miss vehicles smaller
than a cell, so keep the cells small.

Three layers, all in seconds (or m/s * s):
    occupancy   every road vehicle (not pedestrians)    -> where traffic is
    moving      vehicles with valid kinematics          -> used to get the average speed
    speed       speed * dt for those same vehicles      -> average speed = speed / moving
A map of where conflicts happen would just be a 2D histogram of the few PET/TTC
events per minute, so it doesn't need the GPU and can be made from the event lists.

Fading over time (optional, for the live dashboard): with tau > 0, something
added at time s is worth exp(-(t - s)/tau) at time t. Multiplying every cell
by the fade factor every frame would mean touching the whole grid every frame.
Instead, NEW contributions get scaled UP by g = exp((t - t_ref)/tau), and the
real value is read as stored * exp(-(t - t_ref)/tau). The grid only gets
touched when g gets big (> RENORM): then everything is scaled down once and
t_ref moves to now. So the cost per frame no longer depends on the grid size.

This is the reference version (double precision, one vehicle at a time). The
C++ and CUDA versions have to give the same grids.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .ttc import PEDESTRIAN_CLASS, box_geometry

RENORM = 1e4          # rescale the grid when the fade factor gets bigger than this
LAYERS = ("occupancy", "moving", "speed")


@dataclass
class Raster:
    x0: float         # position of the grid's left / top edge, in meters
    y0: float
    cell: float
    W: int
    H: int

    @staticmethod
    def covering(x, y, cell: float, margin: float = 5.0) -> "Raster":
        """Smallest grid that covers all the positions plus a margin. Same formula in C++."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        x0, y0 = float(x.min()) - margin, float(y.min()) - margin
        W = int(math.ceil((float(x.max()) + margin - x0) / cell))
        H = int(math.ceil((float(y.max()) + margin - y0) / cell))
        return Raster(x0, y0, cell, max(W, 1), max(H, 1))


class Heatmap:
    def __init__(self, raster: Raster, tau: float = 0.0, pedestrian_class: int = PEDESTRIAN_CLASS):
        self.r = raster
        self.tau = tau
        self.ped = pedestrian_class
        self.layers = np.zeros((3, raster.H, raster.W), dtype=np.float64)
        self.t_ref = None

    def gain(self, t: float) -> float:
        """Fade factor for things added at time t (rescales the grid first if needed)."""
        if self.tau <= 0:
            return 1.0
        if self.t_ref is None:
            self.t_ref = t
        g = math.exp((t - self.t_ref) / self.tau)
        if g > RENORM:
            self.layers *= 1.0 / g
            self.t_ref = t
            g = 1.0
        return g

    def values(self, t: float) -> np.ndarray:
        """The three layers as they look at time t (with fading applied)."""
        if self.tau <= 0 or self.t_ref is None:
            return self.layers.copy()
        return self.layers * math.exp(-(t - self.t_ref) / self.tau)

    def update(self, t, dt, x, y, w, h, angle, cls, speed, valid) -> None:
        """One frame: the raw box centers and boxes (x, y, w, h, angle, cls) and the
        smoothed speed/valid of the same vehicles, in the same order.
        """
        wgt = dt * self.gain(t)
        length, width, ux, uy = box_geometry(w, h, angle)
        r = self.r
        for i in range(len(x)):
            if cls[i] == self.ped:
                continue
            xi, yi = float(x[i]), float(y[i])
            hl, hw = 0.5 * length[i], 0.5 * width[i]
            ex = hl * abs(ux[i]) + hw * abs(uy[i])        # half width/height of the straight box
            ey = hl * abs(uy[i]) + hw * abs(ux[i])        # that fits around the rotated one
            ix0 = max(0, math.floor((xi - ex - r.x0) / r.cell))
            ix1 = min(r.W - 1, math.floor((xi + ex - r.x0) / r.cell))
            iy0 = max(0, math.floor((yi - ey - r.y0) / r.cell))
            iy1 = min(r.H - 1, math.floor((yi + ey - r.y0) / r.cell))
            if ix0 > ix1 or iy0 > iy1:
                continue
            ix = np.arange(ix0, ix1 + 1)
            iy = np.arange(iy0, iy1 + 1)
            dx = (r.x0 + (ix + 0.5) * r.cell - xi)[None, :]
            dy = (r.y0 + (iy + 0.5) * r.cell - yi)[:, None]
            a = dx * ux[i] + dy * uy[i]                   # along the box
            b = dy * ux[i] - dx * uy[i]                   # across it
            inside = (np.abs(a) <= hl) & (np.abs(b) <= hw)
            sub = (slice(iy0, iy1 + 1), slice(ix0, ix1 + 1))
            self.layers[0][sub] += np.where(inside, wgt, 0.0)
            if valid[i]:
                self.layers[1][sub] += np.where(inside, wgt, 0.0)
                self.layers[2][sub] += np.where(inside, wgt * float(speed[i]), 0.0)


def load_heat_bin(path: str):
    """Read a heatmap saved by tsa_cpu --heat-out or the GPU bench.
    Returns (Raster, tau, t, layers[3][H][W]) with fading applied at time t.
    """
    with open(path, "rb") as f:
        if f.read(4) != b"TSAH":
            raise ValueError(f"{path}: not a heatmap file")
        W, H = np.frombuffer(f.read(8), dtype="<i4")
        x0, y0, cell, tau, t = np.frombuffer(f.read(40), dtype="<f8")
        layers = np.frombuffer(f.read(), dtype="<f8").reshape(3, int(H), int(W))
    return Raster(float(x0), float(y0), float(cell), int(W), int(H)), float(tau), float(t), layers


def run_heatmap(tracks, cell: float, tau: float = 0.0, raster: Raster | None = None, window: int = 15):
    """Run every frame through kinematics + heatmap. Returns the Heatmap."""
    from .kinematics import KinematicsEstimator
    raster = raster or Raster.covering(tracks.x, tracks.y, cell)
    hm = Heatmap(raster, tau)
    kin = KinematicsEstimator(window=window)
    dt = 1.0 / tracks.meta["fps"]
    for _, t, sl in tracks.frames():
        st = kin.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl])
        hm.update(t, dt, tracks.x[sl], tracks.y[sl], tracks.w[sl], tracks.h[sl], tracks.angle[sl], tracks.cls[sl],
                  np.hypot(st.vx, st.vy), st.valid)
    return hm
