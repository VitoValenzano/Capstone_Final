"""One analytics pipeline with four backends you can swap between.

    eng = make_engine("gpu", raster=(x0, y0, cell, W, H), fps=30)
    eng.update(t, ids, x, y, w, h, angle, cls)     # one frame, positions in meters
    eng.frame()          # vx vy ax ay valid for each vehicle + time per stage (ms)
    eng.pet_events(k)    # PET events from index k on (dict of columns)
    eng.ttc_events(k)    # TTC events from index k on; an open encounter keeps updating
    eng.heatmap(t)       # [3, H, W]: occupancy, moving, speed (with fading applied)

Backends:
    python      the version in this package (NumPy)
    cpu         C++ with OpenMP           } compiled Python module tsa_native
    gpu         CUDA, in float            } (cuda/build/tsa_native*.pyd,
    gpu_double  CUDA, in double           }  built by cuda/build.bat)
All four get the same input and find the same events (float within its
precision), so the dashboard can switch between them, or run a few at once,
and compare their times on the exact same frames.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

from .heatmap import Heatmap, Raster
from .kinematics import KinematicsEstimator
from .pet import PETDetector
from .ttc import TTCDetector, TTCParams

BACKENDS = ("python", "cpu", "gpu", "gpu_double")
NATIVE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cuda", "build")


def native_module():
    if NATIVE_DIR not in sys.path:
        sys.path.insert(0, NATIVE_DIR)
    import tsa_native  # noqa: PLC0415
    return tsa_native


def make_engine(backend: str, raster, **kw):
    """raster is (x0, y0, cell, W, H) or a tsa.heatmap.Raster."""
    if isinstance(raster, Raster):
        raster = (raster.x0, raster.y0, raster.cell, raster.W, raster.H)
    if backend == "python":
        return PythonEngine(raster, **kw)
    return native_module().Engine(backend, raster=tuple(raster), **kw)


class PythonEngine:
    name = "python"

    def __init__(self, raster, fps=30.0, heat_tau=0.0, heatmap=True, pet_cell=0.0, ttc_cell=0.0, history=5.0,
                 min_speed=2.0, keep_rear_end=False, threads=0, max_obs=0, slot_capacity=0, window=15,
                 min_points=5, stale_after=1.0):
        # pet_cell / ttc_cell / threads / capacities only matter for the C++ and GPU
        # backends (the grids find the same events as brute force anyway)
        self.dt = 1.0 / fps
        self.kin = KinematicsEstimator(window=window, min_points=min_points, stale_after=stale_after)
        keep = ("crossing", "lane_change") + (("rear_end",) if keep_rear_end else ())
        self.pet = PETDetector(history_s=history, min_speed=min_speed, keep_types=keep, stale_after=stale_after)
        self.ttc = TTCDetector(TTCParams(min_speed=min_speed))
        self.heat = Heatmap(Raster(*raster), heat_tau) if heatmap else None
        self._frame = {}

    def update(self, t, ids, x, y, w, h, angle, cls):
        t0 = time.perf_counter()
        st = self.kin.update(t, ids, x, y)
        t1 = time.perf_counter()
        self.pet.update(t, st.track_id, st.x, st.y, st.vx, st.vy, st.valid)
        t2 = time.perf_counter()
        self.ttc.update(t, st.track_id, st.x, st.y, st.vx, st.vy, st.ax, st.ay, st.valid, cls, w, h, angle)
        t3 = time.perf_counter()
        if self.heat is not None:
            self.heat.update(t, self.dt, x, y, w, h, angle, cls, st.speed, st.valid)
        t4 = time.perf_counter()
        ms = lambda a, b: (b - a) * 1e3  # noqa: E731
        self._frame = dict(vx=st.vx, vy=st.vy, ax=st.ax, ay=st.ay, valid=np.asarray(st.valid, bool),
                           total_ms=ms(t0, t4), kin_ms=ms(t0, t1), pet_ms=ms(t1, t2), ttc_ms=ms(t2, t3),
                           heat_ms=ms(t3, t4))

    def frame(self):
        return self._frame

    def pet_events(self, start=0):
        ev = self.pet.events[start:]
        d = {k: np.array([getattr(e, k) for e in ev], dtype=np.int32 if k in "ab" else np.float64)
             for k in ("a", "b", "pet", "t_a", "t_b", "x", "y", "angle_deg", "t_detected")}
        d["conflict_type"] = [e.conflict_type for e in ev]
        d["total"] = len(self.pet.events)
        return d

    def ttc_events(self, start=0, index=None):
        ev = self.ttc.events[start:] if index is None else [self.ttc.events[int(i)] for i in index]
        d = {k: np.array([getattr(e, k) for e in ev], dtype=np.int32 if k in ("follower", "leader") else np.float64)
             for k in ("follower", "leader", "ttc", "t", "x", "y", "gap", "closing", "t_start", "t_end")}
        d["total"] = len(self.ttc.events)
        return d

    def heatmap(self, t):
        if self.heat is None:
            return np.zeros((3, 1, 1))
        return self.heat.values(t)
