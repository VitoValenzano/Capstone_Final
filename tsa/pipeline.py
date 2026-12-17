"""Shared helpers: loading input, preprocessing, the Python run, and event files.

Every version (Python, C++, CUDA) has to see exactly the same preprocessed
tracks, otherwise a benchmark compares inputs and not code. So the
preprocessing (border filter, pixels to meters) lives here, and its output gets
written to a binary file that the C++/CUDA programs read.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict

import numpy as np

from . import synth
from .calibration import estimate_mpp, scale_homography
from .kinematics import KinematicsEstimator
from .pet import PETDetector, PETEvent
from .tracks import Tracks, apply_homography


def load_input(tracks_path: str | None = None, synthetic: str | None = None, n: int = 500, seed: int = 0):
    """Returns (tracks, ground truth or None)."""
    if synthetic == "basic":
        return synth.scenario_basic(seed=seed)
    if synthetic == "grid":
        return synth.random_grid(n, seed=seed), None
    if tracks_path:
        return Tracks.load(tracks_path), None
    raise ValueError("give a tracks file or a synthetic scenario")


def prepare(tracks: Tracks, border: float = 10.0, mpp: str | float | None = None,
            homography: str | None = None, verbose: bool = True):
    """Border filter + pixels to meters. Returns (tracks, H_world or None)."""
    if border >= 0 and tracks.units == "px" and "width" in tracks.meta:
        n0 = len(tracks)
        tracks = tracks.drop_border(border)
        if verbose:
            print(f"border filter: dropped {n0 - len(tracks)} of {n0} observations touching the frame edge")
    H_world = None
    if mpp and tracks.units == "px":
        value = estimate_mpp(tracks) if mpp == "auto" else float(mpp)
        if verbose:
            print(f"scale: {value:.4f} m/px" + (" (estimated from passenger-car lengths)" if mpp == "auto" else ""))
        H_world = scale_homography(value)
    elif homography:
        with open(homography) as f:
            H_world = np.array(json.load(f)["H"], dtype=np.float64)
    if H_world is not None:
        tracks = tracks.to_world(H_world)
    return tracks, H_world


def default_min_speed(tracks: Tracks) -> float:
    """2 m/s for tracks in meters; 0 for tracks in pixels (no sensible threshold without a scale)."""
    return 2.0 if tracks.units == "m" else 0.0


def run_reference(tracks: Tracks, window: int = 15, history: float = 5.0, min_speed: float = 2.0):
    """Run every frame through kinematics + PET.

    Returns (events, timings), where timings has one row per frame:
    (frame, n_obs, kinematics_ms, pet_ms).
    """
    kin = KinematicsEstimator(window=window)
    pet = PETDetector(history_s=history, min_speed=min_speed)
    rows = []
    for frame, t, sl in tracks.frames():
        t0 = time.perf_counter()
        st = kin.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl])
        t1 = time.perf_counter()
        pet.update(t, st.track_id, st.x, st.y, st.vx, st.vy, st.valid)
        t2 = time.perf_counter()
        rows.append((frame, sl.stop - sl.start, (t1 - t0) * 1e3, (t2 - t1) * 1e3))
    return pet.events, np.array(rows, dtype=np.float64).reshape(-1, 4)


EVENT_FIELDS = ["a", "b", "pet", "t_a", "t_b", "x", "y", "angle_deg", "conflict_type", "t_detected"]


def write_events_csv(path: str, events: list[PETEvent], H_world=None) -> None:
    rows = [asdict(e) for e in events]
    for row in rows:   # also save the conflict point in video pixels, for drawing
        if H_world is not None:
            px, py = apply_homography(np.linalg.inv(H_world), row["x"], row["y"])
            row["x_px"], row["y_px"] = float(px), float(py)
        else:
            row["x_px"], row["y_px"] = row["x"], row["y"]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=EVENT_FIELDS + ["x_px", "y_px"])
        wr.writeheader()
        wr.writerows(rows)


def read_events_csv(path: str) -> list[PETEvent]:
    with open(path) as f:
        return [PETEvent(a=int(r["a"]), b=int(r["b"]), pet=float(r["pet"]), t_a=float(r["t_a"]),
                         t_b=float(r["t_b"]), x=float(r["x"]), y=float(r["y"]),
                         angle_deg=float(r["angle_deg"]), conflict_type=r["conflict_type"],
                         t_detected=float(r["t_detected"]))
                for r in csv.DictReader(f)]


def compare_events(ref: list[PETEvent], other: list[PETEvent], pet_tol: float = 1e-3,
                   pos_tol: float = 1e-2, angle_tol: float = 0.1) -> dict:
    """Match events by (pair, type, encounter) and report the differences.

    They won't be exactly equal: adding floats in a different order and using a
    different least squares solver (lstsq in Python vs normal equations in C++)
    changes the last few digits. An event whose PET or angle sits right on a
    threshold can flip either way, and those show up as unmatched.
    """
    def key(e):
        return (min(e.a, e.b), max(e.a, e.b), e.conflict_type)

    pool: dict = {}
    for e in other:
        pool.setdefault(key(e), []).append(e)
    matched, unmatched_ref, worst = 0, [], {"pet": 0.0, "pos": 0.0, "angle": 0.0}
    for e in ref:
        cands = pool.get(key(e), [])
        best = min(cands, key=lambda o: abs(o.t_detected - e.t_detected), default=None)
        if best is None or abs(best.t_detected - e.t_detected) > 0.5:
            unmatched_ref.append(e)
            continue
        cands.remove(best)
        matched += 1
        worst["pet"] = max(worst["pet"], abs(best.pet - e.pet))
        worst["pos"] = max(worst["pos"], float(np.hypot(best.x - e.x, best.y - e.y)))
        worst["angle"] = max(worst["angle"], abs(best.angle_deg - e.angle_deg))
    unmatched_other = [e for v in pool.values() for e in v]
    ok = (not unmatched_ref and not unmatched_other and worst["pet"] <= pet_tol
          and worst["pos"] <= pos_tol and worst["angle"] <= angle_tol)
    return {"ok": ok, "matched": matched, "ref_only": unmatched_ref, "other_only": unmatched_other, "worst": worst}
