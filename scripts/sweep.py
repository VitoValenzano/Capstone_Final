"""The benchmark sweep for the report: every backend, same frames, one CSV.

Everything goes through the same engine interface the dashboard uses
(tsa.engine.make_engine), so every backend gets the same input and is timed
the same way. Each frame runs all four stages: kinematics, PET, TTC, heatmap.

Inputs
  synthetic   tsa.synth.GridStream: a city grid at the same density, getting
              bigger with N (100 -> 50k vehicles). Each run fills up the PET
              history first (warm-up), then times `--frames` frames.
  real        data/4_min_tracks.npz replayed (26 vehicles per frame, median).

What gets run (one CSV row each, saved as soon as it's done)
  python                     the NumPy version (PET is brute force)
  cpu  threads 1 / all       C++; PET with the spatial grid ("grid") or brute force ("brute")
  gpu  / gpu_double          CUDA float / double; PET with the grid or brute force
  pacing "tight"             frames back to back (best case for the GPU)
  pacing "paced"             each frame starts on a 30 fps tick, like a camera.
                             The GPU sits idle between frames and lowers its clock

For each stage the CSV has the median and the 90th percentile:
  cpu / python: how long the stage took
  gpu:          how long the stage's kernels took (timed on the GPU with
                cudaEvent); total_ms is the whole update (upload, kernels,
                download, bookkeeping)
wall_ms is timed in Python around update(), so it includes the Python binding.

Brute force and single thread runs stop at the size where they'd take minutes
each (see LIMITS). Rerunning skips rows already in the CSV, so if a sweep gets
stopped it picks up where it left off.

    python scripts/sweep.py                       # full sweep -> results/sweep.csv
    python scripts/sweep.py --sizes 100,1000 --frames 30 --out results/quick.csv
    python scripts/sweep.py --backends gpu,gpu_double --out results/sweep_locked.csv   # GPU only
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tsa.calibration import estimate_mpp, scale_homography  # noqa: E402
from tsa.engine import make_engine  # noqa: E402
from tsa.overlay import raster_for_frame  # noqa: E402
from tsa.synth import GridStream  # noqa: E402
from tsa.tracks import Tracks  # noqa: E402

SIZES = (100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000)
STAGES = ("total_ms", "kin_ms", "pet_ms", "ttc_ms", "heat_ms")

# (backend, threads, pet) -> biggest N it gets run at. Past these one run
# takes several minutes (brute force grows with N^2)
LIMITS = {
    ("python", 1, "brute"): 500,
    ("cpu", 1, "brute"): 1000,
    ("cpu", 0, "brute"): 4000,
    ("gpu", 0, "brute"): 20000,
    ("gpu_double", 0, "brute"): 2000,
    ("cpu", 1, "grid"): 50000,
    ("cpu", 0, "grid"): 50000,
    ("gpu", 0, "grid"): 50000,
    ("gpu_double", 0, "grid"): 50000,
}
PACED_SIZES = (100, 1000, 10000, 50000)     # GPU grid also gets run at 30 fps pacing

FIELDS = (["input", "n", "veh_per_frame", "backend", "threads", "pet", "pacing", "frames"]
          + [f"{s}_{q}" for s in STAGES + ("wall_ms",) for q in ("med", "p90")]
          + ["pet_events", "ttc_events", "seconds"])


def configs(sizes):
    for n in sizes:
        for (b, thr, pet), lim in LIMITS.items():
            if n <= lim:
                yield n, b, thr, pet, "tight"
        if n in PACED_SIZES:
            yield n, "gpu", 0, "grid", "paced"


def engine_for(backend, threads, pet, raster, **kw):
    return make_engine(backend, raster, threads=threads, pet_cell=(4.0 if pet == "grid" else 0.0), **kw)


def run(frames_iter, eng, warmup: int, pacing: str, fps: float):
    """Runs the frames and returns the time per stage for each frame (after warm-up) plus the total times."""
    rows, walls = [], []
    period = 1.0 / fps
    tick = time.perf_counter()
    for i, (t, ids, x, y, w, h, ang, cls) in enumerate(frames_iter):
        if pacing == "paced":
            tick += period
            while time.perf_counter() < tick:      # sleep, then busy-wait for the last little bit
                rest = tick - time.perf_counter()
                if rest > 0.002:
                    time.sleep(rest - 0.0015)
        t0 = time.perf_counter()
        eng.update(t, ids, x, y, w, h, ang, cls)
        fr = eng.frame()
        wall = (time.perf_counter() - t0) * 1e3
        if i >= warmup:
            rows.append([fr[s] for s in STAGES])
            walls.append(wall)
    return np.array(rows), np.array(walls)


def summarize(rows, walls):
    out = {}
    for j, s in enumerate(STAGES):
        out[f"{s}_med"] = float(np.median(rows[:, j]))
        out[f"{s}_p90"] = float(np.percentile(rows[:, j], 90))
    out["wall_ms_med"] = float(np.median(walls))
    out["wall_ms_p90"] = float(np.percentile(walls, 90))
    return out


def synthetic_frames(n, count, seed):
    g = GridStream(n, fps=30.0, seed=seed)
    for _ in range(count):
        f, t, ids, x, y, w, h, ang, cls = g.step()
        yield t, ids, x, y, w, h, ang, cls


def bench_synthetic(n, backend, threads, pet, pacing, a):
    g = GridStream(n, fps=30.0, seed=a.seed)
    cell = max(1.0, g.size / 1000.0)
    W = int(np.ceil((g.size + 10) / cell))
    raster = (-5.0, -5.0, cell, W, W)
    eng = engine_for(backend, threads, pet, raster, fps=30.0, history=a.history, min_speed=2.0,
                     max_obs=n + 64, slot_capacity=2 * n + 4096)
    warmup = int(a.history * 30) + 10
    t0 = time.perf_counter()
    rows, walls = run(synthetic_frames(n, warmup + a.frames, a.seed), eng, warmup, pacing, 30.0)
    secs = time.perf_counter() - t0
    res = dict(input="synthetic", n=n, veh_per_frame=n, backend=backend, threads=threads, pet=pet,
               pacing=pacing, frames=len(rows), pet_events=eng.pet_events(0)["total"],
               ttc_events=eng.ttc_events(0)["total"], seconds=round(secs, 1))
    res.update(summarize(rows, walls))
    del eng
    return res


def real_setup(path):
    tr = Tracks.load(path)
    px = tr.drop_border(10.0)
    H = scale_homography(estimate_mpp(px))
    w = px.to_world(H)
    size = (int(tr.meta["width"]), int(tr.meta["height"]))
    raster = raster_for_frame(H, size, 0.25)
    frames = [(t, w.track_id[sl], w.x[sl], w.y[sl], w.w[sl], w.h[sl], w.angle[sl], w.cls[sl])
              for _, t, sl in px.frames()]
    vpf = float(np.median([len(f[1]) for f in frames]))
    return frames, raster, float(tr.meta["fps"]), vpf


def bench_real(setup, backend, threads, pacing, a):
    frames, raster, fps, vpf = setup
    eng = engine_for(backend, threads, "grid", raster, fps=fps, history=10.0, min_speed=2.0)
    t0 = time.perf_counter()
    rows, walls = run(iter(frames), eng, 300, pacing, fps)
    res = dict(input="real", n=int(round(vpf)), veh_per_frame=vpf, backend=backend, threads=threads,
               pet=("brute" if backend == "python" else "grid"), pacing=pacing, frames=len(rows),
               pet_events=eng.pet_events(0)["total"], ttc_events=eng.ttc_events(0)["total"],
               seconds=round(time.perf_counter() - t0, 1))
    res.update(summarize(rows, walls))
    del eng
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sweep.csv"))
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--frames", type=int, default=90, help="frames to time per synthetic run (after warm-up)")
    ap.add_argument("--history", type=float, default=5.0, help="PET history for synthetic runs, s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", default=os.path.join(ROOT, "data", "4_min_tracks.npz"),
                    help="tracks file for the real-video runs ('' to skip)")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--backends", default="python,cpu,gpu,gpu_double",
                    help="only these backends (e.g. gpu,gpu_double to rerun the GPU with locked clocks)")
    a = ap.parse_args(argv)
    keep = {b.strip() for b in a.backends.split(",") if b.strip()}
    try:   # idle clock, about 200 MHz normally, or the locked value if it's locked
        import subprocess  # noqa: PLC0415
        q = subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr,clocks.max.gr", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10).stdout.strip()
        print(f"GPU clock now / max: {q}", flush=True)
    except Exception:  # noqa: BLE001
        pass

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["input"], r["backend"], r["threads"], r["pet"], r["pacing"],
                          r["n"] if r["input"] == "synthetic" else "real"))
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        wr.writeheader()

    def emit(res):
        wr.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in res.items()})
        fh.flush()
        print(f"{res['input']:9s} n={res['n']:6d} {res['backend']:10s} thr={res['threads']:2d} {res['pet']:5s} "
              f"{res['pacing']:6s} total {res['total_ms_med']:9.3f} ms (p90 {res['total_ms_p90']:9.3f})  "
              f"pet {res['pet_ms_med']:8.3f} ttc {res['ttc_ms_med']:7.3f} heat {res['heat_ms_med']:7.3f}  "
              f"events {res['pet_events']}/{res['ttc_events']}  [{res['seconds']} s]", flush=True)

    if a.real and not os.path.exists(a.real):
        print(f"skipping the real-video runs: {a.real} doesn't exist (make it with extract_tracks.py)")
    elif a.real:
        setup = real_setup(a.real)
        for backend, threads in (("python", 1), ("cpu", 1), ("cpu", 4), ("cpu", 0), ("gpu", 0), ("gpu_double", 0)):
            if backend not in keep:
                continue
            for pacing in (("tight", "paced") if backend == "gpu" else ("tight",)):
                pet = "brute" if backend == "python" else "grid"
                if ("real", backend, str(threads), pet, pacing, "real") in done:
                    continue
                emit(bench_real(setup, backend, threads, pacing, a))

    if not a.skip_synthetic:
        sizes = [int(s) for s in a.sizes.split(",") if s.strip()]
        for n, backend, threads, pet, pacing in configs(sizes):
            if backend not in keep:
                continue
            if ("synthetic", backend, str(threads), pet, pacing, str(n)) in done:
                continue
            emit(bench_synthetic(n, backend, threads, pet, pacing, a))
    fh.close()


if __name__ == "__main__":
    main()
