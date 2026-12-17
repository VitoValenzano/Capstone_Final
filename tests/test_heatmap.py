"""Heatmaps (tsa/heatmap.py) against answers worked out by hand."""
import math

import numpy as np
import pytest

from tsa import synth
from tsa.heatmap import Heatmap, Raster, run_heatmap

FPS = 30.0


def one_car(heading=0.0, speed=0.0, start=(10.03, 5.02), duration=2.0, cls=2):
    rng = np.random.default_rng(0)
    part = synth._straight(1, start, heading, speed, 0.0, duration, FPS, rng, noise=0.0, cls=cls)
    return synth._concat([part], {"fps": FPS, "units": "m"})


def raster():
    return Raster(0.0, 0.0, 0.1, 400, 200)


def test_parked_car_footprint():
    tracks = one_car()
    hm = run_heatmap(tracks, 0.1, raster=raster())
    T = len(tracks) / FPS                       # frames * dt
    occ = hm.layers[0]
    # 4.5 x 1.8 m box, 0.1 m cells, no cell center on an edge, so 45 x 18 cells covered
    assert np.count_nonzero(occ) == 45 * 18
    assert occ.max() == pytest.approx(T)
    assert occ.sum() * 0.1 ** 2 == pytest.approx(4.5 * 1.8 * T)
    assert hm.layers[2].max() == pytest.approx(0.0, abs=1e-9)    # it never moves


def test_mean_speed_of_moving_car():
    hm = run_heatmap(one_car(speed=8.0, duration=3.0), 0.1, raster=raster())
    moving, speed = hm.layers[1], hm.layers[2]
    m = moving > 0
    assert m.sum() > 1000
    # positions are stored as float32, so the smoothed speed is only exact to about 1e-6
    np.testing.assert_allclose(speed[m] / moving[m], 8.0, rtol=1e-5)


@pytest.mark.parametrize("heading", [30.0, 117.0])
def test_rotated_box_area(heading):
    hm = run_heatmap(one_car(heading=heading), 0.1, raster=raster())
    T = len(one_car()) / FPS
    area = np.count_nonzero(hm.layers[0]) * 0.1 ** 2
    assert area == pytest.approx(4.5 * 1.8, rel=0.03)            # just from the cells being a fixed size


def test_pedestrians_not_painted():
    hm = run_heatmap(one_car(cls=0), 0.1, raster=raster())
    assert not hm.layers.any()


@pytest.mark.parametrize("tau", [2.0, 0.1])   # 0.1 s makes it rescale the grid several times
def test_decay_matches_closed_form(tau):
    tracks = one_car(duration=3.0)
    hm = Heatmap(raster(), tau)
    dt = 1 / FPS
    zeros = np.zeros(1)
    for _, t, sl in tracks.frames():
        hm.update(t, dt, tracks.x[sl], tracks.y[sl], tracks.w[sl], tracks.h[sl], tracks.angle[sl], tracks.cls[sl],
                  zeros, np.zeros(1, bool))
    t_end = tracks.t[-1]
    expect = sum(dt * math.exp(-(t_end - t) / tau) for t in tracks.t)
    assert hm.values(t_end)[0].max() == pytest.approx(expect, rel=1e-9)


def test_raster_covers_all_positions():
    tracks = synth.random_grid(50, duration=1.0)
    r = Raster.covering(tracks.x, tracks.y, 0.5)
    assert r.x0 + r.W * r.cell >= tracks.x.max() + 5 and r.y0 + r.H * r.cell >= tracks.y.max() + 5


# ---- C++ and CUDA against this reference ---------------------------------------
import os
import subprocess

from tsa.heatmap import load_heat_bin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU_EXE = os.path.join(ROOT, "cpp", "build", "tsa_cpu.exe" if os.name == "nt" else "tsa_cpu")
GPU_EXE = os.path.join(ROOT, "cuda", "build", "tsa_heat_bench.exe" if os.name == "nt" else "tsa_heat_bench")


def gappy(n=150, seed=7, drop=0.3):
    tracks = synth.random_grid(n, duration=3.0, seed=seed)
    return tracks.subset(np.random.default_rng(seed).random(len(tracks)) > drop)


def cpp_heat(tracks, tmp_path, cell, tau=0.0, threads=8, tile=32):
    b, out = tmp_path / "h.bin", tmp_path / "h.heat"
    tracks.save_bin(str(b))
    r = subprocess.run([CPU_EXE, str(b), "--threads", str(threads), "--quiet", "--heat-out", str(out),
                        "--heat-cell", str(cell), "--heat-tau", str(tau), "--heat-tile", str(tile)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return load_heat_bin(str(out))


needs_cpu = pytest.mark.skipif(not os.path.exists(CPU_EXE), reason="tsa_cpu not built (run cpp/build.bat)")
needs_gpu = pytest.mark.skipif(not os.path.exists(GPU_EXE), reason="tsa_heat_bench not built (run cuda/build.bat)")


@needs_cpu
@pytest.mark.parametrize("make, cell, tau", [(lambda: synth.scenario_rear_end(noise=0.05)[0], 0.25, 0.0),
                                             (gappy, 0.5, 0.0), (gappy, 0.25, 0.2)])
def test_cpp_heatmap_matches_python(tmp_path, make, cell, tau):
    tracks = make()
    ref = run_heatmap(tracks, cell, tau)
    raster, _, t, got = cpp_heat(tracks, tmp_path, cell, tau)
    assert (raster.W, raster.H, raster.x0, raster.y0) == (ref.r.W, ref.r.H, ref.r.x0, ref.r.y0)
    want = ref.values(t)
    assert want[0].sum() > 0
    # occupancy and moving add the same values in the same order, so they match exactly
    assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    # speed only differs because of the kinematics (C++ vs NumPy least squares)
    assert np.abs(got[2] - want[2]).max() <= 1e-9 * np.abs(want[2]).max()


@needs_cpu
@pytest.mark.parametrize("threads, tile", [(1, 32), (20, 32), (20, 3), (20, 1000)])
def test_cpp_heatmap_independent_of_threads_and_tiles(tmp_path, threads, tile):
    tracks = gappy(200, seed=3)
    base = cpp_heat(tracks, tmp_path, 0.25, threads=1, tile=32)[3]
    assert np.array_equal(cpp_heat(tracks, tmp_path, 0.25, threads=threads, tile=tile)[3], base)


@needs_gpu
@pytest.mark.parametrize("cell, tau", [("0.25", "0"), ("0.5", "0.2")])
def test_gpu_heatmaps_match_cpp(tmp_path, cell, tau):
    b = tmp_path / "g.bin"
    gappy(200, seed=3).save_bin(str(b))
    out = subprocess.run([GPU_EXE, str(b), "--cell", cell, "--tau", tau, "--warmup", "3", "--skip-cpu1"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    s = {}
    for line in out.stdout.splitlines():
        if line.startswith("SUMMARY"):
            kv = dict(item.split("=") for item in line.split()[1:])
            variant = kv.pop("variant")
            s[variant] = {k: float(v) for k, v in kv.items()}
    for mode in ("scatter", "tiles"):
        d, f = s[f"gpu_double_{mode}"], s[f"gpu_float_{mode}"]
        assert d["same_occ"] == 1 and d["same_moving"] == 1, (mode, d)
        assert d["rel_speed"] < 1e-9, (mode, d)
        # float: a few cells on box edges flip. With fast fading the map is just the
        # last few frames, so one flip counts for more. One missing vehicle out of 200
        # would still be about 5e-3.
        # Worst single cell: one frame's flip is dt / (that cell's total). Without
        # fading that's small, but with tau = 0.2 s the newest frame is about 15% of a
        # cell's value, so only the totals mean anything there
        assert f["mass_occ"] < 1e-3 and f["mass_speed"] < 1e-3, (mode, f)
        if tau == "0":
            assert f["rel_occ"] < 0.05, (mode, f)
