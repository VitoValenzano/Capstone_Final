"""The four analytics backends (tsa/engine.py) and the dashboard."""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from tsa import synth
from tsa.engine import NATIVE_DIR, make_engine
from tsa.heatmap import Raster

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_NATIVE = bool(glob.glob(os.path.join(NATIVE_DIR, "tsa_native*.pyd")) + glob.glob(os.path.join(NATIVE_DIR, "tsa_native*.so")))
needs_native = pytest.mark.skipif(not HAVE_NATIVE, reason="tsa_native not built (run cuda/build.bat)")


def gappy(n=150, seed=7, drop=0.3):
    tracks = synth.random_grid(n, duration=4.0, seed=seed)
    return tracks.subset(np.random.default_rng(seed).random(len(tracks)) > drop)


def run(backend, tracks, cell=0.5, **kw):
    r = Raster.covering(tracks.x, tracks.y, cell)
    e = make_engine(backend, r, fps=tracks.meta["fps"], **kw)
    for _, t, sl in tracks.frames():
        e.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl], tracks.w[sl], tracks.h[sl], tracks.angle[sl],
                 tracks.cls[sl])
    p, q = e.pet_events(), e.ttc_events()
    pet = sorted(zip(p["a"].tolist(), p["b"].tolist(), p["conflict_type"], np.round(p["pet"], 4).tolist()))
    ttc = sorted(zip(q["follower"].tolist(), q["leader"].tolist(), np.round(q["t_start"], 6).tolist(),
                     np.round(q["ttc"], 3).tolist()))
    return pet, ttc, e.heatmap(tracks.t[-1]), e.frame()


@needs_native
@pytest.mark.parametrize("make", [lambda: synth.scenario_rear_end(noise=0.05)[0], lambda: synth.scenario_basic()[0],
                                  gappy])
def test_backends_agree(make):
    tracks = make()
    ref_pet, ref_ttc, ref_heat, _ = run("python", tracks)
    assert ref_pet or ref_ttc
    for b in ("cpu", "gpu_double", "gpu"):
        pet, ttc, heat, fr = run(b, tracks)
        assert [e[:3] for e in pet] == [e[:3] for e in ref_pet], b
        assert [e[:3] for e in ttc] == [e[:3] for e in ref_ttc], b
        tol = 2e-3 if b == "gpu" else 1e-6
        assert all(abs(x[3] - y[3]) <= tol for x, y in zip(pet, ref_pet)), b
        assert all(abs(x[3] - y[3]) <= 10 * tol for x, y in zip(ttc, ref_ttc)), b
        if b != "gpu":   # occupancy / moving match exactly (every backend adds the same values)
            assert np.array_equal(heat[:2], ref_heat[:2]), b
        else:
            assert abs(heat[0].sum() - ref_heat[0].sum()) <= 1e-4 * ref_heat[0].sum()
        assert set(fr) >= {"vx", "vy", "valid", "total_ms", "kin_ms", "pet_ms", "ttc_ms", "heat_ms"}


@needs_native
def test_cpu_engine_survives_thread_count_changes():
    """This used to crash: the per-thread hit buffers were sized when the engine was
    made. An engine made while OpenMP had 1 thread (ultralytics sets
    OMP_NUM_THREADS=1) and then run with more threads wrote past the end of them.
    Runs in a separate process so a crash fails the test instead of killing pytest.
    """
    code = (
        "import sys; sys.path.insert(0, r'%s')\n"
        "from tsa import synth\nfrom tsa.engine import make_engine\nfrom tsa.heatmap import Raster\n"
        "tr = synth.random_grid(200, duration=2.0, seed=1)\n"
        "for th in (1, 4, 20, 2):\n"
        "    e = make_engine('cpu', Raster.covering(tr.x, tr.y, 1.0), fps=tr.meta['fps'], threads=th, pet_cell=0)\n"
        "    for _, t, sl in tr.frames():\n"
        "        e.update(t, tr.track_id[sl], tr.x[sl], tr.y[sl], tr.w[sl], tr.h[sl], tr.angle[sl], tr.cls[sl])\n"
        "print('ok')\n" % ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "ok" in r.stdout, (r.returncode, r.stderr[-2000:])


@needs_native
def test_dashboard_headless_smoke(tmp_path):
    """Replays a synthetic scenario over a blank video through the dashboard."""
    mpp = 0.4                                         # the scenario covers about 200 x 400 m
    tracks, _ = synth.scenario_rear_end(noise=0.0)
    x0, y0 = tracks.x.min() - 20, tracks.y.min() - 20
    W = int(np.ceil((tracks.x.max() + 20 - x0) / mpp / 2)) * 2   # the video encoder wants even sizes
    H = int(np.ceil((tracks.y.max() + 20 - y0) / mpp / 2)) * 2
    px = tracks.subset(np.ones(len(tracks), bool))
    px.x[:] = (tracks.x - x0) / mpp
    px.y[:] = (tracks.y - y0) / mpp
    px.w[:] = tracks.w / mpp
    px.h[:] = tracks.h / mpp
    n_frames = int(px.frame.max()) + 1
    assert px.x.max() < W and px.y.max() < H
    video = str(tmp_path / "blank.mp4")
    vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), px.meta["fps"], (W, H))
    for _ in range(n_frames):
        vw.write(np.full((H, W, 3), 90, np.uint8))
    vw.release()
    px.meta.update(units="px", width=W, height=H, source=video)
    npz = str(tmp_path / "tracks.npz")
    px.save(npz)
    out = str(tmp_path / "dash.mp4")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "dashboard.py"), "--tracks", npz, "--mpp",
                        str(mpp), "--backends", "cpu,python,gpu", "--headless", "--out", out, "--heat-every", "5"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "TTC events 2" in r.stdout, r.stdout
    cap = cv2.VideoCapture(out)
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0 and int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == W + 420


# ------------------------------------------------------- synthetic stress view ----

def test_grid_stream_matches_random_grid_model():
    """GridStream: same density as random_grid, never ends, ids never get reused."""
    g = synth.GridStream(2000, seed=3)
    ref = synth.random_grid(2000, duration=0.1, seed=3)
    assert g.size == pytest.approx(ref.x.max() + 10, abs=100)       # same number of 100 m blocks
    seen_ids, last = set(), None
    for _ in range(int(60 * g.fps)):                                  # one minute, about half the cars go off the edge and come back
        f, t, ids, x, y, w, h, ang, cls = g.step()
        assert len(np.unique(ids)) == len(ids) == 2000
        assert x.min() > -5 and y.min() > -5 and x.max() < g.size + 5 and y.max() < g.size + 5
        if last is not None:
            gone = set(last) - set(ids.tolist())
            assert not gone & set(ids.tolist())                       # an old id never comes back
        seen_ids |= set(ids.tolist())
        last = ids.tolist()
    assert len(seen_ids) > 2500 and g.next_id > max(seen_ids)          # ids are given out in order


@needs_native
@pytest.mark.parametrize("backend", ["python", "cpu", "gpu"])
def test_ttc_events_by_index(backend):
    tracks = synth.scenario_rear_end(noise=0.05)[0]
    r = Raster.covering(tracks.x, tracks.y, 1.0)
    e = make_engine(backend, r, fps=tracks.meta["fps"])
    for _, t, sl in tracks.frames():
        e.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl], tracks.w[sl], tracks.h[sl], tracks.angle[sl],
                 tracks.cls[sl])
    full = e.ttc_events()
    assert full["total"] >= 2
    ix = np.array([full["total"] - 1, 0], np.int64)
    part = e.ttc_events(index=ix)
    for k in ("follower", "leader", "ttc", "t_start", "t_end"):
        np.testing.assert_array_equal(part[k], np.asarray(full[k])[ix])


def run_synthetic_dashboard(tmp_path, backends, n=1500, frames=150, extra=()):
    snap = tmp_path / backends.replace(",", "_")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "dashboard.py"), "--synthetic", str(n),
                        "--backends", backends, "--headless", "--max-frames", str(frames), "--snapshots",
                        str(frames - 1), "--snap-dir", str(snap), *extra], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    line = [s for s in r.stdout.splitlines() if s.startswith("PET events")][0]
    img = cv2.imread(str(snap / f"frame_{frames - 1:06d}.png"))
    return line, img


@needs_native
def test_synthetic_dashboard(tmp_path):
    """Synthetic top-down view: runs without a window, finds conflicts, and the event
    counts come out the same no matter which backend is drawn
    (python gets one run, at a size it can handle).
    """
    gpu, img = run_synthetic_dashboard(tmp_path, "gpu,cpu")
    cpu, _ = run_synthetic_dashboard(tmp_path, "cpu,gpu")
    assert gpu == cpu, (gpu, cpu)
    assert "PET events 0 " not in gpu and "TTC events 0 " not in gpu
    assert img.shape == (720, 1280 + 420, 3)
    # zoomed in: boxes, arrows and labels instead of dots
    _, zoom = run_synthetic_dashboard(tmp_path, "gpu", extra=("--zoom", "10"))
    assert zoom.shape == img.shape
    small = [run_synthetic_dashboard(tmp_path, b, n=200, frames=90)[0] for b in ("python,cpu", "cpu,python")]
    assert small[0] == small[1], small


@needs_native
def test_dashboard_event_counts_match_engine():
    """The dashboard keeps running counts while only rereading new and still open
    TTC events. They have to match a fresh count over the engine's full lists.
    """
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import dashboard as D
    a = D.parse_args(["--synthetic", "3000", "--backends", "gpu", "--headless", "--heat", "off", "--keep", "1"])
    src, dash = D.build(a)
    for _ in range(240):
        _, f, t, obs = src.next()
        dash.step(t, obs)
        dash.frames_done += 1
        if f % 40 == 39:
            eng = dash.engines["gpu"]
            p, q = eng.pet_events(), eng.ttc_events()
            assert dash.n_pet == len(p["pet"]) and dash.n_pet_severe == int((p["pet"] < D.SEVERE).sum())
            assert dash.n_ttc == len(q["ttc"]) and dash.n_ttc_severe == int((q["ttc"] < D.SEVERE).sum())
            # everything still open is on screen with its latest values
            open_ = np.nonzero(q["t_end"] >= t - D.GAP_FINAL)[0]
            assert set(open_.tolist()) <= set(dash.ttc["index"].tolist())
            k = np.searchsorted(dash.ttc["index"], open_)
            np.testing.assert_array_equal(dash.ttc["ttc"][k], q["ttc"][open_])
            np.testing.assert_array_equal(dash.ttc["t_end"][k], q["t_end"][open_])
    assert dash.n_ttc_severe > 0
