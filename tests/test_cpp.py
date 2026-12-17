"""C++ version vs the Python version. Skipped if cpp/build/tsa_cpu.exe isn't built."""
import os
import subprocess

import pytest

from tsa import pipeline, synth

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "cpp", "build", "tsa_cpu.exe" if os.name == "nt" else "tsa_cpu")
pytestmark = pytest.mark.skipif(not os.path.exists(EXE), reason="tsa_cpu not built (run cpp/build.bat)")


def run_cpp(tracks, tmp_path, threads=1, extra=()):
    b, ev = tmp_path / "t.bin", tmp_path / f"ev{threads}.csv"
    tracks.save_bin(str(b))
    out = subprocess.run([EXE, str(b), "--threads", str(threads), "--events-out", str(ev), "--quiet", *extra],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return pipeline.read_events_csv(str(ev))


@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_cpp_matches_python_on_known_scenario(tmp_path, noise):
    tracks, truth = synth.scenario_basic(noise=noise)
    ref, _ = pipeline.run_reference(tracks, min_speed=2.0)
    got = run_cpp(tracks, tmp_path)
    cmp = pipeline.compare_events(ref, got)
    assert cmp["ok"], cmp
    assert len(got) == len(truth)


def test_cpp_thread_count_does_not_change_results(tmp_path):
    tracks = synth.random_grid(150, duration=4.0)
    one = run_cpp(tracks, tmp_path, threads=1)
    many = run_cpp(tracks, tmp_path, threads=8)
    assert [(e.a, e.b, e.conflict_type, e.pet) for e in one] == [(e.a, e.b, e.conflict_type, e.pet) for e in many]


def test_cpp_matches_python_on_dense_grid(tmp_path):
    tracks = synth.random_grid(120, duration=4.0, seed=5)
    ref, _ = pipeline.run_reference(tracks, min_speed=2.0)
    got = run_cpp(tracks, tmp_path)
    cmp = pipeline.compare_events(ref, got)
    assert cmp["ok"], cmp
    assert cmp["matched"] > 0     # make sure the grid actually has crossings


def gappy_grid(n=200, seed=7, drop=0.3):
    """Grid traffic with about 30% of detections dropped. Then segments span several
    frames (and several grid cells), which tests putting a segment in more than one cell.
    """
    import numpy as np
    tracks = synth.random_grid(n, duration=4.0, seed=seed)
    keep = np.random.default_rng(seed).random(len(tracks)) > drop
    return tracks.subset(keep)


@pytest.mark.parametrize("cell", [0.25, 2.0, 4.0, 100.0])
def test_cpp_grid_identical_to_brute_force(tmp_path, cell):
    # Tiny cells: segments cover lots of cells and buckets collide. Huge cells:
    # everything shares a few cells. Both have to give exactly the brute force events
    tracks = gappy_grid()
    brute = run_cpp(tracks, tmp_path, threads=8)
    grid = run_cpp(tracks, tmp_path, threads=8, extra=("--cell", str(cell)))
    key = lambda e: (e.a, e.b, e.conflict_type, e.pet, e.x, e.y)
    assert len(brute) > 20
    assert sorted(map(key, grid)) == sorted(map(key, brute))
