"""Rear-end TTC (tsa/ttc.py) against situations with known answers."""
import numpy as np
import pytest

from tsa import synth
from tsa.ttc import TTCParams, box_geometry, pair_ttc, run_ttc


def car(x, y, vx, vy, length=4.5, width=1.8, ok=True):
    _, _, ux, uy = box_geometry(length, width, np.arctan2(vy, vx) if (vx or vy) else 0.0)
    return dict(x=np.float64(x), y=np.float64(y), vx=np.float64(vx), vy=np.float64(vy), len=np.float64(length),
                wid=np.float64(width), ux=ux, uy=uy, ok=np.bool_(ok))


def ttc(F, L, **kw):
    return float(pair_ttc(F, L, TTCParams(**kw))[0])


def test_same_lane_follower_ttc():
    # 19 m between centers, they touch at 4.5 m -> 14.5 m bumper gap, closing at 5 m/s
    assert ttc(car(0, 0, 15, 0), car(19, 0, 10, 0)) == pytest.approx(14.5 / 5)


def test_leader_behind_or_opening_or_too_far():
    assert np.isinf(ttc(car(20, 0, 15, 0), car(0, 0, 10, 0)))      # "leader" is behind
    assert np.isinf(ttc(car(0, 0, 10, 0), car(20, 0, 15, 0)))      # gap getting bigger
    assert np.isinf(ttc(car(0, 0, 15, 0), car(40, 0, 10, 0)))      # TTC 7.1 s > ttc_max


def test_adjacent_lane_and_crossing_traffic_excluded():
    assert np.isinf(ttc(car(0, 0, 15, 0), car(10, 3.5, 10, 0)))    # next lane
    assert np.isinf(ttc(car(0, 0, 15, 0), car(10, 0, 0, 10)))      # crossing in front at 90 deg


def test_stopped_leader_counts_but_not_if_parked_across_the_path():
    # coming up on a queue
    assert ttc(car(0, 0, 10, 0), car(14.5, 0, 0, 0)) == pytest.approx(1.0)
    # parked car pointing 20 deg off from the follower's direction. From the parked
    # car's point of view the follower isn't in its lane
    L = car(14.5, 0, 0, 0)
    L["ux"], L["uy"] = np.cos(np.radians(20)), np.sin(np.radians(20))
    assert np.isinf(ttc(car(0, 0, 10, 0), L))


def test_overlapping_boxes_are_not_a_conflict():
    # centers 3 m apart in the lane with 4.5 m cars, so it's one vehicle detected twice
    assert np.isinf(ttc(car(0, 0, 12, 0), car(3, 0, 10, 0)))


def test_trailer_length_sets_contact_distance():
    # car behind a 12 m trailer, they touch at (4.5 + 12) / 2 = 8.25 m
    assert ttc(car(0, 0, 15, 0), car(18.25, 0, 10, 0, length=12)) == pytest.approx(10 / 5)


@pytest.mark.parametrize("noise, tol", [(0.0, 1e-6), (0.05, 0.15)])
def test_known_scenario(noise, tol):
    tracks, truth = synth.scenario_rear_end(noise=noise)
    events = run_ttc(tracks)
    assert [(e.follower, e.leader) for e in events] == [(t.follower, t.leader) for t in truth]
    for e, t in zip(events, truth):
        assert e.ttc == pytest.approx(t.ttc, abs=tol)


def test_no_rear_end_events_in_crossing_scenario():
    assert run_ttc(synth.scenario_basic()[0]) == []


def test_pedestrians_and_jumps_excluded():
    tracks, _ = synth.scenario_rear_end(noise=0.0)
    tracks.cls[tracks.track_id == 12] = 0            # leader 12 becomes a pedestrian
    assert [(e.follower, e.leader) for e in run_ttc(tracks)] == [(13, 14)]
    tracks, _ = synth.scenario_rear_end(noise=0.0)
    assert run_ttc(tracks, params=TTCParams(a_max=-1.0)) == []   # every state "not believable"


# ---- C++ and CUDA against this reference ---------------------------------------
import csv
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPU_EXE = os.path.join(ROOT, "cpp", "build", "tsa_cpu.exe" if os.name == "nt" else "tsa_cpu")
GPU_EXE = os.path.join(ROOT, "cuda", "build", "tsa_ttc_bench.exe" if os.name == "nt" else "tsa_ttc_bench")


def gappy(n=200, seed=7, drop=0.3):
    tracks = synth.random_grid(n, duration=4.0, seed=seed)
    return tracks.subset(np.random.default_rng(seed).random(len(tracks)) > drop)


def cpp_ttc(tracks, tmp_path, cell=0.0, threads=8):
    b, ev = tmp_path / "t.bin", tmp_path / "ttc.csv"
    tracks.save_bin(str(b))
    out = subprocess.run([CPU_EXE, str(b), "--threads", str(threads), "--quiet", "--ttc-events-out", str(ev),
                          "--ttc-cell", str(cell)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    with open(ev) as f:
        return [(int(r["follower"]), int(r["leader"]), float(r["t_start"]), float(r["ttc"])) for r in csv.DictReader(f)]


@pytest.mark.skipif(not os.path.exists(CPU_EXE), reason="tsa_cpu not built (run cpp/build.bat)")
@pytest.mark.parametrize("make", [lambda: synth.scenario_rear_end(noise=0.05)[0],
                                  lambda: synth.random_grid(300, duration=4.0, seed=1), gappy])
def test_cpp_ttc_matches_python(tmp_path, make):
    tracks = make()
    ref = sorted((e.follower, e.leader, e.t_start, e.ttc) for e in run_ttc(tracks))
    got = sorted(cpp_ttc(tracks, tmp_path))
    assert len(ref) > 0 and [r[:3] for r in got] == [r[:3] for r in ref]
    assert max(abs(a[3] - b[3]) for a, b in zip(got, ref)) < 1e-9


def stopped_leader_first():
    """Rear-end scenario with the stopped leader given a LOWER id than its follower,
    so it comes first in the frame. The grid only checks each pair from the
    lower index, so the stopped car's own search radius has to reach the fast
    follower. That's what the max speed part of the radius is for.
    """
    tracks, _ = synth.scenario_rear_end(noise=0.05)
    tracks.track_id[tracks.track_id == 14] = 5
    return tracks.subset(np.ones(len(tracks), bool))   # sort again by (frame, id)


@pytest.mark.skipif(not os.path.exists(CPU_EXE), reason="tsa_cpu not built (run cpp/build.bat)")
@pytest.mark.parametrize("cell", [2.0, 16.0, 500.0])
@pytest.mark.parametrize("make, min_events", [(lambda: gappy(400, seed=3), 20), (stopped_leader_first, 2)])
def test_cpp_ttc_grid_identical_to_brute_force(tmp_path, cell, make, min_events):
    tracks = make()
    brute = sorted(cpp_ttc(tracks, tmp_path))
    assert len(brute) >= min_events
    assert sorted(cpp_ttc(tracks, tmp_path, cell=cell)) == brute


@pytest.mark.skipif(not os.path.exists(GPU_EXE), reason="tsa_ttc_bench not built (run cuda/build.bat)")
@pytest.mark.parametrize("cell", ["4", "32"])
@pytest.mark.parametrize("make, min_events", [(lambda: gappy(400, seed=3), 20), (stopped_leader_first, 2)])
def test_gpu_ttc_matches_cpp(tmp_path, cell, make, min_events):
    b = tmp_path / "g.bin"
    make().save_bin(str(b))
    out = subprocess.run([GPU_EXE, str(b), "--warmup", "3", "--skip-cpu1", "--cell", cell], capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr
    s = {}
    for line in out.stdout.splitlines():
        if line.startswith("SUMMARY"):
            kv = dict(item.split("=") for item in line.split()[1:])
            variant = kv.pop("variant")
            s[variant] = {k: float(v) for k, v in kv.items()}
    ref = s["cpuN"]["events"]
    assert ref >= min_events
    for v in ("cpuN_grid", "gpu_double_grid", "gpu_float_grid"):
        assert s[v]["events"] == ref and s[v]["missing"] == 0 and s[v]["extra"] == 0, (v, s[v])
    assert s["gpu_double_grid"]["max_dttc"] < 1e-8
