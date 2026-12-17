"""GPU kinematics vs the C++ version. Skipped unless cuda/build/tsa_kin_bench.exe is built."""
import os
import subprocess

import pytest

from tsa import synth

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "cuda", "build", "tsa_kin_bench.exe" if os.name == "nt" else "tsa_kin_bench")
pytestmark = pytest.mark.skipif(not os.path.exists(EXE), reason="tsa_kin_bench not built (run cuda/build.bat)")


def summaries(tracks, tmp_path):
    b = tmp_path / "t.bin"
    tracks.save_bin(str(b))
    out = subprocess.run([EXE, str(b), "--warmup", "5"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    res = {}
    for line in out.stdout.splitlines():
        if line.startswith("SUMMARY"):
            kv = dict(item.split("=") for item in line.split()[1:])
            variant = kv.pop("variant")
            res[variant] = {k: float(v) for k, v in kv.items()}
    return res


@pytest.mark.parametrize("make", [
    lambda: synth.scenario_basic(noise=0.05)[0],
    lambda: synth.random_grid(300, duration=2.0, seed=2),
])
def test_gpu_kinematics_matches_cpp(tmp_path, make):
    s = summaries(make(), tmp_path)
    d, f = s["gpu_double"], s["gpu_float"]
    # double: same math as C++, any difference is just rounding
    assert d["valid_mismatch"] == 0 and d["vel_err"] < 1e-8 and d["acc_err"] < 1e-6
    # float: way below the detector's noise (jitter on stopped cars is about 0.2 m/s)
    assert f["valid_mismatch"] == 0 and f["vel_err"] < 1e-2 and f["acc_err"] < 5e-2


def test_float_time_precision_does_not_degrade_late_in_stream(tmp_path):
    # The stream starts at t=0 (one dummy point) and the scenario happens 2 hours
    # later, so times are about 7200 s. A float can only tell times about 0.5 ms
    # apart there, so with float timestamps the speed errors would blow up. With
    # double timestamps they shouldn't.
    # (Just shifting the whole stream wouldn't test anything, since times are
    # measured from the first frame and the shift cancels out)
    import numpy as np
    from tsa.tracks import COLUMNS, Tracks

    tracks, _ = synth.scenario_basic(noise=0.05)
    early = summaries(tracks, tmp_path)["gpu_float"]["vel_err"]

    shift_frames = int(7200 * tracks.meta["fps"])
    cols = {k: getattr(tracks, k).copy() for k in COLUMNS}
    cols["frame"] += shift_frames
    cols["t"] += shift_frames / tracks.meta["fps"]
    dummy = dict(frame=0, t=0.0, track_id=99999, cls=2, x=0.0, y=0.0, w=1.8, h=4.5, angle=0.0)
    cols = {k: np.concatenate(([dummy[k]], v)) for k, v in cols.items()}
    late_tracks = Tracks.from_columns(tracks.meta, **cols)
    late = summaries(late_tracks, tmp_path)["gpu_float"]["vel_err"]
    assert late < 1e-2
    assert late < 5 * max(early, 1e-4)


PET_EXE = os.path.join(ROOT, "cuda", "build", "tsa_pet_bench.exe" if os.name == "nt" else "tsa_pet_bench")


def pet_summaries(tracks, tmp_path, *extra):
    b = tmp_path / "p.bin"
    tracks.save_bin(str(b))
    out = subprocess.run([PET_EXE, str(b), "--warmup", "3", *extra], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    res = {}
    for line in out.stdout.splitlines():
        if line.startswith("SUMMARY"):
            kv = dict(item.split("=") for item in line.split()[1:])
            variant = kv.pop("variant")
            res[variant] = {k: float(v) for k, v in kv.items()}
    return res


@pytest.mark.skipif(not os.path.exists(PET_EXE), reason="tsa_pet_bench not built (run cuda/build.bat)")
@pytest.mark.parametrize("make, n_events", [
    (lambda: synth.scenario_basic(noise=0.05)[0], 3),     # the scenario's 3 real conflicts
    (lambda: synth.random_grid(150, duration=4.0, seed=3), None),
])
def test_gpu_pet_matches_cpp(tmp_path, make, n_events):
    s = pet_summaries(make(), tmp_path, "--skip-cpu1")
    ref = s["cpuN"]["events"]
    assert ref > 0
    if n_events is not None:
        assert ref == n_events
    for v in ("gpu_double", "gpu_float"):
        g = s[v]
        assert g["events"] == ref and g["missing"] == 0 and g["extra"] == 0, (v, g)
    assert s["gpu_double"]["max_dpet"] < 1e-9      # same math, just rounding
    assert s["gpu_float"]["max_dpet"] < 1e-3


@pytest.mark.skipif(not os.path.exists(PET_EXE), reason="tsa_pet_bench not built (run cuda/build.bat)")
@pytest.mark.parametrize("cell", ["0.5", "4"])
def test_gpu_grid_pet_matches_cpp_brute_force(tmp_path, cell):
    import numpy as np
    tracks = synth.random_grid(200, duration=4.0, seed=7)
    tracks = tracks.subset(np.random.default_rng(7).random(len(tracks)) > 0.3)   # gaps make segments that span several cells
    s = pet_summaries(tracks, tmp_path, "--skip-cpu1", "--cell", cell)
    ref = s["cpuN"]["events"]
    assert ref > 20
    for v in ("cpuN_grid", "gpu_double_grid", "gpu_float_grid"):
        g = s[v]
        assert g["events"] == ref and g["missing"] == 0 and g["extra"] == 0, (v, g)
    assert s["cpuN_grid"]["max_dpet"] == 0
    assert s["gpu_double_grid"]["max_dpet"] < 1e-9
