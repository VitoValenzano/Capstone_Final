import numpy as np
import pytest

from tsa import synth
from tsa.kinematics import KinematicsEstimator, fit_local_poly
from tsa.pet import PETDetector, classify_angle, intersect_one_to_many
from tsa.tracks import Tracks


def run_pipeline(tracks, **pet_kw):
    kin = KinematicsEstimator()
    pet = PETDetector(**pet_kw)
    for _, t, sl in tracks.frames():
        st = kin.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl])
        pet.update(t, st.track_id, st.x, st.y, st.vx, st.vy, st.valid)
    return kin, pet


# ---------- kinematics ----------

def test_quadratic_fit_is_exact_without_noise():
    ts = np.linspace(0, 0.5, 15)
    x = 3 + 10 * ts + 0.5 * 4 * ts**2      # v0 = 10, a = 4
    y = -2 * ts
    px, py, vx, vy, ax, ay = fit_local_poly(ts, x, y, t_eval=0.5, degree=2)
    assert px == pytest.approx(3 + 5 + 0.5, abs=1e-9)
    assert vx == pytest.approx(10 + 4 * 0.5, abs=1e-9)
    assert ax == pytest.approx(4, abs=1e-9)
    assert vy == pytest.approx(-2, abs=1e-9) and ay == pytest.approx(0, abs=1e-9)


def test_smoothing_beats_raw_differencing_on_noisy_track():
    fps, v, noise = 30.0, 12.0, 0.1
    rng = np.random.default_rng(1)
    t = np.arange(90) / fps
    x = v * t + rng.normal(0, noise, t.size)
    kin = KinematicsEstimator(window=15)
    est = [kin.update(ti, [1], [xi], [0.0]).vx[0] for ti, xi in zip(t, x)][20:]
    raw = (np.diff(x) * fps)[20:]
    assert np.std(np.array(est) - v) < 0.5 * np.std(raw - v)


def test_handles_dropped_frames():
    # Uneven timestamps, a fixed filter would get this wrong
    t = np.array([0, 1, 2, 5, 6, 9, 10, 11]) / 30.0
    kin = KinematicsEstimator()
    for ti in t:
        st = kin.update(ti, [7], [10.0 * ti], [0.0])
    assert st.vx[0] == pytest.approx(10.0, abs=1e-6)


def test_stale_tracks_are_pruned():
    kin = KinematicsEstimator(stale_after=1.0)
    kin.update(0.0, [1, 2], [0, 0], [0, 0])
    kin.update(0.5, [2], [0], [0])
    kin.update(1.6, [2], [0], [0])
    assert kin.n_tracks == 1


# ---------- geometry ----------

def test_segment_intersection_basic_and_parallel():
    p0, p1 = np.array([0.0, 0.0]), np.array([2.0, 0.0])
    Q0 = np.array([[1.0, -1.0], [0.0, 1.0], [0.0, 0.0]])
    Q1 = np.array([[1.0, 1.0], [2.0, 1.0], [2.0, 0.0]])   # crossing, parallel, collinear
    hit, s, u = intersect_one_to_many(p0, p1, Q0, Q1)
    assert hit.tolist() == [True, False, False]
    assert s[0] == pytest.approx(0.5) and u[0] == pytest.approx(0.5)


def test_angle_classes():
    assert classify_angle(10) == "rear_end"
    assert classify_angle(60) == "lane_change"
    assert classify_angle(90) == "crossing"
    assert classify_angle(170) == "crossing"


# ---------- PET end to end ----------

def test_pet_recovers_ground_truth():
    tracks, truth = synth.scenario_basic(noise=0.05)
    _, pet = run_pipeline(tracks, min_speed=1.0)
    for g in truth:
        m = [e for e in pet.events if {e.a, e.b} == {g.a, g.b}]
        assert len(m) == 1, f"pair {g.a},{g.b}: expected one event, got {len(m)}"
        assert m[0].pet == pytest.approx(g.pet, abs=0.05)
        assert m[0].angle_deg == pytest.approx(g.angle_deg, abs=5)
        assert m[0].conflict_type == "crossing"
        assert np.hypot(m[0].x - g.x, m[0].y - g.y) < 0.5


def test_following_vehicles_are_not_crossing_conflicts():
    tracks, _ = synth.scenario_basic(noise=0.05)
    _, pet = run_pipeline(tracks, min_speed=1.0)
    assert not [e for e in pet.events if {e.a, e.b} == {7, 8}]


def test_pet_above_one_second_is_observable():
    # The old dashboard only kept 1 s of history, so PET over about 1 s could never show up
    tracks, truth = synth.scenario_basic(noise=0.0)
    _, pet = run_pipeline(tracks, min_speed=1.0)
    assert any(e.pet > 2.5 for e in pet.events)


def test_noise_free_pet_is_precise():
    tracks, truth = synth.scenario_basic(noise=0.0)
    _, pet = run_pipeline(tracks, min_speed=1.0)
    for g in truth:
        e = next(e for e in pet.events if {e.a, e.b} == {g.a, g.b})
        assert e.pet == pytest.approx(g.pet, abs=1e-6)


# ---------- saving / loading ----------

def test_tracks_roundtrip(tmp_path):
    tracks, _ = synth.scenario_basic()
    p = tmp_path / "t.npz"
    tracks.save(str(p))
    back = Tracks.load(str(p))
    assert back.meta == tracks.meta
    np.testing.assert_array_equal(back.x, tracks.x)
    assert sum(1 for _ in back.frames()) == len(np.unique(tracks.frame))


def test_identity_homography_keeps_positions():
    tracks, _ = synth.scenario_basic()
    w = tracks.to_world(np.eye(3))
    np.testing.assert_allclose(w.x, tracks.x, rtol=1e-6)
    np.testing.assert_allclose(w.w, tracks.w, rtol=1e-6)


# ---------- real-data filters ----------

def _px_tracks(xs, ys, w=50.0, h=20.0, cls=2):
    n = len(xs)
    return Tracks.from_columns({"units": "px", "width": 1280, "height": 720, "fps": 30.0},
                               frame=np.arange(n), t=np.arange(n) / 30.0, track_id=np.arange(n),
                               cls=np.full(n, cls), x=xs, y=ys, w=np.full(n, w), h=np.full(n, h),
                               angle=np.zeros(n))


def test_drop_border_removes_truncated_boxes():
    # box half width 25 px, so a center at x=30 puts its left edge at 5 px (inside a 10 px margin)
    tr = _px_tracks([30.0, 640.0, 1250.0, 640.0], [360.0, 360.0, 360.0, 15.0])
    kept = tr.drop_border(10.0)
    assert kept.x.tolist() == [640.0]


def test_drop_border_accounts_for_rotation():
    tr = _px_tracks([640.0], [30.0])           # 50x20 box, not rotated: top edge at y=20 -> kept
    assert len(tr.drop_border(10.0)) == 1
    tr.angle[:] = np.pi / 2                     # rotated 90 deg: top edge at y=5 -> dropped
    assert len(tr.drop_border(10.0)) == 0


def test_estimate_mpp_from_car_length():
    from tsa.calibration import estimate_mpp
    n = 40
    tr = Tracks.from_columns({"units": "px"}, frame=np.arange(n), t=np.arange(n) / 30.0,
                             track_id=np.repeat([1, 2], n // 2), cls=np.full(n, 2),
                             x=np.zeros(n), y=np.zeros(n), w=np.full(n, 20.0), h=np.full(n, 46.0),
                             angle=np.zeros(n))
    assert estimate_mpp(tr, length_m=4.6) == pytest.approx(0.1)


def test_stationary_jitter_creates_no_events():
    # One parked car detected twice (boxes 2 cm apart) with about 5 cm of jitter,
    # like in the real footage. Without the speed filter the two zig-zag paths
    # cross, with it there shouldn't be any events. (Much bigger jitter isn't
    # realistic here, 0.3 m already gives smoothed "speeds" of about 2.4 m/s)
    rng = np.random.default_rng(3)
    n = 300
    t = np.arange(n) / 30.0
    tr = Tracks.from_columns({"units": "m"}, frame=np.tile(np.arange(n), 2), t=np.tile(t, 2),
                             track_id=np.repeat([1, 2], n), cls=np.full(2 * n, 2),
                             x=np.concatenate([rng.normal(0, 0.05, n), 0.02 + rng.normal(0, 0.05, n)]),
                             y=rng.normal(0, 0.05, 2 * n), w=np.full(2 * n, 1.8), h=np.full(2 * n, 4.5),
                             angle=np.zeros(2 * n))
    _, loose = run_pipeline(tr, min_speed=0.0)
    _, strict = run_pipeline(tr, min_speed=2.0)
    assert len(loose.events) > 0      # make sure the scenario really does make fake crossings
    assert len(strict.events) == 0


def test_rear_end_event_does_not_hide_crossing_of_same_pair():
    from tsa.pet import PETEvent
    det = PETDetector(keep_types=("crossing", "lane_change", "rear_end"))
    common = dict(a=1, b=2, t_a=0.0, x=0.0, y=0.0)
    assert det._record(PETEvent(pet=1.0, t_b=1.0, angle_deg=10, conflict_type="rear_end", t_detected=1.0, **common))
    assert det._record(PETEvent(pet=2.0, t_b=2.0, angle_deg=90, conflict_type="crossing", t_detected=2.0, **common))
    assert len(det.events) == 2
