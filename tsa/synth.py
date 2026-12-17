"""Fake traffic with known answers, in meters.

Two uses:
  * scenario_basic: a few vehicles with PETs I know exactly, to test that
    every version (Python, C++, CUDA) gets them right.
  * random_grid: lots of vehicles on a city grid, for the scaling benchmarks.
    The area gets bigger as you add vehicles so the density stays realistic.
    Packing 50k cars into one intersection would make every car a neighbor of
    every other car, and a spatial grid couldn't help at all.

It makes a normal Tracks table, so it goes through the same code as tracks
from video. Random noise on the positions mimics the detector's jitter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tracks import Tracks

CAR_W, CAR_L = 1.8, 4.5   # meters


@dataclass
class TruthPET:
    a: int
    b: int
    pet: float
    x: float
    y: float
    angle_deg: float


def _straight(tid, start, heading_deg, speed, t_start, t_end, fps, rng, noise, cls=2):
    """One vehicle driving in a straight line, with a position every frame from t_start to t_end."""
    f0, f1 = int(np.ceil(t_start * fps)), int(np.floor(t_end * fps))
    frames = np.arange(f0, f1 + 1)
    t = frames / fps
    th = np.radians(heading_deg)
    d = np.array([np.cos(th), np.sin(th)])
    pos = np.asarray(start, float)[None, :] + (t - t_start)[:, None] * speed * d[None, :]
    if noise > 0:
        pos = pos + rng.normal(0.0, noise, pos.shape)
    n = len(frames)
    return dict(frame=frames, t=t, track_id=np.full(n, tid), cls=np.full(n, cls),
                # YOLO's rotated boxes measure w along the box angle (here that's the heading)
                x=pos[:, 0], y=pos[:, 1], w=np.full(n, CAR_L), h=np.full(n, CAR_W),
                angle=np.full(n, th))


def _through_point(tid, point, heading_deg, speed, t_at_point, approach, fps, rng, noise):
    """A vehicle driving straight that goes through `point` at t_at_point, visible for `approach` m before and after."""
    th = np.radians(heading_deg)
    start = np.asarray(point, float) - approach * np.array([np.cos(th), np.sin(th)])
    t_start = t_at_point - approach / speed
    return _straight(tid, start, heading_deg, speed, t_start, t_start + 2 * approach / speed, fps, rng, noise)


def _concat(parts, meta) -> Tracks:
    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return Tracks.from_columns(meta, **cols)


def scenario_basic(fps: float = 30.0, noise: float = 0.05, seed: int = 0):
    """Four separate encounters with known PETs, spread out in space and time.

    1. crossing at 90 deg, PET 1.0 s   (a conflict, with a 1.5 s threshold)
    2. crossing at 90 deg, PET 3.0 s   (not a conflict, but it should still be measured)
    3. crossing at 135 deg, PET 0.6 s  (like a left turn against oncoming traffic)
    4. two cars following in one lane, 1.2 s apart: should NOT give a crossing event
    """
    rng = np.random.default_rng(seed)
    parts, truth = [], []

    def crossing(ta, tb, origin, ha, hb, pet, t0, va=12.0, vb=10.0):
        parts.append(_through_point(ta, origin, ha, va, t0, 30.0, fps, rng, noise))
        parts.append(_through_point(tb, origin, hb, vb, t0 + pet, 30.0, fps, rng, noise))
        ang = abs((hb - ha + 180) % 360 - 180)
        truth.append(TruthPET(ta, tb, pet, origin[0], origin[1], ang))

    crossing(1, 2, (0.0, 0.0), 0.0, 90.0, pet=1.0, t0=4.0)
    crossing(3, 4, (200.0, 0.0), 0.0, 90.0, pet=3.0, t0=6.0)
    crossing(5, 6, (0.0, 200.0), 0.0, 135.0, pet=0.6, t0=8.0)
    # following pair, same lane and speed, 1.2 s apart
    parts.append(_through_point(7, (200.0, 200.0), 0.0, 11.0, 5.0, 30.0, fps, rng, noise))
    parts.append(_through_point(8, (200.0, 200.0), 0.0, 11.0, 6.2, 30.0, fps, rng, noise))

    meta = {"source": "synthetic:scenario_basic", "fps": fps, "units": "m", "noise_m": noise}
    return _concat(parts, meta), truth


@dataclass
class TruthTTC:
    follower: int
    leader: int
    ttc: float      # smallest TTC of the encounter


def scenario_rear_end(fps: float = 30.0, noise: float = 0.05, seed: int = 0, length: float = CAR_L):
    """Rear-end encounters with known smallest TTC, plus look-alikes that shouldn't count.

    1. a follower going 15 m/s behind a 10 m/s leader in the same lane. The
       follower is last seen at t = 4 s, when TTC = 1.0 s (its smallest)
    2. a follower going 12 m/s toward a stopped car (a queue). Last seen at
       t = 5 s, when TTC = 2.0 s
    3. a faster car passing in the NEXT lane over (3.5 m to the side): no event
    4. two cars driving straight at each other: not a rear-end, no event
    """
    rng = np.random.default_rng(seed)
    parts, truth = [], []
    # 1. moving leader, gap closes at 5 m/s. Starting gap picked so TTC = 1 s at t = 4 s
    parts.append(_straight(12, (length + 5.0 * 5.0, 0.0), 0.0, 10.0, 0.0, 6.0, fps, rng, noise))
    parts.append(_straight(11, (0.0, 0.0), 0.0, 15.0, 0.0, 4.0, fps, rng, noise))
    truth.append(TruthTTC(11, 12, 1.0))
    # 2. stopped leader at x=200, follower last seen at t=5 s with TTC 2 s
    parts.append(_straight(14, (200.0, 0.0), 0.0, 0.0, 0.0, 8.0, fps, rng, noise))
    parts.append(_straight(13, (200.0 - length - 12.0 * 7.0, 0.0), 0.0, 12.0, 0.0, 5.0, fps, rng, noise))
    truth.append(TruthTTC(13, 14, 2.0))
    # 3. overtaking in the next lane
    parts.append(_straight(16, (30.0, 200.0), 0.0, 10.0, 0.0, 6.0, fps, rng, noise))
    parts.append(_straight(15, (0.0, 203.5), 0.0, 16.0, 0.0, 6.0, fps, rng, noise))
    # 4. head-on, same line
    parts.append(_straight(17, (0.0, -200.0), 0.0, 10.0, 0.0, 3.0, fps, rng, noise))
    parts.append(_straight(18, (80.0, -200.0), 180.0, 10.0, 0.0, 3.0, fps, rng, noise))
    meta = {"source": "synthetic:scenario_rear_end", "fps": fps, "units": "m", "noise_m": noise}
    return _concat(parts, meta), truth


def random_grid(n_vehicles: int, duration: float = 10.0, fps: float = 30.0, noise: float = 0.05,
                block: float = 100.0, vehicles_per_block: float = 8.0, seed: int = 0) -> Tracks:
    """n_vehicles driving straight along a city grid for `duration` seconds.

    The grid has about n_vehicles / vehicles_per_block blocks, so the density is
    the same at any size. Vehicles go both ways on every road, so they run into
    both crossing traffic (at intersections) and cars in front of them.
    """
    rng = np.random.default_rng(seed)
    n_blocks = max(1, int(np.ceil(np.sqrt(n_vehicles / vehicles_per_block))))
    size = n_blocks * block
    roads = np.arange(n_blocks + 1) * block
    lane_off = 1.75   # drive on the right, each direction gets its own lane

    parts = []
    for tid in range(n_vehicles):
        horizontal = rng.random() < 0.5
        forward = rng.random() < 0.5
        road = rng.choice(roads)
        along = rng.uniform(0, size)
        speed = rng.uniform(8.0, 15.0)
        if horizontal:
            heading = 0.0 if forward else 180.0
            start = (along, road + (-lane_off if forward else lane_off))
        else:
            heading = 90.0 if forward else 270.0
            start = (road + (lane_off if forward else -lane_off), along)
        parts.append(_straight(tid, start, heading, speed, 0.0, duration, fps, rng, noise))

    meta = {"source": f"synthetic:random_grid n={n_vehicles}", "fps": fps, "units": "m",
            "noise_m": noise, "grid_size_m": size}
    return _concat(parts, meta)


class GridStream:
    """random_grid as an endless stream, one frame at a time (for the live demo).

    Same grid, density, speeds and noise as random_grid. A vehicle that drives
    off the grid comes back on the other side with a NEW track id, so the
    analytics see a new track instead of one teleporting across the map (which
    would draw a fake path segment through everything). Positions are float32,
    same as tracks from video.
    """

    def __init__(self, n_vehicles: int, fps: float = 30.0, noise: float = 0.05, block: float = 100.0,
                 vehicles_per_block: float = 8.0, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.rng, self.fps, self.noise, self.n = rng, fps, noise, n_vehicles
        n_blocks = max(1, int(np.ceil(np.sqrt(n_vehicles / vehicles_per_block))))
        self.size = n_blocks * block
        roads = np.arange(n_blocks + 1) * block
        lane_off = 1.75
        self.horizontal = rng.random(n_vehicles) < 0.5
        forward = rng.random(n_vehicles) < 0.5
        self.sign = np.where(forward, 1.0, -1.0)
        road = rng.choice(roads, n_vehicles)
        # position across the road (the right-hand lane)
        self.cross = np.where(self.horizontal, road - self.sign * lane_off, road + self.sign * lane_off)
        self.along = rng.uniform(0, self.size, n_vehicles)
        self.speed = rng.uniform(8.0, 15.0, n_vehicles)
        self.angle = np.where(self.horizontal, np.where(forward, 0.0, np.pi),
                              np.where(forward, np.pi / 2, 3 * np.pi / 2)).astype(np.float32)
        self.ids = np.arange(n_vehicles, dtype=np.int32)
        self.next_id = n_vehicles
        self.frame = 0
        self.w = np.full(n_vehicles, CAR_L, np.float32)
        self.h = np.full(n_vehicles, CAR_W, np.float32)
        self.cls = np.full(n_vehicles, 2, np.int16)

    def step(self):
        """Returns the current frame as (frame, t, ids, x, y, w, h, angle, cls), then moves forward one frame."""
        t = self.frame / self.fps
        x = np.where(self.horizontal, self.along, self.cross)
        y = np.where(self.horizontal, self.cross, self.along)
        if self.noise > 0:
            x = x + self.rng.normal(0.0, self.noise, self.n)
            y = y + self.rng.normal(0.0, self.noise, self.n)
        out = (self.frame, t, self.ids.copy(), x.astype(np.float32), y.astype(np.float32), self.w, self.h,
               self.angle, self.cls)
        self.along += self.sign * self.speed / self.fps
        gone = (self.along < 0) | (self.along > self.size)
        if gone.any():
            self.along[gone] %= self.size
            k = int(gone.sum())
            self.ids[gone] = np.arange(self.next_id, self.next_id + k, dtype=np.int32)
            self.next_id += k
        self.frame += 1
        return out
