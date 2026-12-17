"""Post-encroachment time (PET), checked exactly by testing path segments for crossings.

If two vehicles' paths cross at a point P, PET is the time between the first
one passing P and the second one getting there. Each vehicle is treated as a
point (its smoothed center), so PET = |t_A(P) - t_B(P)|. The textbook version
uses the whole vehicle (the first one *leaves*, the second *arrives*), which
comes out a bit smaller, about half of each vehicle's length divided by its
speed. footprint_correction does that conversion if you want it.

What's different from pet_conflict_dashboard.py, and why:

1. Each pair of segments only gets tested once. Every frame, each moving track
   adds ONE new segment (last position -> current position), and only the new
   segments get tested against the other tracks' stored ones. The old script
   retested all 29x29 segment pairs of every pair of tracks every frame, and
   its sliding window renumbered the segments, so the same crossing got
   reported again under a new key.
2. History is based on time (5 s by default) and is longer than the conflict
   threshold. With only 1 s of history you can never see a PET over about 1 s,
   so a 1.5 s threshold flagged everything.
3. Old tracks get removed.
4. The crossing time is worked out along each segment instead of just using the
   time at the start of the segment (that was off by up to one frame per vehicle).
5. Each event gets a conflict angle and type (same rules as FHWA's SSAM),
   using the smoothed velocities instead of the segment between two frames. A
   0.4 m segment with a few cm of leftover noise can be off by several degrees,
   which is enough to push a 90 deg crossing over the 85 deg line. Types:
   under 30 deg is rear-end, over 85 deg is crossing, anything else is a lane
   change. PET only makes sense for crossings and lane changes; for two cars
   following each other in one lane it's just the gap between them, so
   rear-end events get dropped by default (TTC handles those).
6. One event per pair of vehicles per encounter (the smallest PET wins), so
   jittery zig-zag paths that cross a few times only give one event.

Each frame costs (new segments) x (stored segments), so it grows with the
square of the number of vehicles. That's on purpose: this is the simple
brute force version that the faster ones get checked against.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

REAR_END_MAX_DEG = 30.0
CROSSING_MIN_DEG = 85.0
_EPS = 1e-12


@dataclass
class PETEvent:
    a: int                # track that went through the conflict point first
    b: int                # track that got there second
    pet: float            # seconds
    t_a: float            # when A went through the point
    t_b: float            # when B went through the point
    x: float              # conflict point
    y: float
    angle_deg: float      # angle between their directions of travel, 0..180
    conflict_type: str    # "rear_end" | "lane_change" | "crossing"
    t_detected: float     # when we find out about the event (= t_b, the later one)


def classify_angle(angle_deg: float) -> str:
    if angle_deg < REAR_END_MAX_DEG:
        return "rear_end"
    if angle_deg > CROSSING_MIN_DEG:
        return "crossing"
    return "lane_change"


def intersect_one_to_many(p0: np.ndarray, p1: np.ndarray, Q0: np.ndarray, Q1: np.ndarray):
    """Check where segment p0->p1 crosses each segment Q0[i]->Q1[i].

    Solves p0 + s*r = Q0 + u*q with r = p1-p0, q = Q1-Q0 using 2D cross
    products:  s = (w x q) / (r x q),  u = (w x r) / (r x q),  w = Q0 - p0.

    s and u have to be in [0, 1) (0 included, 1 not), so a crossing right at the
    point where two segments of one path meet only counts once. Parallel
    segments (r x q close to 0) don't count as crossing: two vehicles on the same
    line are following each other, not crossing.

    Returns (hit_mask, s, u).
    """
    r = p1 - p0
    q = Q1 - Q0
    w = Q0 - p0
    denom = r[0] * q[:, 1] - r[1] * q[:, 0]
    ok = np.abs(denom) > _EPS
    safe = np.where(ok, denom, 1.0)
    s = (w[:, 0] * q[:, 1] - w[:, 1] * q[:, 0]) / safe
    u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / safe
    hit = ok & (s >= 0.0) & (s < 1.0) & (u >= 0.0) & (u < 1.0)
    return hit, s, u


def angle_between(d1: np.ndarray, d2: np.ndarray) -> float:
    n = np.linalg.norm(d1) * np.linalg.norm(d2)
    if n < _EPS:
        return 0.0
    c = np.clip(np.dot(d1, d2) / n, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


class PETDetector:
    """PET detector that runs frame by frame. Call update() once per frame with the smoothed tracks."""

    def __init__(self, history_s: float = 5.0, min_speed: float = 0.0,
                 keep_types: tuple[str, ...] = ("crossing", "lane_change"),
                 stale_after: float = 1.0):
        self.history_s = history_s
        self.min_speed = min_speed
        self.keep_types = set(keep_types)
        self.stale_after = stale_after
        # Stored segments for each track: (t0, t1, x0, y0, x1, y1, vx, vy)
        self._segs: dict[int, deque] = {}
        self._last: dict[int, tuple[float, float, float]] = {}   # tid -> (t, x, y)
        self._pair_event: dict[tuple[int, int], PETEvent] = {}
        self.events: list[PETEvent] = []

    def update(self, t: float, track_ids, xs, ys, vxs, vys, valid=None) -> list[PETEvent]:
        """Add this frame's smoothed positions and velocities.

        `valid` (optional, one bool per track) says which tracks have a full
        smoothing window. Newer tracks have noisy velocities so they get skipped.
        Returns the events found this frame.
        """
        if valid is None:
            valid = np.ones(len(track_ids), dtype=bool)
        new_segs = []  # (tid, t0, t1, x0, y0, x1, y1, vx, vy)
        for tid, x, y, vx, vy, ok in zip(track_ids, xs, ys, vxs, vys, valid):
            tid = int(tid)
            prev = self._last.get(tid)
            self._last[tid] = (t, float(x), float(y))
            # Stopped vehicles jitter in place, and their tiny segments would
            # "cross" everything around them
            if prev is None or not ok or np.hypot(vx, vy) < self.min_speed:
                continue
            new_segs.append((tid, prev[0], t, prev[1], prev[2], float(x), float(y), float(vx), float(vy)))

        stored = self._stored_array()
        new_arr = np.array(new_segs, dtype=np.float64).reshape(-1, 9)
        new_events = []
        for k, seg in enumerate(new_segs):
            # Test against the stored history, and against the new segments
            # before this one, so every pair only gets tested once.
            # (Two calls instead of stacking them, since stacking would copy
            # the whole history for every new segment.)
            new_events.extend(self._test(seg, stored))
            new_events.extend(self._test(seg, new_arr[:k]))

        for seg in new_segs:
            self._segs.setdefault(seg[0], deque()).append(seg[1:])
        self._prune(t)
        return new_events

    # ---------- internal stuff ----------

    def _stored_array(self) -> np.ndarray:
        rows = [(tid, *s) for tid, dq in self._segs.items() for s in dq]
        return np.array(rows, dtype=np.float64) if rows else np.empty((0, 9))

    def _test(self, seg, cand: np.ndarray) -> list[PETEvent]:
        if len(cand) == 0:
            return []
        tid, t0, t1, x0, y0, x1, y1, vx, vy = seg
        p0, p1 = np.array([x0, y0]), np.array([x1, y1])
        Q0, Q1 = cand[:, 3:5], cand[:, 5:7]
        hit, s, u = intersect_one_to_many(p0, p1, Q0, Q1)
        hit &= cand[:, 0] != tid   # a track can't conflict with itself
        events = []
        for i in np.flatnonzero(hit):
            other = int(cand[i, 0])
            t_self = t0 + s[i] * (t1 - t0)
            t_other = cand[i, 1] + u[i] * (cand[i, 2] - cand[i, 1])
            px, py = p0 + s[i] * (p1 - p0)
            ang = angle_between(np.array([vx, vy]), cand[i, 7:9])
            ctype = classify_angle(ang)
            if ctype not in self.keep_types:
                continue
            first, second = (tid, other) if t_self <= t_other else (other, tid)
            ev = PETEvent(a=first, b=second, pet=abs(t_self - t_other),
                          t_a=min(t_self, t_other), t_b=max(t_self, t_other),
                          x=float(px), y=float(py), angle_deg=ang, conflict_type=ctype,
                          t_detected=max(t_self, t_other))
            if self._record(ev):
                events.append(ev)
        return events

    def _record(self, ev: PETEvent) -> bool:
        """Keep one event per pair, conflict type and encounter. Returns True if ev is new.

        The type is part of the key so that, if rear-end events are being kept, a
        pair's rear-end event doesn't hide a crossing between them later on.
        """
        key = (min(ev.a, ev.b), max(ev.a, ev.b), ev.conflict_type)
        old = self._pair_event.get(key)
        if old is not None and ev.t_detected - old.t_detected <= self.history_s:
            if ev.pet < old.pet:   # same encounter, keep the closest call
                idx = self.events.index(old)
                self.events[idx] = ev
                self._pair_event[key] = ev
            return False
        self._pair_event[key] = ev
        self.events.append(ev)
        return True

    def _prune(self, t: float) -> None:
        horizon = t - self.history_s
        for tid in list(self._segs):
            dq = self._segs[tid]
            while dq and dq[0][1] < horizon:   # dq[0][1] is the segment's t1
                dq.popleft()
            if not dq:
                del self._segs[tid]
        for tid in [k for k, v in self._last.items() if t - v[0] > self.stale_after]:
            del self._last[tid]


def footprint_correction(pet_center: float, len_a: float, speed_a: float,
                         len_b: float, speed_b: float) -> float:
    """Convert center-to-center PET to the textbook version (first one leaves -> second one arrives)."""
    return max(0.0, pet_center - 0.5 * len_a / max(speed_a, _EPS) - 0.5 * len_b / max(speed_b, _EPS))
