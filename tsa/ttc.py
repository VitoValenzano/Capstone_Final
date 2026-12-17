"""Rear-end time to collision (TTC), using the car-following definition.

PET covers paths that cross. Vehicles in the same lane never cross paths, one
just follows the other along the same line, so PET can't see dangerous
tailgating. TTC covers that: if both keep their current speeds, how long until
the follower's front bumper reaches the leader's back bumper?

How it's worked out for a follower F and a leader L, using the smoothed
kinematics and each vehicle's box (length = long side, width = short side,
axis = direction of the long side):
    h        = F's heading (unit vector along F's velocity)
    p        = L's position - F's position
    lon      = p . h                     how far ahead of F the leader is
    lat_F    = |p x h|                   how far L is to the side of F's line
    lat_L    = |p x u_L|                 how far F is to the side of L's line (u_L = L's box axis)
    contact  = (len_F + len_L) / 2       center distance where they'd touch
    gap      = lon - contact             bumper to bumper gap
    c        = (v_F - v_L) . h           how fast F is closing in
    TTC      = gap / c

A pair only counts if all of these are true:
  * both are road vehicles (not pedestrians) with valid kinematics, and
    neither one's acceleration is over a_max (8 m/s^2, more than any car can
    brake). A bigger number means the track jumped (ID switch, box jitter),
    not that the car really did that;
  * F is moving (speed >= min_speed). A stopped car isn't about to hit
    anything, and jitter on stopped cars would make fake closing speeds;
  * L is in front (lon > 0) and the boxes don't already overlap (gap >= 0).
    Overlapping boxes in one lane are one vehicle detected twice (like a truck
    and its trailer), not two vehicles;
  * SAME LANE, checked from both sides: lat_F and lat_L <= (width_F + width_L) / 2,
    so their widths overlap. Cars in the next lane over (3.5 m away) never
    count. Checking from L's side matters for stopped leaders: a car going
    around a curve briefly points at a car parked at the curb, but the parked
    car's direction shows the follower isn't in its lane;
  * F is closing in (c > 0) and TTC <= ttc_max;
  * it actually looks like a rear-end situation: L is going almost the same
    way (angle between velocities under max_angle, the same 30 deg used for
    PET), or L is stopped (coming up on a queue, which is the most common case).

Events: one per (follower, leader, encounter). An encounter keeps going as long
as the pair keeps qualifying within `encounter_gap` seconds, and its event keeps
the smallest TTC (the closest call). Each pair gets checked both ways, so either
vehicle can be the follower.

This is the reference version: it checks every pair every frame with NumPy.
The C++ and CUDA versions do the math in the same order as pair_ttc.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PEDESTRIAN_CLASS = 0   # model_new.pt: 0 '5 Pedestrian'


@dataclass
class TTCEvent:
    follower: int
    leader: int
    ttc: float       # smallest TTC of the encounter (s)
    t: float         # when that smallest TTC happened
    x: float         # where the follower was then
    y: float
    gap: float       # bumper gap then (m)
    closing: float   # closing speed then (m/s)
    t_start: float   # first and last frame of the encounter
    t_end: float


@dataclass
class TTCParams:
    ttc_max: float = 3.0
    max_angle: float = 30.0
    min_speed: float = 2.0
    a_max: float = 8.0
    encounter_gap: float = 1.0
    pedestrian_class: int = PEDESTRIAN_CLASS


def box_geometry(w, h, angle):
    """Rotated box -> (length, width, ux, uy): long side, short side, unit vector along the long side.

    YOLO's rotated boxes measure w along `angle`.
    """
    w, h, angle = (np.asarray(a, dtype=np.float64) for a in (w, h, angle))
    along_w = w >= h
    a = np.where(along_w, angle, angle + np.pi / 2)
    return np.maximum(w, h), np.minimum(w, h), np.cos(a), np.sin(a)


def pair_ttc(F, L, p: TTCParams):
    """TTC of followers F against leaders L. F and L are dicts of arrays that NumPy
    can broadcast together: x y vx vy ax ay len wid ux uy ok (ok = usable vehicle).
    Returns (ttc, gap, closing), with ttc = inf where the pair doesn't count.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        sf = np.hypot(F["vx"], F["vy"])
        sl = np.hypot(L["vx"], L["vy"])
        hx, hy = F["vx"] / sf, F["vy"] / sf
        px, py = L["x"] - F["x"], L["y"] - F["y"]
        lon = px * hx + py * hy
        lat_f = np.abs(px * hy - py * hx)
        lat_l = np.abs(px * L["uy"] - py * L["ux"])
        half_w = 0.5 * (F["wid"] + L["wid"])
        gap = lon - 0.5 * (F["len"] + L["len"])
        c = (F["vx"] - L["vx"]) * hx + (F["vy"] - L["vy"]) * hy
        ttc = gap / c
        cos_ang = (F["vx"] * L["vx"] + F["vy"] * L["vy"]) / (sf * sl)
        ok = (F["ok"] & L["ok"] & (sf >= p.min_speed) & (lon > 0) & (gap >= 0)
              & (lat_f <= half_w) & (lat_l <= half_w) & (c > 0) & (ttc <= p.ttc_max)
              & ((sl < p.min_speed) | (cos_ang > np.cos(np.radians(p.max_angle)))))
    return np.where(ok, ttc, np.inf), gap, c


class TTCDetector:
    def __init__(self, params: TTCParams | None = None, **kw):
        self.p = params or TTCParams(**kw)
        self.events: list[TTCEvent] = []
        self._open: dict[tuple[int, int], int] = {}   # (follower, leader) -> index of its newest event

    def update(self, t, ids, x, y, vx, vy, ax, ay, valid, cls, w, h, angle) -> int:
        """Add one frame: the smoothed state (x .. valid) and the raw boxes (cls, w, h, angle)
        of the same vehicles, in the same order. Returns how many new events there were.
        """
        length, width, ux, uy = box_geometry(w, h, angle)
        ok = (np.asarray(valid, bool) & (np.asarray(cls) != self.p.pedestrian_class)
              & (np.hypot(ax, ay) <= self.p.a_max))
        V = dict(x=np.asarray(x, float), y=np.asarray(y, float), vx=np.asarray(vx, float),
                 vy=np.asarray(vy, float), len=length, wid=width, ux=ux, uy=uy, ok=ok)
        if len(ok) < 2:
            return 0
        F = {k: v[:, None] for k, v in V.items()}   # rows are follower i
        L = {k: v[None, :] for k, v in V.items()}   # columns are leader j
        ttc, gap, c = pair_ttc(F, L, self.p)
        np.fill_diagonal(ttc, np.inf)
        fi, li = np.nonzero(np.isfinite(ttc))
        before = len(self.events)
        for i, j in zip(fi, li):
            self._record(t, int(ids[i]), int(ids[j]), float(ttc[i, j]), float(V["x"][i]), float(V["y"][i]),
                         float(gap[i, j]), float(c[i, j]))
        return len(self.events) - before

    def _record(self, t, f, l, ttc, x, y, gap, c):
        k = self._open.get((f, l))
        if k is not None:
            ev = self.events[k]
            if t - ev.t_end <= self.p.encounter_gap:
                ev.t_end = t
                if ttc < ev.ttc:
                    ev.ttc, ev.t, ev.x, ev.y, ev.gap, ev.closing = ttc, t, x, y, gap, c
                return
        self.events.append(TTCEvent(f, l, ttc, t, x, y, gap, c, t, t))
        self._open[(f, l)] = len(self.events) - 1


def run_ttc(tracks, window: int = 15, params: TTCParams | None = None):
    """Run every frame through kinematics + TTC. Returns the events."""
    from .kinematics import KinematicsEstimator
    kin = KinematicsEstimator(window=window)
    det = TTCDetector(params)
    for _, t, sl in tracks.frames():
        st = kin.update(t, tracks.track_id[sl], tracks.x[sl], tracks.y[sl])
        det.update(t, st.track_id, st.x, st.y, st.vx, st.vy, st.ax, st.ay, st.valid,
                   tracks.cls[sl], tracks.w[sl], tracks.h[sl], tracks.angle[sl])
    return det.events
