"""Live traffic safety dashboard. Shows the analytics on top of the drone video,
or on a top-down fake city grid so you can watch the GPU pull ahead.

Replay (uses tracks saved earlier, same every run, no YOLO needed):
    python scripts/dashboard.py --tracks data/4_min_tracks.npz --backends gpu,cpu,python

Live (runs YOLO + the tracker frame by frame, then the analytics):
    python scripts/dashboard.py --live --video data/4_min.mp4 --model models/model_new.pt --mpp 0.0959

Synthetic (endless city grid, same density as the benchmarks):
    python scripts/dashboard.py --synthetic 10000 --backends gpu,cpu

Every frame goes through one or more analytics engines (tsa/engine.py):
Python, C++ (OpenMP), CUDA float, CUDA double. The first one in --backends is
the one drawn on screen; the others run on the same frames so the panel can
compare their times live (log scale graph with the 33 ms limit for 30 fps
marked). They all find the same events (the tests check this).

On screen: vehicle boxes colored by smoothed speed (gray until the speed is
known, dots when zoomed out), short trails, PET conflict points, rear-end TTC
pairs, and a heatmap (occupancy or average speed) that gets downloaded from
the engine every few frames.

Keys: space pause, h heatmap off/occupancy/speed, t trails, l labels,
      b switch the overlay to the next backend, s save a screenshot, q/Esc quit.
Synthetic only: [ / ] halve / double the number of vehicles (restarts the
      engines), left click zooms in 2x there, right click zooms out, f fits the grid.
No window: --headless --out dashboard.mp4 [--max-frames N] [--snapshots f1,f2 --snap-dir dir]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa.calibration import estimate_mpp, scale_homography  # noqa: E402
from tsa.engine import BACKENDS, make_engine  # noqa: E402
from tsa.overlay import _TURBO, frame_tracks, heat_images, raster_for_frame, text, to_px, warp_to_video  # noqa: E402
from tsa.synth import GridStream  # noqa: E402
from tsa.tracks import Tracks  # noqa: E402

PANEL_W = 420
SEVERE = 1.5          # PET / TTC under this (s) gets drawn red
BUDGET_MS = 1000 / 30  # time we have per frame at 30 fps
PET_COLS = ("a", "b", "pet", "x", "y", "t_detected", "conflict_type")
GAP_FINAL = 1.05       # s, a TTC encounter is done after encounter_gap (1 s) with no hit
TTC_COLS = ("follower", "leader", "ttc", "x", "y", "t", "t_start", "t_end")
TYPE_SHORT = {"crossing": "cross", "lane_change": "lane", "rear_end": "rear"}
BACKEND_COLOR = {"python": (80, 200, 255), "cpu": (120, 220, 120), "gpu": (255, 160, 60),
                  "gpu_double": (255, 110, 200)}
GRAY = (160, 160, 160)
# 32 speed colors (0 .. 15 m/s) + gray for "speed not known yet", index = bin + 1
SPEED_LUT = np.array([GRAY] + [_TURBO[int(b / 31 * 255)] for b in range(32)], np.uint8)


def ptext(img, s, org, scale=0.5, color=(255, 255, 255), thickness=1):
    text(img, s, org, scale, color, thickness, outline=False)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_argument_group("source")
    src.add_argument("--tracks", help="replay a tracks .npz from extract_tracks.py (finds the video from its info)")
    src.add_argument("--live", action="store_true", help="run YOLO + tracker on --video")
    src.add_argument("--synthetic", type=int, metavar="N", help="top-down fake city grid with N vehicles")
    src.add_argument("--seed", type=int, default=0, help="synthetic: random seed")
    src.add_argument("--video", help="video file (default: the tracks file's source)")
    src.add_argument("--model", help="YOLO weights for --live (default: the tracks file's model)")
    src.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), default=None,
                     help="frame size to work at (default: the tracks' size, or 1280 720)")
    src.add_argument("--imgsz", type=int, default=1280)
    src.add_argument("--conf", type=float, default=0.35)
    src.add_argument("--tracker", default="bytetrack.yaml")
    src.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    src.add_argument("--max-frames", type=int, default=0)
    cal = ap.add_argument_group("calibration")
    cal.add_argument("--mpp", type=float, help="meters per pixel (default with --tracks: estimated from car lengths)")
    cal.add_argument("--border", type=float, default=10.0, help="drop boxes within this many px of the edge")
    an = ap.add_argument_group("analytics (defaults depend on the source: video / synthetic)")
    an.add_argument("--backends", default="gpu,cpu", help=f"comma list from {', '.join(BACKENDS)}")
    an.add_argument("--cpu-threads", type=int, default=None,
                    help="CPU threads for the cpu backend (4 / all). A few vehicles per frame don't need more, and idle OpenMP threads keep spinning and slow the other backends down")
    an.add_argument("--history", type=float, default=None, help="PET history, s (10 / 5)")
    an.add_argument("--min-speed", type=float, default=2.0)
    an.add_argument("--heat-cell", type=float, default=None, help="heatmap cell, m (0.25 / grid size / 1000)")
    an.add_argument("--heat-tau", type=float, default=0.0, help="how fast the heatmap fades (s); 0 = never fades")
    an.add_argument("--heat-every", type=int, default=None, help="download the heatmap every N frames (15 / 30)")
    ui = ap.add_argument_group("display")
    ui.add_argument("--heat", choices=("off", "occupancy", "speed"), default="occupancy")
    ui.add_argument("--keep", type=float, default=6.0, help="seconds a conflict stays on screen")
    ui.add_argument("--trail", type=float, default=2.0, help="trail length (s)")
    ui.add_argument("--zoom", type=float, default=1.0, help="synthetic: initial zoom (1 = whole grid)")
    ui.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"), help="synthetic: view center, m")
    ui.add_argument("--headless", action="store_true")
    ui.add_argument("--out", help="also write the dashboard to this .mp4")
    ui.add_argument("--snapshots", default="", help="comma list of frame numbers to save as PNG")
    ui.add_argument("--snap-dir", default="data/dashboard_snaps")
    ui.add_argument("--timings-out", help="save the time each frame took per stage (ms) to this CSV")
    a = ap.parse_args(argv)
    synthetic = a.synthetic is not None
    for k, video, synth in (("cpu_threads", 4, 0), ("history", 10.0, 5.0), ("heat_every", 15, 30)):
        if getattr(a, k) is None:
            setattr(a, k, synth if synthetic else video)
    return a


# ---------------------------------------------------------------- sources ----

class Obs:
    """One frame of vehicles in meters (has the same columns as Tracks that the dashboard uses)."""

    def __init__(self, track_id, x, y, w, h, angle, cls):
        self.track_id, self.x, self.y, self.w, self.h, self.angle, self.cls = track_id, x, y, w, h, angle, cls

    def __len__(self):
        return len(self.track_id)


class ReplaySource:
    """Frames from the video, detections from a tracks file (already border filtered)."""
    kind, gen_label = "replay", "decode"

    def __init__(self, a):
        tr = Tracks.load(a.tracks)
        self.size = tuple(a.size or (tr.meta["width"], tr.meta["height"]))
        self.fps = float(tr.meta["fps"])
        px = tr.drop_border(a.border) if a.border >= 0 else tr
        self.mpp = a.mpp or estimate_mpp(px)
        self.H = scale_homography(self.mpp)
        self.world = px.to_world(self.H)
        self.rows = {f: sl for f, _, sl in px.frames()}
        self.cap = cv2.VideoCapture(a.video or tr.meta["source"])
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {a.video or tr.meta['source']}")
        self.frame = int(round(a.start * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame)
        self.detect_ms = 0.0
        self.heat_cell = a.heat_cell or 0.25
        self.raster = raster_for_frame(self.H, self.size, self.heat_cell)
        self.engine_kw = {}

    def describe(self):
        return f"replay {self.size[0]}x{self.size[1]} @ {self.fps:.2f} fps, {self.mpp:.4f} m/px"

    def next(self):
        ok, img = self.cap.read()
        if not ok:
            return None
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        f = self.frame
        self.frame += 1
        sl = self.rows.get(f)
        if sl is None:
            return img, f, f / self.fps, None
        w = self.world
        return img, f, f / self.fps, Obs(w.track_id[sl], w.x[sl], w.y[sl], w.w[sl], w.h[sl], w.angle[sl], w.cls[sl])


class LiveSource:
    """Frames from the video, detections from YOLO + the tracker, one frame at a time."""
    kind, gen_label = "live", "decode"

    def __init__(self, a):
        from ultralytics import YOLO  # noqa: PLC0415 (big import, only load it when needed)
        if not a.video or not a.model:
            raise SystemExit("--live needs --video and --model")
        if not a.mpp:
            raise SystemExit("--live needs --mpp (meters per pixel at the processing size)")
        self.model = YOLO(a.model)
        self.a = a
        self.cap = cv2.VideoCapture(a.video)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {a.video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.size = tuple(a.size or (1280, 720))
        self.mpp = a.mpp
        self.H = scale_homography(a.mpp)
        self.frame = int(round(a.start * self.fps))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame)
        self.detect_ms = 0.0
        self.heat_cell = a.heat_cell or 0.25
        self.raster = raster_for_frame(self.H, self.size, self.heat_cell)
        self.engine_kw = {}

    def describe(self):
        return f"live {self.size[0]}x{self.size[1]} @ {self.fps:.2f} fps, {self.mpp:.4f} m/px"

    def next(self):
        ok, img = self.cap.read()
        if not ok:
            return None
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        f = self.frame
        self.frame += 1
        t = f / self.fps
        t0 = time.perf_counter()
        r = self.model.track(img, persist=True, conf=self.a.conf, tracker=self.a.tracker, imgsz=self.a.imgsz,
                             agnostic_nms=True, verbose=False)[0]
        det = r.obb if r.obb is not None else r.boxes
        self.detect_ms = (time.perf_counter() - t0) * 1e3
        if det is None or det.id is None or len(det.id) == 0:
            return img, f, t, None
        if r.obb is not None:
            x, y, w, h, ang = det.xywhr.cpu().numpy().T
        else:
            x, y, w, h = det.xywh.cpu().numpy().T
            ang = np.zeros_like(x)
        px = frame_tracks(det.id.cpu().numpy().astype(np.int32), x, y, w, h, ang,
                          det.cls.cpu().numpy().astype(np.int16), t, f, self.size)
        if self.a.border >= 0:
            px = px.drop_border(self.a.border)
        if len(px) == 0:
            return img, f, t, None
        w = px.to_world(self.H)
        return img, f, t, Obs(w.track_id, w.x, w.y, w.w, w.h, w.angle, w.cls)


class SyntheticSource:
    """Endless top-down city grid (tsa.synth.GridStream). There's no video, the view gets drawn."""
    kind, gen_label = "synthetic", "generate"

    def __init__(self, a, n):
        self.n = n
        self.fps = 30.0
        self.stream = GridStream(n, fps=self.fps, seed=a.seed)
        self.size = tuple(a.size or (1280, 720))
        self.detect_ms = 0.0
        self.grid = self.stream.size
        # The heatmap covers the whole grid. About 1000 x 1000 cells keeps the
        # download (every --heat-every frames) at a few ms no matter what N is
        self.heat_cell = a.heat_cell or max(1.0, self.grid / 1000.0)
        W = int(np.ceil((self.grid + 10) / self.heat_cell))
        self.raster = (-5.0, -5.0, self.heat_cell, W, W)
        # room for every vehicle in one frame, plus ones coming back in (new ids) while the old ids time out
        self.engine_kw = dict(max_obs=n + 64, slot_capacity=2 * n + 4096)

    def describe(self):
        return f"synthetic grid {self.grid / 1000:.1f} km, {self.n} vehicles @ {self.fps:.0f} fps"

    def next(self):
        f, t, ids, x, y, w, h, ang, cls = self.stream.step()
        return None, f, t, Obs(ids, x, y, w, h, ang, cls)


# -------------------------------------------------------------- dashboard ----

class Dashboard:
    def __init__(self, a, src):
        self.a, self.src = a, src
        self.size = src.size
        self.synthetic = src.kind == "synthetic"
        self.raster = src.raster
        if self.synthetic:
            c = a.center or (src.grid / 2, src.grid / 2)
            self.view = [float(c[0]), float(c[1]), self.fit_scale() * a.zoom]
        self.update_view()
        names = [b.strip() for b in a.backends.split(",") if b.strip()]
        for b in names:
            if b not in BACKENDS:
                raise SystemExit(f"unknown backend {b}; choose from {BACKENDS}")
        if "python" in names and self.synthetic and src.n > 2000:
            print(f"warning: the python backend tests every pair of segments; at {src.n} vehicles "
                  f"a frame takes seconds")
        kw = dict(fps=src.fps, heat_tau=a.heat_tau, history=a.history, min_speed=a.min_speed,
                  threads=a.cpu_threads, **src.engine_kw)
        self.engines = {b: make_engine(b, self.raster, **kw) for b in names}
        self.shown = names[0]
        self.ms = {b: deque(maxlen=300) for b in names}
        self.stage = {b: {} for b in names}
        self.heat_mode = a.heat
        self.heat_layers = None
        self.heat_img = None
        self.heat_ms = 0.0
        self.trails: dict[int, deque] = {}
        self.show_trails, self.show_labels = True, True
        self.reset_events()
        self.pipe = deque(maxlen=60)
        self.frames_done = 0
        self.t = 0.0
        self.obs = None

    # -- view (world -> screen) -------------------------------------------------
    def fit_scale(self):
        return 0.98 * min(self.size) / self.src.grid

    def update_view(self):
        """S maps meters to screen pixels. For video it's the inverse of the
        pixel -> meters calibration. For synthetic it's a pan/zoom view.
        """
        if self.synthetic:
            cx, cy, s = self.view
            W, H = self.size
            self.S = np.array([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy], [0, 0, 1.0]])
            self.background = self.draw_grid()
        else:
            self.S = np.linalg.inv(self.src.H)
            self.background = None
        self.s_scale = float(np.sqrt(abs(np.linalg.det(self.S[:2, :2]))))   # pixels per meter
        if getattr(self, "heat_layers", None) is not None:
            self.warp_heat()

    def zoom_at(self, sx, sy, factor):
        if not self.synthetic:
            return
        wx, wy = to_px(np.linalg.inv(self.S), sx, sy)
        cx, cy, s = self.view
        s = float(np.clip(s * factor, self.fit_scale() * 0.5, 40.0))
        # center the view where you clicked
        self.view = [float(wx), float(wy), s]
        self.update_view()

    def fit(self):
        if self.synthetic:
            self.view = [self.src.grid / 2, self.src.grid / 2, self.fit_scale()]
            self.update_view()

    def draw_grid(self):
        W, H = self.size
        img = np.full((H, W, 3), 32, np.uint8)
        g, s = self.src.grid, self.view[2]
        th = max(1, int(round(7.0 * s)))           # roads ~7 m wide
        for r in np.arange(0, g + 1, 100.0):
            (x0, y0), (x1, y1) = [tuple(int(v) for v in to_px(self.S, *p)) for p in ((r, 0), (r, g))]
            cv2.line(img, (x0, y0), (x1, y1), (58, 58, 58), th)
            (x0, y0), (x1, y1) = [tuple(int(v) for v in to_px(self.S, *p)) for p in ((0, r), (g, r))]
            cv2.line(img, (x0, y0), (x1, y1), (58, 58, 58), th)
        return img

    # -- analytics ------------------------------------------------------------
    def step(self, t, obs):
        self.t = t
        self.obs = obs
        if obs is None or len(obs) == 0:
            return
        args = (t, obs.track_id, obs.x, obs.y, obs.w, obs.h, obs.angle, obs.cls)
        for b, eng in self.engines.items():
            eng.update(*args)
            fr = eng.frame()
            self.ms[b].append(fr["total_ms"])
            self.stage[b] = fr
        self.collect_events()
        if self.heat_mode != "off" and (self.frames_done % self.a.heat_every == 0 or self.heat_layers is None):
            self.refresh_heat()

    def reset_events(self):
        """Events are kept as NumPy columns instead of one dict per event. At city
        size thousands get found every second, and making a Python object for
        each one takes longer than the GPU takes to find them.
        """
        self.pet = {k: np.zeros(0) for k in PET_COLS}
        self.pet["conflict_type"] = np.zeros(0, object)
        self.ttc = {k: np.zeros(0) for k in TTC_COLS}
        self.ttc["index"] = np.zeros(0, np.int64)
        self.ttc_open = np.zeros(0, np.int64)            # indexes of encounters that can still change
        self.ttc_final_seen = np.zeros(0, np.int64)      # finished events still on screen (already counted)
        self.pet_cursor = self.ttc_cursor = 0
        self.n_pet = self.n_pet_severe = self.n_ttc = self.n_ttc_severe = 0
        self.ttc_final_n = self.ttc_final_severe = 0

    def collect_events(self):
        eng = self.engines[self.shown]
        # PET events never change once found, so just add the new ones
        d = eng.pet_events(self.pet_cursor)
        self.pet_cursor = d["total"]
        d["conflict_type"] = np.array(d["conflict_type"], object)
        self.pet = {k: np.concatenate([v, d[k]]) for k, v in self.pet.items()}
        self.n_pet += len(d["pet"])
        self.n_pet_severe += int((d["pet"] < SEVERE).sum())
        keep = self.pet["t_detected"] >= self.t - self.a.keep
        self.pet = {k: v[keep] for k, v in self.pet.items()}
        # A TTC event stays open (its smallest TTC and end time keep changing)
        # until its pair goes encounter_gap (1 s) without a hit. So read the
        # new events (index >= cursor) plus the ones still open, by index.
        # Rereading everything from the oldest open event doesn't work: two
        # cars going the same speed bumper to bumper keep one encounter open
        # for minutes, and the list would just keep growing
        d = eng.ttc_events(self.ttc_cursor)
        new = {k: np.asarray(d[k]) for k in TTC_COLS}
        new["index"] = np.arange(self.ttc_cursor, int(d["total"]), dtype=np.int64)
        self.ttc_cursor = int(d["total"])
        old = self.ttc
        if len(self.ttc_open):
            o = eng.ttc_events(index=self.ttc_open)
            o = {k: np.asarray(o[k]) for k in TTC_COLS} | {"index": self.ttc_open}
            pos = np.searchsorted(old["index"], self.ttc_open)      # all open events are in old
            for k in o:
                old[k][pos] = o[k]
        T = {k: np.concatenate([old[k], new[k]]) for k in old}
        final = T["t_end"] < self.t - GAP_FINAL
        open_ = ~final
        self.ttc_open = T["index"][open_]
        # count each event once, when it's done (its TTC can't change anymore)
        newly_final = final & np.isin(T["index"], self.ttc_final_seen, invert=True) if len(T["index"]) else final
        self.ttc_final_n += int(newly_final.sum())
        self.ttc_final_severe += int((T["ttc"][newly_final] < SEVERE).sum())
        self.ttc_final_seen = T["index"][final]
        self.n_ttc = int(d["total"])
        self.n_ttc_severe = self.ttc_final_severe + int((T["ttc"][open_] < SEVERE).sum())
        keep = open_ | (T["t_end"] >= self.t - self.a.keep)
        self.ttc = {k: v[keep] for k, v in T.items()}
        self.ttc_final_seen = self.ttc["index"][final[keep]]

    def refresh_heat(self):
        t0 = time.perf_counter()
        self.heat_layers = self.engines[self.shown].heatmap(self.t)
        self.heat_ms = (time.perf_counter() - t0) * 1e3
        self.warp_heat()

    def warp_heat(self):
        if self.heat_mode == "off" or self.heat_layers is None:
            self.heat_img = None
            return
        min_time = (1.0 if self.a.heat_tau == 0 else 0.2) if not self.synthetic else 0.05
        img, mask = heat_images(self.heat_layers, min_time=min_time)[self.heat_mode]
        self.heat_img = warp_to_video(img, mask, self.raster, np.linalg.inv(self.S), self.size)

    def switch_backend(self):
        names = list(self.engines)
        self.shown = names[(names.index(self.shown) + 1) % len(names)]
        # events/heatmap come from a different engine now, so reread its lists from the start
        self.reset_events()
        self.collect_events()
        self.heat_layers = None
        if self.heat_mode != "off":
            self.refresh_heat()

    # -- drawing --------------------------------------------------------------
    def screen(self, x, y):
        return to_px(self.S, x, y)

    def draw_video(self, img):
        out = (img if img is not None else self.background).copy()
        if self.heat_mode != "off" and self.heat_img is not None:
            warped, m = self.heat_img
            blend = cv2.addWeighted(out, 0.45, warped, 0.55, 0)
            cv2.copyTo(blend, m, out)
        fr = self.stage[self.shown]
        obs = self.obs
        W, H = self.size
        n_vis = 0
        if obs is not None and len(obs) and "vx" in fr and len(fr["vx"]) == len(obs):
            sx, sy = self.screen(obs.x, obs.y)
            vis = np.nonzero((sx > -30) & (sx < W + 30) & (sy > -30) & (sy < H + 30))[0]
            n_vis = len(vis)
            speed = np.hypot(fr["vx"], fr["vy"])
            valid = np.asarray(fr["valid"], bool)
            self.draw_vehicles(out, vis, sx, sy, obs, speed, valid)
            self.update_trails(obs, vis)
            if self.show_labels and n_vis <= 150:
                for i in vis:
                    if valid[i]:
                        col = tuple(int(c) for c in SPEED_LUT[self.speed_bin(speed[i]) + 1])
                        text(out, f"{speed[i] * 3.6:.0f}", (int(sx[i]) + 8, int(sy[i]) - 8), 0.4, col)
        if self.show_trails and n_vis <= 500:
            for tr in self.trails.values():
                if len(tr) > 1:
                    pts = np.array([(x, y) for _, x, y in tr])
                    px, py = self.screen(pts[:, 0], pts[:, 1])
                    cv2.polylines(out, [np.stack([px, py], 1).astype(np.int32)], False, (230, 230, 230), 1,
                                  cv2.LINE_AA)
        self.draw_events(out)
        return out

    @staticmethod
    def speed_bin(v):
        return int(np.clip(v / 15.0, 0, 1) * 31 + 0.5)

    def draw_vehicles(self, out, vis, sx, sy, obs, speed, valid):
        if len(vis) == 0:
            return
        bins = np.where(valid[vis], (np.clip(speed[vis] / 15.0, 0, 1) * 31 + 0.5).astype(int), -1)
        length = np.maximum(obs.w[vis], obs.h[vis]) * self.s_scale
        H, W = out.shape[:2]
        if np.median(length) >= 4:     # big enough to see the box
            c, s = np.cos(obs.angle[vis]), np.sin(obs.angle[vis])
            hw = obs.w[vis] * self.s_scale / 2
            hh = obs.h[vis] * self.s_scale / 2
            dx = np.stack([hw, -hw, -hw, hw], 1)
            dy = np.stack([hh, hh, -hh, -hh], 1)
            X = sx[vis, None] + dx * c[:, None] - dy * s[:, None]
            Y = sy[vis, None] + dx * s[:, None] + dy * c[:, None]
            pts = np.stack([X, Y], 2).round().astype(np.int32)
            few = len(vis) < 400
            for b in np.unique(bins):      # one call per color instead of one per vehicle
                col = tuple(int(v) for v in SPEED_LUT[b + 1])
                cv2.polylines(out, list(pts[bins == b]), True, col, 2 if few else 1,
                              cv2.LINE_AA if few else cv2.LINE_8)
        else:                          # zoomed out, so 2x2 px dots written straight into the image
            xi = np.clip(sx[vis].astype(int), 0, W - 2)
            yi = np.clip(sy[vis].astype(int), 0, H - 2)
            cols = SPEED_LUT[bins + 1]
            for ox in (0, 1):
                for oy in (0, 1):
                    out[yi + oy, xi + ox] = cols

    def update_trails(self, obs, vis):
        if len(obs) > 500:            # thousands of trails would take longer than everything else
            self.trails.clear()
            return
        for i in range(len(obs)):
            self.trails.setdefault(int(obs.track_id[i]), deque()).append((self.t, float(obs.x[i]), float(obs.y[i])))
        for tid in list(self.trails):
            tr = self.trails[tid]
            while tr and tr[0][0] < self.t - self.a.trail:
                tr.popleft()
            if not tr:
                del self.trails[tid]

    def draw_events(self, out):
        W, H = self.size
        P, T = self.pet, self.ttc
        px, py = self.screen(P["x"], P["y"])
        tx, ty = self.screen(T["x"], T["y"])
        inside = lambda x, y: np.nonzero((x > -20) & (x < W + 20) & (y > -20) & (y < H + 20))[0]  # noqa: E731
        p_on, t_on = inside(px, py), inside(tx, ty)
        if len(p_on) + len(t_on) > 150:
            # Lots of vehicles and zoomed out: circles, arrows and labels would
            # cover the whole map and take longer to draw than the analytics
            # take to run. So only show the bad conflicts from the last 2 s, as
            # 3x3 dots written straight into the image
            p_on = p_on[(P["pet"][p_on] < SEVERE) & (P["t_detected"][p_on] >= self.t - 2)]
            t_on = t_on[(T["ttc"][t_on] < SEVERE) & (T["t_end"][t_on] >= self.t - 2)]
            xi = np.clip(np.concatenate([px[p_on], tx[t_on]]).astype(int), 1, W - 2)
            yi = np.clip(np.concatenate([py[p_on], ty[t_on]]).astype(int), 1, H - 2)
            cols = np.array([(40, 40, 255)] * len(p_on) + [(255, 80, 255)] * len(t_on), np.uint8).reshape(-1, 3)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    out[yi + oy, xi + ox] = cols
            return
        labels = len(p_on) + len(t_on) <= 60
        for i in p_on:
            c = (int(px[i]), int(py[i]))
            col = (40, 40, 255) if P["pet"][i] < SEVERE else (0, 165, 255)
            r = int(6 + 10 * max(0.0, 1 - (self.t - P["t_detected"][i]) / self.a.keep))
            cv2.circle(out, c, r, col, 2, cv2.LINE_AA)
            cv2.drawMarker(out, c, col, cv2.MARKER_CROSS, 8, 2)
            if labels:
                text(out, f"PET {P['pet'][i]:.1f}s", (c[0] + r + 3, c[1] + 4), 0.5, col)
        obs = self.obs
        if len(t_on) and obs is not None and len(obs):
            order = np.argsort(obs.track_id)
            ids_sorted = obs.track_id[order]
            sx, sy = self.screen(obs.x[order], obs.y[order])

            def pos(tid):
                k = np.searchsorted(ids_sorted, tid)
                return (int(sx[k]), int(sy[k])) if k < len(ids_sorted) and ids_sorted[k] == tid else None
        for i in t_on:
            col = (40, 40, 255) if T["ttc"][i] < SEVERE else (0, 200, 255)
            if T["t_end"][i] >= self.t - 1e-6 and obs is not None and len(obs):      # encounter is live
                a, b = pos(int(T["follower"][i])), pos(int(T["leader"][i]))
                if a is not None and b is not None:
                    if abs(a[0] - b[0]) + abs(a[1] - b[1]) >= 6:
                        cv2.arrowedLine(out, a, b, col, 2, cv2.LINE_AA, tipLength=0.15)
                    else:
                        cv2.circle(out, a, 4, col, 2, cv2.LINE_AA)
                    if labels:
                        text(out, f"TTC {T['ttc'][i]:.1f}s", (a[0] + 8, a[1] + 16), 0.5, col)
                    continue
            cv2.drawMarker(out, (int(tx[i]), int(ty[i])), col, cv2.MARKER_TRIANGLE_UP, 10, 2)

    def draw_panel(self, h):
        p = np.full((h, PANEL_W, 3), 28, np.uint8)
        y = 28
        ptext(p, "Traffic safety analytics", (14, y), 0.7, (255, 255, 255), 2)
        y += 26
        n_now = len(self.obs) if self.obs is not None else 0
        if self.synthetic:
            ptext(p, f"t {self.t:7.2f} s   {n_now} vehicles, {self.src.grid / 1000:.1f} km grid   "
                     f"overlay: {self.shown}", (14, y), 0.42, (200, 200, 200))
        else:
            ptext(p, f"t {self.t:7.2f} s   vehicles {n_now:3d}   overlay: {self.shown}", (14, y), 0.45,
                  (200, 200, 200))
        y += 30
        ptext(p, "analytics per frame (median of 300)", (14, y), 0.5, (255, 255, 255))
        y += 22
        med = {b: float(np.median(d)) if d else 0.0 for b, d in self.ms.items()}
        for b in self.ms:
            mark = ">" if b == self.shown else " "
            ptext(p, f"{mark} {b:10s} {med[b]:8.3f} ms", (14, y), 0.5, BACKEND_COLOR.get(b, (255, 255, 255)))
            y += 20
        gpus = [b for b in med if b.startswith("gpu") and med[b] > 0]
        if "cpu" in med and gpus and med["cpu"] > 0:
            g = min(gpus, key=lambda b: med[b])
            ratio = med["cpu"] / med[g]
            ptext(p, f"  C++ ({self.a.cpu_threads or 'all'} thr) / {g}: {ratio:.1f}x"
                     + ("   (GPU slower at this size)" if ratio < 1 else ""), (14, y), 0.45, (230, 230, 230))
            y += 18
        fr = self.stage[self.shown]
        if fr:
            unit = "last frame, kernel" if self.shown.startswith("gpu") else "last frame, stage"
            ptext(p, f"  {unit}: kin {fr['kin_ms']:.3f}  pet {fr['pet_ms']:.3f}  ttc {fr['ttc_ms']:.3f}  "
                     f"heat {fr['heat_ms']:.3f}", (14, y), 0.38, (180, 180, 180))
        y += 12
        y = self.draw_sparkline(p, y + 6, 90)
        y += 24
        if self.pipe:
            m = {k: float(np.median([r[k] for r in self.pipe])) for k in self.pipe[0]}
            ptext(p, "pipeline (ms/frame, median of 60)", (14, y), 0.5, (255, 255, 255))
            y += 20
            ptext(p, f"{self.src.gen_label} {m['decode']:.1f}  detect {m['detect']:.1f}  "
                     f"analytics {m['analytics']:.2f}  draw {m['draw']:.1f}", (14, y), 0.42, (200, 200, 200))
            y += 18
            fps = 1000.0 / max(m["frame"], 1e-6)
            ptext(p, f"heatmap download {self.heat_ms:.2f} ms every {self.a.heat_every} frames   "
                     f"{fps:.0f} fps", (14, y), 0.42, (200, 200, 200))
            y += 28
        ptext(p, f"PET events {self.n_pet}  (< {SEVERE:g} s: {self.n_pet_severe})", (14, y), 0.5, (255, 255, 255))
        y += 20
        ptext(p, f"TTC events {self.n_ttc}  (< {SEVERE:g} s: {self.n_ttc_severe})", (14, y), 0.5, (255, 255, 255))
        y += 26
        P = self.pet
        last = np.argsort(P["t_detected"])[-12:]
        rows = [(P["t_detected"][i], f"PET {P['pet'][i]:4.1f}s {TYPE_SHORT.get(P['conflict_type'][i], '?'):5s} "
                                     f"#{int(P['a'][i])} x #{int(P['b'][i])}", P["pet"][i]) for i in last]
        T = self.ttc
        rows += [(T["t_end"][i], f"TTC {T['ttc'][i]:4.1f}s rear  #{int(T['follower'][i])} -> #{int(T['leader'][i])}",
                  T["ttc"][i]) for i in np.argsort(T["t_end"])[-12:]]
        for tt, s, v in sorted(rows, reverse=True)[:12]:
            col = (90, 90, 255) if v < SEVERE else (120, 200, 255)
            ptext(p, f"{tt:7.1f}  {s}", (14, y), 0.45, col)
            y += 19
            if y > h - 64:
                break
        keys = "space pause  h heatmap  t trails  l labels  b backend  s snap  q quit"
        if self.synthetic:
            ptext(p, "[ ] vehicles /2 x2   click zoom in   right-click out   f fit", (14, h - 32), 0.38,
                  (150, 150, 150))
        ptext(p, keys, (14, h - 14), 0.38, (150, 150, 150))
        return p

    def draw_sparkline(self, p, y0, height):
        """log10 of ms over the last 300 frames, one line per backend (0.01 .. 100 ms).
        The red line is the 33 ms limit for 30 fps.
        """
        x0, w = 14, PANEL_W - 28
        cv2.rectangle(p, (x0, y0), (x0 + w, y0 + height), (60, 60, 60), 1)
        ylog = lambda v: int(y0 + height - (np.log10(v) + 2) / 4 * height)  # noqa: E731
        for v in (0.01, 0.1, 1, 10, 100):
            cv2.line(p, (x0, ylog(v)), (x0 + w, ylog(v)), (48, 48, 48), 1)
            ptext(p, f"{v:g}", (x0 + w - 34, ylog(v) - 2), 0.32, (130, 130, 130))
        cv2.line(p, (x0, ylog(BUDGET_MS)), (x0 + w, ylog(BUDGET_MS)), (60, 60, 170), 1)
        ptext(p, "30 fps", (x0 + 4, ylog(BUDGET_MS) - 3), 0.32, (90, 90, 200))
        for b, d in self.ms.items():
            if len(d) < 2:
                continue
            v = np.log10(np.clip(np.array(d), 0.01, 100))
            xs = x0 + np.arange(len(v)) * w / 299
            ys = y0 + height - (v + 2) / 4 * height
            cv2.polylines(p, [np.stack([xs, ys], 1).astype(np.int32)], False, BACKEND_COLOR.get(b, (255, 255, 255)),
                          1, cv2.LINE_AA)
        return y0 + height


def build(a, n=None):
    if a.synthetic is not None:
        src = SyntheticSource(a, n or a.synthetic)
    elif a.live:
        src = LiveSource(a)
    elif a.tracks:
        src = ReplaySource(a)
    else:
        raise SystemExit("give --tracks (replay), --live or --synthetic N")
    dash = Dashboard(a, src)
    r = dash.raster
    print(f"source {src.describe()}; raster {r[3]}x{r[4]} @ {r[2]:g} m; backends {', '.join(dash.engines)}")
    return src, dash


def main(argv=None):
    a = parse_args(argv)
    src, dash = build(a)
    snaps = {int(s) for s in a.snapshots.split(",") if s.strip()}
    if snaps:
        os.makedirs(a.snap_dir, exist_ok=True)
    writer = None
    paused, n = False, 0
    win = "traffic safety dashboard"
    holder = {"dash": dash}
    if not a.headless:
        cv2.namedWindow(win)

        def on_mouse(event, x, y, flags, param):
            d = holder["dash"]
            if x >= d.size[0]:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                d.zoom_at(x, y, 2.0)
            elif event == cv2.EVENT_RBUTTONDOWN:
                d.zoom_at(x, y, 0.5)
        cv2.setMouseCallback(win, on_mouse)
    canvas = None
    timings = []
    while True:
        if not paused:
            t0 = time.perf_counter()
            item = src.next()
            if item is None:
                break
            img, f, t, obs = item
            t1 = time.perf_counter()
            dash.step(t, obs)
            t2 = time.perf_counter()
            canvas = np.hstack([dash.draw_video(img), dash.draw_panel(dash.size[1])])
            t3 = time.perf_counter()
            dash.pipe.append({"decode": (t1 - t0) * 1e3 - src.detect_ms, "detect": src.detect_ms,
                              "analytics": (t2 - t1) * 1e3, "draw": (t3 - t2) * 1e3, "frame": (t3 - t0) * 1e3})
            if a.timings_out:
                timings.append((f, len(obs) if obs is not None else 0, dash.pipe[-1]))
            dash.frames_done += 1
            n += 1
            if a.out:
                if writer is None:
                    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), src.fps,
                                             (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
            if f in snaps:
                cv2.imwrite(os.path.join(a.snap_dir, f"frame_{f:06d}.png"), canvas)
            if a.max_frames and n >= a.max_frames:
                break
        if not a.headless and canvas is not None:
            cv2.imshow(win, canvas)
            k = cv2.waitKey(1 if not paused else 30) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord(" "):
                paused = not paused
            elif k == ord("h"):
                modes = ("off", "occupancy", "speed")
                dash.heat_mode = modes[(modes.index(dash.heat_mode) + 1) % 3]
                if dash.heat_mode != "off":
                    dash.refresh_heat()
                else:
                    dash.heat_img = None
            elif k == ord("t"):
                dash.show_trails = not dash.show_trails
            elif k == ord("l"):
                dash.show_labels = not dash.show_labels
            elif k == ord("b"):
                dash.switch_backend()
            elif k == ord("f"):
                dash.fit()
            elif k in (ord("["), ord("]")) and dash.synthetic:
                new_n = int(np.clip(src.n * (2 if k == ord("]") else 0.5), 125, 100_000))
                if new_n != src.n:
                    keep = (dash.heat_mode, dash.show_trails, dash.show_labels)
                    del dash.engines        # free the GPU memory before making the next size
                    src, dash = build(a, new_n)
                    dash.heat_mode, dash.show_trails, dash.show_labels = keep
                    holder["dash"] = dash
            elif k == ord("s"):
                os.makedirs(a.snap_dir, exist_ok=True)
                cv2.imwrite(os.path.join(a.snap_dir, f"snap_{dash.t:08.2f}.png"), canvas)
    if writer is not None:
        writer.release()
    if a.timings_out:
        import csv  # noqa: PLC0415
        os.makedirs(os.path.dirname(os.path.abspath(a.timings_out)), exist_ok=True)
        with open(a.timings_out, "w", newline="") as fh:
            w = csv.writer(fh)
            keys = ("decode", "detect", "analytics", "draw", "frame")
            w.writerow(("frame", "vehicles") + tuple(f"{k}_ms" for k in keys))
            w.writerows((f, n) + tuple(f"{r[k]:.3f}" for k in keys) for f, n, r in timings)
    if not a.headless:
        cv2.destroyAllWindows()
    for b, d in dash.ms.items():
        if d:
            print(f"{b:10s} analytics median {np.median(d):.3f} ms/frame (last {len(d)} frames)")
    if dash.pipe:
        m = {k: float(np.median([r[k] for r in dash.pipe])) for k in dash.pipe[0]}
        print(f"pipeline median (last {len(dash.pipe)} frames): {src.gen_label} {m['decode']:.1f}  detect "
              f"{m['detect']:.1f}  analytics {m['analytics']:.2f}  draw {m['draw']:.1f}  ms -> "
              f"{1000 / max(m['frame'], 1e-6):.0f} fps")
    print(f"PET events {dash.n_pet} (< {SEVERE:g} s: {dash.n_pet_severe}), TTC events {dash.n_ttc} "
          f"(< {SEVERE:g} s: {dash.n_ttc_severe}), {n} frames")


if __name__ == "__main__":
    main()
