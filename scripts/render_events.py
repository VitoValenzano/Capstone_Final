"""Draws each PET event on the video frame where it happened, so I can check them by eye.

For each event it shows the frame when the second vehicle crosses, with
  * vehicle A's path (the one through the conflict point first) in orange,
  * vehicle B's path in cyan,
  * the conflict point as a red circle,
plus a zoomed in crop around the conflict point. Each event gets its own PNG,
and there's also one contact sheet with all of them.

Example:
    python scripts/run_reference.py data/4_min_tracks.npz --mpp auto --events-out data/ev.csv
    python scripts/render_events.py data/4_min_tracks.npz data/ev.csv --out data/ev_png
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa.tracks import Tracks  # noqa: E402

COL_A = (39, 159, 239)    # orange (BGR)
COL_B = (230, 200, 40)    # cyan
COL_P = (60, 60, 230)     # red


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks")
    ap.add_argument("events")
    ap.add_argument("--video", help="defaults to the video saved in the tracks file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=3.0, help="seconds of path to draw before and after")
    ap.add_argument("--crop", type=int, default=160, help="half the size of the zoomed crop, in px")
    args = ap.parse_args()

    import cv2

    tracks = Tracks.load(args.tracks)
    with open(args.events) as f:
        events = list(csv.DictReader(f))
    if not events:
        sys.exit("no events")
    os.makedirs(args.out, exist_ok=True)

    cap = cv2.VideoCapture(args.video or tracks.meta["source"])
    fps = tracks.meta["fps"]
    size = (tracks.meta["width"], tracks.meta["height"])
    panels = []

    for k, ev in enumerate(events):
        a, b = int(ev["a"]), int(ev["b"])
        t_a, t_b, pet = float(ev["t_a"]), float(ev["t_b"]), float(ev["pet"])
        px, py = float(ev["x_px"]), float(ev["y_px"])   # saved by run_reference

        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t_b * fps)))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.resize(frame, size)

        for tid, col in ((a, COL_A), (b, COL_B)):
            m = (tracks.track_id == tid) & (tracks.t >= t_a - args.pad) & (tracks.t <= t_b + args.pad)
            pts = np.column_stack((tracks.x[m], tracks.y[m])).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(frame, [pts.reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
            # mark where this vehicle is in the frame shown
            now = m & (np.abs(tracks.t - t_b) < 0.5 / fps)
            for x, y in zip(tracks.x[now], tracks.y[now]):
                cv2.circle(frame, (int(x), int(y)), 4, col, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(px), int(py)), 10, COL_P, 1, cv2.LINE_AA)

        label = f"#{k} A={a} B={b} PET={pet:.2f}s ang={float(ev['angle_deg']):.0f} {ev['conflict_type']} t={t_b:.1f}s"
        cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(args.out, f"event_{k:03d}.png"), frame)

        c = args.crop
        x0, y0 = int(np.clip(px - c, 0, size[0] - 2 * c)), int(np.clip(py - c, 0, size[1] - 2 * c))
        crop = cv2.resize(frame[y0:y0 + 2 * c, x0:x0 + 2 * c], (320, 320), interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, f"#{k} PET {pet:.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, f"#{k} PET {pet:.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        panels.append(crop)
    cap.release()

    cols = 4
    while len(panels) % cols:
        panels.append(np.zeros_like(panels[0]))
    rows = [np.hstack(panels[i:i + cols]) for i in range(0, len(panels), cols)]
    cv2.imwrite(os.path.join(args.out, "contact_sheet.png"), np.vstack(rows))
    print(f"{len(events)} events -> {args.out}")


if __name__ == "__main__":
    main()
