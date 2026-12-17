"""Draws the heatmaps over a frame of the video.

    python scripts/render_heatmap.py data/4_min.heat --mpp 0.0959 --size 1280 720 --video data/4_min.mp4 --out heat.png

The .heat file comes from `tsa_cpu tracks.bin --heat-out f.heat` (or the
Python version in tsa.heatmap). Its grid is in meters, and --mpp (or
--homography, the pixel -> meters matrix used by prepare()) maps it back
onto the video. --size is the frame size the tracks were measured at (the
extraction resizes frames, see width/height in the tracks file's info).
There are two panels: occupancy (seconds each cell was covered, log scale)
and average speed where vehicles were moving (cells with less than
--min-time s are hidden).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa.heatmap import load_heat_bin  # noqa: E402
from tsa.overlay import heat_images, warp_to_video  # noqa: E402


def label(img: np.ndarray, text: str) -> None:
    cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("heat")
    ap.add_argument("--video", required=True)
    ap.add_argument("--frame", type=int, default=0, help="background video frame")
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"),
                    help="frame size the track pixel positions are in (default: the video's)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--mpp", type=float, help="meters per pixel (just a scale)")
    g.add_argument("--homography", help="JSON with key H: pixel -> meters")
    ap.add_argument("--min-time", type=float, default=1.0, help="hide the speed where vehicles moved for less than this (s)")
    ap.add_argument("--max-speed", type=float, default=15.0, help="top of the speed color scale (m/s)")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    raster, tau, t, layers = load_heat_bin(a.heat)
    occ, moving, speed = layers
    H_world = np.diag([a.mpp, a.mpp, 1.0]) if a.mpp else np.array(json.load(open(a.homography))["H"], float)

    cap = cv2.VideoCapture(a.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.frame)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot read frame {a.frame} of {a.video}")
    if a.size:
        frame = cv2.resize(frame, tuple(a.size), interpolation=cv2.INTER_AREA)
    size = (frame.shape[1], frame.shape[0])

    imgs = heat_images(layers, min_time=a.min_time, max_speed=a.max_speed)
    ras = (raster.x0, raster.y0, raster.cell, raster.W, raster.H)
    panels = []
    for key, title in (("occupancy", f"occupancy (log, max {occ.max():.0f} s)"),
                       ("speed", f"mean speed 0-{a.max_speed:.0f} m/s (moving >= {a.min_time:g} s)")):
        warped, m = warp_to_video(*imgs[key], ras, H_world, size)
        out = frame.copy()
        blend = cv2.addWeighted(frame, 1 - a.alpha, warped, a.alpha, 0)
        cv2.copyTo(blend, m, out)
        label(out, title)
        panels.append(out)
    sheet = np.vstack(panels)
    cv2.imwrite(a.out, sheet)
    print(f"wrote {a.out}: raster {raster.W} x {raster.H} @ {raster.cell} m, {t:.1f} s of video, tau {tau}")


if __name__ == "__main__":
    main()
