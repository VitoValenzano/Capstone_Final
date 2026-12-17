"""Drawing helpers for putting the analytics on top of video (dashboard, render scripts).

The engines work in meters and the video is in pixels. H_world is the 3x3
pixel -> meters homography from pipeline.prepare(), and its inverse maps the
results (conflict points, heatmap cells) back onto the frame.
"""
from __future__ import annotations

import cv2
import numpy as np

from .tracks import Tracks, apply_homography


def frame_tracks(ids, x, y, w, h, angle, cls, t: float, frame: int, size) -> Tracks:
    """One frame of detections as a Tracks table in pixels (for drop_border / to_world)."""
    n = len(ids)
    return Tracks.from_columns({"width": size[0], "height": size[1], "units": "px"},
                               frame=np.full(n, frame, np.int32), t=np.full(n, t), track_id=ids, cls=cls,
                               x=x, y=y, w=w, h=h, angle=angle)


def to_px(H_inv: np.ndarray, x, y) -> tuple[np.ndarray, np.ndarray]:
    return apply_homography(H_inv, x, y)


def colorize(v: np.ndarray, mask: np.ndarray, cmap: int) -> np.ndarray:
    """v from 0 to 1 -> BGR image using an OpenCV color map; black where mask is False."""
    img = cv2.applyColorMap(np.clip(v * 255, 0, 255).astype(np.uint8), cmap)
    return np.where(mask[..., None], img, 0).astype(np.uint8)


def heat_images(layers: np.ndarray, min_time: float = 1.0, max_speed: float = 15.0, decades: float = 3.0):
    """Heatmap layers [3, H, W] -> {"occupancy": (img, mask), "speed": (img, mask)}, in grid cells.
    Occupancy is on a log scale covering `decades` powers of ten below the max.
    Average speed is only shown where vehicles moved for at least `min_time` (s, or faded s).
    """
    occ, moving, speed = layers
    top = max(float(occ.max()), 1e-9)
    occ_mask = occ > top * 10 ** -decades
    occ_v = np.log10(np.maximum(occ, top * 10 ** -decades) / top) / decades + 1.0
    spd_mask = moving >= min_time
    mean = np.divide(speed, moving, out=np.zeros_like(speed), where=moving > 0)
    return {"occupancy": (colorize(occ_v, occ_mask, cv2.COLORMAP_INFERNO), occ_mask),
            "speed": (colorize(mean / max_speed, spd_mask, cv2.COLORMAP_TURBO), spd_mask)}


def warp_to_video(img: np.ndarray, mask: np.ndarray, raster, H_world: np.ndarray, size):
    """Warp an image in grid cells onto the video: pixel = H_world^-1 * (grid cell -> meters)."""
    idx_to_m = np.array([[raster[2], 0, raster[0] + 0.5 * raster[2]],
                         [0, raster[2], raster[1] + 0.5 * raster[2]], [0, 0, 1]])
    M = np.linalg.inv(H_world) @ idx_to_m
    warped = cv2.warpPerspective(img, M, size, flags=cv2.INTER_NEAREST)
    m = cv2.warpPerspective(mask.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST)
    return warped, m   # m is uint8 0/1 for cv2.copyTo (indexing with a bool array is about 10x slower)


def raster_for_frame(H_world: np.ndarray, size, cell: float, margin: float = 5.0):
    """(x0, y0, cell, W, H) covering the whole video frame, in meters."""
    w, h = size
    xs, ys = apply_homography(H_world, np.array([0, w, w, 0]), np.array([0, 0, h, h]))
    x0, y0 = float(xs.min()) - margin, float(ys.min()) - margin
    W = int(np.ceil((float(xs.max()) + margin - x0) / cell))
    H = int(np.ceil((float(ys.max()) + margin - y0) / cell))
    return (x0, y0, cell, W, H)


_TURBO = [tuple(int(c) for c in row) for row in
          cv2.applyColorMap(np.arange(256, dtype=np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]]


def speed_color(speed: float, max_speed: float = 15.0) -> tuple[int, int, int]:
    """BGR on the turbo color scale (blue is slow, red is fast). Uses a lookup table instead of a color map call per box."""
    return _TURBO[int(np.clip(speed / max_speed, 0, 1) * 255)]


def text(img, s: str, org, scale: float = 0.5, color=(255, 255, 255), thickness: int = 1,
         outline: bool = True) -> None:
    """Draws text, with a dark outline by default so you can read it on video. (The
    outline is drawn thicker so it's a little off from the letters. On a plain
    background just leave it off.)
    """
    if outline:
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
