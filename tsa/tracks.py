"""The track table, which is the only thing passed from detection/tracking to the analytics.

Why save tracks to a file at all? Running YOLO is by far the slowest step and it
has nothing to do with the analytics I'm trying to speed up. Saving the tracks
once means I can (1) work on the analytics without rerunning the detector,
(2) time Python vs C++ vs CUDA on exactly the same input, and (3) run fake
tracks through the same code as real ones.

Layout: one row per (frame, track), stored as one array per column (a
"structure of arrays"). The GPU kernels use the same layout, because neighboring
threads reading neighboring values of one array is what lets the GPU combine
their reads into one. Rows are sorted by (frame, track_id), so each frame is
one continuous slice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

COLUMNS: dict[str, type] = {
    "frame": np.int32,     # frame number
    "t": np.float64,       # seconds since the start of the video
    "track_id": np.int32,  # tracker ID (keeps going up, with gaps)
    "cls": np.int16,       # YOLO class
    "x": np.float32,       # box center (pixels, or meters after converting)
    "y": np.float32,
    "w": np.float32,       # box size, same units as x/y
    "h": np.float32,
    "angle": np.float32,   # box rotation in radians (0 for normal boxes)
}


@dataclass
class Tracks:
    frame: np.ndarray
    t: np.ndarray
    track_id: np.ndarray
    cls: np.ndarray
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray
    h: np.ndarray
    angle: np.ndarray
    # fps, width, height, units ("px" or "m"), source, ...
    meta: dict = field(default_factory=dict)

    # ---------- making / saving / loading ----------

    @classmethod
    def from_columns(klass, meta: dict | None = None, **cols) -> "Tracks":
        # (first parameter isn't called `cls` since that's also a column name)
        missing = set(COLUMNS) - set(cols)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        arrays = {k: np.asarray(cols[k], dtype=dt) for k, dt in COLUMNS.items()}
        n = len(arrays["frame"])
        if any(len(a) != n for a in arrays.values()):
            raise ValueError("all columns must have the same length")
        order = np.lexsort((arrays["track_id"], arrays["frame"]))
        arrays = {k: a[order] for k, a in arrays.items()}
        return klass(**arrays, meta=dict(meta or {}))

    def save(self, path: str) -> None:
        cols = {k: getattr(self, k) for k in COLUMNS}
        np.savez(path, meta=np.array(json.dumps(self.meta)), **cols)

    def save_bin(self, path: str) -> None:
        """Simple binary file for the C++/CUDA programs, so they don't have to read zip/npy files.

        Little-endian. Header (32 bytes):
            char[4] "TSAT", uint32 version=1, uint64 n_rows, float64 fps,
            uint32 units (0 = px, 1 = m), uint32 reserved
        then each column of COLUMNS, in order, as one raw array of its type. Rows
        are sorted by (frame, track_id) like everywhere else.
        """
        header = np.zeros(1, dtype=[("magic", "S4"), ("version", "<u4"), ("n", "<u8"),
                                    ("fps", "<f8"), ("units", "<u4"), ("reserved", "<u4")])
        header["magic"] = b"TSAT"
        header["version"] = 1
        header["n"] = len(self)
        header["fps"] = float(self.meta.get("fps", 30.0))
        header["units"] = 1 if self.units == "m" else 0
        with open(path, "wb") as f:
            f.write(header.tobytes())
            for k, dt in COLUMNS.items():
                f.write(np.ascontiguousarray(getattr(self, k), dtype=np.dtype(dt).newbyteorder("<")).tobytes())

    @classmethod
    def load(klass, path: str) -> "Tracks":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            cols = {k: f[k] for k in COLUMNS}
        return klass.from_columns(meta, **cols)

    # ---------- access ----------

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def units(self) -> str:
        return self.meta.get("units", "px")

    def frames(self) -> Iterator[tuple[int, float, slice]]:
        """Gives (frame, t, row_slice) for each frame that has any tracks."""
        if len(self) == 0:
            return
        starts = np.flatnonzero(np.diff(self.frame)) + 1
        bounds = np.concatenate(([0], starts, [len(self)]))
        for a, b in zip(bounds[:-1], bounds[1:]):
            yield int(self.frame[a]), float(self.t[a]), slice(int(a), int(b))

    def subset(self, mask: np.ndarray) -> "Tracks":
        cols = {k: getattr(self, k)[mask] for k in COLUMNS}
        return Tracks.from_columns(self.meta, **cols)

    def drop_border(self, margin: float = 10.0) -> "Tracks":
        """Remove boxes that come within `margin` px of the edge of the frame.

        When a vehicle is entering or leaving the frame its box is cut off, so the
        center lags behind the real one and shifts sideways. Those bent path ends
        make fake crossings, so they get dropped. Only works in pixels, before
        to_world().
        """
        if self.units != "px":
            raise ValueError("drop_border needs pixel coordinates")
        W, H = self.meta["width"], self.meta["height"]
        c, s = np.abs(np.cos(self.angle)), np.abs(np.sin(self.angle))
        hx = 0.5 * (self.w * c + self.h * s)   # half width/height of the straight box
        hy = 0.5 * (self.w * s + self.h * c)   # that fits around the rotated one
        keep = ((self.x - hx > margin) & (self.x + hx < W - margin) &
                (self.y - hy > margin) & (self.y + hy < H - margin))
        return self.subset(keep)

    def to_world(self, H: np.ndarray, units: str = "m") -> "Tracks":
        """Convert box centers from pixels to ground positions with a 3x3 homography.

        Box sizes get scaled by how much H stretches things at each center, which
        is exact for a camera pointing straight down and close enough for a small
        tilt. Box angles get converted too (a point one pixel along the box is run
        through H), so they stay right if H rotates or flips the image. A homography
        assumes the ground is flat.
        """
        H = np.asarray(H, dtype=np.float64)
        x, y = apply_homography(H, self.x, self.y)
        # how far one pixel to the right moves the point on the ground
        x1, y1 = apply_homography(H, self.x + 1.0, self.y)
        scale = np.hypot(x1 - x, y1 - y)
        xa, ya = apply_homography(H, self.x + np.cos(self.angle), self.y + np.sin(self.angle))
        angle = np.arctan2(ya - y, xa - x).astype(np.float32)
        cols = {k: getattr(self, k) for k in COLUMNS}
        cols.update(x=x, y=y, w=self.w * scale, h=self.h * scale, angle=angle)
        return Tracks.from_columns({**self.meta, "units": units, "homography": H.tolist()}, **cols)


def apply_homography(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    return ((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d,
            (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d)
