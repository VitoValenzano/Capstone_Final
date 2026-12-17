"""Converting pixels to meters.

The proper way is a homography from 4 or more points on the ground whose real
positions you know (like lane marking corners measured on a map). I don't have
those yet, so estimate_mpp just gets one scale from the vehicles themselves:
a typical car length divided by the median length of passenger car boxes.

Why that's good enough for now:
  * The drone looks straight down, so one scale works for the whole frame. If
    the camera were tilted, far away cars would look smaller and you'd need a
    real homography.
  * Most cars are 4.3-4.9 m long, so the median is good to about 5%. Speeds
    are off by the same amount. PET isn't, since it's a time, but the speed
    filter that ignores stopped cars is.
The median is taken per track first and then across tracks, so a few parked
cars that show up in every frame don't take over.
"""
from __future__ import annotations

import numpy as np

from .tracks import Tracks

PASSENGER_CAR_CLASS = 2
TYPICAL_CAR_LENGTH_M = 4.6


def estimate_mpp(tracks: Tracks, cls: int = PASSENGER_CAR_CLASS,
                 length_m: float = TYPICAL_CAR_LENGTH_M, min_obs: int = 15) -> float:
    """Meters per pixel from the median box length of one vehicle class."""
    m = tracks.cls == cls
    if not m.any():
        raise ValueError(f"no detections of class {cls} to calibrate from")
    long_side = np.maximum(tracks.w[m], tracks.h[m])
    ids = tracks.track_id[m]
    per_track = [np.median(long_side[ids == tid]) for tid in np.unique(ids)
                 if (ids == tid).sum() >= min_obs]
    if not per_track:
        per_track = [np.median(long_side)]
    return float(length_m / np.median(per_track))


def scale_homography(mpp: float) -> np.ndarray:
    """Homography that's just a scale (camera looking straight down, origin at the top left pixel)."""
    return np.diag([mpp, mpp, 1.0])
