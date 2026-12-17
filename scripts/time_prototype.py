"""Times the original prototype (pet_conflict_dashboard.py) frame by frame.

The prototype runs without any edits (with runpy, from its own folder). Three
things get swapped out from the outside:
  * cv2.imshow / cv2.waitKey do nothing (no window, same as the new
    dashboard's --headless runs, so both are timed without drawing to screen);
  * print goes nowhere (it prints a line for every PET event);
  * cv2.VideoCapture.read saves a timestamp every frame and ends the video
    after --max-frames frames or --max-seconds of real time.
YOLO's track() gets wrapped so detection + tracking can be timed on their own.

Each row of the CSV has: frame, frame_ms (the whole loop), detect_ms,
stored_tracks (how many track ids are in the prototype's trajectory dict,
which it never cleans out) and active (vehicles detected this frame).

    python scripts/time_prototype.py path/to/pet_conflict_dashboard.py --max-frames 1800
"""
from __future__ import annotations

import argparse
import builtins
import csv
import os
import runpy
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help="path to pet_conflict_dashboard.py (run from its own folder)")
    ap.add_argument("--max-frames", type=int, default=1800)
    ap.add_argument("--max-seconds", type=float, default=1800.0)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "prototype_frames.csv"))
    a = ap.parse_args(argv)

    script = os.path.abspath(a.script)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows = []
    state = {"last": None, "detect": 0.0, "start": time.perf_counter(), "n": 0}

    real_read = cv2.VideoCapture.read

    class TimedCapture(cv2.VideoCapture):
        def read(self, *args):
            now = time.perf_counter()
            g = sys._getframe(1).f_globals          # the prototype's global variables
            if state["last"] is not None:
                rows.append((state["n"] - 1, (now - state["last"]) * 1e3, state["detect"],
                             len(g.get("trajectories", {})), len(g.get("active", {}))))
                if state["n"] % 100 == 0:
                    r = rows[-1]
                    sys.__stdout__.write(f"frame {r[0]:5d}  {r[1]:8.1f} ms  detect {r[2]:5.1f}  "
                                         f"stored tracks {r[3]:5d}\n")
                    sys.__stdout__.flush()
            if state["n"] >= a.max_frames or now - state["start"] > a.max_seconds:
                return False, None
            state["last"] = time.perf_counter()
            state["n"] += 1
            return real_read(self, *args)

    from ultralytics import YOLO  # noqa: PLC0415
    real_track = YOLO.track

    def timed_track(self, *args, **kw):
        t0 = time.perf_counter()
        out = real_track(self, *args, **kw)
        state["detect"] = (time.perf_counter() - t0) * 1e3
        return out

    cv2.VideoCapture = TimedCapture
    cv2.imshow = lambda *args, **kw: None
    cv2.waitKey = lambda *args, **kw: -1
    YOLO.track = timed_track
    real_print = builtins.print
    builtins.print = lambda *args, **kw: None
    cwd = os.getcwd()
    os.chdir(os.path.dirname(script))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        os.chdir(cwd)
        builtins.print = real_print

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "frame_ms", "detect_ms", "stored_tracks", "active"])
        w.writerows((r[0], f"{r[1]:.3f}", f"{r[2]:.3f}", r[3], r[4]) for r in rows)
    print(f"{len(rows)} frames -> {a.out}")


if __name__ == "__main__":
    main()
