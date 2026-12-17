"""Runs the Python analytics over a saved track table, frame by frame.

Frames get processed one at a time (one update() per frame), the same way a
live pipeline would, and every stage gets timed each frame.

Examples:
    python scripts/run_reference.py data/4_min_tracks.npz
    python scripts/run_reference.py data/4_min_tracks.npz --mpp auto
    python scripts/run_reference.py data/4_min_tracks.npz --homography data/4_min_H.json
    python scripts/run_reference.py --synthetic basic
    python scripts/run_reference.py --synthetic grid --n 2000
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa import pipeline  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", nargs="?", help=".npz from extract_tracks.py")
    ap.add_argument("--synthetic", choices=["basic", "grid"])
    ap.add_argument("--n", type=int, default=500, help="vehicles for --synthetic grid")
    ap.add_argument("--homography", help='JSON file with {"H": 3x3 pixel->meter matrix}')
    ap.add_argument("--mpp", help="meters per pixel (a number), or 'auto' to estimate it from car sizes")
    ap.add_argument("--border", type=float, default=10.0,
                    help="drop boxes within this many px of the edge of the frame (they're cut off); -1 = off")
    ap.add_argument("--window", type=int, default=15, help="smoothing window (frames)")
    ap.add_argument("--history", type=float, default=5.0, help="PET history (s)")
    ap.add_argument("--min-speed", type=float, default=None,
                    help="ignore vehicles slower than this (units/s); default 2 m/s, or 0 for tracks in pixels")
    ap.add_argument("--threshold", type=float, default=1.5, help="PET conflict threshold (s)")
    ap.add_argument("--events-out", help="CSV to save the events to")
    return ap.parse_args()


def main():
    args = parse_args()
    try:
        tracks, truth = pipeline.load_input(args.tracks, args.synthetic, args.n)
    except ValueError as e:
        sys.exit(str(e))
    tracks, H_world = pipeline.prepare(tracks, args.border, args.mpp, args.homography)

    min_speed = args.min_speed
    if min_speed is None:
        min_speed = pipeline.default_min_speed(tracks)
        if tracks.units != "m":
            print("note: tracks are in pixels; speeds are px/s and --min-speed defaults to 0")

    ev, r = pipeline.run_reference(tracks, args.window, args.history, min_speed)

    print(f"\n{tracks.meta.get('source', '?')}")
    print(f"frames {len(r)}, observations {len(tracks)}, mean vehicles/frame {r[:, 1].mean():.1f}")
    print(f"{'stage':12s} {'median ms':>10s} {'p95 ms':>8s} {'total s':>8s}")
    for name, col in (("kinematics", 2), ("pet", 3)):
        print(f"{name:12s} {np.median(r[:, col]):10.3f} {np.percentile(r[:, col], 95):8.3f} {r[:, col].sum() / 1e3:8.2f}")
    per_frame = r[:, 2] + r[:, 3]
    print(f"{'analytics':12s} {np.median(per_frame):10.3f} {np.percentile(per_frame, 95):8.3f} {per_frame.sum() / 1e3:8.2f}"
          f"   (= {1e3 / np.median(per_frame):.0f} fps if analytics were the only cost)")

    n_conf = sum(e.pet < args.threshold for e in ev)
    print(f"\nPET events: {len(ev)}  (conflicts < {args.threshold}s: {n_conf})")
    for e in sorted(ev, key=lambda e: e.t_b)[:15]:
        flag = "CONFLICT" if e.pet < args.threshold else ""
        print(f"  t={e.t_b:7.2f}s  A={e.a:<5d} B={e.b:<5d} PET={e.pet:5.2f}s  angle={e.angle_deg:5.1f}  {e.conflict_type:11s} {flag}")
    if len(ev) > 15:
        print(f"  ... {len(ev) - 15} more")

    if truth:
        print("\nground truth vs detected:")
        for g in truth:
            m = [e for e in ev if {e.a, e.b} == {g.a, g.b}]
            got = f"{m[0].pet:.3f}s (err {m[0].pet - g.pet:+.3f})" if m else "MISSED"
            print(f"  A={g.a} B={g.b}  true PET {g.pet:.3f}s -> {got}")

    if args.events_out:
        pipeline.write_events_csv(args.events_out, ev, H_world)
        print(f"\nevents -> {args.events_out}")


if __name__ == "__main__":
    main()
