"""Saves preprocessed tracks as the .bin file the C++/CUDA programs read.

Does the same preprocessing as everything else (tsa.pipeline.prepare), so
every version gets the same input.

Examples:
    python scripts/export_bin.py data/4_min_tracks.npz --mpp auto --out data/4_min.bin
    python scripts/export_bin.py --synthetic grid --n 50000 --duration 3 --out data/grid_50k.bin
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa import pipeline, synth  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", nargs="?")
    ap.add_argument("--synthetic", choices=["basic", "grid"])
    ap.add_argument("--n", type=int, default=1000, help="vehicles for --synthetic grid")
    ap.add_argument("--duration", type=float, default=10.0, help="seconds for --synthetic grid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mpp")
    ap.add_argument("--border", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.synthetic == "grid":
        tracks = synth.random_grid(args.n, duration=args.duration, seed=args.seed)
    else:
        tracks, _ = pipeline.load_input(args.tracks, args.synthetic, args.n, seed=args.seed)
    tracks, _ = pipeline.prepare(tracks, args.border, args.mpp, None)
    tracks.save_bin(args.out)
    frames = len(np.unique(tracks.frame))
    print(f"{args.out}: {len(tracks)} observations, {frames} frames, "
          f"{len(tracks) / max(frames, 1):.1f} per frame, units {tracks.units}, "
          f"{os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
