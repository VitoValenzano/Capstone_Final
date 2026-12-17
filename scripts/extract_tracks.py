"""Runs YOLO + the tracker over a video once, saves the tracks, and times each stage.

This was step 1 of the plan (profiling), and everything after it uses its
output. It does NO drawing and NO analytics on purpose, so the timings only
show detection/tracking.

Example:
    python scripts/extract_tracks.py data/4_min.mp4 --model models/model_new.pt \
        --out data/4_min_tracks.npz

Saves:
    <out>.npz            the track table (see tsa/tracks.py)
    <out>_timings.csv    time per stage for each frame, in ms
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tsa.tracks import Tracks  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--tracker", default="bytetrack.yaml")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--class-nms", action="store_true",
                    help="remove overlapping boxes separately for each class (Ultralytics' default). Off by default, since then one vehicle can get detected as both 'car' and 'van' and end up as two overlapping tracks")
    ap.add_argument("--classes", default="0,1,2,3,4,6,7,8", help="comma separated list; empty = all")
    ap.add_argument("--resize", default="1280x720", help="WxH to resize frames to, or 'none'")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = whole video")
    return ap.parse_args()


def main():
    args = parse_args()
    import cv2                    # imported here so the rest of the project
    from ultralytics import YOLO  # doesn't need torch/ultralytics installed

    model = YOLO(args.model)
    classes = [int(c) for c in args.classes.split(",") if c.strip()] or None
    resize = None if args.resize.lower() == "none" else tuple(int(v) for v in args.resize.lower().split("x"))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cols = {k: [] for k in ("frame", "t", "track_id", "cls", "x", "y", "w", "h", "angle")}
    timing_rows = []
    frame_idx = 0
    is_obb = None

    while True:
        if args.max_frames and frame_idx >= args.max_frames:
            break
        t0 = time.perf_counter()
        ok, frame = cap.read()
        t1 = time.perf_counter()
        if not ok:
            break
        if resize:
            frame = cv2.resize(frame, resize)
        t2 = time.perf_counter()

        results = model.track(frame, persist=True, conf=args.conf, classes=classes,
                              agnostic_nms=not args.class_nms,
                              tracker=args.tracker, imgsz=args.imgsz, verbose=False)
        t3 = time.perf_counter()

        r = results[0]
        det = r.obb if r.obb is not None else r.boxes
        is_obb = r.obb is not None
        n = 0
        if det is not None and det.id is not None:
            # Copy each field from the GPU in one go. Reading boxes one at a time
            # (box.id[0], box.xyxy[0]) makes the CPU wait on the GPU for every box
            if is_obb:
                xywhr = det.xywhr.cpu().numpy()
                x, y, w, h, ang = xywhr.T
            else:
                xywh = det.xywh.cpu().numpy()
                x, y, w, h = xywh.T
                ang = np.zeros_like(x)
            ids = det.id.cpu().numpy().astype(np.int32)
            cl = det.cls.cpu().numpy().astype(np.int16)
            n = len(ids)
            cols["frame"].append(np.full(n, frame_idx, np.int32))
            cols["t"].append(np.full(n, frame_idx / fps))
            cols["track_id"].append(ids)
            cols["cls"].append(cl)
            for k, v in (("x", x), ("y", y), ("w", w), ("h", h), ("angle", ang)):
                cols[k].append(v)
        t4 = time.perf_counter()

        sp = r.speed  # ms, timed by ultralytics itself
        track_ms = (t3 - t2) * 1e3
        timing_rows.append({
            "frame": frame_idx,
            "decode_ms": (t1 - t0) * 1e3,
            "resize_ms": (t2 - t1) * 1e3,
            "track_call_ms": track_ms,
            "preprocess_ms": sp.get("preprocess", 0.0),
            "inference_ms": sp.get("inference", 0.0),
            "postprocess_ms": sp.get("postprocess", 0.0),
            # The tracker runs after ultralytics stops its own timer, so its
            # time only shows up in what's left over
            "tracker_and_overhead_ms": track_ms - sum(sp.get(k, 0.0) for k in ("preprocess", "inference", "postprocess")),
            "extract_ms": (t4 - t3) * 1e3,
            "total_ms": (t4 - t0) * 1e3,
            "n_tracks": n,
        })
        frame_idx += 1
        if frame_idx % 300 == 0:
            fps_now = 1e3 / np.mean([row["total_ms"] for row in timing_rows[-300:]])
            print(f"frame {frame_idx}: {fps_now:.1f} fps (last 300 frames)")
    cap.release()

    if cols["frame"]:
        data = {k: np.concatenate(v) for k, v in cols.items()}
    else:
        data = {k: np.zeros(0) for k in cols}
    out_w, out_h = resize if resize else (src_w, src_h)
    meta = {"source": os.path.abspath(args.video), "model": os.path.abspath(args.model),
            "fps": fps, "width": out_w, "height": out_h, "units": "px",
            "tracker": args.tracker, "imgsz": args.imgsz, "conf": args.conf, "obb": bool(is_obb),
            "agnostic_nms": not args.class_nms}
    tracks = Tracks.from_columns(meta, **data)
    tracks.save(args.out)

    timings_path = os.path.splitext(args.out)[0] + "_timings.csv"
    with open(timings_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(timing_rows[0].keys()) if timing_rows else ["frame"])
        wr.writeheader()
        wr.writerows(timing_rows)

    print(f"\nsaved {len(tracks)} observations over {frame_idx} frames -> {args.out}")
    print(f"timings -> {timings_path}")
    if timing_rows:
        print("\nmedian ms per frame:")
        for k in timing_rows[0]:
            if k.endswith("_ms"):
                print(f"  {k:26s} {np.median([r[k] for r in timing_rows]):8.2f}")


if __name__ == "__main__":
    main()
