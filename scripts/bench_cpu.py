"""Checks the C++ version against the Python version, and times both.

For each input it:
  1. preprocesses the tracks once (tsa.pipeline.prepare) and saves them as .bin,
     so every version gets the exact same bytes;
  2. runs Python, then tsa_cpu with 1 thread and with all threads;
  3. checks that C++ finds the same events as Python (same pairs and types, PET,
     position and angle within a tolerance) and that 1 thread and N threads
     give identical results;
  4. prints the time per frame.

Examples:
    python scripts/bench_cpu.py data/4_min_tracks.npz --mpp auto
    python scripts/bench_cpu.py --synthetic basic
    python scripts/bench_cpu.py --sweep 50,100,200,400,800,1600 --python-max 200
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tsa import pipeline  # noqa: E402

EXE = os.path.join(ROOT, "cpp", "build", "tsa_cpu.exe" if os.name == "nt" else "tsa_cpu")


def run_cpp(bin_path: str, threads: int, events_path: str, history: float, min_speed: float) -> dict:
    cmd = [EXE, bin_path, "--threads", str(threads), "--events-out", events_path, "--quiet",
           "--history", str(history), "--min-speed", str(min_speed)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"tsa_cpu failed: {out.stderr.strip()}")
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("SUMMARY"))
    res = {}
    for kv in line.split()[1:]:
        k, v = kv.split("=")
        res[k] = float(v)
    res["events"] = pipeline.read_events_csv(events_path)
    return res


def bench_one(tracks, label: str, args, run_python: bool, workdir: str) -> dict:
    min_speed = args.min_speed if args.min_speed is not None else pipeline.default_min_speed(tracks)
    bin_path = os.path.join(workdir, "tracks.bin")
    tracks.save_bin(bin_path)
    n_frames = len(np.unique(tracks.frame))
    row = {"label": label, "frames": n_frames, "veh_per_frame": len(tracks) / max(n_frames, 1)}

    if run_python:
        ev_py, r = pipeline.run_reference(tracks, history=args.history, min_speed=min_speed)
        row["py_ms"] = float(np.median(r[:, 2] + r[:, 3]))
        row["py_total_s"] = float((r[:, 2] + r[:, 3]).sum() / 1e3)
    c1 = run_cpp(bin_path, 1, os.path.join(workdir, "ev1.csv"), args.history, min_speed)
    cn = run_cpp(bin_path, args.threads, os.path.join(workdir, "evn.csv"), args.history, min_speed)
    row.update(cpp1_ms=c1["total_median_ms"], cppn_ms=cn["total_median_ms"], threads=int(cn["threads"]),
               cpp1_total_s=c1["kin_total_s"] + c1["pet_total_s"],
               cppn_total_s=cn["kin_total_s"] + cn["pet_total_s"],
               pair_tests_per_frame=c1["pair_tests"] / max(n_frames, 1), events=len(c1["events"]))

    # 1 thread vs N threads have to match exactly
    same = [(e.a, e.b, e.conflict_type, e.pet) for e in c1["events"]] == \
           [(e.a, e.b, e.conflict_type, e.pet) for e in cn["events"]]
    row["threads_identical"] = same
    if run_python:
        cmp = pipeline.compare_events(ev_py, c1["events"])
        row["matches_python"] = cmp["ok"]
        row["cmp"] = cmp
    return row


def print_row(r: dict) -> None:
    py = f"{r['py_ms']:9.3f}" if "py_ms" in r else "        -"
    sp1 = f"{r['py_ms'] / r['cpp1_ms']:6.0f}x" if "py_ms" in r and r["cpp1_ms"] > 0 else "      -"
    spn = f"{r['cpp1_ms'] / r['cppn_ms']:5.1f}x" if r["cppn_ms"] > 0 else "    -"
    ok = {True: "yes", False: "NO"}
    print(f"{r['label']:>14s} {r['veh_per_frame']:8.1f} {r['pair_tests_per_frame']:12.0f} {py} "
          f"{r['cpp1_ms']:9.3f} {r['cppn_ms']:9.3f} {sp1} {spn} {r['events']:6d} "
          f"{ok.get(r.get('matches_python'), '-'):>6s} {ok[r['threads_identical']]:>6s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tracks", nargs="?")
    ap.add_argument("--synthetic", choices=["basic", "grid"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--sweep", help="comma separated vehicle counts (synthetic grid)")
    ap.add_argument("--python-max", type=int, default=400, help="skip Python above this many vehicles")
    ap.add_argument("--mpp")
    ap.add_argument("--border", type=float, default=10.0)
    ap.add_argument("--history", type=float, default=5.0)
    ap.add_argument("--min-speed", type=float, default=None)
    ap.add_argument("--threads", type=int, default=0, help="threads for the parallel run (0 = all)")
    args = ap.parse_args()

    if not os.path.exists(EXE):
        sys.exit(f"{EXE} not found: run cpp\\build.bat first")

    inputs = []
    if args.sweep:
        for n in (int(v) for v in args.sweep.split(",")):
            inputs.append((f"grid n={n}", lambda n=n: pipeline.load_input(synthetic="grid", n=n)[0], n <= args.python_max))
    else:
        label = os.path.basename(args.tracks) if args.tracks else f"{args.synthetic}"
        inputs.append((label, lambda: pipeline.load_input(args.tracks, args.synthetic, args.n)[0], True))

    print(f"{'input':>14s} {'veh/frm':>8s} {'tests/frm':>12s} {'python ms':>9s} {'c++ 1t ms':>9s} "
          f"{'c++ Nt ms':>9s} {'py/c++1':>7s} {'1t/Nt':>6s} {'events':>6s} {'=py?':>6s} {'1t=Nt':>6s}")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, make, run_py in inputs:
            tracks, _ = pipeline.prepare(make(), args.border, args.mpp, None, verbose=False)
            r = bench_one(tracks, label, args, run_py, tmp)
            print_row(r)
            rows.append(r)
    print("(times are median per frame for kinematics + PET; N threads =", rows[0]["threads"], ")")

    for r in rows:
        cmp = r.get("cmp")
        if cmp and not cmp["ok"]:
            print(f"\n{r['label']}: C++ differs from Python: matched {cmp['matched']}, "
                  f"python-only {len(cmp['ref_only'])}, c++-only {len(cmp['other_only'])}, worst {cmp['worst']}")
            for e in cmp["ref_only"][:5]:
                print("  python only:", e)
            for e in cmp["other_only"][:5]:
                print("  c++ only:   ", e)
        elif cmp:
            w = cmp["worst"]
            print(f"{r['label']}: {cmp['matched']} events match; worst |dPET| {w['pet']:.2e} s, "
                  f"|dpos| {w['pos']:.2e}, |dangle| {w['angle']:.2e} deg")
    if any(r.get("matches_python") is False or not r["threads_identical"] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
