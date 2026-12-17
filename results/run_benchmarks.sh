#!/bin/sh
# Runs every benchmark for the report, one at a time (never at the same time,
# so they don't share the CPU or GPU). Results go in results/.
#
# Run it from Git Bash with the tsa env active. The live-video and prototype
# parts need files passed in as environment variables, and get skipped if
# they aren't set (the video download is in the README's Setup section):
#   VIDEO=data/4_min.mp4 MODEL=models/model_new.pt MPP=0.0959 \
#   PROTOTYPE=path/to/pet_conflict_dashboard.py sh results/run_benchmarks.sh
# MPP is meters per pixel for that video (run_reference.py --mpp auto prints
# it for a tracks file made from the same video).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}
echo "== sweep"; $PY scripts/sweep.py --out results/sweep.csv
if [ -n "$VIDEO" ] && [ -n "$MODEL" ] && [ -n "$MPP" ]; then
  for cfg in "gpu 640" "cpu 640" "gpu 1280"; do
    set -- $cfg
    echo "== live $1 imgsz $2"
    $PY scripts/dashboard.py --live --video "$VIDEO" --model "$MODEL" --mpp "$MPP" \
        --imgsz $2 --backends $1 --headless --max-frames 1800 --timings-out results/live_$1_$2.csv | tail -3
  done
else
  echo "== skipping the live pipeline runs (set VIDEO, MODEL and MPP)"
fi
if [ -n "$PROTOTYPE" ]; then
  echo "== prototype"; $PY scripts/time_prototype.py "$PROTOTYPE" --max-frames 1800 \
        --max-seconds 1500 --out results/prototype_frames.csv
else
  echo "== skipping the original prototype (set PROTOTYPE)"
fi
echo "== done"
