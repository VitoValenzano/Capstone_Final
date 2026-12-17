# Real-Time Traffic Safety Analytics with CUDA

I'm Vito Valenzano, and this is my undergraduate capstone project. I started with a 
Python project that ran a You Only Look Once (YOLO) computer vision model and an object 
tracker on drone footage of an intersection and looks for near miss incidents. It worked, but it was really slow  and got slower the longer the video ran. The goal here was to take 
everything that happens AFTER tracking (speed and acceleration, conflict detection, 
heatmaps), rewrite it both in C++ and in custom CUDA kernels on the GPU, and then measure 
honestly how much the GPU actually helps. There's also a live dashboard that shows all of 
it running on the video.

The TLDR of the results:
- The new pipeline runs the real video at about 30 fps. The original script
  ended up at over 3 seconds per frame after 27 seconds of video.
- At a real intersection (about 26 vehicles at a time) the C++ version is
  actually faster than the GPU. There just isn't enough work to keep a GPU busy.
- The GPU starts winning at around 380 vehicles, and at 50,000 vehicles it's
  15× faster than C++ on 20 threads.
- Picking a better algorithm (a spatial grid) mattered far more than offloading 
  to the GPU.

## A few terms

Some words come up a lot below. Here's what they mean in this project.

**Traffic safety**
- **Track:** one vehicle followed over time, with an ID and a position every frame.
- **PET (post-encroachment time):** two vehicles pass through the same spot,
  and PET is the time between the first one leaving and the second one
  arriving. Small PET (under about 1.5 s) means a near miss.
- **TTC (time to collision):** if two vehicles keep their current speeds, how
  long until they hit. Here it's only used for one car following another.
- **Homography:** the math that maps pixel positions in the video to real
  positions on the ground. This project uses a simple version of it, one
  scale factor in meters per pixel, which works because the drone looks
  straight down.

**GPU programming**
- **CUDA:** NVIDIA's way of writing programs that run on the GPU, as an
  extension of C++.
- **Kernel:** a function that runs on the GPU. When you launch it you pick how
  many copies (threads) run at once, often thousands.
- **Thread, block, warp:** a thread is one copy of the kernel. Threads are
  grouped into blocks (up to 1,024 threads) that can share fast memory. A warp
  is 32 threads that the hardware runs in lockstep.
- **Host / device:** the host is the CPU and its memory, the device is the GPU
  and its memory. Data has to be copied between them, and each copy takes time.
- **Global / shared memory:** global memory is the GPU's main memory (big but
  slow-ish). Shared memory is a small, fast memory that the threads of one
  block share.
- **Coalesced access:** when the 32 threads of a warp read 32 neighboring values
  at the same time, the GPU does it in one memory request instead of 32. A lot
  of the design is about making sure that happens.
- **Atomic operation:** an update (like `atomicAdd`) that can't be interrupted
  by another thread, so many threads can safely add to the same counter.
- **Prefix sum (scan):** turns `[3, 1, 2]` into `[0, 3, 4]`, so each item knows
  where its output goes. It's a standard way to let thousands of threads write
  into one array without fighting over it.
- **Stream:** a queue of GPU work. Things in one stream run in order, so the
  CPU can queue up a whole frame's work and only wait at the end.
- **Pinned memory:** CPU memory that the GPU can copy from directly, which
  makes copies faster.

**Everything else**
- **OpenMP:** a simple way to spread a C++ loop over several CPU threads.
- **Amdahl's law:** if part of a program can't be sped up, that part ends up
  limiting the whole thing. It shows up a lot here.
- **Backend:** one of the four implementations of the analytics: `python`
  (NumPy), `cpu` (C++ with OpenMP), `gpu` (CUDA in float) and `gpu_double`
  (CUDA in double, used to check correctness).

## File Hierarchy
```
tsa/                  Basic Python pipeline that C++ and CUDA are checked against
  tracks.py           track table format + pixel-to-meter mapping
  kinematics.py       smoothing, velocity, acceleration
  pet.py              PET conflict detection
  ttc.py              rear-end TTC
  heatmap.py          occupancy and speed heatmaps
  engine.py           runs any of the four backends behind the same interface
  overlay.py          drawing helpers for the dashboard
  calibration.py      meters-per-pixel estimate from car sizes
  pipeline.py         shared preprocessing, running and comparing events
  synth.py            fake traffic with known answers, for testing and scaling
scripts/
  extract_tracks.py   runs YOLO + tracker on a video and saves the tracks
  run_reference.py    runs the Python analytics on a tracks file and times it
  render_events.py    draws each PET event on its video frame so you can check it by eye
  render_heatmap.py   draws a heatmap over a video frame
  dashboard.py        the live dashboard (replay, live YOLO, or a synthetic city)
  bench_cpu.py        checks C++ against Python and times both
  export_bin.py       writes tracks to the binary format the C++/CUDA programs read
  sweep.py            the main benchmark: every backend from 100 to 50k vehicles
  time_prototype.py   times the original pet_conflict_dashboard.py without changing it
  make_figures.py     turns the benchmark results into the report figures
cpp/                  C++ version (single thread + OpenMP)
  build.bat           builds cpp/build/tsa_cpu.exe
  msvc_env.bat        finds Visual Studio's compiler (both build scripts use it)
  src/                the C++ source
cuda/                 GPU version
  build.bat           builds everything into cuda/build/
  src/smoke.cu        quick test that the CUDA setup works
  src/*_gpu.cuh       the kernels (each file starts with notes on how it works)
  src/*_bench.cu      programs that check a GPU stage against C++ and time it
  src/engine_gpu.cu   chains all the GPU stages together
  src/native.cpp      the Python module (tsa_native) that exposes the C++ and GPU engines
tests/                pytest tests (the C++/GPU ones skip if those aren't built)
environment.yml       the conda environment (see Setup)
models/model_new.pt   the trained YOLO model (rotated boxes)
data/                 the video (downloaded, see Setup) and everything generated from it
results/              benchmark results + run_benchmarks.sh to rerun them all
figures/              report figures and summary tables
```

## Setup

I should warn you that I've only tested on Windows, and that while I've tested the 
environment creation I have not recreated the entire repo on a separate machine. 
Other than that, these are the requirements:

- **An NVIDIA GPU from the RTX 20 / GTX 16 series or newer** (compute
  capability 7.5+, which is the oldest CUDA 13 supports), with a recent driver.
  Run `nvidia-smi`; the top right should say `CUDA Version: 13.0` or higher. If
  it doesn't, update the driver from NVIDIA's site.
- **Visual Studio 2022 or 2026** (the free Community edition or the standalone
  Build Tools both work) with the **"Desktop development with C++"** workload.
  It's only needed for building the C++ and CUDA code.
- **Miniconda or Anaconda**, plus **Git**.

You shouldn't need to install the CUDA toolkit yourself. The conda environment
includes a CUDA compiler, and any CUDA toolkit you already have shouldn't
get in the way.

### 1. Clone and make the environment

From an Anaconda Prompt (or any terminal where `conda` works):
```powershell
git clone https://github.com/VitoValenzano/Capstone_Final.git traffic_safety_cuda
cd traffic_safety_cuda
conda env create -f environment.yml
conda activate tsa
```
This makes an environment called `tsa` with Python 3.12, PyTorch (with GPU
support), Ultralytics, OpenCV, the CUDA 13.3 compiler, CMake, Ninja and
pybind11. It's a few GB, mostly PyTorch, so it takes a while. Every command
after this assumes `tsa` is active.

### 2. Build the C++ and CUDA code

```powershell
cpp\build.bat
cuda\build.bat
```
The scripts find Visual Studio on their own (with `vswhere`, which comes with
every Visual Studio install) and use the compiler and tools from the `tsa`
environment. The kernels get compiled for whatever GPU is in the machine. The
CUDA build takes a few minutes.

The first one makes `cpp\build\tsa_cpu.exe`. The second makes the GPU test
programs and `tsa_native`, the Python module the dashboard and benchmarks use
for the C++ and GPU backends.

### 3. Make sure everything works

```powershell
cuda\build\cuda_smoke.exe      # should end with "OK"
python -m pytest -q            # runs a bunch of tests, will probably take a minute
```
If you skipped the build, the C++ and GPU tests get skipped and the Python
ones still run.

### 4. Try it

The synthetic city view doesn't need any video, so it's the quickest way to
see the whole thing working:
```powershell
python scripts/dashboard.py --synthetic 10000 --backends gpu,cpu
```
Press `]` a few times to double the vehicle count and watch the C++ and GPU
times in the side panel. See [Dashboard](#dashboard) for the rest of the keys.

### Running it on the drone footage

The trained YOLO model is at `models/model_new.pt` (YOLOv8 with
rotated boxes, trained on top-down drone footage). The video is too big for
the repo (about 1.2 GB), so it's on Dropbox:

**[Download the 4-minute intersection video](https://www.dropbox.com/scl/fo/pf1xc4c8lcyer6ox35emt/AOA2QYGmMV2NZVzdrP-FdnM?rlkey=uwzno10915u2gqg87e4wpha3v&st=7snjhyyi&dl=0)**

Save it as `data\4_min.mp4` (make the `data` folder if it isn't there). Then:
```powershell
# run YOLO + the tracker over the whole video once and save the tracks (a few minutes)
python scripts/extract_tracks.py data\4_min.mp4 --model models\model_new.pt --out data\4_min_tracks.npz
# run the analytics on them and save the PET events (also prints the estimated meters per pixel)
python scripts/run_reference.py data\4_min_tracks.npz --mpp auto --events-out data\4_min_events.csv
# draw every event on its video frame to check them by eye
python scripts/render_events.py data\4_min_tracks.npz data\4_min_events.csv --out data\4_min_events_png
# dashboard, replaying the saved tracks
python scripts/dashboard.py --tracks data\4_min_tracks.npz --backends gpu,cpu,python
# dashboard running YOLO live on the video
python scripts/dashboard.py --live --video data\4_min.mp4 --model models\model_new.pt --mpp 0.0959
```
0.0959 m/px is the scale for this video at the 1280x720 size everything runs
at. `data\4_min_tracks.npz` is also what the benchmark sweep uses for its
real-video row.

**Using a different video or model.** Any top-down video works with a YOLO
model that outputs oriented bounding boxes (OBB). The code assumes the class numbers 
of `model_new.pt`: class 0 is pedestrians (left out of TTC and the heatmaps, really 
just an artifact from my old project to be honest but training a new CV model is beyond 
the scope of this project, so we'll just ignore it) and class 2 is passenger cars (used 
to estimate the pixel-to-meter scale). If your model numbers them differently, change 
`PEDESTRIAN_CLASS` in `tsa/ttc.py` and `PASSENGER_CAR_CLASS` in `tsa/calibration.py`. For 
`--mpp` in live mode, use the scale `run_reference.py --mpp auto` prints for that video.

### A few weird things I do above and why

- **A fresh conda-forge environment instead of Anaconda's `base`.** On my
  machine, `base` couldn't load recent PyTorch because Anaconda puts an old
  Visual C++ runtime next to `python.exe`, Windows loads that one first, and
  PyTorch crashes and burns. conda-forge ships a current one.
- **CUDA 13.3 from conda, not the newest version.** NVIDIA's 13.3 install guide
  lists Visual Studio 2026 as supported while 13.4.1 doesn't. Getting it from 
  conda also means it doesn't touch any CUDA toolkit you already have (`build.bat` 
  will give CMake the conda one).
- **PyTorch has its own CUDA runtime**, so it doesn't care which CUDA compiler
  is installed. Only the GPU driver matters for it.
- **The programs have the CUDA runtime built in** (static linking), so they
  run from any terminal, not just one with `tsa` active.

## Basic Pipeline

```
video -> YOLO -> tracker -> tracks -> pixels to meters -> kinematics -> PET (crossing conflicts)
                                                                     -> TTC (rear-end conflicts)
                                                                     -> heatmaps
```
Detection and analytics are split up by saving the tracks to a file. That way
the Python, C++ and GPU versions can all be timed on the same input,
and simulated traffic (we'll get there) goes through exactly the same code as 
the real video for simplicity.

Every frame, each backend does four things:
1. **Kinematics:** smooth each vehicle's recent positions and get its velocity
   and acceleration.
2. **PET:** find vehicles whose paths crossed in the last few seconds.
3. **TTC:** find vehicles closing in on the one in front of them.
4. **Heatmaps:** add each vehicle's footprint to a map of where traffic spends
   time and how fast it moves there.

## Design choices

**Tracks are stored as one array per field** (`x[]`, `y[]`, ...) instead of a
list of objects. This is called structure of arrays, and it's the layout the
GPU takes: thread 0 reads `x[0]`, thread 1 reads `x[1]` and so on.

**Smooth before taking derivatives.** Detector boxes jitter. If
you take the difference between two frames directly, the jitter can turn
into fake speed. So each track's last 15 positions
(half a second) get fit with a curve using the real timestamps
so that dropped frames don't break it, and the speed comes from that curve. This is
a Savitzky–Golay smoothing filter that only looks backwards, so it adds no delay. A
track only counts as "valid" once it has enough points, and PET ignores tracks
until then.

**PET is the main metric, with TTC for rear-end conflicts.** My proposal said
TTC, but I've since changed my mind. PET is the better fit for an intersection because:
- PET doesn't need to predict where vehicles are going, so it works for
  turning vehicles. TTC assumes straight lines.
- PET is a time, so it doesn't even need the pixel-to-meter scale to figure out real-world distance.
- For two crossing vehicles, TTC is basically worthless unless they're on an exact
  collision course.

PET doesn't work for one car following another, though, because there it's purely the
gap between them that matters. So conflicts are sorted by the angle between the two
vehicles' directions

PET is checked as the video plays. Every frame, each moving vehicle adds
one path segment (from its last position to its current one), and that
segment gets tested against the other vehicles' segments from the last 5
seconds. Each pair of vehicles gets one event per encounter, keeping the
smallest PET.

**Filters for the real video.** 300 frames of real video gave
16 events and none of them were real. Not great. I checked every one of these against
rendered frames.
- Class-agnostic NMS when running YOLO. By default Ultralytics removes
  overlapping boxes separately for each class, so one vehicle could be
  detected as both a "car" and a "van". That made two overlapping tracks whose
  jittery paths kept crossing each other.
- A 2 m/s speed filter. Over half the vehicles are stopped at any moment, and
  their jitter traces tiny zig-zags that "cross". This also gets rid of false
  detections on light poles and a rooftop AC unit, which creep along at under
  1 m/s.
- A 10 px border filter. A vehicle that's half out of the frame has a cut-off
  box, so its center shifts sideways and makes fake crossings.
- Meters per pixel from car sizes (`--mpp auto`): the median length of
  passenger-car boxes compared to a typical 4.6 m car. Cars and vans agree
  within 5%, and it comes out to 0.096 m/px on `4_min.mp4`.

## Synthetic/Simulated traffic (`tsa/synth.py`)

One intersection only ever has a few dozen vehicles in it, so to put some actual strain on the system I needed to simulate a larger traffic system. The generator makes a normal tracks table such that it can use the same code as the
real video. Every position gets a bit of random noise (5 cm) to act like
detector jitter.

There are two kinds:
- **Scenarios with known answers.** A handful of vehicles set up so I know the
  right answer ahead of time. `scenario_basic` has crossings with a PET of
  exactly 1.0 s, 3.0 s and 0.6 s, plus two cars following each other that
  shouldn't count as a crossing. `scenario_rear_end` has a follower closing in
  on a slower car and on a stopped one (known smallest TTC), plus look-alikes
  that shouldn't count: a car passing in the next lane over and two cars
  driving straight at each other. The tests check that every backend has consistent results.
- **A city grid for scaling** (`random_grid`). Vehicles drive straight along
  a grid of roads with 100 m blocks, both directions on every road, each in its
  own lane, at 8 to 15 m/s. So they run into both crossing traffic at the
  intersections and cars in front of them.

The city physically scales as you add vehicles, maintaining about
8 vehicles per block, so the density stays realistic. 50,000 vehicles end up
on an 8 km × 8 km grid. If you packed 50k cars into one intersection, every car
would be inside every other car which wouldn't make for a very helpful test.

The dashboard's synthetic view uses a streaming version (`GridStream`) that
makes one frame at a time and runs forever. A car that drives off one edge
comes back on the other side with a new track ID, so it doesn't look like it
teleported across the whole map.

## C++ version (`cpp/`)

Same algorithms as the Python version.

Python does the preprocessing once and writes a binary file with a 32-byte header and then one raw array per column. Every version reads the same bytes so we're comparing apples to apples.

Tracker IDs keep growing and have big
gaps. Each ID gets mapped to a small reusable index (a slot), and all per-vehicle
data lives in flat arrays indexed by slot. On the GPU, one slot = one thread.

Each vehicle has a fixed-size ring buffer
of its last 5 s of segments.

The intersection test checks a fraction
against 0 and 1. Instead of dividing first, it compares the top and bottom of
the fraction directly, and only divides for real hits.

New segments are tested in parallel
with OpenMP. Each thread collects its hits separately before they're sorted and
recorded in order, so that any number of threads give identical results.

Checked against Python: same events on everything I tested (synthetic
scenario, up to 200 vehicles of synthetic traffic, and the whole real video),
with PET.

**Timing** (i7-12700F, 20 threads; median ms per frame for kinematics + PET,
brute-force version):

| input | vehicles | Python | C++ 1 thread | C++ 20 threads |
|---|---:|---:|---:|---:|
| 4_min.mp4 | 26 | 1.75 | 0.020 | 0.028 |
| synthetic | 200 | 198 | 22.8 | 2.9 |
| synthetic | 1,600 | – | 1,407 | 152 |

- Checking every pair of segments (brute force) grows with the square of the
  vehicle count. At 1,600 vehicles even 20 threads only manage about 6.5 fps.
  Which is where the GPU, and then the spatial grid, come in.

## GPU version

Each stage has its own kernel file with notes at the top explaining how it
works. Here's the idea behind each one. Everything runs in float, since my GPU
does double math at 1/64 the speed.

### Kinematics (`cuda/src/kinematics_gpu.cuh`)

One thread per vehicle. Each vehicle shows up once per frame, so each thread
owns its vehicle's history and nothing needs atomics.

- The CPU does the ID lookups because looking up an ID in a
  hash table is cheap on the CPU, so only the slot numbers get sent to the GPU.
- Positions get shifted to be relative to the newest point before summing otherwise big
  coordinates like 10,000 m lose their decimals due to using float. Timestamps unforetunately have to stay in double because floats just don't have the room after a few minutes. Don't ask me how I found out.

### PET, brute force (`cuda/src/pet_gpu.cuh`)

This runs right after kinematics on the same stream and uses its results
straight from GPU memory. Only the hits get copied back. Three steps per frame:

1. Build: one thread per vehicle makes its new segment, if the vehicle is
   valid and moving at least 2 m/s.
2. Compact: a prefix sum gives each kept segment its position in the
   segment store. Using a scan instead of an atomic counter keeps the order the
   same as in C++, so results are identical from run to run.
3. Test: each block loads 128 new segments into shared memory, then every
   thread tests one stored segment against all 128. This way each stored
   segment is read from slow global memory once per block instead of once per
   pair. Hits are rare and get added to a list with `atomicAdd`.

Segments are stored by frame instead of by vehicle. All segments from one
frame expire at the same time, so removing old ones is just moving a pointer.

### PET with a spatial grid

Almost all pairs of segments are far apart, so most of the brute-force work is
wasted. The grid version only tests segments that share a grid cell, and it's
in both C++ and CUDA so the comparison is fair. It gives the EXACT same
events as brute force.

- Each frame adds a few new segments
  but about 150 times as many are stored. The grid is rebuilt every frame from
  just the new ones, and every stored segment looks up the cells it touches.
- Segment length is basically irrelevant. A segment goes into every cell its
  bounding box covers. Two segments that cross share a point, so they always
  meet in some cell. Each pair is only tested in one specific cell, so pairs
  don't get tested twice.

At 4,000 vehicles the grid is 440× faster than brute force on the CPU and 60×
faster on the GPU. Cell size barely matters between 1 and 8 m.

![PET brute force vs spatial grid on CPU and GPU](figures/fig4_algorithm_vs_hardware.png)

### Rear-end TTC (`cuda/src/ttc_gpu.cuh`)

PET can't see tailgating, because cars in the same lane never cross paths. TTC
covers that: A pair only counts if:
- both vehicles with motion in threshold(acceleration
  under 8 m/s²; otherwise I assumed the track jumped);
- the follower is moving, the leader is in front, and the boxes don't already
  overlap (overlapping boxes in one lane usually means one vehicle detected twice);
- they're in the same lane;
- they're closing in, TTC is 3 s or less, and the leader is going the same way
  or is stopped.

My first version, with fixed car
sizes and the lane only checked from the follower's side, gave 141 events in
4 minutes. Drawing them on the video showed they were almost all fake:
- trucks and their trailers detected as two vehicles;
- boxes near lamp posts and tiny false detections;
- a car parked at the curb on a curve that every turning car briefly "aims at".

Each rule is in response to one of those specific cases. With them there are 48 events, 10 under 1.5 s,
and 18 of the 20 lowest are real close following, mostly cars coming up on a
slowing queue.

On the GPU, TTC uses a grid of points (one per vehicle). Each vehicle searches
a radius that's guaranteed to include every pair that could count. That radius
depends on the fastest vehicle in the frame, which the GPU finds with
`atomicMax`.

### Heatmaps (`cuda/src/heatmap_gpu.cuh`)

Every frame, each vehicle's box gets painted onto a grid of cells in meters.
There are three layers: occupancy (where traffic spends time), and moving time
and speed × time, which together give the average speed in each cell.

![Heatmap of the real video](figures/heatmap_4_min.jpg)
*Top: where traffic spends time (queues at the stop lines light up). Bottom: average speed, fast through traffic and slow turns and queues.*

The tricky part on the GPU is that lots of vehicles can cover the same cell, so
lots of threads want to write to the same spot. I built two versions that make
the exact same grid, to compare the two usual ways of handling that:

1. **Atomics.** One warp (32 threads) per vehicle. The threads go through the
   cells around the vehicle and `atomicAdd` into every cell its box covers. Simple,
   and no sorting needed, but vehicles that overlap (like cars in a queue) fight
   over the same cells.
2. **Tile ownership.** The grid gets cut into 32 × 32 cell tiles and each tile
   is owned by one block for the frame, so nobody else writes to it and no
   atomics are needed on the grid. The catch is the vehicles have to be sorted
   into tiles first, which takes three extra kernels.

The atomics version won. Even after I made the tile version only load a cell
when a vehicle actually covers it (2–3× faster), sorting the vehicles cost more
than the atomics it saved. At this traffic density there just isn't much
fighting over cells. At 50,000 vehicles with 1 m cells, kinematics plus the
atomics heatmap take 0.8 ms per frame, against 11.1 ms for C++ on 20 threads.

Atomics happen in a random order, but within one frame every vehicle adds the
same amount to a cell, so the order doesn't change the total. The occupancy
layer matches C++ exactly when run in double.

### How the GPU stages fit together (`cuda/src/engine_gpu.cu`)

All four stages run one after another on the same CUDA stream. Each frame is
uploaded once, and only the velocities and the event lists come back.
The Python module (`native.cpp`) is built with the normal C++ compiler and talks
to the GPU code through a small interface, and it lets go of Python's lock
while a frame runs.

![Time per stage](figures/fig3_stages.png)

### Checking the GPU against C++

Every GPU stage has a bench program that runs it next to C++ on the same frames
and compares everything:
- double: same events as C++ everywhere;
- float: same events up to 4,000 vehicles. Beyond that, one or two events
  out of tens of thousands differ, always ones sitting right on a threshold

## Dashboard

`scripts/dashboard.py` shows the video with everything drawn on top, plus a
side panel with timings.

**Three modes:**
- Live: runs YOLO + the tracker on the video frame by frame.
- Replay: uses a saved tracks file, so it's the same input as the benchmarks.
- Synthetic (`--synthetic N`): a top-down view of a made-up city grid with N
  vehicles, to show the GPU pulling ahead as N grows.

Vehicle boxes are colored by speed (or gray if the speed isn't known yet),
trails, PET conflict points (red under 1.5s to represent a mor esevere incident), rear-end pairs as arrows with
their TTC, and the heatmap. The side panel shows each backend's time per frame,
the time per stage, and any recent events.

**Keys:** `Space` pause, `h` heatmap (off / occupancy / speed), `t` trails,
`l` labels, `b` switch backend shown in the panel, `s` screenshot, `q` quit.
In the synthetic view: left click zooms in, right click zooms out, `f` fits the
whole grid, and `[` / `]` halve / double the number of vehicles.

You can optionally list the backend(s) you want(`--backends gpu,cpu,python`). They all run
on every frame, the first one drives the overlay, and all of them show up in the
timing panel. The tests check that they all find the same events.

**Live on `4_min.mp4`:** about 30 fps. YOLO + tracking take about 17 ms per
frame, decoding about 9 ms, drawing about 5 ms, and the analytics under 1 ms.
So the object detection/tracking is really what determines the frame rate.

![Live pipeline by stage](figures/fig7_live_pipeline.png)

## Benchmarks and figures

To rerun every benchmark under the same conditions, one at a time (about an
hour, most of it the original prototype and Python). Run this from Git Bash
with `tsa` active. The synthetic sweep works on any machine. The real-video and
live runs need the video (see Setup) and the prototype run needs the original
`pet_conflict_dashboard.py`. Each one gets skipped if its files aren't given:
```sh
VIDEO=data/4_min.mp4 MODEL=models/model_new.pt MPP=0.0959 \
PROTOTYPE=path/to/pet_conflict_dashboard.py sh results/run_benchmarks.sh
python scripts/make_figures.py
```
The real-video row of the sweep uses `data/4_min_tracks.npz`, which you make
with `extract_tracks.py` (see Setup), or pick another file with `sweep.py --real`. The results and figures in `results/` and
`figures/` are from my machine (RTX 3070, i7-12700F), so yours will differ.
- **`sweep.py`** runs every backend on the same frames: Python, C++ on 1 and on
  all threads, and the GPU in float and double, each with the grid and (up to a
  size limit) brute-force PET. The synthetic runs fill up 5 s of history first,
  then time 90 frames. The GPU is also run "paced", one frame every 33 ms like a
  real camera.
- **The live pipeline** is timed with the dashboard in headless mode for 1,800
  frames.
- **`time_prototype.py`** runs the original `pet_conflict_dashboard.py` without
  changing it. It just turns off the window and printing and times each frame.
  I stopped it after 25 minutes.

| Figure | Shows |
|---|---|
| fig1_scaling | time per frame vs number of vehicles, with the crossover marked |
| fig2_speedup | how much faster the GPU is than C++ and Python |
| fig3_stages | time per stage (kinematics, PET, TTC, heatmap) |
| fig4_algorithm_vs_hardware | PET brute force vs the grid, on CPU and GPU |
| fig5_gpu_pacing | the GPU back to back vs at camera speed |
| fig6_real_video_backends | every backend on the real video |
| fig7_live_pipeline | the live pipeline broken down by stage |
| fig8_before_after | the original prototype vs the new pipeline |
| fig9_locked_clocks | the GPU with normal vs locked clock speeds |

**Results** (all the numbers are in `figures/summary.md`):
- Crossover: the GPU beats C++ on 20 threads from about 380 vehicles.
  At 50k it's 15× faster than 20 threads and 56× faster than 1 thread (3.1 ms
  vs 45.6 and 170 ms). C++ on 20 threads can't keep up with 30 fps past about
  37,000 vehicles.

![Time per frame vs vehicle count](figures/fig1_scaling.png)

![GPU speedup](figures/fig2_speedup.png)

- Python vs C++: with the same algorithm, C++ on one thread is about 9–11×
  faster than Python.
- The algorithm matters more than the hardware. At 1,000 vehicles, the grid
  makes PET 320× faster on a single CPU thread (508 ms down to 1.6 ms). The GPU
  running brute force is slower than 20-thread C++ running the grid at every
  size I measured.
- At a real intersection the CPU wins: about 26 vehicles per frame takes
  43 µs in C++, 250 µs on the GPU, and 3 ms in Python. The GPU has a fixed cost
  per frame (copying data, launching kernels, waiting for results) that's bigger
  than the whole C++ computation.

![Every backend on the real video](figures/fig6_real_video_backends.png)

- The GPU slows down when it's idle. The same GPU work takes 4–8× longer
  when frames come in at camera pace instead of back to back. Locking the GPU's
  clock speed showed about half of that is the GPU lowering its clock between
  frames, and the other half is overhead outside the kernels (copies, launches
  and waiting on results).

![GPU back to back vs camera pace](figures/fig5_gpu_pacing.png)

![GPU with normal vs locked clocks](figures/fig9_locked_clocks.png)

- Live pipeline: 30–32 fps, limited by YOLO.
- Before and after: the original prototype starts at about 0.24 s per frame
  and gets to 3.1 s per frame after 27 s of video (it never drops old tracks,
  and had 119 by then). That's about 90× slower than the new pipeline at
  that point, and still getting worse.

![Original prototype vs new pipeline](figures/fig8_before_after.png)

- Accuracy: all backends find the same number of events up to 10k vehicles.
  At 20k and 50k, the float GPU is off by one TTC event that sits right on the
  3 s cutoff.

## Conclusion

The new pipeline runs the real video at about 30 fps and finds PET and rear-end TTC conflicts 
every frame, with the Python, C++ and GPU versions conistently agreeing on events. The GPU part 
works and scales well, about 15× faster than 20-thread C++ at 50,000 vehicles, but
my initial thought that hardware acceleration with CUDA would help was generally incorrect at 
the single intersection I was working with. With a few dozen vehicles, the GPU's fixed cost per 
frame causes it to be completely outdone by the standard C++ code, and detection is what limits the frame rate anyway at that level anyway. The GPU approach does pay off at massive scales with thousands of vehicles at once.

## Disclosure of AI Usage

The assistance of generative AI was used in this project in the following tasks

- File hierarchy organization & associated naming conventions
- UI style design
- Documenting setup instructions & markdown formatting
- Assistance with design of test scripts & data formatting
- Proof reading technical explanations for correctness
- Assistance with creation of code, filters, etc. to sort out object detection/tracking issues outside the scope of the project, and associated documentation 
- Assistance with transcribing code between languages
- Assistance with creation of scripts for generating graphs & maps from results for visualization purposes
- Occasional help with general debugging
