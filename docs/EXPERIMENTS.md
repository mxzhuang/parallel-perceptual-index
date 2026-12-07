# Experiments

One command sets up the environment, builds and checks the program, fetches the data, runs
every experiment, and packs the results:

```bash
bash run_all.sh            # full campaign
bash run_all.sh --quick    # smoke test of a few minutes (bundled images, no downloads)
bash run_all.sh --help
```

Requirements: Linux, `g++` (C++17, OpenMP), `make`, `python3`, `git`, and `curl` or `wget`.
No root access is needed. The script adapts to the number of CPUs and can be run again at any
time: measurements that already have a report are kept, only missing ones are run.

The result is a single archive, `results/pi-results-<hostname>-<YYYYmmdd-HHMMSS>.tar.gz`, with
CSV files, raw reports, logs, the machine description, figures and tables. Datasets and model
files are never included.

**Time.** The full campaign is long. It measures ten images at two sizes instead of one, and
launches every configuration several times, which by the forecast makes it seven to eight
times as long as a campaign on one image with one launch per configuration: plan for 6 to 10
hours on a workstation with about 20 threads, and more on slower cores or with fewer threads, plus
the downloads (about 1.5 GB). These figures are forecasts, not measurements. The strong
scaling (E2) and the throughput over complete sets (E6) take most of the time. The forecast
for the machine at hand, per experiment, is printed before the experiments start and stored
in `experiment_plan.json`. Run the campaign on a machine that is otherwise idle.

## Design in brief

- **Inputs are super-resolution outputs.** The Perceptual Index scores the output of a
  super-resolution method, so the timing experiments run on such outputs, not on original
  images: x4 bicubic outputs generated here from the DIV2K validation set.
- **Several images, two sizes.** The scaling inputs are the first ten images of that set
  (`--scaling-images N`), each as a 1080x800 centre crop (size class `crop1080x800`) and as
  the complete 2K image (`full2k`). Results are reported per image and, per size class, as
  the median across images with the smallest and the largest value.
- **Several launches.** A configuration is started several times as separate processes, and
  inside each process the image is evaluated several times. The speed of a process can
  settle at a different level from one start to the next, which repetitions inside one
  process cannot show.
- **Complete test sets.** Throughput is measured over the complete x4 bicubic set of every
  test set that is available, and the image-level strategies are measured from one thread to
  all threads over one complete set.
- **Pinned threads, local disk.** Threads are pinned (see the protocol below). The script
  warns when the data directory is on a network file system; `--data-dir DIR` moves it.

## Useful options

| Option | Effect |
|---|---|
| `--only E2,E3` | run only the listed experiments (E1 to E8) |
| `--threads-max N` | never use more than N threads |
| `--scaling-images N` | number of images used as fixed inputs, each at both sizes (default 10) |
| `--reps N` | evaluations inside one launch of a single-image configuration (default 5) |
| `--launches N` | launches of every configuration of E1, E3, E4, E5 (default 3) |
| `--e2-launches N` | launches of every configuration of E2 (default 2) |
| `--e6-images N` | use only the first N images of every set in E6 (default: complete sets) |
| `--e6-reps N` | launches of every throughput configuration of E6 (default 3) |
| `--skip-faithful` | leave out the faithful sequential variant in E1 (minutes per launch) |
| `--div2k-subset N` | keep and use only the first N DIV2K validation images |
| `--skip-optional-data` | download DIV2K only |
| `--offline` | no downloads; use what is in the data directory and the bundled test images |
| `--data-dir DIR` | where datasets and inputs are kept (default `data/`); use a local disk |
| `--no-pyiqa` | never run the pyiqa comparison of E8 |
| `--with-pyiqa` | run the pyiqa comparison without the CUDA extension too, and also on the CPU |
| `--with-reference [N]` | compare with the official code under Octave on N images per set (default 2) |
| `--with-perf` | `perf` profile of the sequential baseline |
| `--machine-id NAME` | label of the machine in tables and figures (default: host name) |
| `--force` | repeat measurements that already have a report |

Options that reduce the campaign (`--scaling-images`, `--launches`, `--e2-launches`, `--reps`,
`--e6-images`, `--e6-reps`, `--div2k-subset`) are recorded in `run_info.json` and
`experiment_plan.json`; results taken with them are not the default design.

## Stages

1. **Environment.** Checks the tools, creates `.venv` with numpy, scipy, pillow and matplotlib
   (falls back to `pip install --user`), installs `gdown` into `.venv` for the Google Drive
   download (the run continues without it), and records the machine in `machine/`.
2. **Models.** `tools/fetch_models.sh`, skipped when `models/*.bin` exist.
3. **Build and check.** `make`, then `make check`. A failed check does not stop the run; it is
   flagged in the summary and by a `CHECK_FAILED.txt` file in the archive. `--quick` runs the
   same steps with the short list of parallel configurations.
4. **Data.** `tools/fetch_data.sh` (see below), then the check of the file system that holds
   the data.
5. **Experiments.** `tools/run_experiments.py` (E1 to E7), then the optional hooks: the
   official-code reference, the CUDA extension, pyiqa, perf.
6. **Summaries.** `tools/summarize_results.py` writes `csv/` and `summary.txt`.
7. **Figures and tables.** `tools/plot_results.py` writes `figures/*.pdf` and `tables/*.tex`.
   A figure that cannot be drawn is reported and never stops the run.
8. **Archive.**

Warnings (data on a network file system, synthetic inputs, fewer scaling images than asked
for) are printed when they arise, repeated in `RUN_SUMMARY.txt` and stored in `run_info.json`.

## Data

`tools/fetch_data.sh` fills the untracked data directory and can be run on its own.

| Item | Source | Required |
|---|---|---|
| DIV2K validation HR (100 images, about 450 MB) | `data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip` | yes, with fallback |
| Set5, Set14, BSD100, Urban100 (HR) | Hugging Face `eugenesiow/<set>`; fallback: GitHub `jbhuang0604/SelfExSR` (x4 HR crops) | no |
| PIRM 2018 image sets | Dropbox archive linked from GitHub `roimehrez/PIRM2018` | no |
| PIRM 2018 baseline outputs (EDSR, EnhanceNet, CX) | `pirm2018.org`, linked from `pirm.github.io`; the link has answered 404 since the domain became another site (no copy in the Internet Archive), so this item is normally skipped | no |
| ESRGAN outputs | one sample image in GitHub `xinntao/ESRGAN`; the complete result sets are in a Google Drive folder, fetched with `gdown` | no |

Every optional item that cannot be fetched is skipped and listed with its reason in
`data_status.tsv`. The Google Drive folder needs the `gdown` package, which `run_all.sh`
installs; `gdown` refuses folders with more than 50 files, in which case the folder is
skipped and can be unpacked by hand into `data/sr/<set>/ESRGAN/`. Archives found inside the
downloaded folder are unpacked. The folder holds `<Method>/<Set>_<Method>.zip`; each is placed
in `data/sr/<set>/<Method>/` under the set names used here (BSDS100 -> BSD100, PIRM_val ->
pirm_validation_original, PIRM_test -> pirm_test_original). On 2026-11-29 that gave ESRGAN on
all seven sets, EnhanceNet on all but DIV2K, SRGAN on Set5, Set14 and BSD100, and CX on the
PIRM test set; EnhanceNet and CX on the PIRM sets stand in for the missing PIRM baselines. Left
out: `LR` (the low-resolution inputs, not outputs) and OST300 and DIV2K test (no HR images).

Layout: `data/hr/<set>/` holds originals, `data/sr/<set>/<method>/` holds the images that are
scored. Results of other super-resolution methods can be added by hand as
`data/sr/<set>/<method>/*.png`; E7 scores every such directory.

**Bicubic x4 outputs.** For every HR set `tools/make_inputs.py bicubic` produces
`data/sr/<set>/bicubic_x4/`: the image is cropped (top-left) to a multiple of 4, reduced by 4
and enlarged by 4 with Pillow's `Image.resize(..., Image.BICUBIC)` on 8-bit RGB. This is not
MATLAB's `imresize`; scores differ slightly from numbers published for MATLAB-generated
bicubic images.

**Fixed inputs.** `tools/make_inputs.py inputs` takes the first N images (name order) of
`data/sr/div2k_val/bicubic_x4/` and writes each of them twice into `data/inputs/`:

| id | size class | content |
|---|---|---|
| `crop1080x800_<stem>` | `crop1080x800` | 1080x800 (width x height) centre crop |
| `full2k_<stem>` | `full2k` | the complete image |

`<stem>` is the file name without its extension, for example `0801`. An image smaller than
the crop is passed over and the next one is taken. `data/inputs/manifest.json` lists the
inputs in the order crop and full image of image 1, crop and full image of image 2, and so
on; each entry has `id`, `path`, `width`, `height`, `source`, `size_class` and `image`.
Files of an earlier layout or of a longer list are removed from `data/inputs/`.

Without DIV2K the run still completes: the inputs are replaced by synthetic stand-ins of the
same sizes (x4 bicubic versions of the bundled test images, mirror-tiled; at most five), and
the image sets that are present are used. The manifest records this, and the run summary
carries a warning, because such a run tests the pipeline but is not the experiment design.
With `--quick` the inputs are two bundled images, each as a 320x240 crop (`quick_crop`) and
complete (`quick_full`), listed in `manifest_quick.json`.

## Measurement protocol

- Every number comes from the file that `pi_eval --report` writes; nothing is read from the
  screen. All runs use the PIRM protocol (`--pirm`: Y channel, 4-pixel border removed).
- **Launches and evaluations.** A launch is one process. A single-image configuration is
  launched L times (3 for E1, E3, E4, E5; 2 for E2). Inside a launch the image is evaluated
  R times (5) after `--warmup`, and the report has one line per evaluation. Launches are
  interleaved: every configuration of an experiment runs once before any runs a second
  time, so that a slow drift of the machine does not fall on one configuration. Exceptions:
  the faithful variant (one evaluation per launch, no warm-up) and the load-balance runs of
  E4 (no warm-up, because the counters accumulate over everything the process evaluates).
- **Statistics.** The value of a launch is the median over its evaluations. The CSV files
  give the median, minimum and maximum of these values over the launches, and the number of
  launches. Across images, `E2_by_size.csv` gives the median, minimum and maximum of the
  per-image values.
- Throughput runs (E6) are whole-process measurements; each configuration is launched 3 times.
- Threads are pinned: `OMP_PROC_BIND=close OMP_PLACES=cores` for single-image runs and
  `OMP_PROC_BIND=spread,close OMP_PLACES=cores` for image-set runs, so that images are spread
  over the machine and the threads of one image stay on neighbouring cores. The environment of
  each run is stored in its `.meta.json` file. `--no-pin` turns pinning off.
- Speedup is the median wall time of the sequential baseline (`pi_eval_seq`, built without
  OpenMP) on the same input and machine, divided by the median wall time of the configuration.
  Efficiency is speedup divided by the thread count.
- The sequential binary does not read the OpenMP environment, so it is pinned with `taskset`
  to one CPU of the fastest core. Unpinned, it could migrate during a run.
- Thread counts: powers of two up to the number of usable CPUs, that number itself, and the
  number of physical cores when hyper-threading is detected.
- Hybrid processors (performance and efficiency cores, detected from the maximum frequency
  that cpufreq reports per core) get three adjustments. The places are listed explicitly with
  the fastest cores first, so T threads always run on the T fastest cores. The number of fast
  cores is added to the thread counts. E1 also times the baseline on one of the slowest cores
  (variant `baseline_slow_core`). The ablations (E3) and the load-balance runs (E4) use the
  fast cores alone as their second thread count, so that one set of runs is free of the
  imbalance that unequal cores cause by themselves. On such a machine the speedup at full thread count cannot
  reach the thread count: with f fast cores, s slow cores and a slow core taking r times as
  long as a fast one for the baseline, the capacity is f + s / r fast-core equivalents.
- **Storage.** Image decoding is part of the throughput numbers. `machine/filesystem.txt`
  records the file systems of the data, program and results directories, and the run warns
  when the data directory is on a network file system (NFS, CIFS, Lustre and similar).

## Experiments

| | What | Inputs | Runs |
|---|---|---|---|
| E1 | Cost breakdown | first image, 1080x800 | per-module time of the sequential baseline and of the faithful variant |
| E2 | Strong scaling | every input: N images x 2 sizes | sequential baseline, and modes `naive`, `intra`, `graph` over the thread sweep: wall time, module times, speedup, efficiency |
| E3 | Ablations | first image, both sizes | each design switch against the default, at the maximum thread count and at half of it, for `intra` and `graph`: `--m2-sched`, `--m7-sched`, `--m4-level`, `--m5-gather` (with peak memory), `--m6-ssim`, `--rf-sum`, `--m1`, `--light` |
| E4 | Load balance | first image, both sizes | `--balance`: per-thread busy time of the M2, M6 and M7 loops under each schedule, at the maximum thread count and, with hyper-threading, at one thread per physical core (on a hybrid processor: the fast cores alone) |
| E5 | Task trace | first image, both sizes | `--trace` for `intra` and `graph` at the maximum thread count and, with hyper-threading or a hybrid processor, at the second thread count of E4 (Gantt chart) |
| E6 | Throughput | complete image sets | two parts, described below |
| E7 | Real data | every image set and method | `tests/check_parallel.py --quick --pirm` on dataset images, and the PI of every image set and method |
| E8 | Optional | first images of the manifest | CUDA extension, pyiqa, perf (below) |

**E6, strong scaling of the image-level strategies.** Over one complete set, for every
thread count T of the sweep and without prefetching:

| Strategy | Mode | Images at a time | Threads per image |
|---|---|---|---|
| `per_image`: one image per thread | `intra` | T | 1 |
| `in_image`: all threads inside one image | `graph` | 1 | T |
| `in_image` | `intra` | 1 | T |
| `hybrid` (T even and at least 4) | `intra` | T / 2 | 2 |

With one thread the strategies of a mode coincide, so one measurement per mode serves as
their common starting point. The sequential baseline (`pi_eval_seq`) is run over the same
set. The set is a PIRM test set when one is available, else the 100-image set with the
smallest images, else the set with the most images; `experiment_plan.json` records the
choice. This part runs first, so an interrupted campaign still has it.

**E6, strategy matrix on complete sets.** At the maximum thread count, over the complete x4
bicubic set of every test set that is present with at least two images (DIV2K validation,
PIRM validation and test, Set5, Set14, BSD100, Urban100, in this order): one image per
thread, all threads inside one image (`intra`, `graph`), hybrids with T/2, T/4, T/8 and T/16
images at a time and either version inside an image (`intra`, `graph`), each with and without
`--prefetch`; and `--rf-order image` against `tree`.
Images per second and peak memory are reported per set. A set with fewer images than
threads (Set5, Set14) cannot keep every worker busy; its numbers show that.

**E7** scores `bicubic_x4`, the originals (method `HR`) and every published result that was
fetched or added by hand, for each set.

**E8, CUDA extension.** `cuda/run_experiments.sh`, when a `cuda/` directory, `nvcc` and a GPU
exist (`nvcc` is also looked for in `$CUDA_HOME/bin`, `$CUDA_PATH/bin` and
`/usr/local/cuda/bin`, where rented images often keep it off `PATH`): the first 3 images of the manifest at both sizes, for all CPU threads and for one,
3 launches of 5 evaluations each. Each report holds the time of every stage (CPU stages,
upload, each kernel group, download), the end-to-end time, and the time of the same two
modules on the CPU with the same number of threads. The end-to-end time of the OpenMP
versions on the same inputs is in `E2_per_image.csv` under the same input ids.

**E8, pyiqa.** After a successful CUDA stage the PI of the pyiqa package (IQA-PyTorch) is
timed on the GPU of the same machine, on the first image at both sizes: one warm-up call,
then 3 timed calls with `torch.cuda.synchronize()` around the timed region. A timed call is
`metric(path)`: decoding, transfer to the device and the score. `--with-pyiqa` runs the
comparison without the CUDA extension as well and adds a timing on the CPU; `--no-pyiqa`
turns it off. Installing pyiqa pulls in PyTorch (a download of a few GB); it goes into
`.venv` only. pyiqa also pulls in `opencv-python`, whose `cv2` needs `libGL.so.1`; container
images often lack it, and then `opencv-python-headless` is installed in its place.
Other processes on the GPU make these times unusable: `nvidia-smi` is recorded before and after
E8 (`machine/gpu_before_e8.txt`, `gpu_after_e8.txt`), and a warning is written when the GPU is
busy (utilization above 5% or any compute process). pyiqa uses its own MATLAB-compatible resizing and colour conversion, so its PI
is close to, not identical with, the value of `pi_eval`.

**Official-code reference on dataset images** (`--with-reference [N]`, off by default).
`make check` compares the sequential baseline with outputs of the official code run in
MATLAB R2026b on seven calibration images (`reference/matlab_reference.txt`; the earlier GNU
Octave 8.4 values stay in `reference/octave_reference.txt`). This hook does the same on the
first N images (default 2) of Set5, Set14 and BSD100: `tools/reference_check.py` prepares
the official code under GNU Octave (`reference/setup_octave.sh`, inside the data directory),
converts the images as the PIRM evaluation script does (Y channel, 4-pixel border removed),
runs `reference/run_reference.m` and `pi_eval_seq --dump` on the same files, and compares
them with `tests/compare.py`. An image passes when its PI differs from the official code by
at most 1e-4. The hook needs `octave` with the image and signal packages and `mkoctfile`;
without them it is skipped and the summary says why. The official code takes two to three
minutes per image under Octave. `reference/octave_reference.txt` and `models/` are never
written.

Known limit of this hook: GNU Octave is not a bit-exact stand-in for MATLAB here. A run of
the official code under MATLAB R2026b showed two differences. Octave's `rgb2ycbcr` rounds
exact .5 ties up where MATLAB (and `pi_eval`) round down, and in flat image areas the NIQE
of the official code depends on how `imfilter` rounds, which differs between MATLAB and
Octave; `pi_eval` follows MATLAB's order of operations. A mismatch reported by this hook on
an image with clipped, flat areas is therefore not by itself a defect of the C++ code. Ma
and the forest outputs are identical to MATLAB on the seven test images. On a sample of 240
dataset images Ma is identical on 239; the exception, Set5 SRGAN woman, takes the other branch
at one split of a tree in forest 1.

**Checks over the whole campaign** (always on, written by `tools/summarize_results.py`).
`pi_consistency.csv`: every image must get one PI value in all runs, whatever the version,
thread count, schedule or launch; the faithful variant and the control switch
`--rf-sum reduction` are compared with the other runs separately. `load_check.csv`: for
every run, the CPU time that other processes used while it ran (busy time of the whole
machine minus the run's own, in CPUs), from `/proc/stat`; `summary.txt` names the runs
above 5% of the machine, which should be repeated on an idle machine (`--force` with
`--only`).

`tools/run_experiments.py` can also be called directly, for example
`python3 tools/run_experiments.py --results results/run-$(hostname -s) --only E3 --launches 5`.

## What the campaign covers, and what it does not

| Planned item | Experiment | Output |
|---|---|---|
| Scores on the PIRM validation and test sets, Set5, Set14, BSD100, Urban100 and DIV2K validation, for x4 bicubic outputs and published results | E7 | `E7_dataset_pi.csv`, `E7_image_scores.csv`, `tab_dataset_pi` |
| Cost breakdown per module, faithful and optimized sequential versions | E1 | `E1_cost_breakdown.csv`, `fig_cost_breakdown`, `tab_cost_breakdown` |
| Speedup, efficiency and strong scaling from one thread to all cores: naive, modules in sequence, task graph | E2 | `E2_per_image.csv`, `E2_by_size.csv`, `E2_scaling.csv`, `fig_speedup_<size>`, `fig_efficiency_<size>`, `tab_scaling_<size>` |
| The same for the image-level strategies: one image per thread, all threads inside one image, hybrid | E6, strong scaling | `E6_scaling.csv`, `fig_throughput_scaling_<set>`, `tab_throughput_scaling` |
| Per-thread load balance | E4 | `E4_load_balance.csv`, `E4_load_balance_threads.csv`, `fig_load_balance_<size>` |
| Naive baseline and ablations | E2 (`naive`), E3 | `E3_ablations.csv`, `fig_ablation_<size>_<mode>_t<threads>`, `tab_ablation` |
| GPU extension: kernel and end-to-end times, compared with the OpenMP version and with pyiqa on the same machine | E8 | `cuda/*.report`, `E8_cuda.csv`, `E8_pyiqa.csv`; OpenMP times of the same inputs in `E2_per_image.csv` |
| Throughput over complete test sets, peak memory per strategy | E6, strategy matrix | `E6_throughput.csv`, `fig_throughput_<set>`, `tab_throughput` |
| Two input sizes, 1080x800 and 2K; repetitions, local disk, pinned threads, real super-resolution outputs | inputs, launches, pinning, storage check | `manifest.json`, `experiment_plan.json`, `machine/omp_env.txt`, `machine/filesystem.txt`, warnings in `RUN_SUMMARY.txt` |

Not covered by the campaign:

- **Timing of the official MATLAB code.** The campaign times the faithful C++ variant, which
  repeats the redundant work of the official code, not the MATLAB code itself.
  `reference/time_official_modules.m` times the official modules and is run by hand.
- **Scaling on all 100 DIV2K images.** The scaling experiment uses the first N images
  (default 10) at two sizes. All 100 images are used for throughput (E6) and scores (E7).
- **Official-code comparison on every dataset image.** The accuracy check uses seven
  calibration images; `--with-reference` adds a few images of three sets. The other dataset
  images are checked against the sequential baseline only (E7).
- **Scaling on outputs of learned methods.** The timing inputs are x4 bicubic outputs.
  Published ESRGAN, EnhanceNet and other results are scored in E7 when they could be
  fetched, but are not used as timing inputs. Whether they could be fetched depends on the
  network of the machine; `data_status.tsv` says what is present. SRGAN results are not
  fetched from a source of their own: they are scored only if the ESRGAN folder on Google
  Drive contains them or if they are added by hand.
- **MATLAB bicubic.** The bicubic outputs are generated with Pillow.
- **pyiqa and the CUDA extension on every input.** pyiqa is timed on the first image, the
  CUDA extension on the first three, each at both sizes.

## Results layout

```
results/run-<hostname>/            (in the archive: pi-results-<hostname>-<date>/)
  RUN_SUMMARY.txt                  stages that ran, were skipped or failed, with reasons; warnings
  summary.txt                      the main numbers in readable form
  CHECK_FAILED.txt                 only present when the accuracy check failed
  run_info.json                    machine id, commit, options, data directory, stage status, warnings
  experiment_plan.json             thread sweep, launches, repetitions, inputs (all, and per
                                   experiment), the sets of E6 and the set used for its strong
                                   scaling, image sets, forecast
  experiment_status.json           status of E1 to E7, list of failed runs
  data_status.tsv, manifest*.json  what data was available and where it came from
  machine/                         lscpu, memory, kernel, compiler, git, virtualization, GPU,
                                   frequency boost and governor (cpufreq.txt),
                                   OpenMP environment, file systems
  logs/                            one log per stage (03_check.log is the accuracy check)
  raw/E1 ... raw/E7/               <name>.report, <name>.meta.json, <name>.log per launch; E5: <name>.trace
  csv/                             tidy tables (below)
  figures/*.pdf, tables/*.tex
  cuda/, pyiqa/, reference/, perf/ optional
```

Report names end in the launch number: `_L<k>` for single-image runs (for example
`crop1080x800_0801_graph_t8_L1`), `_r<k>` for image-set runs. E6 names start with the set
and the number of images used, for example `BSD100_n100_per_image_intra_k20_noprefetch_rf-image_r0`
and `scaling_BSD100_n100_hybrid_intra_t8_k4_r2`. Reports written by an earlier version of the
tooling (one launch, one input image) are neither reused nor summarized; `summary.txt` says
how many were ignored.

## CSV files

All files are long format with a header row. `machine` is the machine id.

Configuration columns (`CONFIG`), copied from the `config` line of the report:
`mode, variant, threads, image_workers, threads_per_image, prefetch, light, m1, m2_sched,
m7_sched, m4_level, m5_gather, m6_ssim, rf_sum, rf_order`.

Statistics columns (`STATS`): `metric, unit, n, median, min, max`, taken over the launches;
`n` is the number of launches behind them.

Launch columns (`LAUNCH`): `size_class, image, launches, evals_per_launch`.

| File | Columns | Metrics |
|---|---|---|
| `machine.csv` | `machine, hostname, cpu_model, logical_cpus, physical_cores, sockets, threads_per_core, threads_max, mem_gb, virtualization, compiler, kernel, git_commit, gpu, omp_pinning, quick, check` | |
| `E1_cost_breakdown.csv` | `machine, experiment, input, CONFIG, STATS, share, LAUNCH` | `wall`, `io`, `m1`..`m8`, `modules_sum`; `share` = fraction of the summed module time |
| `E2_scaling.csv` | `machine, experiment, input, CONFIG, STATS, LAUNCH` | `wall`, `m1`..`m8`, `speedup`, `efficiency`, `speedup_m1`..`speedup_m8`; the baseline has `mode=seq` |
| `E2_per_image.csv` | `machine, input, size_class, image, width, height, mode, threads, metric, unit, launches, median, min, max, baseline, speedup, efficiency` | one row per input, mode, thread count and metric (`wall`, `m1`..`m8`); `baseline` = sequential baseline of the same input for that metric; `speedup` = baseline / median; `efficiency` = speedup / threads, for `wall` only; empty for the baseline rows |
| `E2_by_size.csv` | `machine, size_class, mode, threads, metric, unit, n_images, median, min, max` | median, minimum and maximum across the images of a size class of `wall`, `speedup`, `efficiency`, `m1`..`m8`, `speedup_m1`..`speedup_m8` |
| `E3_ablations.csv` | `machine, experiment, input, CONFIG, group, value, is_default, STATS, rel_to_default, LAUNCH` | `wall`, `m1`..`m8`, `peak_rss_mb`; `rel_to_default` = wall / wall of the default (same input, mode and threads) |
| `E4_load_balance.csv` | `machine, experiment, input, CONFIG, group, value, loop, loop_threads, busy_max, busy_mean, imbalance, size_class, launches, imbalance_min, imbalance_max` | one row per input and schedule; `imbalance` = max / mean, median over the launches |
| `E4_load_balance_threads.csv` | `machine, input, mode, threads, group, value, loop, thread, busy_seconds, size_class, launches` | median over the launches |
| `E5_trace.csv` | `machine, input, mode, threads, image, task, start, end, thread, launch, size_class` | seconds from the start of the batch |
| `E6_throughput.csv` | `machine, experiment, input, CONFIG, strategy, set, n_images, STATS, launches` | strategy matrix: `throughput` (images/s), `wall`, `peak_rss_mb`, `io`; `strategy` is `per_image`, `in_image` or `hybrid`; `input` repeats `set` |
| `E6_scaling.csv` | `machine, experiment, set, n_images, strategy, mode, threads, image_workers, threads_per_image, STATS, launches` | strong scaling of the image-level strategies: `throughput`, `wall`, `peak_rss_mb`, `speedup` (throughput / throughput of the same mode with one thread), `efficiency`, `speedup_vs_seq` (throughput / throughput of the sequential baseline), `efficiency_vs_seq`; `strategy` is also `sequential` for the baseline |
| `E7_dataset_pi.csv` | `machine, set, method, n_images, n_valid, pi, mean_ma, mean_niqe, wall, throughput` | `pi` = ((10 - mean Ma) + mean NIQE) / 2 |
| `E7_image_scores.csv` | `machine, set, method, image, valid, ma, niqe, pi` | |
| `E7_correctness.csv` | `machine, configuration, feature_rel, forest_abs, niqe_abs, pi_abs, result` | |
| `E7_reference_check.csv` | `machine, set, image, ma_abs, niqe_abs, pi_abs, f1_rel, f2_rel, f3_rel, forest_abs, result` | differences from the official code (`--with-reference`) |
| `E8_cuda.csv` | `machine, input, size_class, threads, STATS, launches` | `total` (end to end), `gpu_path` (M5+M6 with the GPU), `cpu_m5_m6` (the same modules on the CPU), every stage, and the feature differences |
| `E8_pyiqa.csv` | `machine, input, device, pi, STATS, size_class, width, height, pyiqa, torch, cuda` | `n` = timed calls; metric `wall` includes image decoding, `wall_decoded` does not (as `pi_eval` is timed) |
| `pi_consistency.csv` | `machine, group, image, runs, pi_values, pi, max_abs_diff_to_main, example_runs` | one row per image and group (`main`, `faithful`, `rf_sum-reduction`); `pi_values` must be 1 |
| `load_check.csv` | `machine, experiment, name, threads, elapsed_seconds, own_cpus, outside_cpus, loadavg_before` | one row per run; `outside_cpus` = CPU use of other processes during the run |

A file is written only when its experiment produced data.

## Regenerating figures

```bash
# from a results directory or from an archive
python3 tools/plot_results.py results/run-myhost
python3 tools/plot_results.py pi-results-myhost-20260101-120000.tar.gz

# several machines in one set of figures (one series per machine)
python3 tools/plot_results.py pi-results-a-*.tar.gz pi-results-b-*.tar.gz --out results/combined

# rebuild the CSV files from the raw reports
python3 tools/summarize_results.py results/run-myhost
```

`plot_results.py` needs matplotlib only. Figures are vector PDF, 3.4 in wide with 8 pt text,
meant for one column of a two-column paper; tables are `tabular` environments using booktabs
rules, ready for `\input`.

| Figure | Content |
|---|---|
| `fig_speedup_<size>`, `fig_efficiency_<size>` | per size class: speedup and efficiency against threads, median across images with a band from the smallest to the largest image value, and the ideal line |
| `fig_module_time_<size>_<mode>` | stacked per-module time for each thread count (median across images) |
| `fig_module_speedup_<size>_<mode>` | speedup of each module (median across images) |
| `fig_cost_breakdown` | share of each module in the sequential time |
| `fig_ablation_<size>_<mode>_t<threads>` | time of each switch value relative to the default; bars span the launches |
| `fig_load_balance_<size>`, `fig_load_balance_threads_<size>` | max / mean busy time, and busy time per thread |
| `fig_gantt_<size>_<mode>` | module tasks on each thread over time (first launch) |
| `fig_throughput_<set>` | images per second per strategy, with peak memory |
| `fig_throughput_scaling_<set>`, `fig_throughput_threads_<set>` | image-level strategies against threads: speedup over one thread, and images per second; the band spans the launches |

Tables: `tab_machines`, `tab_cost_breakdown`, `tab_scaling_<size>`, `tab_ablation`,
`tab_load_balance`, `tab_throughput`, `tab_throughput_scaling`, `tab_dataset_pi`, `tab_pyiqa`,
`tab_cuda`.
