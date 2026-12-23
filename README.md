<div align="center">

# Parallelizing the Perceptual Index

**Fast, bit-reproducible quality evaluation for image super-resolution on multi-core CPUs**

Ruei-Bin Li · Yan-Han Chang · Ming-Xian Zhuang

National Yang Ming Chiao Tung University · Parallel Programming, final project (Group 01)

[Design notes](docs/DESIGN.md) · [Experiments](docs/EXPERIMENTS.md) · [CUDA extension](cuda/README.md)

</div>

---

This repository contains a C++17/OpenMP implementation of the **Perceptual Index (PI)**, the no-reference metric that ranked the [PIRM 2018](https://github.com/roimehrez/PIRM2018) super-resolution challenge:

```
PI = ((10 − Ma) + NIQE) / 2        # lower is better
```

The official MATLAB code is sequential and repeats a lot of work. IQA-PyTorch's public benchmark reports about 17 s for one 1080×800 image on a Xeon 6150 (their number, not ours). PI has to be recomputed for every method, test set and checkpoint. We first remove the repeated work on one core, then parallelize what remains on 64 cores, and the score does not change.

<div align="center">

| One 1080×800 image, one evaluation | Time | Gain | Kind of gain |
|---|---:|---:|---|
| Official algorithm (our faithful port), 1 core | 74.8 s | | |
| **Our sequential baseline**, 1 core | 2.91 s | **25.7×** | removing repeated work (sequential) |
| **Our task graph**, 64 cores | 0.11 s | **26.0×** | parallel speedup over the same code on 1 thread |

</div>

We report the two gains separately. Every parallel speedup in this README is measured from our own optimized baseline, not from the official code.

## Highlights

- **25.7× faster on one core (21.5× on 2K images)** than a faithful port of the official algorithm. Most of the gain is in one place: the official code rebuilds a 9,971-entry lookup table for every one of 124,080 DCT windows, and we build it once.
- **26.0× parallel speedup on 64 cores** (25.3× on 2K images), median over ten images of each size. A plain `parallel for` port stops at 2.6×, and running the modules in sequence stops at about 10×. With the task graph, a 2K image takes **0.35 s instead of 11.3 s**.
- **Scaling matches Amdahl's law.** The serial share implied by the measured speedups stays between 2.1% and 2.7% from 8 to 64 threads (Karp–Flatt; limit ≈ 42×). Because it stays flat, overhead does not grow as threads are added.
- **The same score for every thread count.** The `intra` and `graph` versions give byte-identical output for any thread count and schedule, with forest outputs, Ma, NIQE and PI identical to the sequential baseline. Across all 1,364 timing reports (2,221 images), every image has a single PI value; the only exception is the deliberate `--rf-sum reduction` ablation switch.
- **Agrees with the official code in MATLAB R2026b.** Ma and all three forest outputs are identical on the seven test images, and PI differs by at most 3.2 × 10⁻¹³. NIQE differs by at most 1.4 × 10⁻¹¹ over 1,037 dataset images.
- **Whole test sets.** With 128 threads, a few image workers that each run the task graph are the fastest way to score a test set. On DIV2K (2K), 16 workers × 8 threads score 4.40 images/s, 19% more than one image per thread (3.68 images/s), with a third of the memory (16.8 GB against 54.4 GB). On BSD100 the best split reaches 89.5 images/s.
- **No numerical libraries.** Only C++17 and OpenMP. The FFT (radix-2 and Bluestein), DCT, convolutions, QR, Jacobi SVD and eigen-decompositions are our own code. Image decoding uses the single-header `stb_image.h`.

## Method

### Eight modules

We split PI into a preprocessing step (P0: the Y channel, 4-pixel border removed) and eight modules, following their data dependencies. Percentages are each module's share of single-core time in the sequential baseline (1080×800 input).

```
                      ┌─> M2 block-DCT statistics  (2.7%) ──┐
M1 spatial pyramid ───┤                                     │
      (0.4%)          └─> M3 patch SVD  (0.7%) ─────────────┤
                                                            │
                      ┌─> M6a 12 SSIM terms ────────────────┤
M4 steerable pyramid ─┤                                     ├─> M8 random forests ─> Ma ───┐
      (30.9%)         └─> M5 divisive normalization ─> M6b ─┘         (0.2%)               │
                                 (38.2%)              M6a+M6b = M6 (25.3%)                 ├─> PI
                                                                                           │
M7 NIQE  (1.7%) ───────────────────────────────────────────────────────────────────────────┘
```

**M4 → M5 → M6 hold 94% of the time and must run in order.** The main speedup therefore has to come from inside these three modules. The light modules (M1–M3, M7, M8) do not depend on that chain, so they can use cores the chain leaves idle.

### Design

| Idea | What we do |
|---|---|
| **One thread budget** | Three levels of parallelism (inside a module, across modules, across images) share one budget of `T` threads. Outside the task graph a loop is a `parallel for`. Inside it, the loop becomes a `taskloop` on the running team, so a nested loop adds tasks but never threads. |
| **Task graph** | Each module is one OpenMP task, ordered with `depend` clauses. Idle cores pick up whatever is ready: the 12 SSIM terms of M6a run alongside M5, and the light modules finish within 13 ms while M4 is still running. One 1080×800 image at 64 threads takes 101 ms instead of 268 ms when modules run one after another. |
| **M4 · FFT** | Column pass, then row pass. Each chunk of the row pass owns a contiguous block of rows (no false sharing). The 13 inverse transforms are concurrent tasks whose 1-D transforms are taskloops. |
| **M5 · normalization** | Each chunk sums its own 15×15 second-moment matrix, and the matrices are added in chunk order. Neighbourhood vectors are gathered on the fly, not stored (about 100 MB per fine band). |
| **M6 · SSIM** | Every SSIM term is cut into 64-column strips that are scheduled dynamically. A strip stays in cache and returns one partial sum, so a group of terms needs a single join. |
| **Deterministic reductions** | No lock in any hot path. Partial sums go into per-chunk slots on a chunk grid that depends only on the problem size, and are added in a fixed order. Results therefore do not depend on the thread count or schedule. |
| **Across images** | `K` image workers each get `T/K` threads. An optional helper thread decodes upcoming images through a bounded producer–consumer buffer. |

[docs/DESIGN.md](docs/DESIGN.md) explains each decision and the alternatives we measured.

## Results

Unless noted otherwise, the numbers below come from one formal run of the experiment pipeline at commit `f060768`, on an idle **AMD Ryzen Threadripper PRO 7985WX** (64 cores, 2 hardware threads per core, 251 GB RAM). Software: GCC 13.3.0, `-O2 -ffp-contract=off` (no `-ffast-math`), `OMP_PROC_BIND=close OMP_PLACES=cores`. Each run does one warm-up and then five timed evaluations, and we report the median. Timings exclude model loading and image decoding, except in the throughput results. Inputs are 4× bicubic super-resolution outputs of DIV2K validation images 0801–0810, at full size (2040 px wide, "2K") and as 1080×800 centre crops.

### 1. Sequential baseline: removing repeated work

Single-core time (s) of image 0801. The ratio is a sequential gain, not parallel speedup.

| Module | Faithful port | Our baseline | Ratio |
|---|---:|---:|---:|
| M2 block-DCT statistics | 66.11 | 0.08 | 841× |
| M4 steerable pyramid | 0.90 | 0.90 | 1.0× |
| M5 divisive normalization | 1.14 | 1.11 | 1.0× |
| M6 subband statistics | 6.07 | 0.73 | 8.3× |
| M7 NIQE | 0.49 | 0.05 | 10.1× |
| M1, M3, M8 | 0.04 | 0.03 | 1.1× |
| **Total, 1080×800** | **74.79** | **2.91** | **25.7×** |
| **Total, 2K** | **243.39** | **11.31** | **21.5×** |

What the baseline removes:
- The GGD lookup table is built once and searched by binary search. The table is monotonic, and a test over 2,000,007 inputs finds no index that differs from a linear search.
- The DCT of each window is computed once, not five times.
- The Gaussian SSIM window is applied as two 1-D passes.
- Results the official code computes but never uses are skipped.

`--faithful` restores all of this work, so the two effects can be measured apart.

### 2. Strong scaling

Parallel speedup of the task graph over the same code on one thread. Medians over ten images of each size; efficiency = speedup / threads.

| Threads | 1080×800 | 2K |
|---:|---:|---:|
| 8 | 6.7× · 0.84 | 6.7× · 0.84 |
| 16 | 11.6× · 0.73 | 11.8× · 0.74 |
| 32 | 19.9× · 0.62 | 19.5× · 0.61 |
| **64** | **26.0× · 0.41** | **25.3× · 0.39** |
| 128 (2 per core) | 25.0× | 24.2× |

At 64 threads, the ten images of each size range from 24.6× to 27.4× (1080×800) and from 24.8× to 26.5× (2K). A second hardware thread per core brings no further gain, so we recommend one thread per core.

The three parallel versions at 64 threads:

| Version | What it parallelizes | 1080×800 time | 2K time | Speedup (1080×800 / 2K) |
|---|---|---:|---:|---:|
| `naive` | `parallel for` on the hottest loops of M4–M6 | 1.75 s | 8.08 s | 1.6× / 1.4× (best: 2.6× / 1.8× at 8 threads) |
| `intra` | every module, modules in sequence | 0.27 s | 1.00 s | 10.4× / 9.0× |
| **`graph`** | **every module, modules as a task graph** | **0.11 s** | **0.35 s** | **26.0× / 25.3×** |

Restructuring the loops for parallel execution also makes the code faster on one thread: on 2K images the parallel code on one thread is 1.27× faster than the baseline. Combining that with the parallel speedup, `graph` at 64 threads is 26.6× (1080×800) and 32.1× (2K) faster than our sequential baseline.

**Where the difference comes from** (2K image, 64 threads, seconds):

| Module | Baseline | `intra` | `graph` |
|---|---:|---:|---:|
| M4 steerable pyramid | 2.76 | 0.59 | **0.18** |
| M5 normalization | 3.78 | 0.21 | 0.10 |
| M6 subband statistics | 4.24 | 0.10 | 0.12 |
| M1–M3, M7, M8 | 0.56 | 0.08 | 0.08 |
| Wall time | 11.37 | 1.00 | **0.35** |

In `intra`, M4 speeds up only 4.4× because its 13 inverse FFTs run one after another. The task graph runs them concurrently, which takes M4 from 0.59 s to 0.18 s. Module times overlap in `graph`, so that column does not add up to the wall time.

### 3. Design choices and load balance

Each row switches off one design choice and reports wall time relative to our default (64 threads, image 0801, median of 3 launches). A ratio above 1 means the alternative is slower.

| Alternative | 1080×800 `intra` | 1080×800 `graph` | 2K `intra` | 2K `graph` |
|---|---:|---:|---:|---:|
| M4: whole transforms as work units | 1.03 | 1.89 | 0.80 | 1.67 |
| M5: store all neighbour vectors | 1.14 | 1.26 | 1.14 | 1.33 |
| M6: one task per SSIM term | 1.19 | 1.19 | 1.15 | 1.18 |
| M6: each filter pass parallel | 3.07 | 1.51 | 4.38 | 1.99 |
| M2/M7 schedules, M1 filter, M8 reduction | ≤ 1.07 | ≤ 1.07 | ≤ 1.07 | ≤ 1.07 |
| *Default: range between launches* | *0%* | *5%* | *1%* | *2%* |

Load balance of M6 at 64 threads (busiest thread ÷ mean, 1.00 = even): strips **1.07 / 1.03**, against 3.35 / 3.27 for one task per SSIM term (1080×800 / 2K).

### 4. Throughput over complete test sets

Images per second with all 128 threads, split into `workers × threads`. Image decoding is included, and higher is better. Rows with more than one thread per image name the version that runs inside each image. Peak memory is given for the whole DIV2K set.

| Workers × threads | DIV2K val. (2K) | Peak memory (DIV2K) | Urban100 | BSD100 | PIRM val. | PIRM test |
|---|---:|---:|---:|---:|---:|---:|
| 128 × 1 | 3.68 | 54.4 GB | 13.3 | 88.7 | 39.9 | 39.8 |
| 64 × 2 `graph` | 3.70 | 41.2 GB | 15.6 | **89.5** | 41.8 | 39.3 |
| 32 × 4 `graph` | 4.27 | 24.8 GB | 16.2 | 84.9 | 45.9 | 43.4 |
| **16 × 8 `graph`** | **4.40** | 16.8 GB | **17.5** | 84.9 | **47.8** | **45.1** |
| 16 × 8 `intra` | 4.15 | 13.5 GB | 12.9 | 15.5 | 14.6 | 14.5 |
| 1 × 128 `graph` | 2.46 | 8.2 GB | 10.0 | 27.1 | 19.1 | 19.1 |

**The fastest split is a few workers, each running the task graph.**
- On DIV2K (2K), 16 workers × 8 threads with `graph` score 4.40 images/s against 3.68 for one image per thread. That is **19% faster with a third of the memory** (16.8 GB against 54.4 GB).
- 16 × 8 `graph` is also the fastest split on Urban100 and on both PIRM sets. On BSD100, 64 × 2 `graph` and one image per thread are level (89.5 and 88.7 images/s).
- The task graph inside each worker is what makes the hybrids pay off: with `intra` inside, the same 16 × 8 split drops to 14.5–15.5 images/s on the small-image sets.
- When memory is tight, or a single image must be scored quickly, use one `graph` worker with all threads (8.2 GB on DIV2K).

The task-graph hybrid rows come from a later run of the same pipeline with the extended strategy matrix (commit `4d57e4c`, which changes only the experiment tools; the program is the one measured above).

On DIV2K, decoding upcoming images on a helper thread (`--prefetch`) raises the throughput of the single `graph` worker by 12%.

### 5. Correctness

| Comparison | Result |
|---|---|
| vs. official code (MATLAB R2026b), 7 test images | Ma and all three forest outputs identical; PI within 3.2 × 10⁻¹³ |
| vs. MATLAB, luminance (Y) input | identical on all 2,194 dataset images |
| vs. MATLAB, NIQE | max. difference 1.4 × 10⁻¹¹ over 1,037 images (mean 4.8 × 10⁻¹³) |
| vs. MATLAB, Ma (240 sampled images) | identical on 239. On the last one, a feature 10⁻¹⁵ off falls on the other side of one tree split; PI differs by 2.1 × 10⁻⁵, within the 10⁻⁴ tolerance we set in the proposal |
| parallel vs. sequential | all 39 build-check configurations pass at 1, 2, 4 and 128 threads. Features agree within 9.8 × 10⁻¹³ (relative), and forest outputs, Ma, NIQE and PI are identical. `intra` and `graph` give byte-identical output for every thread count and schedule |

There is one intended exception. The ablation switch `--rf-sum reduction` replaces the ordered sum in M8 with an OpenMP reduction, and that changes the 14th digit. This is the effect the ordered sum is there to remove.

### 6. Comparison with IQA-PyTorch, and the optional GPU path

On the same machine, IQA-PyTorch on the RTX A6000 GPU needs 0.537 s for a 1080×800 image and 1.529 s for a 2K image, including image decoding. Our CPU task graph with decoding needs 0.124 s and 0.405 s, which is **4.3× and 3.8× faster**. IQA-PyTorch is a different implementation of PI: on our 20 timing inputs its PI differs from ours by up to 5.6 × 10⁻³ (1080×800) and 1.7 × 10⁻² (2K).

The optional [CUDA extension](cuda/README.md) moves M5 and the SSIM terms of M6 to the GPU. On a 2K image, those two stages take 5.93 s on one CPU core and 0.53 s on the GPU path, transfers included (11.1×), and PI is identical to the CPU result. With 64 CPU threads, however, the CPU task graph (0.11 s / 0.35 s) beats the GPU version (0.318 s / 1.068 s), because M4 still runs on the CPU and transfers cost more than 64 cores need for M5 and M6. The GPU path helps when few CPU cores are available. With one CPU thread, the GPU version scores the 1080×800 image in 1.20 s, against 2.84 s for the CPU code on one thread.

## Lessons learned

- **Summation order is part of the metric.** NIQE leaves out coefficients that are exactly zero, and whether a coefficient is exactly zero depends on the order of additions. Until we added in the order of MATLAB's `imfilter` (found by black-box tests in the manner of FPRev), NIQE was off by up to 0.96 on images with large flat areas.
- **A one-thread parallel region still costs time.** With one image worker, `#pragma omp parallel for if(K > 1)` still opens a nesting level. Every loop inside the image then created its threads anew, about 9,500 thread creations per image at 64 threads. Commit `f060768` runs a plain loop instead. In a quick measurement on a copy (not part of the formal run), `intra` on a 1080×800 image at 128 threads went from 1189 ms to 317 ms, and the scores did not change.
- **Too few work units limit speedup.** In `intra`, the 13 inverse FFTs of M4 cannot keep 64 threads busy. M4 gains only 4.4× there, which is why we built the task graph.
- **A plain `parallel for` stalls.** The naive version peaks at 8 threads because it re-reads memory: its M5 loop sweeps the stored neighbourhoods once per matrix entry.
- **Allocate scratch space once per chunk, not once per block.** The sequential code allocated several matrices per NIQE block, which would make parallel threads contend in the allocator.

## Getting started

### Requirements

- A C++17 compiler with OpenMP (tested with GCC 13.3).
- Python 3 with `numpy` and `scipy`, used once to convert the official model files.
- Optional: CUDA for [`cuda/`](cuda/README.md); MATLAB or GNU Octave for the reference comparison.

### Build and run

```bash
git clone https://github.com/mxzhuang/parallel-perceptual-index.git
cd parallel-perceptual-index
bash tools/fetch_models.sh   # official models at pinned commits, checked by SHA-256
make                         # builds pi_eval (all versions) and pi_eval_seq (no OpenMP)
```

```console
$ ./pi_eval --mode graph --pirm tests/images/coffee_rgb.png tests/images/coffee_x4bicubic_rgb.png
image                                      Ma         NIQE           PI
coffee_rgb.png                       8.834929     4.079441     2.622256
coffee_x4bicubic_rgb.png             3.969566     7.508908     6.769671
Perceptual Index over 2 image(s): 4.695964  (mean Ma 6.402247, mean NIQE 5.794175)
```

| Option | Description |
|---|---|
| `--pirm` | PIRM protocol: Y channel of `rgb2ycbcr`, 4-pixel border removed |
| `--mode seq\|naive\|intra\|graph` | Sequential baseline (default), `parallel for` on the hot loops, modules in sequence with parallel loops inside, or modules as a task graph |
| `--threads N` | Total thread budget (default: all cores) |
| `--image-workers K` | Images evaluated at the same time; each gets N / K threads |
| `--prefetch` | Decode upcoming images on a helper thread |
| `--faithful` | With `--mode seq`: repeat the redundant work of the official code |
| `--timing`, `--balance`, `--trace FILE` | Per-module times, per-thread load, task timeline |
| `--list FILE`, `--report FILE` | Read image paths from a file; write machine-readable results |

`./pi_eval --help` lists every option, including the design switches used in the ablations.

**Which configuration to use:**
- To score one image as fast as possible: `--mode graph` with one thread per core.
- For a whole test set: a few workers that each run the task graph, e.g. `--mode graph --image-workers 16 --threads 128` on a 128-thread machine (one worker per 8 threads).

### Tests

```bash
make check
```

`make check` fails with a non-zero exit status on any of the following:
- the GGD binary search returns a different index from the linear search;
- the sequential baseline differs from the official code on the seven calibration images (any difference in Ma or a forest output, |ΔPI| ≥ 10⁻⁴, a missing image or a NaN);
- the PIRM preprocessing differs from a recomputation of the Y channel;
- an image that is too small to score does not get flagged as invalid;
- any parallel configuration differs from the sequential baseline.

### Reproducing the experiments

```bash
bash run_all.sh            # environment, data, build, checks, all experiments, one archive
bash run_all.sh --quick    # smoke test of a few minutes
```

The formal run above took 311 minutes. It should run on an otherwise idle machine. It records machine load, CPU frequency and environment for every run, and it can be interrupted and resumed. [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) describes each experiment, the result files, what the campaign does not cover, and how to regenerate the figures. `bash run_all.sh --with-reference` additionally compares with the official code under GNU Octave.

## Repository layout

```
src/           the metric: one file per module (m1_…m8_), pipeline, task graph, FFT, I/O
cuda/          optional GPU extension for M5 and the SSIM terms of M6
tests/         accuracy checks against the reference and across parallel configurations
reference/     official-code outputs (MATLAB R2026b, GNU Octave) and the scripts that produced them
tools/         model download, data download, experiment pipeline, summaries and plots
docs/          DESIGN.md (parallel design), EXPERIMENTS.md (measurement protocol)
run_all.sh     one-command experiment campaign
```

## Team

| Member | Contribution |
|---|---|
| Ruei-Bin Li | M4 (FFT), M1, M7; sequential baseline and correctness against MATLAB |
| Yan-Han Chang | M5, M2, M3; profiling, experiments and measurements |
| Ming-Xian Zhuang | M6, M8; task graph and image-level scheduling |
| All | report and slides |

## Citation

If you use this code, please cite the original metrics:

```bibtex
@article{ma2017learning,
  title   = {Learning a No-Reference Quality Metric for Single-Image Super-Resolution},
  author  = {Ma, Chao and Yang, Chih-Yuan and Yang, Xiaokang and Yang, Ming-Hsuan},
  journal = {Computer Vision and Image Understanding},
  volume  = {158},
  pages   = {1--16},
  year    = {2017}
}

@article{mittal2013niqe,
  title   = {Making a ``Completely Blind'' Image Quality Analyzer},
  author  = {Mittal, Anish and Soundararajan, Rajiv and Bovik, Alan C.},
  journal = {IEEE Signal Processing Letters},
  volume  = {20},
  number  = {3},
  pages   = {209--212},
  year    = {2013}
}

@inproceedings{blau2018pirm,
  title     = {The 2018 {PIRM} Challenge on Perceptual Image Super-Resolution},
  author    = {Blau, Yochai and Mechrez, Roey and Timofte, Radu and Michaeli, Tomer and Zelnik-Manor, Lihi},
  booktitle = {Computer Vision -- ECCV 2018 Workshops},
  year      = {2018}
}
```

and this implementation:

```bibtex
@misc{li2026parallelpi,
  title  = {Parallelizing the Perceptual Index: Fast Quality Evaluation for Image Super-Resolution},
  author = {Li, Ruei-Bin and Chang, Yan-Han and Zhuang, Ming-Xian},
  year   = {2026},
  note   = {Final project, Parallel Programming, National Yang Ming Chiao Tung University},
  howpublished = {\url{https://github.com/mxzhuang/parallel-perceptual-index}}
}
```

## Acknowledgements

This code is a port of the official implementations of [Ma et al.](https://github.com/chaoma99/sr-metric) and of NIQE as distributed with the [PIRM 2018 evaluation code](https://github.com/roimehrez/PIRM2018). The model files are downloaded from those repositories and are not included here. Image decoding uses [stb_image](https://github.com/nothings/stb). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for their licenses.
