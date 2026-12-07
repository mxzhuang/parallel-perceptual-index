#!/usr/bin/env python3
"""Run the measurement experiments E1-E7 and store one --report file per configuration.

  python3 tools/run_experiments.py --results results/run-<host> [options]

Every measurement is taken from the machine-readable file that pi_eval writes with
--report; nothing is parsed from the screen. Each run leaves three files in
<results>/raw/<experiment>/:

  <name>.report     written by pi_eval
  <name>.meta.json  what was run: command line, OpenMP environment, experiment labels,
                    exit status, elapsed time
  <name>.log        stdout and stderr of the run

A run whose .meta.json reports success is not run again, so an interrupted session continues
where it stopped (use --force to repeat everything).

Repetition happens at two levels. A launch is one process. Inside a launch of a single-image
configuration the image is evaluated R times after --warmup (--reps), and the report holds
one line (wall time and module times) per evaluation. Every configuration is launched
several times (--launches, --e2-launches), because the speed of a process can settle at a
different level from one launch to the next; report names end in _L<k> and the labels carry
the launch number. Launches are interleaved: all configurations of an experiment are run
once before any of them is run a second time. Throughput runs (E6) are whole-process
measurements; their repetitions (--e6-reps) are launches as well.

Inputs. The manifest written by tools/make_inputs.py lists the fixed inputs: several
super-resolution outputs, each at two size classes (a 1080x800 centre crop and the complete
2K image). E2 uses all of them; E1, E3, E4 and E5 use the first image at both size classes.

Experiments
  E1  cost breakdown     sequential baseline and faithful variant, per-module times
  E2  strong scaling     naive / intra / graph over a thread sweep, every input
  E3  ablations          every design switch at the maximum thread count and at a second one:
                         one thread per physical core with hyper-threading, the fast cores on a
                         hybrid processor, else half the maximum
  E4  load balance       per-thread busy time of the M2, M6 and M7 loops, at the maximum thread
                         count and, with hyper-threading or a hybrid processor, at the second one
  E5  task trace         start/end/thread of every module task (Gantt chart), same thread counts
  E6  throughput         (scaling) strong scaling of the image-level strategies over one
                         complete image set: one image per thread, all threads inside one
                         image, hybrids (T/2, T/4, T/8 images at a time), for every thread
                         count of the sweep
                         (matrix) the strategies, with and without prefetching, at the
                         maximum thread count over the complete x4 bicubic set of every
                         test set that is present
  E7  real data          correctness check on dataset images, PI of every set and method
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
# Version of the report names and labels. Reports of an older layout (one launch per
# configuration, one input image) are neither reused nor summarized.
LAYOUT = 2
IMAGE_EXT = (".png", ".bmp", ".jpg", ".jpeg")

# Design switches: (group, command-line option, values); the first value is the default.
SWITCHES = [
    ("m2_sched", "--m2-sched", ["static", "dynamic,8", "static,1", "guided"]),
    ("m7_sched", "--m7-sched", ["static", "dynamic,1"]),
    ("m4_level", "--m4-level", ["lines", "bands"]),
    ("m5_gather", "--m5-gather", ["fused", "materialized"]),
    ("m6_ssim", "--m6-ssim", ["strips", "tasks", "inner"]),
    ("rf_sum", "--rf-sum", ["ordered", "reduction"]),
    ("m1", "--m1", ["fused", "plain"]),
]
# Loops instrumented by --balance and the switch that changes their schedule.
BALANCE = [("m2_sched", "--m2-sched", ["static", "dynamic,8", "static,1", "guided"]),
           ("m7_sched", "--m7-sched", ["static", "dynamic,1"]),
           ("m6_ssim", "--m6-ssim", ["strips", "tasks", "inner"])]


def log(msg):
    print(msg, flush=True)


def tag(value):
    return value.replace(",", "-")


def cpu_jiffies():
    """(busy, total) CPU time of the whole machine from /proc/stat, in clock ticks; None if unreadable."""
    try:
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
        return sum(v[:8]) - idle, sum(v[:8])
    except (OSError, ValueError, IndexError):
        return None


def images_in(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.lower().endswith(IMAGE_EXT)) if os.path.isdir(folder) else []


def cpu_topology():
    """(usable logical CPUs, physical cores among them)."""
    logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    physical = logical
    try:
        out = subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True, timeout=20).stdout
        usable = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
        cores = set()
        for line in out.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            cpu, core, socket = line.split(",")[:3]
            if usable is None or int(cpu) in usable:
                cores.add((core, socket))
        if cores:
            physical = len(cores)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return logical, min(physical, logical)


def core_classes():
    """Physical cores of this process, fastest first, for machines that mix core types.

    Returns a list of (max frequency in kHz, sorted CPU numbers of the core). The maximum
    frequency comes from cpufreq; where it is unavailable every core gets 0 and the machine
    counts as homogeneous. Hybrid processors (performance and efficiency cores) show up as
    two frequency classes.
    """
    usable = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    groups = {}
    try:
        out = subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET"], capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            cpu, core, socket = line.split(",")[:3]
            if int(cpu) in usable:
                groups.setdefault((socket, core), []).append(int(cpu))
    except (OSError, ValueError, subprocess.SubprocessError):
        groups = {}
    if not groups:
        groups = {("0", str(c)): [c] for c in usable}

    def max_khz(cpu):
        try:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return 0

    cores = [(max(max_khz(c) for c in cpus), sorted(cpus)) for cpus in groups.values()]
    return sorted(cores, key=lambda fc: (-fc[0], fc[1][0]))


def is_hybrid(cores):
    """True if the slowest core's maximum frequency is over 5% below the fastest one's."""
    freqs = [f for f, _ in cores if f > 0]
    return len(freqs) == len(cores) and bool(freqs) and min(freqs) < 0.95 * max(freqs)


def fast_core_count(cores):
    return sum(1 for f, _ in cores if f >= 0.95 * cores[0][0]) if cores else 0


def thread_sweep(tmax, physical, quick, fast_cores=0):
    counts, t = set(), 1
    while t <= tmax:
        counts.add(t)
        t *= 2
    counts.add(tmax)
    if physical < tmax:  # hyper-threading: also measure one thread per physical core
        counts.add(physical)
    if 0 < fast_cores < tmax:  # hybrid processor: also measure the fast cores alone
        counts.add(fast_cores)
    counts = sorted(counts)
    if quick and len(counts) > 3:
        counts = [counts[0], counts[len(counts) // 2], counts[-1]]
    return counts


class Runner:
    def __init__(self, a, tmax, physical, cores=()):
        self.a = a
        self.tmax = tmax
        self.physical = physical
        self.cores = list(cores)
        self.hybrid = is_hybrid(self.cores)
        # On a hybrid processor the places are listed explicitly, fastest cores first, so
        # that T threads with close binding always use the T fastest cores.
        self.places = "cores"
        if self.hybrid:
            self.places = ",".join("{" + ",".join(str(c) for c in cpus) + "}" for _, cpus in self.cores)
        self.taskset = None if a.no_pin else shutil.which("taskset")
        self.raw = os.path.join(a.results, "raw")
        self.ran = self.reused = self.failed = 0
        self.failures = []

    def env(self, bind):
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OMP_SCHEDULE", "GOMP_CPU_AFFINITY", "KMP_AFFINITY"):
            env.pop(k, None)
        omp = {}
        if not self.a.no_pin:
            omp = {"OMP_PROC_BIND": bind, "OMP_PLACES": self.places}
        omp["OMP_DYNAMIC"] = "false"
        env.update(omp)
        return env, omp

    def run(self, exp, name, binary, args, images, labels, bind="close", warmup=True, timeout=None, extra_files=(),
            cpu=None):
        """Run one configuration; returns True if its report is available.

        The binary built without OpenMP ignores OMP_PLACES, so it is pinned with taskset: to
        `cpu` if given, else to the first CPU of the fastest core. An unpinned sequential run
        can migrate between cores, and on a hybrid processor between core types, which would
        make the denominator of every speedup unstable.
        """
        out = os.path.join(self.raw, exp)
        os.makedirs(out, exist_ok=True)
        report = os.path.join(out, name + ".report")
        meta_path = os.path.join(out, name + ".meta.json")
        if not self.a.force and os.path.isfile(meta_path) and os.path.isfile(report):
            try:
                old = json.load(open(meta_path))
                if old.get("returncode") in (0, 2) and old.get("layout") == LAYOUT:
                    self.reused += 1
                    return True
            except ValueError:
                pass
        cmd = [os.path.join(ROOT, binary), "--models", os.path.join(ROOT, "models"), "--pirm", "--quiet",
               "--report", report, *args]
        if warmup:
            cmd.append("--warmup")
        cmd += images
        env, omp = self.env(bind)
        pinned_cpu = None
        if binary == "pi_eval_seq" and self.taskset and self.cores:
            pinned_cpu = self.cores[0][1][0] if cpu is None else cpu
            cmd = [self.taskset, "-c", str(pinned_cpu), *cmd]
        try:
            loadavg = os.getloadavg()[0]
        except OSError:
            loadavg = None
        j0, c0 = cpu_jiffies(), os.times()
        t0 = time.time()
        with open(os.path.join(out, name + ".log"), "w") as lf:
            lf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            lf.flush()
            try:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT,
                                    timeout=timeout or self.a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = -1
                lf.write("\ntimed out\n")
            except OSError as e:
                rc = -2
                lf.write(f"\ncould not start: {e}\n")
        elapsed = time.time() - t0
        # CPU time that other processes used while this run was going on, in CPUs: busy time of the
        # whole machine minus the CPU time of the run itself. A measurement taken while someone
        # else was computing can then be recognized afterwards (tools/summarize_results.py).
        j1, c1 = cpu_jiffies(), os.times()
        load = {"loadavg_before": None if loadavg is None else round(loadavg, 2)}
        if j0 and j1 and elapsed > 0:
            tick = os.sysconf("SC_CLK_TCK")
            own = (c1.children_user - c0.children_user) + (c1.children_system - c0.children_system)
            busy = (j1[0] - j0[0]) / tick
            load.update(machine_busy_cpus=round(busy / elapsed, 3), own_cpus=round(own / elapsed, 3),
                        outside_cpus=round(max(0.0, busy - own) / elapsed, 3))
        meta = {"layout": LAYOUT, "experiment": exp, "name": name, "binary": binary, "command": cmd, "omp_env": omp,
                "pinned_cpu": pinned_cpu, "load": load,
                "warmup": warmup, "returncode": rc, "elapsed_seconds": round(elapsed, 3),
                "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": [os.path.basename(f) for f in extra_files]}
        meta.update(labels)
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=1)
        ok = rc in (0, 2) and os.path.isfile(report)  # 2: some image could not be scored
        if ok:
            self.ran += 1
        else:
            self.failed += 1
            self.failures.append(f"{exp}/{name} (exit {rc})")
        log(f"  {exp} {name:64s} {elapsed:7.1f} s{'' if ok else '   FAILED (exit %d)' % rc}")
        return ok


def load_inputs(a):
    path = os.path.join(a.data, "inputs", "manifest_quick.json" if a.quick else "manifest.json")
    if not os.path.isfile(path):
        sys.exit(f"{path} not found: run tools/fetch_data.sh first")
    inputs = json.load(open(path))["inputs"]
    for e in inputs:
        if not os.path.isfile(e["path"]):
            sys.exit(f"input {e['path']} is missing: run tools/fetch_data.sh again")
        e.setdefault("size_class", e["id"])
        e.setdefault("image", "")
    return inputs


def first_image(inputs):
    """The inputs that come from the first image: one per size class."""
    return [i for i in inputs if i["image"] == inputs[0]["image"]]


def image_sets(a):
    """{(set, method): [paths]} for data/sr/<set>/<method>/ and the originals as method HR."""
    sets = {}
    for folder in sorted(glob.glob(os.path.join(a.data, "sr", "*", "*"))):
        imgs = images_in(folder)
        if imgs:
            sets[(os.path.basename(os.path.dirname(folder)), os.path.basename(folder))] = imgs
    for folder in sorted(glob.glob(os.path.join(a.data, "hr", "*"))):
        imgs = images_in(folder)
        if imgs:
            sets[(os.path.basename(folder), "HR")] = imgs
    return sets


def set_rank(name):
    """Order of the image sets in E6: DIV2K, PIRM validation and test, the classic sets, the rest."""
    low = name.lower()
    if low.startswith("div2k"):
        return (0, low)
    if low.startswith("pirm"):
        if "self" in low:
            return (3, low)
        return (1 if "val" in low else 2 if "test" in low else 3, low)
    classic = ["set5", "set14", "bsd100", "urban100"]
    return (4 + classic.index(low), low) if low in classic else (9, low)


def mean_pixels(paths):
    """Mean number of pixels of the images (header reads only); 0 if Pillow is missing."""
    try:
        from PIL import Image
    except ImportError:
        return 0
    total = n = 0
    for p in paths:
        try:
            with Image.open(p) as im:
                total += im.width * im.height
                n += 1
        except OSError:
            pass
    return total / n if n else 0


def throughput_plan(a, sets, tmax):
    """What E6 runs on.

    Returns {"sets": [(name, images)], "scaling": (name, images) or None, "pixels": {name: mean}}.
    The strategy matrix uses the complete x4 bicubic set of every test set with at least two
    images (--e6-images caps the number of images per set). The strong scaling of the
    image-level strategies uses one complete set: a PIRM test set if there is one, else the
    100-image set with the smallest images, else the set with the most images. With --quick,
    or when no test set is available, the bundled set is used for both.
    """
    def cap(imgs):
        return imgs[:a.e6_images] if a.e6_images > 0 else imgs

    bundled = list(sets.get(("bundled", "bicubic_x4"), []))
    found = [] if a.quick else sorted(((s, imgs) for (s, m), imgs in sets.items()
                                       if m == "bicubic_x4" and s != "bundled" and len(imgs) >= 2),
                                      key=lambda x: set_rank(x[0]))
    if not found:
        if len(bundled) < 2:
            return {"sets": [], "scaling": None, "pixels": {}}
        if a.quick:
            imgs = bundled[:4]
        else:  # few small images: repeat them so that every worker has work
            want = a.e6_images if a.e6_images > 0 else max(24, 2 * tmax)
            imgs = (bundled * (want // len(bundled) + 1))[:want]
        return {"sets": [("bundled", imgs)], "scaling": ("bundled", imgs), "pixels": {"bundled": mean_pixels(bundled)}}
    pixels = {s: mean_pixels(imgs) for s, imgs in found}
    names = [s for s, _ in found]
    pick = ([s for s in names if s.lower().startswith("pirm_test")]
            or [s for s in names if s.lower().startswith("pirm") and "test" in s.lower() and "self" not in s.lower()])
    if not pick:
        hundred = [s for s, imgs in found if len(imgs) == 100]
        pick = [min(hundred, key=lambda s: (pixels[s], s))] if hundred else [max(found, key=lambda x: len(x[1]))[0]]
    scaling = next((s, cap(imgs)) for s, imgs in found if s == pick[0])
    return {"sets": [(s, cap(imgs)) for s, imgs in found], "scaling": scaling, "pixels": pixels}


def set_tag(name, imgs):
    """Part of an E6 report name: the set and the number of images that were used."""
    return f"{re.sub(r'[^A-Za-z0-9-]+', '-', name)}_n{len(imgs)}"


def write_listing(r, name, imgs):
    out = os.path.join(r.raw, "E6")
    os.makedirs(out, exist_ok=True)
    listing = os.path.join(out, f"images_{set_tag(name, imgs)}.txt")
    with open(listing, "w") as f:
        f.write("\n".join(imgs) + "\n")
    return listing


def base_labels(inp, mode, threads, launch, **kw):
    d = {"input": inp["id"], "size_class": inp["size_class"], "image": inp["image"], "input_width": inp["width"],
         "input_height": inp["height"], "mode": mode, "threads": threads, "launch": launch}
    d.update(kw)
    return d


def e1(r, inputs, reps, launches):
    # both size classes of the first image, so that the faithful variant, the baseline and the
    # parallel versions (E2) can be compared on one and the same input for each size
    for k in range(launches):
        for inp in first_image(inputs):
            r.run("E1", f"{inp['id']}_seq_L{k}", "pi_eval_seq", ["--mode", "seq"], [inp["path"]] * reps,
                  base_labels(inp, "seq", 1, k, variant="baseline"))
            if r.hybrid and r.taskset:
                # the same baseline on one of the slowest cores: the ratio of the two times is the
                # relative speed of the core types, needed to judge scaling beyond the fast cores
                r.run("E1", f"{inp['id']}_seq_slow_core_L{k}", "pi_eval_seq", ["--mode", "seq"], [inp["path"]] * reps,
                      base_labels(inp, "seq", 1, k, variant="baseline_slow_core"), cpu=r.cores[-1][1][0])
            if r.a.skip_faithful:
                continue
            # one evaluation and no warm-up per launch: the faithful variant takes minutes per image
            r.run("E1", f"{inp['id']}_faithful_L{k}", "pi_eval_seq", ["--mode", "seq", "--faithful"], [inp["path"]],
                  base_labels(inp, "seq", 1, k, variant="faithful"), warmup=False, timeout=6 * 3600)
    if r.a.skip_faithful:
        log("  E1 faithful variant skipped (--skip-faithful)")


def e2(r, inputs, reps, sweep, launches):
    for k in range(launches):
        for inp in inputs:
            r.run("E2", f"{inp['id']}_seq_L{k}", "pi_eval_seq", ["--mode", "seq"], [inp["path"]] * reps,
                  base_labels(inp, "seq", 1, k, baseline=True))
            for mode in ("naive", "intra", "graph"):
                for t in sweep:
                    r.run("E2", f"{inp['id']}_{mode}_t{t}_L{k}", "pi_eval", ["--mode", mode, "--threads", str(t)],
                          [inp["path"]] * reps, base_labels(inp, mode, t, k))


def second_thread_count(r, tmax):
    """The smaller thread count of E3: on a hybrid processor the number of fast cores, so that
    one set of runs uses identical cores only; with hyper-threading one thread per physical
    core; else half the maximum."""
    if r.hybrid:
        fast = fast_core_count(r.cores)
        return fast if 2 <= fast < tmax else 0
    if 2 <= r.physical < tmax:
        return r.physical
    return tmax // 2 if tmax // 2 >= 2 else 0


def e3_thread_counts(r, tmax):
    second = second_thread_count(r, tmax)
    return [tmax] + ([second] if second else [])


def e3(r, inputs, reps, tmax, launches):
    for k in range(launches):
        for inp in first_image(inputs):
            for t in e3_thread_counts(r, tmax):
                for mode in ("intra", "graph"):
                    common = ["--mode", mode, "--threads", str(t)]
                    r.run("E3", f"{inp['id']}_{mode}_t{t}_default_L{k}", "pi_eval", common, [inp["path"]] * reps,
                          base_labels(inp, mode, t, k, group="default", value="default", is_default=True))
                    for group, opt, values in ([] if r.a.quick and mode == "graph" else SWITCHES):
                        for v in values[1:]:
                            r.run("E3", f"{inp['id']}_{mode}_t{t}_{group}-{tag(v)}_L{k}", "pi_eval", common + [opt, v],
                                  [inp["path"]] * reps, base_labels(inp, mode, t, k, group=group, value=v, is_default=False))
                r.run("E3", f"{inp['id']}_graph_t{t}_light-serial_L{k}", "pi_eval",
                      ["--mode", "graph", "--threads", str(t), "--light", "serial"], [inp["path"]] * reps,
                      base_labels(inp, "graph", t, k, group="light", value="serial", is_default=False))


def e4_thread_counts(r, tmax):
    """Thread counts of the load-balance experiment E4 and of the task trace E5: the maximum,
    and a second count wherever the maximum mixes unequal hardware threads. On a hybrid
    processor that is the fast cores alone, because unequal cores unbalance a static schedule
    by themselves. With hyper-threading it is one thread per physical core, which is also
    where the version without the task graph tends to be fastest."""
    if r.hybrid:
        second = second_thread_count(r, tmax)
    else:
        second = r.physical if 2 <= r.physical < tmax else 0
    return [tmax] + ([second] if second else [])


def e4(r, inputs, reps, tmax, launches):
    # no warm-up: --balance accumulates over everything the process evaluates
    for k in range(launches):
        for inp in first_image(inputs):
            for t in e4_thread_counts(r, tmax):
                for group, opt, values in BALANCE:
                    for v in values:
                        r.run("E4", f"{inp['id']}_intra_t{t}_{group}-{tag(v)}_L{k}", "pi_eval",
                              ["--mode", "intra", "--threads", str(t), "--balance", opt, v], [inp["path"]] * reps,
                              base_labels(inp, "intra", t, k, group=group, value=v, is_default=v == values[0]),
                              warmup=False)


def e5(r, inputs, tmax, launches):
    for k in range(launches):
        for inp in first_image(inputs):
            for t in e4_thread_counts(r, tmax):
                for mode in ("intra", "graph"):
                    name = f"{inp['id']}_{mode}_t{t}_L{k}"
                    trace = os.path.join(r.raw, "E5", name + ".trace")
                    os.makedirs(os.path.dirname(trace), exist_ok=True)
                    r.run("E5", name, "pi_eval", ["--mode", mode, "--threads", str(t), "--trace", trace], [inp["path"]],
                          base_labels(inp, mode, t, k), extra_files=[trace])


def hybrid_workers(t, divisors=(2, 4, 8)):
    """Image workers of the hybrid strategies at T threads: [(rule, K)] for K = T/2, T/4 and T/8
    (or the given divisors), each kept only when it gives at least 2 workers with at least 2
    threads per image. Every image gets floor(T / K) threads, so K * floor(T / K) threads are busy."""
    out = []
    for d in divisors:
        k = t // d
        if k >= 2 and t // k >= 2 and k not in [x[1] for x in out]:
            out.append((f"T/{d}", k))
    return out


def matrix_runs(tmax, quick):
    """Strategy matrix of E6: (strategy, mode, image workers, prefetch, forest order, workers rule)."""
    if quick:  # one run of each kind
        return [("per_image", "intra", tmax, 0, "image", "T"), ("per_image", "intra", tmax, 1, "image", "T"),
                ("in_image", "intra", 1, 0, "image", "1"), ("in_image", "graph", 1, 0, "image", "1"),
                ("per_image", "intra", tmax, 0, "tree", "T")]
    configs = [("per_image", "intra", tmax, "T")]                              # (a) one image per thread
    configs += [("in_image", "intra", 1, "1"), ("in_image", "graph", 1, "1")]  # (b) all threads in one image
    # (c) K images, T / K threads each, with either version inside an image: the task graph
    # pays off as the threads per image grow, so it is measured up to T/16 workers
    configs += [("hybrid", mode, k, rule) for rule, k in hybrid_workers(tmax, (2, 4, 8, 16))
                for mode in ("intra", "graph")]
    runs = [(s, m, k, p, "image", rule) for (s, m, k, rule) in configs for p in (0, 1)]
    return runs + [("per_image", "intra", tmax, 0, "tree", "T"), ("in_image", "intra", 1, 0, "tree", "1")]


def scaling_runs(t):
    """Image-level strategies of the E6 strong scaling at T threads: (strategy, mode, image
    workers, workers rule). With one thread the strategies coincide, so only the two modes
    are run."""
    runs = [("per_image", "intra", t, "T")] if t > 1 else []            # one image per thread
    runs += [("in_image", "graph", 1, "1"), ("in_image", "intra", 1, "1")]  # all threads inside one image
    return runs + [("hybrid", "intra", k, rule) for rule, k in hybrid_workers(t)]


def e6_scaling(r, plan6, sweep, reps):
    if not plan6["scaling"]:
        log("  E6 scaling skipped: no image set available (run tools/fetch_data.sh)")
        return
    set_name, imgs = plan6["scaling"]
    listing = write_listing(r, set_name, imgs)
    stem = f"scaling_{set_tag(set_name, imgs)}"
    log(f"  E6 strong scaling of the image-level strategies: set {set_name}, {len(imgs)} image(s), "
        f"threads {sweep}, {reps} launch(es)")
    for rep in range(reps):
        labels = {"group": "scaling", "set": set_name, "n_images": len(imgs), "prefetch": 0, "rf_order": "image",
                  "launch": rep, "repetition": rep}
        # the sequential baseline over the same set, pinned like every sequential run
        r.run("E6", f"{stem}_seq_r{rep}", "pi_eval_seq", ["--mode", "seq", "--list", listing], [],
              dict(labels, mode="seq", threads=1, image_workers=1, strategy="sequential", workers_rule="1"),
              bind="spread,close")
        for t in sweep:
            for strategy, mode, k, rule in scaling_runs(t):
                r.run("E6", f"{stem}_{strategy}_{mode}_t{t}_k{k}_r{rep}", "pi_eval",
                      ["--mode", mode, "--threads", str(t), "--image-workers", str(k), "--rf-order", "image", "--list", listing],
                      [], dict(labels, mode=mode, threads=t, image_workers=k, strategy=strategy, workers_rule=rule),
                      bind="spread,close")


def e6_matrix(r, plan6, tmax, reps):
    if not plan6["sets"]:
        log("  E6 skipped: no image set available (run tools/fetch_data.sh)")
        return
    runs = matrix_runs(tmax, r.a.quick)
    log(f"  E6 strategy matrix: {len(runs)} configuration(s) x {reps} launch(es) on "
        + ", ".join(f"{s} ({len(imgs)})" for s, imgs in plan6["sets"]))
    for rep in range(reps):
        for set_name, imgs in plan6["sets"]:
            listing = write_listing(r, set_name, imgs)
            for strategy, mode, k, prefetch, order, rule in runs:
                args = ["--mode", mode, "--threads", str(tmax), "--image-workers", str(k), "--rf-order", order,
                        "--list", listing]
                if prefetch:
                    args.append("--prefetch")
                name = (f"{set_tag(set_name, imgs)}_{strategy}_{mode}_k{k}_{'prefetch' if prefetch else 'noprefetch'}"
                        f"_rf-{order}_r{rep}")
                # image level spread over the machine, each image's team on neighbouring cores
                r.run("E6", name, "pi_eval", args, [], {"group": "matrix", "mode": mode, "threads": tmax,
                      "image_workers": k, "strategy": strategy, "workers_rule": rule, "prefetch": prefetch,
                      "rf_order": order, "set": set_name, "n_images": len(imgs), "launch": rep, "repetition": rep},
                      bind="spread,close")


def e6(r, plan6, sweep, tmax, reps):
    """Scaling first: it is the shorter part, and an interrupted run then still has it."""
    errors = []
    for part in (lambda: e6_scaling(r, plan6, sweep, reps), lambda: e6_matrix(r, plan6, tmax, reps)):
        try:
            part()
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - the other part must still run
            errors.append(str(exc))
            log(f"  E6 part stopped: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))


def e7(r, sets, tmax, inputs):
    out = os.path.join(r.raw, "E7")
    os.makedirs(out, exist_ok=True)
    quick = r.a.quick
    # ---- correctness of every mode on dataset images (not the calibration images) ----
    order = ["Set5", "Set14", "BSD100", "Urban100"]
    names = sorted({s for (s, m) in sets if m == "bicubic_x4" and s != "bundled"},
                   key=lambda s: (order.index(s) if s in order else len(order) + (s == "div2k_val"), s))
    picked = []
    for s in names:
        picked += [(s, p) for p in sets[(s, "bicubic_x4")][:2]]
    picked = picked[:2 if quick else 6] or [("bundled", p) for p in sets.get(("bundled", "bicubic_x4"), [])[:2 if quick else 3]]
    # the first image of the timing experiments, at both size classes
    picked += [("input", i["path"]) for i in first_image(inputs)]
    log_path = os.path.join(out, "check_parallel.log")
    meta_path = os.path.join(out, "check_parallel.meta.json")
    done = False
    if not r.a.force and os.path.isfile(meta_path):
        try:
            old = json.load(open(meta_path))
            done = old.get("returncode") == 0 and old.get("layout") == LAYOUT
        except ValueError:
            pass
    if done:
        r.reused += 1
    elif picked:
        # check_parallel.py writes its dumps to ./tests/out and reads ./models: give it a scratch
        # directory. Its dumps are keyed by file name, so the sample gets unique names.
        work = os.path.join(out, "work")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(os.path.join(work, "sample"))
        sample = []
        for s, p in picked:
            sample.append(os.path.join(work, "sample", f"{s}__{os.path.basename(p)}"))
            shutil.copyfile(p, sample[-1])
        link = os.path.join(work, "models")
        if not os.path.exists(link):
            os.symlink(os.path.join(ROOT, "models"), link)
        threads = ",".join(str(t) for t in sorted({1, min(2, tmax), min(4, tmax), tmax}))
        cmd = [sys.executable, os.path.join(ROOT, "tests", "check_parallel.py"), "--quick", "--pirm",
               "--bin", os.path.join(ROOT, "pi_eval"), "--seq", os.path.join(ROOT, "pi_eval_seq"),
               "--threads", threads, *sample]
        t0 = time.time()
        with open(log_path, "w") as lf:
            lf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            lf.flush()
            try:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=work, timeout=r.a.timeout).returncode
            except (subprocess.TimeoutExpired, OSError) as e:
                rc = -1
                lf.write(f"\n{e}\n")
        shutil.rmtree(work, ignore_errors=True)
        json.dump({"layout": LAYOUT, "experiment": "E7", "name": "check_parallel", "command": cmd, "returncode": rc,
                   "threads": threads, "images": [p for _s, p in picked],
                   "elapsed_seconds": round(time.time() - t0, 3)}, open(meta_path, "w"), indent=1)
        log(f"  E7 check_parallel on {len(sample)} dataset image(s): {'ok' if rc == 0 else 'FAILED (see %s)' % log_path}")
        if rc == 0:
            r.ran += 1
        else:
            r.failed += 1
            r.failures.append(f"E7/check_parallel (exit {rc})")
    # ---- PI of every image set and method ----
    for (s, m), imgs in sorted(sets.items()):
        if quick and s != "bundled":
            continue
        if r.a.e7_max_images > 0:
            imgs = imgs[:r.a.e7_max_images]
        listing = os.path.join(out, f"pi_{s}_{m}.txt")
        with open(listing, "w") as f:
            f.write("\n".join(imgs) + "\n")
        k = min(tmax, len(imgs))
        r.run("E7", f"pi_{s}_{m}", "pi_eval", ["--mode", "intra", "--threads", str(tmax), "--image-workers", str(k),
              "--list", listing], [], {"mode": "intra", "threads": tmax, "image_workers": k, "set": s, "method": m,
              "n_images": len(imgs)}, bind="spread,close", warmup=False)


def estimate(r, inputs, n, sweep, tmax, plan6, sets, selected):
    """Rough run-time forecast from one sequential evaluation of the first input.

    n holds the repetition counts: reps (evaluations per launch), launches, e2_launches,
    e6_reps. The time of an evaluation is taken as proportional to the number of pixels; 85%
    of the work of one image is assumed to scale with the thread count, and 95% of the work
    of an image set, where whole images can run side by side.
    """
    inp = inputs[0]
    scratch = os.path.join(r.raw, "calibration")
    if not r.run("calibration", f"{inp['id']}_seq", "pi_eval_seq", ["--mode", "seq"], [inp["path"]],
                 base_labels(inp, "seq", 1, 0), warmup=False):
        return
    t1 = None
    for line in open(os.path.join(scratch, f"{inp['id']}_seq.report")):
        if line.startswith("image "):
            t1 = float(dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)["wall"])
    if not t1:
        return
    per_px = t1 / (inp["width"] * inp["height"])

    def seq(i):
        return per_px * i["width"] * i["height"]

    def factor(threads, scalable=0.85):
        return (1 - scalable) + scalable / threads

    evals = n["reps"] + 1  # with the warm-up evaluation
    first = first_image(inputs)
    est = {}
    est["E1"] = n["launches"] * evals * sum(seq(i) for i in first)
    est["E2"] = n["e2_launches"] * evals * sum(seq(i) for i in inputs) * (1 + 3 * sum(factor(t) for t in sweep))
    per_switch = 12 if r.a.quick else 23
    est["E3"] = n["launches"] * evals * per_switch * sum(seq(i) for i in first) * sum(factor(t) for t in e3_thread_counts(r, tmax))
    est["E4"] = n["launches"] * n["reps"] * 9 * sum(seq(i) for i in first) * sum(factor(t) for t in e4_thread_counts(r, tmax))
    est["E5"] = n["launches"] * 2 * 2 * sum(seq(i) for i in first) * sum(factor(t) for t in e4_thread_counts(r, tmax))
    px = plan6["pixels"]
    parts = {}
    if plan6["scaling"]:
        name, imgs = plan6["scaling"]
        one_pass = (len(imgs) + 1) * per_px * (px.get(name) or inp["width"] * inp["height"])
        parts["strong scaling"] = n["e6_reps"] * one_pass * (1 + sum(len(scaling_runs(t)) * factor(t, 0.95) for t in sweep))
    parts["strategy matrix"] = n["e6_reps"] * len(matrix_runs(tmax, r.a.quick)) * factor(tmax, 0.95) * sum(
        (len(imgs) + 1) * per_px * (px.get(name) or inp["width"] * inp["height"]) for name, imgs in plan6["sets"])
    est["E6"] = sum(parts.values())
    check_threads = sorted({1, min(2, tmax), min(4, tmax), tmax})
    est["E7"] = (sum(len(v) for (s, m), v in sets.items() if not r.a.quick or s == "bundled") * t1 / 4 * factor(tmax)
                 + (sum(seq(i) for i in first) + 6 * t1 / 4) * (3 + 3 * sum(factor(t) for t in check_threads)))
    total = sum(v for k, v in est.items() if k in selected)
    log("Estimated run time (rough; assumes time proportional to pixels, 85% of the work of an image and 95% of the "
        "work of an image set scaling with threads):")
    for k in ALL:
        if k in selected:
            log(f"  {k}  {est[k] / 60:7.1f} min")
            if k == "E6":
                for part, v in parts.items():
                    log(f"        {v / 60:7.1f} min  {part}")
    hours = f" ({total / 3600:.1f} h)" if total >= 5400 else ""
    log(f"  total about {total / 60:.0f} min{hours}" + ("" if r.a.skip_faithful or "E1" not in selected
        else f", plus the faithful variant ({n['launches']} launch(es) of one evaluation per size class, each roughly 20 "
             "times the sequential baseline)"))
    return est


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="results directory of this run")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--only", default="", help="comma-separated subset, e.g. E2,E3 (default: all)")
    ap.add_argument("--quick", action="store_true", help="smoke test: bundled images, 1 launch, 1 repetition, few thread counts")
    ap.add_argument("--reps", type=int, default=0, help="evaluations inside one launch of a single-image configuration (default 5; 1 with --quick)")
    ap.add_argument("--launches", type=int, default=0, help="launches (separate processes) per configuration of E1, E3, E4, E5 (default 3; 1 with --quick)")
    ap.add_argument("--e2-launches", type=int, default=0, help="launches per configuration of E2 (default 2; 1 with --quick)")
    ap.add_argument("--e6-reps", type=int, default=0, help="launches per throughput configuration (default 3; 1 with --quick)")
    ap.add_argument("--e6-images", type=int, default=0,
                    help="cap on the images used per set in E6 (default: every image of the set)")
    ap.add_argument("--e7-max-images", type=int, default=100, help="images scored per set and method (0 = all)")
    ap.add_argument("--threads-max", type=int, default=0, help="cap on the thread count (default: all usable CPUs)")
    ap.add_argument("--skip-faithful", action="store_true")
    ap.add_argument("--no-pin", action="store_true", help="do not set OMP_PROC_BIND / OMP_PLACES")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds before one run is abandoned")
    ap.add_argument("--force", action="store_true", help="repeat runs that already have a report")
    a = ap.parse_args()

    selected = [e.strip().upper() for e in a.only.split(",") if e.strip()] or ALL
    unknown = [e for e in selected if e not in ALL]
    if unknown:
        sys.exit(f"unknown experiment(s) {', '.join(unknown)}; choose from {', '.join(ALL)}")
    for b in ("pi_eval", "pi_eval_seq"):
        if not os.access(os.path.join(ROOT, b), os.X_OK):
            sys.exit(f"{b} not found: run `make` first")
    a.results = os.path.abspath(a.results)
    a.data = os.path.abspath(a.data)
    if a.quick:
        a.skip_faithful = True
    n = {"reps": a.reps if a.reps > 0 else (1 if a.quick else 5),
         "launches": a.launches if a.launches > 0 else (1 if a.quick else 3),
         "e2_launches": a.e2_launches if a.e2_launches > 0 else (1 if a.quick else 2),
         "e6_reps": a.e6_reps if a.e6_reps > 0 else (1 if a.quick else 3)}

    logical, physical = cpu_topology()
    tmax = min(logical, a.threads_max) if a.threads_max > 0 else logical
    physical = min(physical, tmax)
    cores = core_classes()
    hybrid = is_hybrid(cores)
    sweep = thread_sweep(tmax, physical, a.quick, fast_core_count(cores) if hybrid else 0)
    inputs = load_inputs(a)
    sets = image_sets(a)
    plan6 = throughput_plan(a, sets, tmax)
    r = Runner(a, tmax, physical, cores)
    os.makedirs(r.raw, exist_ok=True)
    plan = {"layout": LAYOUT, "experiments": selected, "quick": a.quick,
            "repetitions": n["reps"], "launches": n["launches"], "e2_launches": n["e2_launches"],
            "e6_repetitions": n["e6_reps"],
            "threads_max": tmax, "logical_cpus": logical, "physical_cores": physical, "thread_sweep": sweep,
            "pinning": None if a.no_pin else {"single image": f"OMP_PROC_BIND=close OMP_PLACES={r.places}",
                                              "image sets (E6, E7)": f"OMP_PROC_BIND=spread,close OMP_PLACES={r.places}",
                                              "sequential binary": f"taskset -c {cores[0][1][0]}" if r.taskset and cores else None},
            "hybrid": hybrid,
            "cores": [{"max_khz": f, "cpus": cpus} for f, cpus in cores],
            "inputs": inputs,
            "inputs_by_experiment": {"E1": [i["id"] for i in first_image(inputs)], "E2": [i["id"] for i in inputs],
                                     "E3": [i["id"] for i in first_image(inputs)],
                                     "E4": [i["id"] for i in first_image(inputs)],
                                     "E5": [i["id"] for i in first_image(inputs)]},
            "e6_sets": [{"set": s, "n_images": len(imgs), "mean_pixels": round(plan6["pixels"].get(s, 0))}
                        for s, imgs in plan6["sets"]],
            "e6_images_cap": a.e6_images if a.e6_images > 0 else None,
            "e6_scaling_set": ({"set": plan6["scaling"][0], "n_images": len(plan6["scaling"][1])}
                               if plan6["scaling"] else None),
            "image_sets": {f"{s}/{m}": len(v) for (s, m), v in sorted(sets.items())}}

    def save_plan():
        with open(os.path.join(a.results, "experiment_plan.json"), "w") as f:
            json.dump(plan, f, indent=1)
    save_plan()
    if hybrid:
        log(f"Hybrid processor: {fast_core_count(cores)} fast and {len(cores) - fast_core_count(cores)} slow core(s); "
            "threads are placed on the fastest cores first")
    images = []
    for i in inputs:
        if i["image"] not in images:
            images.append(i["image"])
    log(f"Experiments {', '.join(selected)}: threads {sweep} (max {tmax}, {physical} physical core(s))")
    log(f"  inputs: {len(inputs)} ({len(images)} image(s) x {len({i['size_class'] for i in inputs})} size class(es): "
        f"{', '.join(dict.fromkeys(i['size_class'] for i in inputs))})")
    log(f"  launches per configuration: {n['launches']} (E1, E3, E4, E5), {n['e2_launches']} (E2), {n['e6_reps']} (E6); "
        f"{n['reps']} evaluation(s) per launch")
    est = estimate(r, inputs, n, sweep, tmax, plan6, sets, selected)
    if est:
        plan["estimated_seconds"] = {k: round(v) for k, v in est.items() if k in selected}
        save_plan()

    steps = {"E1": lambda: e1(r, inputs, n["reps"], n["launches"]),
             "E2": lambda: e2(r, inputs, n["reps"], sweep, n["e2_launches"]),
             "E3": lambda: e3(r, inputs, n["reps"], tmax, n["launches"]),
             "E4": lambda: e4(r, inputs, n["reps"], tmax, n["launches"]),
             "E5": lambda: e5(r, inputs, tmax, n["launches"]),
             "E6": lambda: e6(r, plan6, sweep, tmax, n["e6_reps"]),
             "E7": lambda: e7(r, sets, tmax, inputs)}
    status = {}
    for e in selected:
        log(f"== {e}")
        before = r.failed
        t0 = time.time()
        try:
            steps[e]()
            status[e] = "ok" if r.failed == before else f"{r.failed - before} run(s) failed"
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - one broken experiment must not stop the others
            status[e] = f"error: {exc}"
            log(f"  {e} stopped: {exc}")
        status[e] += f" ({(time.time() - t0) / 60:.1f} min)"
    with open(os.path.join(a.results, "experiment_status.json"), "w") as f:
        json.dump({"status": status, "ran": r.ran, "reused": r.reused, "failed": r.failed, "failures": r.failures}, f, indent=1)
    log(f"Runs: {r.ran} new, {r.reused} reused, {r.failed} failed")
    for e in selected:
        log(f"  {e}: {status[e]}")
    return 3 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
