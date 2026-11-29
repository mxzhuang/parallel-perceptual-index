#!/usr/bin/env python3
"""Turn the raw --report files of a results directory into tidy CSV files and summary.txt.

  python3 tools/summarize_results.py results/run-<host>

Reads   <results>/raw/E*/<name>.report + <name>.meta.json, <results>/machine/, run_info.json,
        and the optional <results>/cuda/*.report and <results>/pyiqa/pyiqa.json
Writes  <results>/csv/*.csv (long format, one row per configuration and metric) and
        <results>/summary.txt

Statistics. Every configuration is launched several times (report names end in _L<k> or
_r<k>). The value of one launch is the median over the evaluations inside that launch; the
CSV files give the median, minimum and maximum of these values over the launches, and the
number of launches. For the scaling experiment the same is then done across images:
E2_per_image.csv has one value per input, E2_by_size.csv the median, minimum and maximum
across the images of a size class.

Speedup = median sequential wall time (pi_eval_seq, same input, same machine) divided by the
median wall time of the configuration; efficiency = speedup / threads.

Only the Python standard library is needed.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

MODULES = [f"m{i}" for i in range(1, 9)]
MODULE_NAMES = {"m1": "spatial pyramid", "m2": "block-DCT statistics", "m3": "patch SVD", "m4": "steerable pyramid",
                "m5": "divisive normalization", "m6": "subband statistics", "m7": "NIQE", "m8": "random forests"}
CONFIG_KEYS = ["mode", "variant", "threads", "image_workers", "threads_per_image", "prefetch", "light", "m1",
               "m2_sched", "m7_sched", "m4_level", "m5_gather", "m6_ssim", "rf_sum", "rf_order"]
COMMON = ["machine", "experiment", "input"] + CONFIG_KEYS
STATS = ["metric", "unit", "n", "median", "min", "max"]
# Report layout written by tools/run_experiments.py; reports of an older layout are ignored.
LAYOUT = 2


def kv(text):
    return dict(p.split("=", 1) for p in text.split() if "=" in p)


def parse_report(path):
    rep = {"config": {}, "images": [], "total": {}, "load": []}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("config "):
                c = kv(line[7:])
                for k in ("m2_sched", "m7_sched"):  # "static,0" means the default chunk
                    if c.get(k, "").endswith(",0"):
                        c[k] = c[k][:-2]
                rep["config"] = c
            elif line.startswith("image "):
                m = re.match(r"image name=(.*) valid=(\d) (.*)$", line)
                if m:
                    d = {k: float(v) for k, v in kv(m.group(3)).items()}
                    d["name"], d["valid"] = m.group(1), int(m.group(2))
                    rep["images"].append(d)
            elif line.startswith("total "):
                rep["total"] = {k: float(v) for k, v in kv(line[6:]).items()}
            elif line.startswith("load "):
                d = kv(line[5:])
                rep["load"].append({"loop": d["name"], "threads": int(d["threads"]), "max": float(d["max"]),
                                    "mean": float(d["mean"]), "imbalance": float(d["imbalance"]),
                                    "per_thread": [float(x) for x in d["per_thread"].split(",") if x]})
    return rep


def load_runs(results, exp, ignored=None):
    """Successful runs of one experiment. Reports written before the campaign launched every
    configuration several times have another naming and are counted in `ignored` instead."""
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(results, "raw", exp, "*.meta.json"))):
        try:
            meta = json.load(open(meta_path))
        except ValueError:
            continue
        report = meta_path[:-len(".meta.json")] + ".report"
        if meta.get("returncode") not in (0, 2) or not os.path.isfile(report):
            continue
        if meta.get("layout") != LAYOUT:
            if ignored is not None:
                ignored.append(os.path.relpath(meta_path, results))
            continue
        meta["report"] = parse_report(report)
        meta["_dir"] = os.path.dirname(meta_path)
        runs.append(meta)
    return runs


def by_config(runs):
    """{configuration name: its launches in launch order}; the name is the report name
    without the launch suffix (_L<k> for single-image runs, _r<k> for image-set runs)."""
    groups = {}
    for run in runs:
        groups.setdefault(re.sub(r"_[Lr]\d+$", "", run.get("name", "")), []).append(run)
    for grp in groups.values():
        grp.sort(key=lambda r: r.get("launch", 0))
    return groups


def stat(values):
    values = [v for v in values if v == v]
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values), "min": min(values), "max": max(values)}


def fmt(x):
    if isinstance(x, float):
        return f"{x:.6g}"
    return "" if x is None else str(x)


def common(machine, exp, run, input_name=None):
    row = {"machine": machine, "experiment": exp, "input": input_name or run.get("input", "")}
    cfg = run["report"]["config"]
    for k in CONFIG_KEYS:
        row[k] = cfg.get(k, "")
    # the run's own label is more specific than the program's (e.g. baseline_slow_core)
    if run.get("variant"):
        row["variant"] = run["variant"]
    return row


def stat_row(base, metric, unit, s, **extra):
    row = dict(base)
    row.update({"metric": metric, "unit": unit, "n": s["n"], "median": s["median"], "min": s["min"], "max": s["max"]})
    row.update(extra)
    return row


def image_stats(run):
    """Statistics over the evaluations (image lines) of one launch of a single-image run."""
    imgs = [i for i in run["report"]["images"] if i["valid"]]
    out = {"wall": stat([i["wall"] for i in imgs]), "io": stat([i["io"] for i in imgs])}
    for m in MODULES:
        out[m] = stat([i[m] for i in imgs])
    return out if out["wall"] else None


def launch_stats(runs):
    """Statistics over the launches of one single-image configuration.

    The value of a launch is the median over its evaluations; the result holds, per metric,
    the median, minimum and maximum of these values, plus the number of launches and the
    (median) number of evaluations inside one launch.
    """
    per = [st for st in (image_stats(r) for r in runs) if st]
    if not per:
        return None
    out = {m: stat([st[m]["median"] for st in per]) for m in ["wall", "io"] + MODULES}
    out["launches"] = len(per)
    out["evals"] = int(statistics.median(st["wall"]["n"] for st in per))
    rss = stat([r["report"]["total"].get("peak_rss_mb", float("nan")) for r in runs])
    if rss:
        out["peak_rss_mb"] = rss
    return out


def total_stats(runs, field):
    """Statistics over the launches of an image-set configuration, from the report's total line."""
    return stat([r["report"]["total"].get(field, float("nan")) for r in runs])


def ratio(num, den, scale=1.0):
    """Statistics of num / den for a fixed denominator (a baseline median)."""
    return {"n": num["n"], "median": num["median"] / den / scale, "min": num["min"] / den / scale,
            "max": num["max"] / den / scale}


def inverse_ratio(base, den, scale=1.0):
    """Statistics of base / den for a fixed numerator: a speedup from times."""
    return {"n": den["n"], "median": base / den["median"] / scale, "min": base / den["max"] / scale,
            "max": base / den["min"] / scale}


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([fmt(r.get(c, "")) for c in columns])
    return len(rows)


# ---- machine ---------------------------------------------------------------------------------
def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def machine_info(results):
    info = {}
    run_info = {}
    try:
        run_info = json.load(open(os.path.join(results, "run_info.json")))
    except (OSError, ValueError):
        pass
    mdir = os.path.join(results, "machine")
    lscpu = {}
    for line in read_text(os.path.join(mdir, "lscpu.txt")).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            lscpu.setdefault(k.strip(), v.strip())
    plan = {}
    try:
        plan = json.load(open(os.path.join(results, "experiment_plan.json")))
    except (OSError, ValueError):
        pass
    mem = re.search(r"MemTotal:\s+(\d+)", read_text(os.path.join(mdir, "meminfo.txt")))
    hostname = read_text(os.path.join(mdir, "hostname.txt")).strip()
    info["machine"] = run_info.get("machine_id") or hostname or os.path.basename(os.path.normpath(results))
    info["hostname"] = hostname
    info["cpu_model"] = lscpu.get("Model name", "")
    info["logical_cpus"] = plan.get("logical_cpus", lscpu.get("CPU(s)", ""))
    info["physical_cores"] = plan.get("physical_cores", "")
    info["sockets"] = lscpu.get("Socket(s)", "")
    info["threads_per_core"] = lscpu.get("Thread(s) per core", "")
    info["threads_max"] = plan.get("threads_max", "")
    info["mem_gb"] = round(int(mem.group(1)) / 1048576, 1) if mem else ""
    info["virtualization"] = read_text(os.path.join(mdir, "virt.txt")).strip().splitlines()[0] if read_text(os.path.join(mdir, "virt.txt")).strip() else ""
    info["compiler"] = (read_text(os.path.join(mdir, "gxx.txt")).splitlines() or [""])[0]
    info["kernel"] = read_text(os.path.join(mdir, "uname.txt")).strip()
    info["git_commit"] = run_info.get("git_commit", "")
    info["gpu"] = (read_text(os.path.join(mdir, "gpu.txt")).strip().splitlines() or [""])[0]
    info["omp_pinning"] = "none" if plan.get("pinning") is None and plan else "OMP_PROC_BIND=close OMP_PLACES=cores"
    info["quick"] = int(bool(plan.get("quick", run_info.get("quick", False))))
    info["check"] = run_info.get("check", "")
    return info


MACHINE_COLS = ["machine", "hostname", "cpu_model", "logical_cpus", "physical_cores", "sockets", "threads_per_core",
                "threads_max", "mem_gb", "virtualization", "compiler", "kernel", "git_commit", "gpu", "omp_pinning",
                "quick", "check"]


# ---- experiments -----------------------------------------------------------------------------
LAUNCH_COLS = ["size_class", "image", "launches", "evals_per_launch"]


def launch_extra(run, st):
    return {"size_class": run.get("size_class", ""), "image": run.get("image", ""), "launches": st["launches"],
            "evals_per_launch": st["evals"]}


def plural(n, word):
    return f"{n} {word}{'' if n == 1 else 'es' if word.endswith('ch') else 's'}"


def pi_consistency(results):
    """Every image must get the same PI in every run of the campaign, whatever the version, the
    thread count, the schedule or the launch. Returns (rows, number of reports read).

    Key of an image: the input id for single-image runs, set/method/file for image sets. Two
    kinds of runs are compared with the others separately: the faithful sequential variant
    (must be identical) and the control switch --rf-sum reduction, whose forest sums may
    differ in the last digits by design."""
    groups = {"main": {}, "faithful": {}, "rf_sum-reduction": {}}
    n = 0
    for exp_dir in sorted(glob.glob(os.path.join(results, "raw", "E*"))):
        exp = os.path.basename(exp_dir)
        for run in load_runs(results, exp):
            n += 1
            if run.get("group") == "rf_sum" and run.get("value") == "reduction":
                g = "rf_sum-reduction"
            elif run.get("variant") == "faithful":
                g = "faithful"
            else:
                g = "main"
            for img in run["report"]["images"]:
                if not img["valid"] or "pi" not in img:
                    continue
                if "set" in run:
                    key = f"{run['set']}/{run.get('method', 'bicubic_x4')}/{img['name']}"
                else:
                    key = f"input/{run.get('input', img['name'])}"
                groups[g].setdefault(key, {}).setdefault(img["pi"], []).append(f"{exp}/{run.get('name', '')}")
    rows = []
    for g, keys in groups.items():
        for key, values in sorted(keys.items()):
            ref = groups["main"].get(key, {})
            ref_pi = max(ref, key=lambda v: len(ref[v])) if ref else None
            diff = max(abs(v - ref_pi) for v in values) if ref_pi is not None else ""
            rows.append({"group": g, "image": key, "runs": sum(len(v) for v in values.values()), "pi_values": len(values),
                         "pi": repr(max(values, key=lambda v: len(values[v]))), "max_abs_diff_to_main": diff,
                         "example_runs": "; ".join(v[0] for v in values.values()) if len(values) > 1 else ""})
    return rows, n


def load_check(results):
    """CPU use of other processes during every run (recorded by tools/run_experiments.py)."""
    rows = []
    for exp_dir in sorted(glob.glob(os.path.join(results, "raw", "E*"))):
        exp = os.path.basename(exp_dir)
        for run in load_runs(results, exp):
            load = run.get("load") or {}
            if "outside_cpus" in load:
                rows.append({"experiment": exp, "name": run.get("name", ""), "threads": run.get("threads", ""),
                             "elapsed_seconds": run.get("elapsed_seconds", ""), "own_cpus": load.get("own_cpus", ""),
                             "outside_cpus": load["outside_cpus"], "loadavg_before": load.get("loadavg_before", "")})
    return rows


def summarize(results, out=None):
    results = os.path.abspath(results)
    out = out or os.path.join(results, "csv")
    os.makedirs(out, exist_ok=True)
    info = machine_info(results)
    machine = info["machine"]
    written = {}
    text = []
    ignored = []
    plan = {}
    try:
        plan = json.load(open(os.path.join(results, "experiment_plan.json")))
    except (OSError, ValueError):
        pass

    def emit(name, columns, rows):
        if rows:
            written[name] = write_csv(os.path.join(out, name), columns, rows)
        else:  # a file of an earlier summary must not survive with outdated content
            try:
                os.remove(os.path.join(out, name))
            except OSError:
                pass

    emit("machine.csv", MACHINE_COLS, [info])
    text.append(f"Machine {machine}: {info['cpu_model']}, {info['logical_cpus']} logical CPU(s), "
                f"{info['physical_cores']} physical core(s), {info['mem_gb']} GB, virtualization: {info['virtualization'] or 'unknown'}")
    text.append(f"Compiler: {info['compiler']}; commit {info['git_commit']}; pinning: {info['omp_pinning']}")
    if info["quick"]:
        text.append("QUICK RUN: smoke-test settings (bundled images, few repetitions); the numbers are not measurements to report.")
    if info["check"] and info["check"] != "passed":
        text.append(f"*** accuracy check: {info['check'].upper()} -- see logs/03_check.log ***")
    elif info["check"]:
        text.append("accuracy check: passed")
    text.append("Statistics: per launch the median over its evaluations; then median [min, max] over the launches.")

    # E1 ---------------------------------------------------------------------------------------
    rows = []
    for _key, grp in sorted(by_config(load_runs(results, "E1", ignored)).items()):
        st = launch_stats(grp)
        if not st:
            continue
        run = grp[0]
        base = dict(common(machine, "E1", run), **launch_extra(run, st))
        total = sum(st[m]["median"] for m in MODULES)
        rows.append(stat_row(base, "wall", "s", st["wall"]))
        rows.append(stat_row(base, "io", "s", st["io"]))
        for m in MODULES:
            rows.append(stat_row(base, m, "s", st[m], share=st[m]["median"] / total if total else ""))
        rows.append(stat_row(base, "modules_sum", "s", {"n": st["wall"]["n"], "median": total, "min": total, "max": total}))
        text.append(f"\nE1 cost breakdown, {base['variant']} sequential, input {base['input']} "
                    f"({plural(st['launches'], 'launch')} of {plural(st['evals'], 'evaluation')}): wall {st['wall']['median']:.3f} s "
                    f"[{st['wall']['min']:.3f}, {st['wall']['max']:.3f}]")
        for m in MODULES:
            text.append(f"  {m.upper()} {MODULE_NAMES[m]:24s} {st[m]['median']:9.3f} s  {100 * st[m]['median'] / total if total else 0:5.1f}%")
    emit("E1_cost_breakdown.csv", COMMON + STATS + ["share"] + LAUNCH_COLS, rows)

    # E2 ---------------------------------------------------------------------------------------
    rows, image_rows, size_rows = [], [], []
    agg = [(grp[0], launch_stats(grp)) for _key, grp in sorted(by_config(load_runs(results, "E2", ignored)).items())]
    agg = [(run, st) for run, st in agg if st]
    base_stats = {run["input"]: st for run, st in agg if run.get("baseline")}
    per_size = {}   # (size class, mode, threads) -> {metric: [value per image]}
    size_order = []
    for run, st in agg:
        base = dict(common(machine, "E2", run), **launch_extra(run, st))
        t = int(base["threads"])
        ref = None if run.get("baseline") else base_stats.get(run["input"])
        values = {"wall": st["wall"]["median"]}
        rows.append(stat_row(base, "wall", "s", st["wall"]))
        for m in MODULES:
            rows.append(stat_row(base, m, "s", st[m]))
            values[m] = st[m]["median"]
        sp = None
        if ref:
            sp = inverse_ratio(ref["wall"]["median"], st["wall"])
            rows.append(stat_row(base, "speedup", "x", sp))
            rows.append(stat_row(base, "efficiency", "fraction", inverse_ratio(ref["wall"]["median"], st["wall"], t)))
            values["speedup"], values["efficiency"] = sp["median"], sp["median"] / t
            for m in MODULES:
                if st[m]["median"] > 0 and st[m]["min"] > 0 and st[m]["max"] > 0:
                    msp = inverse_ratio(ref[m]["median"], st[m])
                    rows.append(stat_row(base, f"speedup_{m}", "x", msp))
                    values[f"speedup_{m}"] = msp["median"]
        # one row per input and metric, with the speedup over the baseline of the same input
        ident = {"machine": machine, "input": base["input"], "size_class": base["size_class"], "image": base["image"],
                 "width": run.get("input_width", ""), "height": run.get("input_height", ""), "mode": base["mode"],
                 "threads": base["threads"], "launches": st["launches"]}
        for metric in ["wall"] + MODULES:
            row = dict(ident, metric=metric, unit="s", median=st[metric]["median"], min=st[metric]["min"], max=st[metric]["max"])
            if ref:
                row["baseline"] = ref[metric]["median"]
                key = "speedup" if metric == "wall" else f"speedup_{metric}"
                row["speedup"] = values.get(key, "")
                if metric == "wall":
                    row["efficiency"] = values["efficiency"]
            image_rows.append(row)
        size = base["size_class"] or base["input"]
        if size not in size_order:
            size_order.append(size)
        slot = per_size.setdefault((size, base["mode"], t), {})
        for metric, v in values.items():
            slot.setdefault(metric, []).append(v)
    emit("E2_scaling.csv", COMMON + STATS + LAUNCH_COLS, rows)
    emit("E2_per_image.csv", ["machine", "input", "size_class", "image", "width", "height", "mode", "threads", "metric",
                              "unit", "launches", "median", "min", "max", "baseline", "speedup", "efficiency"], image_rows)
    units = {"wall": "s", "speedup": "x", "efficiency": "fraction"}
    for (size, mode, t), metrics in sorted(per_size.items(), key=lambda kv: (size_order.index(kv[0][0]), kv[0][1], kv[0][2])):
        for metric in ["wall", "speedup", "efficiency"] + MODULES + [f"speedup_{m}" for m in MODULES]:
            v = stat(metrics.get(metric, []))
            if v:
                size_rows.append({"machine": machine, "size_class": size, "mode": mode, "threads": t, "metric": metric,
                                  "unit": units.get(metric, "x" if metric.startswith("speedup") else "s"),
                                  "n_images": v["n"], "median": v["median"], "min": v["min"], "max": v["max"]})
    emit("E2_by_size.csv", ["machine", "size_class", "mode", "threads", "metric", "unit", "n_images", "median", "min", "max"], size_rows)
    for size in size_order:
        threads = sorted({t for (sz, mode, t) in per_size if sz == size and mode != "seq"})
        seq = stat(per_size.get((size, "seq", 1), {}).get("wall", []))
        if not threads or not seq:
            continue
        text.append(f"\nE2 strong scaling, size class {size}: {plural(seq['n'], 'image')}, sequential baseline "
                    f"{seq['median']:.3f} s [{seq['min']:.3f}, {seq['max']:.3f}] across images")
        text.append("  speedup: median [min, max] across images (per image: E2_per_image.csv)")
        text.append("  threads  " + "".join(f"{t:>20d}" for t in threads))
        for mode in ("naive", "intra", "graph"):
            cells = []
            for t in threads:
                v = stat(per_size.get((size, mode, t), {}).get("speedup", []))
                cells.append(f"{v['median']:6.2f} [{v['min']:5.2f},{v['max']:5.2f}]" if v else " " * 20)
            if any(c.strip() for c in cells):
                text.append(f"  {mode:8s} " + "".join(cells))

    # E3 ---------------------------------------------------------------------------------------
    rows = []
    agg = [(grp[0], launch_stats(grp)) for _key, grp in sorted(by_config(load_runs(results, "E3", ignored)).items())]
    agg = [(run, st) for run, st in agg if st]
    defaults = {(r["input"], r["mode"], r["threads"]): st["wall"]["median"] for r, st in agg if r.get("is_default")}
    lines = []
    for run, st in agg:
        base = common(machine, "E3", run)
        extra = dict(launch_extra(run, st), group=run.get("group", ""), value=run.get("value", ""),
                     is_default=int(bool(run.get("is_default"))))
        d = defaults.get((run["input"], run["mode"], run["threads"]))
        rows.append(stat_row(base, "wall", "s", st["wall"], rel_to_default=st["wall"]["median"] / d if d else "", **extra))
        for m in MODULES:
            rows.append(stat_row(base, m, "s", st[m], **extra))
        rss = st.get("peak_rss_mb")
        if rss:
            rows.append(stat_row(base, "peak_rss_mb", "MB", rss, **extra))
        lines.append((run["input"], run["threads"], run["mode"], extra["group"], extra["value"], st["wall"]["median"],
                      st["wall"]["median"] / d if d else float("nan"), rss["max"] if rss else 0, st["launches"]))
    emit("E3_ablations.csv", COMMON + ["group", "value", "is_default"] + STATS + ["rel_to_default"] + LAUNCH_COLS, rows)
    if lines:
        text.append("\nE3 ablations (median wall time over the launches; ratio to the default configuration of the same "
                    "input, mode and thread count)")
        for inp, t, mode, group, value, wall, rel, rss, n in sorted(lines, key=lambda x: (x[0], -x[1], x[2], x[3] != "default", x[3], x[4])):
            text.append(f"  {inp:28s} t={t:<3d} {mode:6s} {group:10s} {value:13s} {wall:9.3f} s  x{rel:5.3f}  peak {rss:7.0f} MB  ({n} launch(es))")

    # E4 ---------------------------------------------------------------------------------------
    rows, thread_rows = [], []
    loop_of = {"m2_sched": "m2_windows", "m7_sched": "m7_blocks", "m6_ssim": "m6_ssim"}
    for _key, grp in sorted(by_config(load_runs(results, "E4", ignored)).items()):
        run = grp[0]
        base = common(machine, "E4", run)
        loop = loop_of.get(run.get("group"))  # only the loop whose schedule this configuration varies
        loads = [ld for g in grp for ld in g["report"]["load"] if ld["loop"] == loop]
        if not loads:
            continue
        extra = {"group": run["group"], "value": run["value"], "loop": loop, "size_class": run.get("size_class", ""),
                 "launches": len(loads)}
        imb = stat([ld["imbalance"] for ld in loads])
        rows.append(dict(base, **extra, loop_threads=loads[0]["threads"], busy_max=statistics.median(ld["max"] for ld in loads),
                         busy_mean=statistics.median(ld["mean"] for ld in loads), imbalance=imb["median"],
                         imbalance_min=imb["min"], imbalance_max=imb["max"]))
        width = min(len(ld["per_thread"]) for ld in loads)
        for i in range(width):
            thread_rows.append({"machine": machine, "input": base["input"], "mode": base["mode"], "threads": base["threads"],
                                **extra, "thread": i, "busy_seconds": statistics.median(ld["per_thread"][i] for ld in loads)})
    emit("E4_load_balance.csv", COMMON + ["group", "value", "loop", "loop_threads", "busy_max", "busy_mean", "imbalance",
                                          "size_class", "launches", "imbalance_min", "imbalance_max"], rows)
    emit("E4_load_balance_threads.csv", ["machine", "input", "mode", "threads", "group", "value", "loop", "thread",
                                         "busy_seconds", "size_class", "launches"], thread_rows)
    if rows:
        text.append("\nE4 load balance (per-thread busy time, max / mean; 1.0 is perfectly balanced; median [min, max] over the launches)")
        for r in rows:
            text.append(f"  {r['input']:28s} {r['loop']:11s} {r['value']:10s} threads {r['loop_threads']:<3d} max/mean {r['imbalance']:.3f} "
                        f"[{r['imbalance_min']:.3f}, {r['imbalance_max']:.3f}]")

    # E5 ---------------------------------------------------------------------------------------
    rows = []
    for run in load_runs(results, "E5", ignored):
        for name in run.get("files", []):
            path = os.path.join(run["_dir"], name)
            if not os.path.isfile(path):
                continue
            with open(path) as f:
                next(f, None)
                for line in f:
                    p = line.split()
                    if len(p) == 5:
                        rows.append({"machine": machine, "input": run["input"], "mode": run["mode"], "threads": run["threads"],
                                     "image": p[0], "task": p[1], "start": float(p[2]), "end": float(p[3]), "thread": p[4],
                                     "launch": run.get("launch", 0), "size_class": run.get("size_class", "")})
    emit("E5_trace.csv", ["machine", "input", "mode", "threads", "image", "task", "start", "end", "thread", "launch", "size_class"], rows)
    if rows:
        text.append(f"\nE5 task trace: {len(rows)} task interval(s) recorded")

    # E6 ---------------------------------------------------------------------------------------
    e6_runs = load_runs(results, "E6", ignored)
    set_order = [e["set"] for e in plan.get("e6_sets", [])]

    def set_pos(name):
        return (set_order.index(name) if name in set_order else len(set_order), name)

    # strategy matrix at the maximum thread count, per image set
    rows, lines = [], {}
    matrix = by_config([r for r in e6_runs if r.get("group") != "scaling"])
    for _key, grp in sorted(matrix.items(), key=lambda kv: (set_pos(kv[1][0]["set"]), kv[1][0]["n_images"], kv[0])):
        run = grp[0]
        base = common(machine, "E6", run, input_name=run["set"])
        extra = {"strategy": run["strategy"], "set": run["set"], "n_images": run["n_images"], "launches": len(grp)}
        for metric, unit, field in (("throughput", "images/s", "throughput"), ("wall", "s", "wall"),
                                    ("peak_rss_mb", "MB", "peak_rss_mb"), ("io", "s", "io")):
            v = total_stats(grp, field)
            if v:
                rows.append(stat_row(base, metric, unit, v, **extra))
        tp, rss = total_stats(grp, "throughput"), total_stats(grp, "peak_rss_mb")
        if tp and rss:
            lines.setdefault((run["set"], run["n_images"], run["threads"]), []).append(
                f"  {run['strategy']:10s} {run['mode']:6s} workers {run['image_workers']:<3d} prefetch {run['prefetch']} "
                f"rf-order {run['rf_order']:5s} {tp['median']:8.3f} images/s [{tp['min']:.3f}, {tp['max']:.3f}]  peak {rss['max']:7.0f} MB")
    emit("E6_throughput.csv", COMMON + ["strategy", "set", "n_images"] + STATS + ["launches"], rows)
    for (name, n_images, threads), block in lines.items():
        text.append(f"\nE6 throughput on {name} ({plural(n_images, 'image')}, {plural(threads, 'thread')}; median [min, max] over the launches)")
        text += block

    # strong scaling of the image-level strategies over one image set
    rows = []
    scaling = {}
    for _key, grp in by_config([r for r in e6_runs if r.get("group") == "scaling"]).items():
        run = grp[0]
        scaling.setdefault((run["set"], run["n_images"]), []).append((run, grp))
    for (name, n_images), configs in sorted(scaling.items(), key=lambda kv: (set_pos(kv[0][0]), kv[0][1])):
        tp_of = {(run["strategy"], run["mode"], run["threads"]): total_stats(grp, "throughput") for run, grp in configs}
        seq = tp_of.get(("sequential", "seq", 1))
        # with one thread the image-level strategies of a mode coincide: one measurement serves them all
        one = {mode: tp_of.get(("in_image", mode, 1)) for mode in ("intra", "graph")}
        entries = [(run["strategy"], run, grp) for run, grp in configs]
        entries += [("per_image", run, grp) for run, grp in configs
                    if (run["strategy"], run["mode"], run["threads"]) == ("in_image", "intra", 1)]
        table = {}
        order = {"sequential": 0, "per_image": 1, "hybrid": 2, "in_image": 3}
        for strategy, run, grp in sorted(entries, key=lambda e: (order.get(e[0], 9), e[1]["mode"], e[1]["threads"])):
            cfg = run["report"]["config"]
            t = int(run["threads"])
            base = {"machine": machine, "experiment": "E6", "set": name, "n_images": n_images, "strategy": strategy,
                    "mode": run["mode"], "threads": t, "image_workers": run["image_workers"],
                    "threads_per_image": cfg.get("threads_per_image", ""), "launches": len(grp)}
            tp = total_stats(grp, "throughput")
            for metric, unit, field in (("throughput", "images/s", "throughput"), ("wall", "s", "wall"),
                                        ("peak_rss_mb", "MB", "peak_rss_mb")):
                v = total_stats(grp, field)
                if v:
                    rows.append(stat_row(base, metric, unit, v))
            if not tp or strategy == "sequential":
                continue
            ref = one.get(run["mode"])
            if ref:
                rows.append(stat_row(base, "speedup", "x", ratio(tp, ref["median"])))
                rows.append(stat_row(base, "efficiency", "fraction", ratio(tp, ref["median"], t)))
            if seq:
                rows.append(stat_row(base, "speedup_vs_seq", "x", ratio(tp, seq["median"])))
                rows.append(stat_row(base, "efficiency_vs_seq", "fraction", ratio(tp, seq["median"], t)))
            rss = total_stats(grp, "peak_rss_mb")
            label = {"per_image": "one image per thread", "hybrid": "hybrid, 2 threads per image",
                     "in_image": f"all threads in one image ({run['mode']})"}.get(strategy, strategy)
            table.setdefault(label, {})[t] = (tp["median"], tp["median"] / ref["median"] if ref else float("nan"),
                                              rss["max"] if rss else float("nan"))
        if table:
            threads = sorted({t for cells in table.values() for t in cells})
            text.append(f"\nE6 strong scaling of the image-level strategies on {name} ({plural(n_images, 'image')})"
                        + (f"; sequential baseline {seq['median']:.3f} images/s" if seq else ""))
            text.append("  images/s (speedup over one thread of the same version), median over the launches; peak memory in E6_scaling.csv")
            text.append(f"  {'threads':38s}" + "".join(f"{t:>17d}" for t in threads))
            for label, cells in table.items():
                text.append(f"  {label:38s}" + "".join(f"{cells[t][0]:8.3f} ({cells[t][1]:5.2f}x)" if t in cells else " " * 17
                                                         for t in threads))
    emit("E6_scaling.csv", ["machine", "experiment", "set", "n_images", "strategy", "mode", "threads", "image_workers",
                            "threads_per_image"] + STATS + ["launches"], rows)

    # E7 ---------------------------------------------------------------------------------------
    set_rows, img_rows = [], []
    for run in load_runs(results, "E7", ignored):
        if "set" not in run:
            continue
        imgs = run["report"]["images"]
        valid = [i for i in imgs if i["valid"]]
        tot = run["report"]["total"]
        set_rows.append({"machine": machine, "set": run["set"], "method": run["method"], "n_images": len(imgs),
                         "n_valid": len(valid), "pi": tot.get("pi", ""),
                         "mean_ma": statistics.fmean(i["ma"] for i in valid) if valid else "",
                         "mean_niqe": statistics.fmean(i["niqe"] for i in valid) if valid else "",
                         "wall": tot.get("wall", ""), "throughput": tot.get("throughput", "")})
        for i in imgs:
            img_rows.append({"machine": machine, "set": run["set"], "method": run["method"], "image": i["name"],
                             "valid": i["valid"], "ma": i["ma"], "niqe": i["niqe"], "pi": i["pi"]})
    emit("E7_dataset_pi.csv", ["machine", "set", "method", "n_images", "n_valid", "pi", "mean_ma", "mean_niqe", "wall", "throughput"], set_rows)
    emit("E7_image_scores.csv", ["machine", "set", "method", "image", "valid", "ma", "niqe", "pi"], img_rows)
    if set_rows:
        text.append("\nE7 Perceptual Index per image set and method (lower is better)")
        for r in set_rows:
            if r["n_valid"]:
                text.append(f"  {r['set']:22s} {r['method']:14s} {r['n_valid']:4d} image(s)  PI {r['pi']:.4f}  Ma {r['mean_ma']:.4f}  NIQE {r['mean_niqe']:.4f}")
            else:
                text.append(f"  {r['set']:22s} {r['method']:14s} no image could be scored")
    rows = []
    check_log = os.path.join(results, "raw", "E7", "check_parallel.log")
    verdict = ""
    for line in read_text(check_log).splitlines():
        m = re.match(r"(.{44}) +(\S+) +(\S+) +(\S+) +(\S+)  (ok|FAIL.*)$", line)
        if m and m.group(1).strip() != "configuration":
            rows.append({"machine": machine, "configuration": m.group(1).strip(), "feature_rel": m.group(2),
                         "forest_abs": m.group(3), "niqe_abs": m.group(4), "pi_abs": m.group(5), "result": m.group(6)})
        elif "failure(s)" in line or line.startswith("all parallel"):
            verdict = line
    emit("E7_correctness.csv", ["machine", "configuration", "feature_rel", "forest_abs", "niqe_abs", "pi_abs", "result"], rows)
    if rows:
        text.append(f"E7 correctness on dataset images: {len(rows)} configuration(s), {sum(r['result'] != 'ok' for r in rows)} failure(s). {verdict}")

    # official-code reference on dataset images (optional) ----------------------------------------
    rows = []
    try:
        ref = json.load(open(os.path.join(results, "reference", "reference_check.json")))
        for r in ref.get("images", []):
            rows.append(dict(r, machine=machine))
        if rows:
            text.append(f"\nOfficial-code reference on dataset images: {len(rows)} image(s), "
                        f"{sum(r.get('result') != 'ok' for r in rows)} above the tolerance of {ref.get('tolerance_pi')} on PI; "
                        f"largest |dPI| {max(float(r['pi_abs']) for r in rows):.2e}")
    except (OSError, ValueError, KeyError):
        pass
    emit("E7_reference_check.csv", ["machine", "set", "image", "ma_abs", "niqe_abs", "pi_abs", "f1_rel", "f2_rel", "f3_rel",
                                    "forest_abs", "result"], rows)

    # E8: CUDA extension (optional) ------------------------------------------------------------
    size_of = {i["id"]: i.get("size_class", "") for i in plan.get("inputs", [])}
    cuda = {}
    for path in sorted(glob.glob(os.path.join(results, "cuda", "*.report"))):
        m = re.match(r"(.+)_t(\d+)_L(\d+)\.report$", os.path.basename(path))
        if not m:
            continue
        for line in read_text(path).splitlines():
            if line.startswith("image "):
                fields = kv(line[6:])
                try:
                    values = {k: float(v) for k, v in fields.items() if k != "name"}
                except ValueError:
                    continue
                values["cpu_m5_m6"] = values.get("cpu_m5", 0.0) + values.get("cpu_m6", 0.0)
                cuda.setdefault((m.group(1), int(m.group(2))), []).append(values)
    rows = []
    for (inp, threads), launches in sorted(cuda.items()):
        base = {"machine": machine, "input": inp, "size_class": size_of.get(inp, ""), "threads": threads, "launches": len(launches)}
        for metric in ("total", "gpu_path", "cpu_m5_m6", "light", "m4", "resize", "upload", "m5_moments", "m5_host",
                       "m5_normalize", "m6_ssim", "download", "m6_ggd", "m7", "m8", "cpu_m5", "cpu_m6"):
            v = stat([l[metric] for l in launches if metric in l])
            if v:
                rows.append(stat_row(base, metric, "s", v))
        for metric, unit in (("pi", ""), ("ssim_max_rel", "relative"), ("ggd_mismatch", "count"), ("ggd_max_rel", "relative")):
            v = stat([l[metric] for l in launches if metric in l])
            if v:
                rows.append(stat_row(base, metric, unit, v))
        tot, gpu, cpu = (stat([l[k] for l in launches if k in l]) for k in ("total", "gpu_path", "cpu_m5_m6"))
        if tot and gpu and cpu:
            text.append(f"\nE8 CUDA on {inp}, {plural(threads, 'CPU thread')} ({plural(len(launches), 'launch')}): end to end "
                        f"{tot['median']:.3f} s; M5+M6 with the GPU {gpu['median']:.3f} s, on the CPU {cpu['median']:.3f} s")
    emit("E8_cuda.csv", ["machine", "input", "size_class", "threads"] + STATS + ["launches"], rows)

    # E8: PI of pyiqa on the same inputs (optional) ----------------------------------------------
    rows = []
    try:
        doc = json.load(open(os.path.join(results, "pyiqa", "pyiqa.json")))
        for r in doc["runs"]:
            v = stat(r.get("seconds") or [])
            if v:
                rows.append({"machine": machine, "input": r["input"], "device": r["device"], "pi": r.get("pi", ""), "unit": "s",
                             "metric": "wall", **v, "size_class": r.get("size_class", ""), "width": r.get("width", ""),
                             "height": r.get("height", ""), "pyiqa": doc.get("pyiqa", ""), "torch": doc.get("torch", ""),
                             "cuda": doc.get("cuda", "")})
            v = stat(r.get("seconds_decoded") or [])
            if v:  # the same calls on an image that is already decoded, as pi_eval is timed
                rows.append({"machine": machine, "input": r["input"], "device": r["device"], "pi": r.get("pi_decoded", ""), "unit": "s",
                             "metric": "wall_decoded", **v, "size_class": r.get("size_class", ""), "width": r.get("width", ""),
                             "height": r.get("height", ""), "pyiqa": doc.get("pyiqa", ""), "torch": doc.get("torch", ""),
                             "cuda": doc.get("cuda", "")})
            if r.get("error"):
                text.append(f"\nE8 pyiqa on {r.get('input')} ({r.get('device')}) failed: {r['error']}")
    except (OSError, ValueError, KeyError):
        pass
    emit("E8_pyiqa.csv", ["machine", "input", "device", "pi"] + STATS + ["size_class", "width", "height", "pyiqa", "torch", "cuda"], rows)
    for r in rows:
        text.append(f"\nE8 pyiqa PI on {r['input']} ({r['device']}, {'without' if r['metric'] == 'wall_decoded' else 'with'} image decoding): {r['median']:.3f} s per image "
                    f"[{r['min']:.3f}, {r['max']:.3f}] over {plural(r['n'], 'timed call')}, PI {float(r['pi']):.4f}")

    # consistency of the scores over the whole campaign ------------------------------------------
    rows, n_reports = pi_consistency(results)
    for r in rows:
        r["machine"] = machine
    emit("pi_consistency.csv", ["machine", "group", "image", "runs", "pi_values", "pi", "max_abs_diff_to_main", "example_runs"], rows)
    if rows:
        main_rows = [r for r in rows if r["group"] == "main"]
        bad = [r for r in main_rows if r["pi_values"] > 1]
        text.append(f"\nPI consistency: {n_reports} report(s), {len(main_rows)} image(s); "
                    + (f"*** {len(bad)} image(s) with more than one PI value, e.g. {bad[0]['image']} ({bad[0]['example_runs']}) ***"
                       if bad else "every image has one PI value in all versions, thread counts and launches"))
        for g, what in (("faithful", "faithful variant"), ("rf_sum-reduction", "--rf-sum reduction (last digits may differ by design)")):
            d = [r["max_abs_diff_to_main"] for r in rows if r["group"] == g and r["max_abs_diff_to_main"] != ""]
            if d:
                text.append(f"  {what}: {len(d)} image(s), largest |dPI| to the other runs {max(d):.1e}")

    # load of the rest of the machine during the runs ---------------------------------------------
    rows = load_check(results)
    for r in rows:
        r["machine"] = machine
    emit("load_check.csv", ["machine", "experiment", "name", "threads", "elapsed_seconds", "own_cpus", "outside_cpus", "loadavg_before"], rows)
    if rows:
        try:
            ncpu = int(info["logical_cpus"])
        except (KeyError, TypeError, ValueError):
            ncpu = 0
        limit = max(1.0, 0.05 * ncpu)
        outside = [float(r["outside_cpus"]) for r in rows]
        over = [r for r in rows if float(r["outside_cpus"]) > limit]
        text.append(f"\nOther processes during the runs (CPU time of the whole machine minus the run's own, in CPUs): "
                    f"median {statistics.median(outside):.2f}, largest {max(outside):.2f} over {len(rows)} run(s)")
        if over:
            worst = max(over, key=lambda r: float(r["outside_cpus"]))
            text.append(f"  *** {len(over)} run(s) above {limit:.1f} CPUs (5% of the machine), e.g. {worst['experiment']}/{worst['name']} "
                        f"with {float(worst['outside_cpus']):.2f}: see load_check.csv and repeat them on an idle machine ***")
        else:
            text.append(f"  no run above {limit:.1f} CPUs (5% of the machine)")

    if ignored:
        text.append(f"\nIgnored {len(ignored)} report(s) of an older campaign layout (single launch, single input image), "
                    f"for example {ignored[0]}; they are not part of any CSV file.")
    text.append("\nCSV files: " + ", ".join(f"{k} ({v} rows)" for k, v in written.items()))
    with open(os.path.join(results, "summary.txt"), "w") as f:
        f.write("\n".join(text) + "\n")
    return written


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0 if len(sys.argv) >= 2 else 1
    for results in sys.argv[1:]:
        if not os.path.isdir(os.path.join(results, "raw")):
            print(f"{results}: no raw/ directory, nothing to summarize", file=sys.stderr)
            return 1
        written = summarize(results)
        print(f"{results}: wrote {len(written)} CSV file(s) to csv/ and summary.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
