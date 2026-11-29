#!/usr/bin/env python3
"""Compare the sequential baseline with the OFFICIAL code on dataset images (optional).

  python3 tools/reference_check.py --data data --out results/<run>/reference [--count N]

`make check` compares pi_eval_seq with reference outputs of the official MATLAB code
(sr-metric and the NIQE release of PIRM2018) on seven calibration images; those outputs are
stored in reference/octave_reference.txt. This script repeats the same comparison on images
of the test sets, with reference outputs it produces itself under GNU Octave. It never
writes to reference/ or models/.

Steps
  1. Environment: reference/setup_octave.sh clones the official code, builds its two MEX
     files for Octave and converts the model, all inside <data>/octave_ref (kept for later
     runs). The model files it converts for the C++ port go to a scratch directory and are
     compared with models/*.bin, so the check also shows that both sides use the same model.
  2. Images: the first N images (default 2) of Set5, Set14 and BSD100, x4 bicubic outputs,
     converted as the PIRM evaluation script does before it calls the metrics: Y channel of
     MATLAB's rgb2ycbcr on 8-bit data, 4 pixels removed from every border
     (the conversion of tools/make_test_images.py). They are written to
     <data>/octave_ref/images as <set>__<name>_y.png.
  3. Official code: reference/run_reference.m on these images
     -> <out>/octave_reference_datasets.txt (the format of reference/octave_reference.txt).
  4. This implementation: pi_eval_seq --dump on the same files -> <out>/cpp_dump.txt.
  5. tests/compare.py on the two files -> <out>/compare.txt, and <out>/reference_check.json
     with the differences per image and the verdict.

Verdict: an image passes when its Perceptual Index differs from the official code by at
most --tol-pi (default 1e-4, the agreement stated for the calibration images).

The official code is slow under Octave (minutes per image), which is why only a few images
are used. An image whose reference line already exists in <out> is not computed again.

Exit status: 0 all images pass, 2 a difference is above the tolerance, 3 skipped because a
prerequisite is missing (the reason is printed), 1 any other failure. The last line printed
starts with "reference check:" and summarizes the outcome.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = ["Set5", "Set14", "BSD100"]
IMAGE_EXT = (".png", ".bmp", ".jpg", ".jpeg")


def finish(code, message):
    print(f"reference check: {message}")
    return code


def run(cmd, log, cwd=None, timeout=None):
    """Run a command with its output appended to the log file; returns the exit status.

    The directory of this Python interpreter is put first on PATH, so that scripts calling
    `python3` (reference/setup_octave.sh) get the environment that has numpy and scipy.
    """
    env = dict(os.environ, PATH=os.path.dirname(os.path.abspath(sys.executable)) + os.pathsep + os.environ.get("PATH", ""))
    with open(log, "a") as lf:
        lf.write("$ " + " ".join(cmd) + "\n")
        lf.flush()
        try:
            return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=cwd, timeout=timeout, env=env).returncode
        except subprocess.TimeoutExpired:
            lf.write("\ntimed out\n")
            return -1
        except OSError as e:
            lf.write(f"\ncould not start: {e}\n")
            return -2


def pirm_y(src, dst, shave=4):
    """Y channel of MATLAB rgb2ycbcr for 8-bit input, borders removed (as tools/make_test_images.py)."""
    import numpy as np
    from PIL import Image

    rgb = np.asarray(Image.open(src).convert("RGB")).astype(np.float64)
    y = 65.481 / 255 * rgb[..., 0] + 128.553 / 255 * rgb[..., 1] + 24.966 / 255 * rgb[..., 2] + 16
    y = np.clip(np.floor(y + 0.5), 0, 255).astype(np.uint8)[shave:-shave, shave:-shave]
    Image.fromarray(y).save(dst)
    return y.shape


def reference_names(path):
    """Names of the images with a complete line in a reference file."""
    names = set()
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                if line.endswith("\n") and len(line.split()) > 6:
                    names.add(line.split()[0])
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", required=True, help="output directory, e.g. results/<run>/reference")
    ap.add_argument("--count", type=int, default=2, help="images per set (default 2)")
    ap.add_argument("--tol-pi", type=float, default=1e-4, help="largest accepted |PI - PI of the official code|")
    ap.add_argument("--offline", action="store_true", help="do not clone the official code; use <data>/octave_ref if it is ready")
    ap.add_argument("--timeout", type=int, default=4 * 3600, help="seconds allowed for the Octave run")
    ap.add_argument("--force", action="store_true", help="compute every reference again")
    a = ap.parse_args()

    out = os.path.abspath(a.out)
    data = os.path.abspath(a.data)
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, "reference_check.log")
    open(log, "w").close()
    work = os.path.join(data, "octave_ref")
    seq = os.path.join(ROOT, "pi_eval_seq")

    # ---- prerequisites ----
    octave = shutil.which("octave-cli") or shutil.which("octave")
    if not octave:
        return finish(3, "skipped: GNU Octave is not installed (octave, octave-image, octave-signal and octave-dev are needed)")
    if not shutil.which("mkoctfile"):
        return finish(3, "skipped: mkoctfile is not installed (package octave-dev); the official MEX files cannot be built")
    if run([octave, "--quiet", "--eval", "pkg load image; pkg load signal;"], log) != 0:
        return finish(3, "skipped: the Octave packages image and signal are not installed")
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
    except ImportError as e:
        return finish(3, f"skipped: {e.name} is missing in this Python environment")
    if not os.access(seq, os.X_OK):
        return finish(1, "pi_eval_seq not found: run `make` first")

    # ---- images ----
    picked = []
    for s in SETS:
        folder = os.path.join(data, "sr", s, "bicubic_x4")
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT)) if os.path.isdir(folder) else []
        picked += [(s, os.path.join(folder, f)) for f in files[:a.count]]
    if not picked:
        return finish(3, "skipped: none of Set5, Set14, BSD100 is available as x4 bicubic outputs (run tools/fetch_data.sh)")

    # ---- official code under Octave ----
    def built(folder, prefix):
        folder = os.path.join(work, folder)
        return os.path.isdir(folder) and any(f.startswith(prefix) for f in os.listdir(folder))

    ready = all(os.path.exists(os.path.join(work, p)) for p in
                ("sr-metric/model_original.mat", "niqe_release/modelparameters.mat", "shims/imresize.m")) and \
        built("shims", "pointOp.") and built("sr-metric/external/randomforest-matlab/RF_Reg_C", "mexRF_predict.")
    models_note = ""
    if not ready:
        if a.offline:
            return finish(3, f"skipped: the official code is not prepared in {work} and downloads are off (--offline)")
        scratch_models = os.path.join(work, "models_converted")
        if run(["bash", os.path.join(ROOT, "reference", "setup_octave.sh"), work, scratch_models], log) != 0:
            return finish(3, "skipped: reference/setup_octave.sh failed (no access to github.com, or the MEX build failed); "
                             "see reference_check.log")
        same = True
        for name in ("ma_model.bin", "niqe_params.bin"):
            mine, theirs = os.path.join(ROOT, "models", name), os.path.join(scratch_models, name)
            same = same and os.path.isfile(mine) and os.path.isfile(theirs) and open(mine, "rb").read() == open(theirs, "rb").read()
        models_note = "models/*.bin are identical to a fresh conversion of the official model files" if same else \
            "models/*.bin DIFFER from a fresh conversion of the official model files"
        with open(os.path.join(work, "models_note.txt"), "w") as f:
            f.write(models_note + "\n")
        shutil.rmtree(scratch_models, ignore_errors=True)
    elif os.path.isfile(os.path.join(work, "models_note.txt")):
        models_note = open(os.path.join(work, "models_note.txt")).read().strip()

    img_dir = os.path.join(work, "images")
    shutil.rmtree(img_dir, ignore_errors=True)
    os.makedirs(img_dir)
    images = []
    for s, src in picked:
        name = f"{s}__{re.sub(r'[^A-Za-z0-9-]+', '_', os.path.splitext(os.path.basename(src))[0])}_y.png"
        rows, cols = pirm_y(src, os.path.join(img_dir, name))
        images.append({"set": s, "image": os.path.basename(src), "name": name, "rows": int(rows), "cols": int(cols)})

    ref_path = os.path.join(out, "octave_reference_datasets.txt")
    wanted = {i["name"] for i in images}
    if a.force or not wanted <= reference_names(ref_path):
        # run_reference.m writes one line per *_y.png of the directory, so the file is complete or rewritten
        tmp = ref_path + ".tmp"
        call = ("addpath('{ref}'); run_reference('{img}', '{out}', '{sr}', '{niqe}', '{shims}')"
                .format(ref=os.path.join(ROOT, "reference"), img=img_dir, out=tmp, sr=os.path.join(work, "sr-metric"),
                        niqe=os.path.join(work, "niqe_release"), shims=os.path.join(work, "shims")))
        print(f"running the official code under Octave on {len(images)} image(s); this takes minutes per image", flush=True)
        rc = run([octave, "--quiet", "--eval", call], log, cwd=work, timeout=a.timeout)
        if rc != 0 or not wanted <= reference_names(tmp):
            return finish(1, f"the Octave run of the official code failed (exit {rc}); see reference_check.log")
        os.replace(tmp, ref_path)
    else:
        print("reference outputs of the official code are already present; not computed again")

    # ---- this implementation, and the comparison ----
    dump = os.path.join(out, "cpp_dump.txt")
    if run([seq, "--models", os.path.join(ROOT, "models"), "--quiet", "--dump", dump,
            *[os.path.join(img_dir, i["name"]) for i in images]], log, cwd=ROOT) != 0:
        return finish(1, "pi_eval_seq failed on the dataset images; see reference_check.log")
    cmp_path = os.path.join(out, "compare.txt")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "compare.py"), ref_path, dump],
                       capture_output=True, text=True)
    with open(cmp_path, "w") as f:
        f.write(p.stdout + p.stderr)
    if p.returncode != 0:
        return finish(1, "tests/compare.py failed; see reference/compare.txt")

    by_name = {i["name"]: i for i in images}
    rows, compared = [], set()
    for line in p.stdout.splitlines():
        t = line.split()
        if len(t) == 8 and t[0] in by_name:
            i = by_name[t[0]]
            compared.add(t[0])
            v = [float(x) for x in t[1:]]
            rows.append({"set": i["set"], "image": i["image"], "rows": i["rows"], "cols": i["cols"], "ma_abs": v[0],
                         "niqe_abs": v[1], "pi_abs": v[2], "f1_rel": v[3], "f2_rel": v[4], "f3_rel": v[5], "forest_abs": v[6],
                         "result": "ok" if v[2] <= a.tol_pi else "FAIL"})
    missing = sorted(wanted - compared)
    failed = [r for r in rows if r["result"] != "ok"]
    worst = max((r["pi_abs"] for r in rows), default=float("nan"))
    doc = {"tolerance_pi": a.tol_pi, "images_per_set": a.count, "sets": SETS, "octave": octave,
           "models": models_note, "largest_pi_abs": worst, "largest_ma_abs": max((r["ma_abs"] for r in rows), default=None),
           "largest_niqe_abs": max((r["niqe_abs"] for r in rows), default=None), "not_compared": missing,
           "passed": bool(rows) and not failed and not missing, "images": rows}
    with open(os.path.join(out, "reference_check.json"), "w") as f:
        json.dump(doc, f, indent=1)
    print(p.stdout)
    if models_note:
        print(models_note)
    if missing:
        return finish(1, f"{len(missing)} image(s) could not be compared: {', '.join(missing)}")
    if failed:
        return finish(2, f"{len(failed)} of {len(rows)} image(s) above the tolerance of {a.tol_pi:g} on PI; largest |dPI| {worst:.2e}")
    return finish(0, f"{len(rows)} image(s) of {', '.join(sorted({r['set'] for r in rows}, key=SETS.index))} agree with the official code; "
                     f"largest |dPI| {worst:.2e} (tolerance {a.tol_pi:g})")


if __name__ == "__main__":
    sys.exit(main())
