#!/usr/bin/env python3
"""Check that an image too small to be scored is reported as invalid and gets no score.

The metric needs 96x96 pixels after preprocessing (NIQE works on 96x96 blocks). A smaller
image must not produce numbers: every version of the program has to

  * print it as invalid and exit with status 2 (some image could not be scored);
  * write `valid=0` for it in the --report file and leave it out of the count of valid
    images and of the Perceptual Index of the set;
  * write no line for it in the --dump file;
  * still score the valid images of the same batch, with exactly the values they get when
    they are scored alone.

Cases: an RGB image that is too small once the 4-pixel border is removed (100x100 with
--pirm), a grey image that is too small as it is (40x40), an image smaller than the border
itself (8x8 with --pirm), and a file that does not exist. They are mixed with one bundled
test image and run through the sequential baseline and the parallel versions.

Usage: check_invalid.py [--bin ./pi_eval] [--seq ./pi_eval_seq]
Exit status 0 if every configuration behaves as described.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pngio import write_png  # noqa: E402


def pattern(rows, cols, channels):
    """A deterministic image with some texture."""
    r, c = np.mgrid[0:rows, 0:cols]
    base = (r * 7 + c * 13 + (r * c) % 31) % 256
    return base.astype(np.uint8) if channels == 1 else np.stack([(base + 40 * k) % 256 for k in range(3)], axis=-1).astype(np.uint8)


def report_images(path):
    """{name: fields} of the image lines and the fields of the total line of a report."""
    images, total = {}, {}
    with open(path) as f:
        for line in f:
            fields = dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
            if line.startswith("image "):
                images[fields["name"]] = fields
            elif line.startswith("total "):
                total = fields
    return images, total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="./pi_eval")
    ap.add_argument("--seq", default="./pi_eval_seq")
    a = ap.parse_args()

    out = os.path.join("tests", "out", "invalid")
    os.makedirs(out, exist_ok=True)
    small_rgb = os.path.join(out, "small_rgb_100x100.png")      # 92x92 after the 4-pixel shave
    tiny_grey = os.path.join(out, "tiny_grey_40x40.png")
    border = os.path.join(out, "border_rgb_8x8.png")
    missing = os.path.join(out, "does_not_exist.png")
    write_png(small_rgb, pattern(100, 100, 3))
    write_png(tiny_grey, pattern(40, 40, 1))
    write_png(border, pattern(8, 8, 3))
    if os.path.exists(missing):
        os.remove(missing)
    good = os.path.join("tests", "images", "chelsea_rgb.png")
    invalid = [small_rgb, tiny_grey, border, missing]
    batch = [small_rgb, good, tiny_grey, border, missing]

    configs = [("seq (pi_eval_seq)", a.seq, ["--mode", "seq"]),
               ("naive t=2", a.bin, ["--mode", "naive", "--threads", "2"]),
               ("intra t=2", a.bin, ["--mode", "intra", "--threads", "2"]),
               ("graph t=2", a.bin, ["--mode", "graph", "--threads", "2"]),
               ("intra t=2 --image-workers 2", a.bin, ["--mode", "intra", "--threads", "2", "--image-workers", "2"]),
               ("intra t=2 --image-workers 2 --prefetch", a.bin, ["--mode", "intra", "--threads", "2", "--image-workers", "2", "--prefetch"]),
               ("intra t=2 --rf-order tree", a.bin, ["--mode", "intra", "--threads", "2", "--rf-order", "tree"])]
    failures = 0
    print(f"{'configuration':42s} result")
    for i, (label, binary, args) in enumerate(configs):
        problems = []
        rep, dmp = os.path.join(out, f"cfg{i}.report"), os.path.join(out, f"cfg{i}.txt")
        alone_rep = os.path.join(out, f"cfg{i}_alone.report")
        for path in (rep, dmp, alone_rep):
            if os.path.exists(path):
                os.remove(path)
        p = subprocess.run([binary, *args, "--pirm", "--report", rep, "--dump", dmp, *batch],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        alone = subprocess.run([binary, *args, "--pirm", "--quiet", "--report", alone_rep, good],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if p.returncode != 2:
            problems.append(f"exit status {p.returncode}, expected 2")
        if alone.returncode != 0 or not os.path.isfile(alone_rep):
            problems.append("the valid image alone was not scored")
        if not os.path.isfile(rep) or not os.path.isfile(dmp):
            problems.append("no report or dump was written")
        else:
            images, total = report_images(rep)
            for path in invalid:
                name = os.path.basename(path)
                if name not in images:
                    problems.append(f"{name}: no line in the report")
                elif images[name].get("valid") != "0":
                    problems.append(f"{name}: valid={images[name].get('valid')} in the report")
                if not any(line.startswith(name) and "invalid" in line for line in p.stdout.splitlines()):
                    problems.append(f"{name}: not printed as invalid")
            good_name = os.path.basename(good)
            if images.get(good_name, {}).get("valid") != "1":
                problems.append("the valid image of the batch was not scored")
            elif os.path.isfile(alone_rep):
                ref = report_images(alone_rep)[0].get(good_name, {})
                for key in ("ma", "niqe", "pi"):
                    if images[good_name].get(key) != ref.get(key):
                        problems.append(f"{key} of the valid image differs from scoring it alone")
                if total.get("pi") != images[good_name].get("pi"):
                    problems.append("the Perceptual Index of the set is not that of its only valid image")
            if total.get("images") != str(len(batch)) or total.get("valid") != "1":
                problems.append(f"total line counts images={total.get('images')} valid={total.get('valid')}")
            with open(dmp) as f:
                dumped = [line.split()[0] for line in f if line.strip()]
            if dumped != [good_name]:
                problems.append(f"the dump holds {dumped}, expected only {good_name}")
        failures += bool(problems)
        print(f"{label:42s} {'ok' if not problems else 'FAIL: ' + '; '.join(problems)}")
    print(f"{failures} failure(s)" if failures else
          "images too small to be scored are reported as invalid and get no score in every configuration")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
