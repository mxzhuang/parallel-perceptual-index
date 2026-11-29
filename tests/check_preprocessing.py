#!/usr/bin/env python3
"""Check the PIRM preprocessing of pi_eval (--pirm) on the bundled RGB test images.

Every measurement of the experiment campaign passes RGB files with --pirm, while the
comparison with the official code (tests/compare.py) reads grey images that were converted
beforehand (tests/images/*_y.png). This test closes the gap between the two paths.

What --pirm does (src/image_io.cpp, src/matlab_compat.cpp): Y channel of MATLAB's rgb2ycbcr
for 8-bit input, Y = round(c1 R + c2 G + c3 B + 16) with c = (1/255) * [65.481 128.553
24.966], then --shave pixels (4) removed from every border.

Checks
  1. Identity (must hold). The Y image is recomputed here with numpy, with the constants
     formed as in the program, (1/255) * c, written to tests/out/, and scored without
     --pirm. The feature dump of `pi_eval_seq --pirm <name>_rgb.png` must be identical,
     digit for digit, to the dump of `pi_eval_seq <recomputed Y image>`.
  2. Stored Y images (must hold). tests/images/<name>_y.png must equal the conversion of
     tools/make_test_images.py, which forms the constants as c / 255.
  3. Report. The two ways of forming the constants differ in the last bit, which decides
     pixels whose value falls exactly between two integers. The test prints how many pixels
     of each stored Y image differ from what --pirm computes, and the resulting difference
     of the scores. It fails if a pixel differs by more than one grey level.

What this verifies, and what it does not: the C++ decoding, colour conversion and border
removal against this project's own Python re-implementation of MATLAB's rgb2ycbcr. It does
NOT verify the conversion against MATLAB itself, and it cannot say which of the two
constant forms MATLAB's arithmetic reproduces on the tie pixels: MATLAB was not available.

Usage: check_preprocessing.py [--seq ./pi_eval_seq] [--images tests/images] [--shave 4]
Exit status 0 if checks 1 and 2 pass and no pixel differs by more than one level.
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pngio import read_png, write_png  # noqa: E402

COEFF = (65.481, 128.553, 24.966)


def y_channel(rgb, coeff, shave):
    """Y of rgb2ycbcr for uint8 input with the given three coefficients, borders removed."""
    rgb = rgb.astype(np.float64)
    v = coeff[0] * rgb[..., 0] + coeff[1] * rgb[..., 1] + coeff[2] * rgb[..., 2] + 16.0
    y = np.clip(np.floor(v + 0.5), 0, 255).astype(np.uint8)  # MATLAB round; the values are positive
    return y[shave:-shave, shave:-shave]


def dump(seq, images, path, pirm):
    cmd = [seq, "--mode", "seq", "--quiet", "--dump", path] + (["--pirm"] if pirm else []) + images
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise SystemExit(f"{' '.join(cmd)}\nexit {p.returncode}\n{p.stdout[-600:]}")
    lines = {}
    with open(path) as f:
        for line in f:
            lines[line.split()[0]] = line.split()[1:]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", default="./pi_eval_seq")
    ap.add_argument("--images", default="tests/images")
    ap.add_argument("--shave", type=int, default=4)
    a = ap.parse_args()

    rgb_files = sorted(glob.glob(os.path.join(a.images, "*_rgb.png")))
    if not rgb_files:
        print(f"no *_rgb.png in {a.images}")
        return 1
    out = os.path.join("tests", "out", "preprocessing")
    os.makedirs(out, exist_ok=True)
    as_program = tuple((1.0 / 255.0) * c for c in COEFF)   # src/matlab_compat.cpp
    as_tool = tuple(c / 255 for c in COEFF)                # tools/make_test_images.py

    failures = 0
    names, recomputed, stored_files, tie_pixels = [], [], [], {}
    for path in rgb_files:
        name = os.path.basename(path)[:-len("_rgb.png")]
        rgb = read_png(path)
        y_prog = y_channel(rgb, as_program, a.shave)
        target = os.path.join(out, f"{name}_y.png")
        write_png(target, y_prog)
        names.append(name)
        recomputed.append(target)
        stored_path = os.path.join(a.images, f"{name}_y.png")
        if not os.path.isfile(stored_path):
            print(f"{name}: no stored {name}_y.png")
            failures += 1
            continue
        stored_files.append(stored_path)
        stored = read_png(stored_path)
        if not np.array_equal(stored, y_channel(rgb, as_tool, a.shave)):
            print(f"FAIL {name}: the stored Y image is not the conversion of tools/make_test_images.py")
            failures += 1
        delta = np.abs(stored.astype(int) - y_prog.astype(int))
        tie_pixels[name] = int((delta != 0).sum())
        if delta.max() > 1:
            print(f"FAIL {name}: a pixel of the stored Y image differs from --pirm by {delta.max()} grey levels")
            failures += 1

    from_rgb = dump(a.seq, rgb_files, os.path.join(out, "pirm_on_rgb.txt"), pirm=True)
    from_y = dump(a.seq, recomputed, os.path.join(out, "recomputed_y.txt"), pirm=False)
    from_stored = dump(a.seq, stored_files, os.path.join(out, "stored_y.txt"), pirm=False)

    print(f"{'image':24s} {'--pirm = recomputed Y':>22s} {'pixels differing':>17s} {'|dMa|':>10s} {'|dNIQE|':>10s} {'|dPI|':>10s}")
    print(f"{'':24s} {'(must be identical)':>22s} {'from stored Y':>17s} {'(--pirm against the stored Y image)':>32s}")
    for name in names:
        a_line, b_line = from_rgb.get(f"{name}_rgb.png"), from_y.get(f"{name}_y.png")
        same = a_line is not None and a_line == b_line
        failures += not same
        c_line = from_stored.get(f"{name}_y.png")
        if a_line and c_line:
            (ma1, nq1), (ma2, nq2) = (float(a_line[0]), float(a_line[1])), (float(c_line[0]), float(c_line[1]))
            dpi = abs(((10 - ma1) + nq1) / 2 - ((10 - ma2) + nq2) / 2)
            tail = f"{abs(ma1 - ma2):10.2e} {abs(nq1 - nq2):10.2e} {dpi:10.2e}"
        else:
            tail = f"{'not scored':>32s}"
            failures += 1
        print(f"{name:24s} {'identical' if same else 'DIFFERENT':>22s} {tie_pixels.get(name, -1):17d} {tail}")
    n_ties = sum(v for v in tie_pixels.values() if v > 0)
    print(f"{len(names)} image(s); {n_ties} pixel(s) of the stored Y images sit on a rounding tie that the two forms of the "
          "constants resolve differently")
    print(f"{failures} failure(s)" if failures else
          "the PIRM preprocessing of pi_eval matches the Python re-implementation of rgb2ycbcr (not checked against MATLAB)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
