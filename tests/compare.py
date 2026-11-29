#!/usr/bin/env python3
"""Compare a C++ dump (pi_eval --dump) with the official reference (reference/run_reference.m).

  python3 tests/compare.py REFERENCE DUMP

Both files hold one line per image: name, Ma, NIQE, the three random-forest outputs (M8) and
the three feature groups (f1 = M2 block-DCT, f2 = M4-M6 subband statistics, f3 = M3 patch
SVD). Per image the script prints the score differences and the largest relative difference
inside each feature group; then, per quantity, the maximum and the mean absolute difference
over all images.

The comparison FAILS (exit status 1) when

  * an image is present in only one of the two files. An image that could not be scored has
    no line in a dump, so this is also how a validity mismatch shows up;
  * a line is malformed (wrong number of fields, a field that is not a number, a feature
    group whose length differs between the two files);
  * a value is NaN or infinite on either side;
  * Ma or one of the three forest outputs differs at all (TOL_MA = TOL_FOREST = 0);
  * |PI - PI of the reference| >= TOL_PI = 1e-4.

Source of the tolerances: the project states that the forests and therefore Ma reproduce the
official code exactly, and that the Perceptual Index agrees with it within 1e-4; the check
holds the implementation to exactly that statement. NIQE and the features are reported, not
judged on their own: NIQE enters through PI, and the features through the forests.

Exit status: 0 every image passes, 1 at least one failure, 2 usage error or unreadable file.
"""
import math
import sys

import numpy as np

TOL_PI = 1e-4      # |dPI| must stay below this
TOL_MA = 0.0       # Ma must be identical
TOL_FOREST = 0.0   # every forest output must be identical


def parse(path):
    """Read a dump or reference file strictly.

    Returns (rows, problems): rows maps the image name to dict(ma, niqe, s, f); problems
    lists every line that is not a complete, well-formed record (including duplicates).
    """
    rows, problems = {}, []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            t = line.split()
            if not t:
                continue
            name = t[0]
            where = f"{path}:{number} ({name})"
            if not line.endswith("\n"):
                problems.append(f"{where}: incomplete last line")
                continue
            try:
                vals = [float(x) for x in t[1:6]]
                if len(vals) != 5:
                    raise ValueError("fewer than five scores")
                pos, groups = 6, []
                for _ in range(3):
                    n = int(t[pos])
                    pos += 1
                    group = np.array([float(x) for x in t[pos:pos + n]])
                    if n <= 0 or len(group) != n:
                        raise ValueError("feature group shorter than announced")
                    groups.append(group)
                    pos += n
                if pos != len(t):
                    raise ValueError("fields after the last feature group")
            except (IndexError, ValueError) as e:
                problems.append(f"{where}: malformed line: {e}")
                continue
            if name in rows:
                problems.append(f"{where}: image listed twice")
                continue
            rows[name] = dict(ma=vals[0], niqe=vals[1], s=np.array(vals[2:5]), f=groups)
    return rows, problems


def load(path):
    """Well-formed rows of a file, keyed by image name (used by tests/check_parallel.py)."""
    return parse(path)[0]


def rel(a, b):
    return np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-12))


def finite(row):
    return all(math.isfinite(v) for v in (row["ma"], row["niqe"], *row["s"], *np.concatenate(row["f"])))


def main(ref_path, cpp_path):
    try:
        (ref, ref_problems), (cpp, cpp_problems) = parse(ref_path), parse(cpp_path)
    except OSError as e:
        print(f"cannot read {e.filename}: {e.strerror}")
        return 2
    failures = list(ref_problems) + list(cpp_problems)
    failures += [f"{n}: in {ref_path} but not in {cpp_path}" for n in ref if n not in cpp]
    failures += [f"{n}: in {cpp_path} but not in {ref_path}" for n in cpp if n not in ref]
    names = [n for n in ref if n in cpp]
    width = max([28] + [len(n) for n in names])
    print(f"{'image':{width}s} {'|dMa|':>10s} {'|dNIQE|':>10s} {'|dPI|':>10s} {'f1 rel':>9s} {'f2 rel':>9s} {'f3 rel':>9s} {'|ds| max':>9s}")
    diffs = {k: [] for k in ("Ma", "NIQE", "PI", "forest 1", "forest 2", "forest 3", "f1 (M2)", "f2 (M4-M6)", "f3 (M3)")}
    for n in names:
        r, c = ref[n], cpp[n]
        if any(len(c["f"][k]) != len(r["f"][k]) for k in range(3)):
            failures.append(f"{n}: feature groups have different lengths in the two files")
            continue
        if not finite(r) or not finite(c):
            failures.append(f"{n}: NaN or infinite value in {'the reference' if not finite(r) else 'the dump'}")
            continue
        dma, dnq = abs(c["ma"] - r["ma"]), abs(c["niqe"] - r["niqe"])
        dpi = abs(((10 - c["ma"]) + c["niqe"]) / 2 - ((10 - r["ma"]) + r["niqe"]) / 2)
        ds = np.abs(c["s"] - r["s"])
        fr = [rel(c["f"][k], r["f"][k]) for k in range(3)]
        print(f"{n:{width}s} {dma:10.2e} {dnq:10.2e} {dpi:10.2e} {fr[0]:9.1e} {fr[1]:9.1e} {fr[2]:9.1e} {np.max(ds):9.1e}")
        for key, values in (("Ma", [dma]), ("NIQE", [dnq]), ("PI", [dpi]), ("forest 1", [ds[0]]), ("forest 2", [ds[1]]),
                            ("forest 3", [ds[2]]), ("f1 (M2)", np.abs(c["f"][0] - r["f"][0])),
                            ("f2 (M4-M6)", np.abs(c["f"][1] - r["f"][1])), ("f3 (M3)", np.abs(c["f"][2] - r["f"][2]))):
            diffs[key].extend(float(v) for v in values)
        if dma > TOL_MA:
            failures.append(f"{n}: Ma differs by {dma:.2e} (must be identical)")
        if np.max(ds) > TOL_FOREST:
            failures.append(f"{n}: a forest output differs by {np.max(ds):.2e} (must be identical)")
        if not dpi < TOL_PI:
            failures.append(f"{n}: |dPI| = {dpi:.2e} is not below {TOL_PI:g}")
    print("\nabsolute differences over all compared images")
    print(f"  {'quantity':12s} {'maximum':>10s} {'mean':>10s}  tolerance")
    limits = {"Ma": "identical", "forest 1": "identical", "forest 2": "identical", "forest 3": "identical", "PI": f"< {TOL_PI:g}"}
    for key, values in diffs.items():
        if values:
            print(f"  {key:12s} {max(values):10.2e} {sum(values) / len(values):10.2e}  {limits.get(key, 'reported only')}")
    worst = max(diffs["PI"], default=float("nan"))
    print(f"images compared: {len(names)}, largest |dPI| = {worst:.2e}")
    if not names and not failures:
        failures.append("no image to compare")
    for msg in failures:
        print(f"FAIL: {msg}")
    print(f"{len(failures)} failure(s)" if failures else "all images agree with the reference within the tolerances")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))
