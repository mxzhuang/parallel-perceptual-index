#!/usr/bin/env bash
# Builds the CUDA extension and times it on the fixed inputs of the experiment campaign.
#
#   bash cuda/run_experiments.sh OUT_DIR [options]
#
#   --manifest FILE   list of the fixed inputs (default data/inputs/manifest.json, written by
#                     tools/fetch_data.sh)
#   --images K        use the first K images of the manifest, each at every size class
#                     (the 1080x800 crop and the complete 2K image; default 3)
#   --launches N      launch every configuration N times as separate processes (default 3)
#   --reps R          evaluations inside one launch; the report holds their median (default 5)
#   --threads N       CPU threads for the stages that stay on the CPU (default: all)
#   --force           repeat configurations that already have a report
#
# For every input, for all CPU threads, for one thread per physical core (when the machine
# has hyper-threading) and for one CPU thread, and for every launch k it
# writes OUT_DIR/<input id>_t<threads>_L<k>.report with the per-stage times of pi_eval_cuda
# and its differences from the CPU modules, plus a .log file with the program's output.
# Launches are interleaved: every configuration runs once before any runs a second time.
# A configuration whose report is complete is not run again.
#
# Without a manifest the bundled test images are used, so the script also works on a fresh
# checkout. Called by run_all.sh when nvcc and a GPU are present; can also be run by hand.
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: bash cuda/run_experiments.sh OUT_DIR [--manifest FILE] [--images K] [--launches N] [--reps R] [--threads N] [--force]" >&2
    exit 1
fi
OUT=$1
shift
REPS=5
THREADS=$(nproc)
IMAGES=3
LAUNCHES=3
MANIFEST=data/inputs/manifest.json
FORCE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --reps) REPS=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --images) IMAGES=$2; shift 2 ;;
        --launches) LAUNCHES=$2; shift 2 ;;
        --manifest) MANIFEST=$2; shift 2 ;;
        --force) FORCE=1; shift ;;
        *) echo "unknown option $1" >&2; exit 1 ;;
    esac
done
for v in "$REPS" "$THREADS" "$IMAGES" "$LAUNCHES"; do
    case "$v" in ''|*[!0-9]*|0) echo "run_experiments.sh: positive integer expected, got '$v'" >&2; exit 1 ;; esac
done

HERE=$(cd "$(dirname "$0")/.." && pwd)
case "$MANIFEST" in /*) ;; *) MANIFEST="$PWD/$MANIFEST" ;; esac
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
cd "$HERE"

command -v nvcc >/dev/null || { echo "nvcc not found: skipping the CUDA extension" >&2; exit 3; }
command -v nvidia-smi >/dev/null && nvidia-smi >"$OUT/nvidia-smi.txt" 2>&1 || true
nvcc --version >"$OUT/nvcc-version.txt" 2>&1 || true

make -C cuda >"$OUT/build.log" 2>&1 || { echo "CUDA build failed, see $OUT/build.log" >&2; exit 4; }

# Inputs: "<id><TAB><path>" for the first IMAGES images of the manifest at every size class.
IDS=()
PATHS=()
PIRM=(--pirm)
if [ -f "$MANIFEST" ]; then
    while IFS=$'\t' read -r id path; do
        [ -n "$id" ] && [ -f "$path" ] || continue
        IDS+=("$id")
        PATHS+=("$path")
    done < <("${PYTHON:-python3}" - "$MANIFEST" "$IMAGES" <<'EOF' || true
import json
import sys

inputs = json.load(open(sys.argv[1]))["inputs"]
images = []
for e in inputs:
    if e.get("image", e["id"]) not in images:
        images.append(e.get("image", e["id"]))
keep = set(images[:int(sys.argv[2])])
for e in inputs:
    if e.get("image", e["id"]) in keep:
        print(f"{e['id']}\t{e['path']}")
EOF
    )
fi
if [ ${#IDS[@]} -eq 0 ]; then
    echo "cuda: no usable manifest at $MANIFEST; using the bundled test images" >&2
    IDS=(coffee_y rocket_y)
    PATHS=(tests/images/coffee_y.png tests/images/rocket_y.png)
    PIRM=()
fi
printf '%s\n' "${IDS[@]}" >"$OUT/inputs.txt"
echo "cuda: ${#IDS[@]} input(s), $LAUNCHES launch(es), $REPS evaluation(s) per launch"

export OMP_PROC_BIND=close OMP_PLACES=cores
THREAD_COUNTS=("$THREADS")
# With hyper-threading the stages that stay on the CPU (above all M4) can be faster with one
# thread per physical core than with all hardware threads, so that count is measured as well.
PHYSICAL=$(cd tools && "${PYTHON:-python3}" -c 'import run_experiments as r; print(r.cpu_topology()[1])' 2>/dev/null || echo 0)
case "$PHYSICAL" in ''|*[!0-9]*) PHYSICAL=0 ;; esac
if [ "$PHYSICAL" -ge 2 ] && [ "$PHYSICAL" -lt "$THREADS" ]; then THREAD_COUNTS+=("$PHYSICAL"); fi
[ "$THREADS" = 1 ] || THREAD_COUNTS+=(1)
echo "cuda: CPU thread counts ${THREAD_COUNTS[*]}"
status=0
for ((k = 0; k < LAUNCHES; k++)); do
    for t in "${THREAD_COUNTS[@]}"; do
        for i in "${!IDS[@]}"; do
            name=${IDS[$i]}_t${t}_L$k
            if [ "$FORCE" = 0 ] && grep -q '^image ' "$OUT/$name.report" 2>/dev/null; then
                echo "cuda: $name kept"
                continue
            fi
            rm -f "$OUT/$name.report"
            if ./pi_eval_cuda ${PIRM[@]+"${PIRM[@]}"} --threads "$t" --repeat "$REPS" --report "$OUT/$name.report" "${PATHS[$i]}" >"$OUT/$name.log" 2>&1; then
                echo "cuda: $name ok"
            else
                echo "cuda: $name FAILED, see $OUT/$name.log" >&2
                status=5
            fi
        done
    done
done
exit $status
