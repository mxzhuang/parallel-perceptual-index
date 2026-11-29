#!/usr/bin/env bash
# One command for the whole experiment campaign: set up, build, check, fetch data, measure,
# summarize, plot, and pack everything into one archive.
#
#   bash run_all.sh [options]
#
# Needs only g++ (C++17 with OpenMP), make, python3, git and curl or wget. No root access.
# Adapts to the number of CPUs of the machine. Safe to run again: finished measurements are
# kept and only missing ones are run.
#
# Result: results/pi-results-<hostname>-<YYYYmmdd-HHMMSS>.tar.gz
#         (CSV files, raw reports, logs, machine description, figures, tables; no datasets,
#         no models). The working copy of the same content stays in results/run-<hostname>/.
#
# What is measured (details in docs/EXPERIMENTS.md): scaling on several super-resolution
# outputs at two sizes (1080x800 crops and complete 2K images), every configuration in
# several separate launches, and throughput over complete test sets.
#
# Time. The default campaign is long: by the forecast it needs seven to eight times as long
# as a campaign that measures one image with one launch per configuration. Plan for 6 to 10
# hours on a workstation with about 20 threads, and more on slower cores or with fewer
# threads (half the per-core speed means about twice the time), plus the downloads (about
# 1.5 GB). The strong scaling (E2) and the throughput over complete sets (E6) take most of
# it. These figures are forecasts, not measurements; the forecast for the machine at hand
# is printed before the experiments start. If the time has to be cut, use it together with
# --scaling-images, --e2-launches, --launches, --reps, --e6-images and --e6-reps. Run the
# campaign on an otherwise idle machine.
#
# Options
#   --quick               smoke test: bundled test images, 1 launch, 1 repetition, few thread
#                         counts, no downloads, reduced accuracy check; finishes in a few
#                         minutes and writes to results/run-<hostname>-quick/
#   --only LIST           comma-separated experiments to run, e.g. --only E2,E3 (default E1-E8)
#   --threads-max N       never use more than N threads
#   --scaling-images N    images used as fixed inputs of the scaling experiments, each as a
#                         1080x800 centre crop and as the complete 2K image (default 10: the
#                         first ten x4 bicubic outputs of the DIV2K validation set)
#   --reps N              evaluations inside one launch of a single-image configuration
#                         (default 5)
#   --launches N          launches (separate processes) of every configuration of E1, E3, E4
#                         and E5 (default 3)
#   --e2-launches N       launches of every configuration of the scaling experiment E2
#                         (default 2)
#   --e6-images N         use only the first N images of every set in the throughput
#                         experiment E6 (default: the complete sets)
#   --e6-reps N           launches of every throughput configuration of E6 (default 3)
#   --skip-faithful       skip the faithful sequential variant in E1 (it takes minutes)
#   --div2k-subset N      keep and use only the first N DIV2K validation images
#   --skip-optional-data  download DIV2K only (no benchmark sets, PIRM sets, published results)
#   --offline             no downloads; use data already present and the bundled test images
#   --data-dir DIR        directory for the datasets and inputs (default: data/ in this
#                         checkout). Point it at a local disk when the checkout is on a
#                         network file system.
#   --no-pyiqa            E8: never run the pyiqa comparison. By default it runs, on the GPU
#                         only, after the CUDA extension was measured successfully.
#   --with-pyiqa          E8: run the pyiqa comparison even without the CUDA extension, and
#                         also time pyiqa on the CPU
#   --with-reference [N]  run the official MATLAB code under GNU Octave on the first N images
#                         (default 2) of Set5, Set14 and BSD100 and compare the sequential
#                         baseline with it; needs octave with the image and signal packages
#                         and mkoctfile, and is skipped with a reason when they are missing.
#                         Octave is not bit-exact with MATLAB in flat image areas and in
#                         the rounding of RGB to Y (docs/EXPERIMENTS.md), so a mismatch
#                         here is not by itself a defect
#   --with-perf           E8: perf stat / perf record through tools/profile.sh
#   --skip-check          do not run the accuracy checks (`make check`)
#   --no-pin              do not pin threads (default: OMP_PROC_BIND=close OMP_PLACES=cores)
#   --machine-id NAME     label of this machine in tables and figures (default: host name)
#   --results-dir DIR     working results directory (default results/run-<hostname>)
#   --force               repeat measurements that already have a report
#   -h, --help            this text
#
# Stages: 1 environment, 2 models, 3 build and check, 4 data, 5 experiments E1-E7,
# optional hooks (official-code reference, CUDA, pyiqa, perf), 6 summaries, 7 figures and
# tables, 8 archive.
# A failed optional stage never stops the run; the final summary lists what ran, what was
# skipped and why, and every warning. See docs/EXPERIMENTS.md.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT"

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

QUICK=0; ONLY=""; THREADS_MAX=0; REPS=0; SKIP_FAITHFUL=0; SUBSET=0; SKIP_OPTIONAL=0; OFFLINE=0
WITH_PYIQA=0; WITH_PERF=0; SKIP_CHECK=0; NO_PIN=0; MACHINE_ID=""; RES=""; FORCE=0
SCALING_IMAGES=0; LAUNCHES=0; E2_LAUNCHES=0; E6_IMAGES=0; E6_REPS=0; NO_PYIQA=0; WITH_REFERENCE=0; DATA=""
need() { [ $# -ge 2 ] || { echo "run_all.sh: $1 needs a value (see --help)" >&2; exit 1; }; }
ARGS="$*"
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) QUICK=1; shift ;;
    --only) need "$@"; ONLY=$2; shift 2 ;;
    --threads-max) need "$@"; THREADS_MAX=$2; shift 2 ;;
    --reps) need "$@"; REPS=$2; shift 2 ;;
    --scaling-images) need "$@"; SCALING_IMAGES=$2; shift 2 ;;
    --launches) need "$@"; LAUNCHES=$2; shift 2 ;;
    --e2-launches) need "$@"; E2_LAUNCHES=$2; shift 2 ;;
    --e6-images) need "$@"; E6_IMAGES=$2; shift 2 ;;
    --e6-reps) need "$@"; E6_REPS=$2; shift 2 ;;
    --data-dir) need "$@"; DATA=$2; shift 2 ;;
    --no-pyiqa) NO_PYIQA=1; shift ;;
    --with-reference)  # the number of images per set is optional
      WITH_REFERENCE=2; shift
      case "${1:-}" in ''|*[!0-9]*) ;; *) WITH_REFERENCE=$1; shift ;; esac ;;
    --skip-faithful) SKIP_FAITHFUL=1; shift ;;
    --div2k-subset) need "$@"; SUBSET=$2; shift 2 ;;
    --skip-optional-data) SKIP_OPTIONAL=1; shift ;;
    --offline) OFFLINE=1; shift ;;
    --with-pyiqa) WITH_PYIQA=1; shift ;;
    --with-perf) WITH_PERF=1; shift ;;
    --skip-check) SKIP_CHECK=1; shift ;;
    --no-pin) NO_PIN=1; shift ;;
    --machine-id) need "$@"; MACHINE_ID=$2; shift 2 ;;
    --results-dir) need "$@"; RES=$2; shift 2 ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "run_all.sh: unknown option $1 (see --help)" >&2; exit 1 ;;
  esac
done
for v in "$THREADS_MAX" "$REPS" "$SUBSET" "$SCALING_IMAGES" "$LAUNCHES" "$E2_LAUNCHES" "$E6_IMAGES" "$E6_REPS"; do
  case "$v" in ''|*[!0-9]*) echo "run_all.sh: numeric option expected, got '$v'" >&2; exit 1 ;; esac
done
ONLY=$(printf '%s' "$ONLY" | tr '[:lower:]' '[:upper:]' | tr -d ' ')
selected() { [ -z "$ONLY" ] || case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

HOST=$(hostname -s 2>/dev/null || uname -n)
HOST=$(printf '%s' "$HOST" | tr -c 'A-Za-z0-9._-' '_')
[ -n "$MACHINE_ID" ] || MACHINE_ID=$HOST
STAMP=$(date +%Y%m%d-%H%M%S)
if [ -z "$RES" ]; then RES="results/run-$HOST"; [ "$QUICK" = 1 ] && RES="$RES-quick"; fi
mkdir -p "$RES/logs" "$RES/machine"
RES=$(cd "$RES" && pwd)
[ -n "$DATA" ] || DATA="$ROOT/data"
mkdir -p "$DATA"
DATA=$(cd "$DATA" && pwd)
LOGS="$RES/logs"
STAGES="$RES/stages.tsv"
WARNINGS="$RES/warnings.txt"
: > "$STAGES"
: > "$WARNINGS"
CHECK_STATUS="not run"
START=$(date +%s)

say() { printf '%s\n' "$*"; }
mark() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$STAGES"; printf '   -> %s: %s%s\n' "$1" "$2" "${3:+ ($3)}"; }
# a warning never stops the run; it is shown at once and again in the final summary
warn() { printf '%s\n' "$*" >> "$WARNINGS"; printf '   WARNING: %s\n' "$*"; }
manifest() { printf '%s' "$DATA/inputs/$([ "$QUICK" = 1 ] && echo manifest_quick.json || echo manifest.json)"; }

# ---- final steps: summaries, figures, archive, report (also used when a required stage fails)
finish() {
  local code=$1
  if [ -n "${PY:-}" ]; then
    {
      echo "machine_id=$MACHINE_ID"; echo "hostname=$HOST"; echo "quick=$QUICK"; echo "check=$CHECK_STATUS"
      echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
      echo "git_dirty=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l)"
      echo "data_dir=$DATA"
      echo "options=$ARGS"; echo "started=$STAMP"; echo "finished=$(date +%Y%m%d-%H%M%S)"; echo "exit_code=$code"
    } > "$RES/run_info.txt"
    "$PY" - "$RES" <<'EOF' || true
import json, sys
res = sys.argv[1]
info = dict(line.rstrip("\n").split("=", 1) for line in open(f"{res}/run_info.txt") if "=" in line)
info["quick"] = info.get("quick") == "1"
info["stages"] = [dict(zip(("stage", "status", "detail"), line.rstrip("\n").split("\t"))) for line in open(f"{res}/stages.tsv")]
try:
    info["warnings"] = [line.rstrip("\n") for line in open(f"{res}/warnings.txt") if line.strip()]
except OSError:
    info["warnings"] = []
json.dump(info, open(f"{res}/run_info.json", "w"), indent=1)
EOF
    rm -f "$RES/run_info.txt"
    if [ -d "$RES/raw" ]; then
      say "[6/8] Summaries"
      if "$PY" tools/summarize_results.py "$RES" > "$LOGS/06_summarize.log" 2>&1; then mark summaries ok "csv/, summary.txt"
      else mark summaries failed "see logs/06_summarize.log"; fi
      say "[7/8] Figures and tables"
      # figures are a convenience: whatever happens here, the measurements and CSV files stand
      local plot_rc=0
      "$PY" tools/plot_results.py "$RES" > "$LOGS/07_plot.log" 2>&1 || plot_rc=$?
      case "$plot_rc" in
        0) mark figures ok "figures/, tables/" ;;
        2) mark figures partial "some figures are missing, see logs/07_plot.log; regenerate later with tools/plot_results.py" ;;
        *) mark figures failed "see logs/07_plot.log; regenerate later with tools/plot_results.py" ;;
      esac
    fi
  fi
  say "[8/8] Archive"
  local name="pi-results-$HOST-$STAMP" archive
  archive="$(dirname "$RES")/$name.tar.gz"
  {
    echo "Run summary for $MACHINE_ID ($(LC_ALL=C date))"
    echo "options: ${ARGS:-(none)}"
    [ "$QUICK" = 1 ] && echo "QUICK RUN: smoke-test settings; not measurements to report."
    case "$CHECK_STATUS" in failed*) echo "*** ACCURACY CHECK FAILED: see logs/03_check.log ***" ;; esac
    if [ -s "$WARNINGS" ]; then
      echo
      echo "Warnings"
      sed 's/^/  - /' "$WARNINGS"
    fi
    echo
    awk -F'\t' '{ printf "  %-14s %-8s %s\n", $1, $2, $3 }' "$STAGES"
    echo "  elapsed        $(( ($(date +%s) - START) / 60 )) min"
  } > "$RES/RUN_SUMMARY.txt"
  rm -rf "$RES/raw/E7/work"
  if tar -C "$(dirname "$RES")" --transform "s,^$(basename "$RES"),$name," -czf "$archive" "$(basename "$RES")" 2> "$LOGS/08_archive.log"; then
    :
  else
    say "   could not write the archive (see $LOGS/08_archive.log)"; archive=""
  fi
  say
  say "================================ summary ================================"
  cat "$RES/RUN_SUMMARY.txt"
  [ -f "$RES/summary.txt" ] && say "  results overview: $RES/summary.txt"
  if [ -n "$archive" ]; then
    say
    say "Archive to send back: $archive ($(du -h "$archive" | cut -f1))"
  fi
  exit "$code"
}
die() { say "ERROR: $*"; mark "$STAGE" failed "$*"; finish 1; }

say "Parallel Perceptual Index: experiment run on $MACHINE_ID, $(nproc 2>/dev/null || echo '?') CPU(s)"
say "Results directory: $RES"
if [ "$QUICK" = 1 ]; then
  say "Quick mode: a smoke test of a few minutes; its numbers are not measurements."
else
  say "Expected time: several hours (forecast: 6 to 10 on a workstation with about 20 threads, more"
  say "on slower cores), plus downloads (about 1.5 GB). A forecast for this machine is printed"
  say "when the experiments start. Run it on an otherwise idle machine."
fi
say

# ---- 1. environment ----------------------------------------------------------------------
STAGE=environment
say "[1/8] Environment"
missing=""
command -v g++ >/dev/null 2>&1 || missing="$missing g++"
command -v make >/dev/null 2>&1 || missing="$missing make"
command -v python3 >/dev/null 2>&1 || missing="$missing python3"
command -v git >/dev/null 2>&1 || missing="$missing git"
if [ -n "$missing" ]; then
  die "missing tool(s):$missing. Install them (Debian/Ubuntu: apt install build-essential python3 python3-venv git; without root: ask the administrator or use a conda/module environment) and run again"
fi
command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 ||
  { [ "$OFFLINE" = 1 ] || [ "$QUICK" = 1 ] || die "neither curl nor wget found; install one of them or use --offline"; }
if ! printf '#include <omp.h>\n#include <optional>\nint main(){std::optional<int> x; return omp_get_max_threads() > 0 ? 0 : 1;}\n' |
     g++ -std=c++17 -fopenmp -x c++ - -o "$RES/.omp_test" > "$LOGS/01_env.log" 2>&1; then
  die "g++ cannot build a C++17 OpenMP program (see $LOGS/01_env.log); a g++ of version 7 or newer with libgomp is required"
fi
rm -f "$RES/.omp_test"

# the CUDA toolkit is often installed without being on PATH (for example /usr/local/cuda/bin)
if ! command -v nvcc >/dev/null 2>&1; then
  for d in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda; do
    if [ -n "$d" ] && [ -x "$d/bin/nvcc" ]; then export PATH="$PATH:$d/bin"; break; fi
  done
fi

PKGS="numpy scipy pillow matplotlib"
have_pkgs() { "$1" -c 'import numpy, scipy, PIL, matplotlib' >/dev/null 2>&1; }
PY=""
{
  if [ ! -x .venv/bin/python ]; then
    echo "creating .venv"; python3 -m venv .venv || { echo "python3 -m venv failed"; rm -rf .venv; }
    # python3-venv is often missing on shared machines; uv can create the same environment
    if [ ! -x .venv/bin/python ] && command -v uv >/dev/null 2>&1; then
      echo "creating .venv with uv"; uv venv --seed .venv || { echo "uv venv failed"; rm -rf .venv; }
    fi
  fi
  if [ -x .venv/bin/python ]; then
    have_pkgs .venv/bin/python || .venv/bin/python -m pip install --disable-pip-version-check -q $PKGS || echo "pip install into .venv failed"
    # gdown fetches the published ESRGAN results from Google Drive; the run goes on without it
    if [ "$OFFLINE" = 0 ] && [ "$QUICK" = 0 ] && [ "$SKIP_OPTIONAL" = 0 ]; then
      .venv/bin/python -c 'import gdown' >/dev/null 2>&1 || .venv/bin/python -m pip install --disable-pip-version-check -q gdown ||
        echo "gdown could not be installed: the published ESRGAN results on Google Drive will be skipped"
    fi
  fi
} >> "$LOGS/01_env.log" 2>&1
if [ -x .venv/bin/python ] && have_pkgs .venv/bin/python; then
  PY="$ROOT/.venv/bin/python"; export PATH="$ROOT/.venv/bin:$PATH"; PYENV=".venv"
else
  have_pkgs python3 || python3 -m pip install --user --disable-pip-version-check -q $PKGS >> "$LOGS/01_env.log" 2>&1 || true
  if have_pkgs python3; then PY=$(command -v python3); PYENV="system python (venv not usable)"; fi
fi
[ -n "$PY" ] || die "could not provide numpy, scipy, pillow and matplotlib (see $LOGS/01_env.log). Install python3-venv, or run: python3 -m pip install --user $PKGS"

M="$RES/machine"
{
  echo "$HOST" > "$M/hostname.txt"
  (lscpu || cat /proc/cpuinfo) > "$M/lscpu.txt" 2>&1
  (lscpu -e 2>/dev/null || true) > "$M/lscpu_topology.txt"
  (nproc; echo "nproc --all: $(nproc --all 2>/dev/null)") > "$M/nproc.txt" 2>&1
  head -n 12 /proc/meminfo > "$M/meminfo.txt" 2>&1
  uname -a > "$M/uname.txt" 2>&1
  g++ --version > "$M/gxx.txt" 2>&1
  make --version 2>&1 | head -n 1 > "$M/make.txt"
  { git rev-parse HEAD; git status --short --untracked-files=no; } > "$M/git.txt" 2>&1
  { "$PY" --version; "$PY" -c 'import numpy, scipy, PIL, matplotlib; print("numpy", numpy.__version__, "scipy", scipy.__version__, "pillow", PIL.__version__, "matplotlib", matplotlib.__version__)'
    "$PY" -c 'import gdown; print("gdown", getattr(gdown, "__version__", "installed"))' 2>/dev/null || echo "gdown not installed"; } > "$M/python.txt" 2>&1
  # virtual machine?
  if command -v systemd-detect-virt >/dev/null 2>&1; then systemd-detect-virt 2>/dev/null > "$M/virt.txt" || echo none > "$M/virt.txt"
  elif grep -qw hypervisor /proc/cpuinfo 2>/dev/null; then echo "virtual machine (hypervisor flag set)" > "$M/virt.txt"
  else echo "none detected" > "$M/virt.txt"; fi
  grep -i 'hypervisor' "$M/lscpu.txt" >> "$M/virt.txt" 2>/dev/null || true
  # GPU
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi > "$M/nvidia-smi.txt" 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$M/gpu.txt" 2>/dev/null || true
  else echo "no NVIDIA GPU detected" > "$M/nvidia-smi.txt"; fi
  if command -v nvcc >/dev/null 2>&1; then nvcc --version > "$M/nvcc.txt" 2>&1; else echo "nvcc not found" > "$M/nvcc.txt"; fi
  # frequency boost and governor: absolute times are comparable across machines only with these
  { for f in /sys/devices/system/cpu/cpufreq/boost /sys/devices/system/cpu/intel_pstate/no_turbo \
             /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; do
      [ -r "$f" ] && echo "$f: $(cat "$f")"
    done; echo "(files that are not readable here are left out)"; } > "$M/cpufreq.txt" 2>&1
  {
    echo "Threads are set with --threads on the command line of every run."
    if [ "$NO_PIN" = 1 ]; then echo "Pinning: none (--no-pin)"
    else
      echo "Single-image runs (E1-E5): OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=false"
      echo "Image-set runs (E6, E7):   OMP_PROC_BIND=spread,close OMP_PLACES=cores OMP_DYNAMIC=false"
    fi
    echo "The exact environment of each run is stored in its .meta.json file."
    echo "OpenMP variables set by the caller (removed for the runs):"
    env | grep -E '^(OMP_|GOMP_|KMP_)' || echo "  (none)"
  } > "$M/omp_env.txt"
} >> "$LOGS/01_env.log" 2>&1 || true
mark environment ok "python: $PYENV; $(head -n 1 "$M/gxx.txt")"

# ---- 2. models ---------------------------------------------------------------------------
STAGE=models
say "[2/8] Models"
if [ -s models/ma_model.bin ] && [ -s models/niqe_params.bin ]; then
  mark models present "models/*.bin"
elif bash tools/fetch_models.sh > "$LOGS/02_models.log" 2>&1; then
  mark models ok "downloaded and converted"
else
  die "tools/fetch_models.sh failed (see $LOGS/02_models.log); it needs access to github.com"
fi

# ---- 3. build and check ------------------------------------------------------------------
STAGE=build
say "[3/8] Build and accuracy check"
if make -j"$(nproc 2>/dev/null || echo 2)" > "$LOGS/03_build.log" 2>&1; then
  mark build ok "pi_eval, pi_eval_seq"
else
  tail -n 20 "$LOGS/03_build.log"
  die "make failed (see $LOGS/03_build.log)"
fi
if [ "$SKIP_CHECK" = 1 ]; then
  CHECK_STATUS="skipped"; mark check skipped "--skip-check"
else
  if [ "$QUICK" = 1 ]; then  # the steps of `make check` with the short list of parallel configurations
    check_cmd() {
      make tests/test_ggd && ./tests/test_ggd &&
        ./pi_eval_seq --dump tests/cpp_dump.txt tests/images/*_y.png > /dev/null &&
        python3 tests/compare.py reference/octave_reference.txt tests/cpp_dump.txt &&
        python3 tests/check_parallel.py --quick --threads 1,2
    }
    kind="reduced check (--quick)"
  else
    check_cmd() { make check; }
    kind="make check"
  fi
  if check_cmd > "$LOGS/03_check.log" 2>&1; then
    CHECK_STATUS="passed"; mark check ok "$kind passed"; rm -f "$RES/CHECK_FAILED.txt"
  else
    CHECK_STATUS="failed"
    { echo "The accuracy check ($kind) FAILED on this machine. Timings may still be valid,"
      echo "but scores must not be trusted until logs/03_check.log has been examined."; } > "$RES/CHECK_FAILED.txt"
    say "   *** ACCURACY CHECK FAILED; continuing. See $LOGS/03_check.log ***"
    mark check FAILED "$kind failed; see logs/03_check.log and CHECK_FAILED.txt"
  fi
fi

# ---- 4. data -----------------------------------------------------------------------------
STAGE=data
say "[4/8] Data"
data_args=(--python "$PY" --data "$DATA")
[ "$SUBSET" -gt 0 ] && data_args+=(--div2k-subset "$SUBSET")
[ "$SCALING_IMAGES" -gt 0 ] && data_args+=(--scaling-images "$SCALING_IMAGES")
[ "$SKIP_OPTIONAL" = 1 ] && data_args+=(--skip-optional)
if [ "$OFFLINE" = 1 ] || [ "$QUICK" = 1 ]; then data_args+=(--offline); fi
if bash tools/fetch_data.sh "${data_args[@]}" > "$LOGS/04_data.log" 2>&1; then
  cp "$DATA/fetch_status.tsv" "$RES/data_status.tsv"
  cp "$DATA"/inputs/manifest*.json "$RES/" 2>/dev/null || true
  skipped=$(awk -F'\t' '$2 == "skipped" || $2 == "failed" { printf "%s%s", sep, $1; sep = ", " }' "$DATA/fetch_status.tsv")
  mark data ok "${skipped:+not available: $skipped; }details in data_status.tsv"
else
  tail -n 5 "$LOGS/04_data.log"
  die "tools/fetch_data.sh could not prepare the inputs (see $LOGS/04_data.log)"
fi
if [ "$QUICK" = 0 ]; then
  # say what the scaling experiments really run on when it is not what the design asks for
  note=$("$PY" tools/make_inputs.py describe --manifest "$DATA/inputs/manifest.json" --requested "$SCALING_IMAGES" 2>> "$LOGS/04_data.log" || true)
  [ -n "$note" ] && warn "$note"
fi

# The measurements are meant to read their images from a local disk.
fs_type() {
  local t=""
  # an automounted path lists the autofs trigger first and the real file system last
  t=$(findmnt -n -o FSTYPE -T "$1" 2>/dev/null | tail -n 1) || true
  [ -n "$t" ] || t=$(df -PT "$1" 2>/dev/null | awk 'NR == 2 { print $2 }') || true
  [ -n "$t" ] || t=$(stat -f -c %T "$1" 2>/dev/null) || true
  printf '%s' "${t:-unknown}"
}
is_network_fs() {
  case "$1" in
    nfs*|cifs|smb*|lustre|gpfs|beegfs|ceph|afs|ncpfs|9p|pvfs2|orangefs|panfs|glusterfs|davfs*|fuse.sshfs|fuse.glusterfs|fuse.ceph*|fuse.beegfs|fuse.gcsfuse|fuse.s3fs|fuse.rclone) return 0 ;;
    *) return 1 ;;
  esac
}
DATA_FS=$(fs_type "$DATA")
{ echo "data directory     $DATA  $DATA_FS"
  echo "program and models $ROOT  $(fs_type "$ROOT")"
  echo "results directory  $RES  $(fs_type "$RES")"; } > "$M/filesystem.txt" 2>/dev/null || true
if is_network_fs "$DATA_FS"; then
  warn "the data directory $DATA is on a network file system ($DATA_FS), while the experiment design asks for a local disk; reading the images is part of the throughput numbers (E6). Use --data-dir DIR to keep the data on a local disk."
  mark storage warning "data on $DATA_FS, a network file system"
else
  mark storage ok "data on $DATA_FS"
fi

# ---- 5. experiments E1-E7 ----------------------------------------------------------------
STAGE=experiments
say "[5/8] Experiments"
core=""
for e in E1 E2 E3 E4 E5 E6 E7; do if selected "$e"; then core="$core${core:+,}$e"; fi; done
if [ -n "$core" ]; then
  exp_args=(--results "$RES" --data "$DATA" --only "$core")
  [ "$QUICK" = 1 ] && exp_args+=(--quick)
  [ "$REPS" -gt 0 ] && exp_args+=(--reps "$REPS")
  [ "$LAUNCHES" -gt 0 ] && exp_args+=(--launches "$LAUNCHES")
  [ "$E2_LAUNCHES" -gt 0 ] && exp_args+=(--e2-launches "$E2_LAUNCHES")
  [ "$E6_IMAGES" -gt 0 ] && exp_args+=(--e6-images "$E6_IMAGES")
  [ "$E6_REPS" -gt 0 ] && exp_args+=(--e6-reps "$E6_REPS")
  [ "$THREADS_MAX" -gt 0 ] && exp_args+=(--threads-max "$THREADS_MAX")
  [ "$SKIP_FAITHFUL" = 1 ] && exp_args+=(--skip-faithful)
  [ "$NO_PIN" = 1 ] && exp_args+=(--no-pin)
  [ "$FORCE" = 1 ] && exp_args+=(--force)
  set +e
  "$PY" tools/run_experiments.py "${exp_args[@]}" 2>&1 | tee "$LOGS/05_experiments.log"
  rc=${PIPESTATUS[0]}
  set -e
  case "$rc" in
    0) mark experiments ok "$core" ;;
    3) mark experiments partial "$core; some runs failed, see logs/05_experiments.log and experiment_status.json" ;;
    *) mark experiments failed "exit $rc, see logs/05_experiments.log" ;;
  esac
else
  mark experiments skipped "none of E1-E7 selected"
fi

# ---- optional hook: official-code reference on dataset images -----------------------------
if [ "$WITH_REFERENCE" -gt 0 ]; then
  say "Official-code reference on dataset images (Octave; minutes per image)"
  ref_args=(--data "$DATA" --out "$RES/reference" --count "$WITH_REFERENCE")
  [ "$OFFLINE" = 1 ] && ref_args+=(--offline)
  [ "$FORCE" = 1 ] && ref_args+=(--force)
  ref_rc=0
  "$PY" tools/reference_check.py "${ref_args[@]}" > "$LOGS/08_reference.log" 2>&1 || ref_rc=$?
  ref_note=$(grep '^reference check:' "$LOGS/08_reference.log" | tail -n 1 | sed 's/^reference check: //' || true)
  case "$ref_rc" in
    0) mark reference ok "${ref_note:-reference/}" ;;
    3) mark reference skipped "${ref_note#skipped: }" ;;
    2) mark reference FAILED "${ref_note:-differences above the tolerance}; see reference/compare.txt"
       warn "the comparison with the official code on dataset images found differences above the tolerance (reference/compare.txt)" ;;
    *) mark reference failed "${ref_note:-see logs/08_reference.log}" ;;
  esac
else
  mark reference skipped "off by default (--with-reference)"
fi

# ---- E8: optional hooks ------------------------------------------------------------------
if selected E8; then
  # (i) CUDA extension, when it is part of the checkout and a GPU toolchain exists
  CUDA_OK=0
  # other processes on the GPU make the E8 times unusable: record them before and after E8
  gpu_busy() {  # gpu_busy FILE: writes GPU use and compute processes; returns 0 if the GPU is in use
    command -v nvidia-smi >/dev/null 2>&1 || return 1
    { date; nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
      nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader; } > "$1" 2>&1 || return 1
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | awk '$1 > 5 { busy = 1 } END { exit !busy }' ||
      [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]
  }
  if gpu_busy "$M/gpu_before_e8.txt"; then
    warn "the GPU was in use by other processes when E8 started (machine/gpu_before_e8.txt); its CUDA and pyiqa times are not usable"
  fi
  cuda_args=("$RES/cuda" --manifest "$(manifest)")
  if [ "$QUICK" = 1 ]; then cuda_args+=(--images 1 --launches 1 --reps 1)
  else
    [ "$REPS" -gt 0 ] && cuda_args+=(--reps "$REPS")
    [ "$LAUNCHES" -gt 0 ] && cuda_args+=(--launches "$LAUNCHES")
  fi
  [ "$THREADS_MAX" -gt 0 ] && cuda_args+=(--threads "$THREADS_MAX")
  [ "$FORCE" = 1 ] && cuda_args+=(--force)
  if [ ! -f cuda/Makefile ] || [ ! -f cuda/run_experiments.sh ]; then mark E8-cuda skipped "no cuda/ directory in this checkout"
  elif ! command -v nvcc >/dev/null 2>&1; then mark E8-cuda skipped "nvcc not found"
  elif ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then mark E8-cuda skipped "no usable NVIDIA GPU"
  elif PYTHON="$PY" bash cuda/run_experiments.sh "${cuda_args[@]}" > "$LOGS/08_cuda.log" 2>&1; then CUDA_OK=1; mark E8-cuda ok "cuda/"
  else mark E8-cuda failed "see logs/08_cuda.log"; fi

  # (ii) pyiqa comparison: on the GPU after a successful CUDA stage. --with-pyiqa forces it
  # and adds the CPU timing; --no-pyiqa turns it off.
  pyiqa_args=(--manifest "$(manifest)" --out "$RES/pyiqa" --reps "$([ "$QUICK" = 1 ] && echo 1 || echo 3)")
  [ "$WITH_PYIQA" = 1 ] && pyiqa_args+=(--cpu)
  if [ "$NO_PYIQA" = 1 ]; then mark E8-pyiqa skipped "--no-pyiqa"
  elif [ "$WITH_PYIQA" = 0 ] && [ "$CUDA_OK" = 0 ]; then mark E8-pyiqa skipped "runs after a successful CUDA stage; force it with --with-pyiqa"
  elif [ "$PYENV" != ".venv" ]; then mark E8-pyiqa skipped "needs the .venv environment"
  elif ! { "$PY" -c 'import pyiqa' 2>/dev/null || "$PY" -m pip install --disable-pip-version-check -q pyiqa
            # pyiqa pulls in opencv-python, whose cv2 needs libGL.so.1, which container images often
            # lack; the headless build has the same functions without it
            "$PY" -c 'import cv2' 2>/dev/null || { echo "cv2 cannot be imported: switching to opencv-python-headless"
              "$PY" -m pip uninstall -y -q opencv-python
              "$PY" -m pip install --disable-pip-version-check -q --no-deps opencv-python-headless; }
            "$PY" -c 'import pyiqa'; } > "$LOGS/08_pyiqa.log" 2>&1; then
    mark E8-pyiqa failed "pyiqa could not be installed or imported, see logs/08_pyiqa.log"
  else
    pyiqa_rc=0
    "$PY" tools/pyiqa_compare.py "${pyiqa_args[@]}" >> "$LOGS/08_pyiqa.log" 2>&1 || pyiqa_rc=$?
    case "$pyiqa_rc" in
      0) mark E8-pyiqa ok "pyiqa/, $([ "$WITH_PYIQA" = 1 ] && echo 'GPU when torch can use one, and CPU' || echo 'GPU only')" ;;
      3) mark E8-pyiqa skipped "torch cannot use a GPU here; --with-pyiqa times pyiqa on the CPU" ;;
      *) mark E8-pyiqa failed "see logs/08_pyiqa.log" ;;
    esac
  fi

  if gpu_busy "$M/gpu_after_e8.txt" && [ -f "$M/gpu_before_e8.txt" ]; then
    warn "the GPU was in use by other processes when E8 ended (machine/gpu_after_e8.txt); check the CUDA and pyiqa times"
  fi

  # (iii) hardware counters
  PERF=$(command -v perf || ls /usr/lib/linux-tools/*/perf 2>/dev/null | tail -n 1 || true)
  if [ "$WITH_PERF" = 0 ]; then mark E8-perf skipped "off by default (--with-perf)"
  elif [ -z "$PERF" ] || ! "$PERF" stat -e task-clock true >/dev/null 2>&1; then mark E8-perf skipped "perf is not installed or not permitted (kernel.perf_event_paranoid)"
  else
    input=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["inputs"][0]["path"])' "$(manifest)")
    if PERF="$PERF" bash tools/profile.sh --pirm -n "$([ "$QUICK" = 1 ] && echo 1 || echo 3)" -o "$RES/perf" "$input" > "$LOGS/08_perf.log" 2>&1; then
      rm -f "$RES"/perf/*/perf.data "$RES"/perf/*/gmon.out
      mark E8-perf ok "perf/"
    else mark E8-perf failed "see logs/08_perf.log"; fi
  fi
else
  mark E8 skipped "not selected"
fi

finish 0
