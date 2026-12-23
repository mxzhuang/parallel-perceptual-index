#!/usr/bin/env bash
# Download the official model files and convert them into models/ for the C++ port.
# The converted files (about 80 MB) are not kept in git.
#
#   pip install numpy scipy
#   bash tools/fetch_models.sh
#
# Both repositories are checked out at fixed commits and the model files are verified by
# SHA-256, so every build scores with the same models as the measurements in the README.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

SR_METRIC_COMMIT=51218dbd5a1a5827cec9259b2fe0024b0b8702d4
PIRM2018_COMMIT=d585552a22b4eb95ddcb23a6edb74a0a3a5d6fbf
MA_MODEL_SHA256=4142385df9f7f3e91647673f6400aa4da567539ebfc92bfb8b97486df5122d31
NIQE_MODEL_SHA256=fa2aa4d12dd9595c3fb6bf8b4e1a15c79d5d1469238d0901c88dead195be578d

fetch() {  # fetch URL COMMIT DIR: check out one commit without its history
    git init -q "$3"
    git -C "$3" fetch -q --depth 1 "$1" "$2"
    git -C "$3" checkout -q FETCH_HEAD
}

fetch https://github.com/chaoma99/sr-metric.git "$SR_METRIC_COMMIT" "$TMP/sr-metric"
fetch https://github.com/roimehrez/PIRM2018.git "$PIRM2018_COMMIT" "$TMP/PIRM2018"

MA_MAT="$TMP/sr-metric/model.mat"
NIQE_MAT="$TMP/PIRM2018/utils/niqe_release/modelparameters.mat"
echo "$MA_MODEL_SHA256  $MA_MAT" | sha256sum -c --quiet
echo "$NIQE_MODEL_SHA256  $NIQE_MAT" | sha256sum -c --quiet

mkdir -p "$HERE/models"
python3 "$HERE/tools/convert_models.py" --ma "$MA_MAT" --niqe "$NIQE_MAT" --out "$HERE/models"
ls -l "$HERE/models"
