#!/usr/bin/env bash
# Pre-ship gate for the ML layer kernels (machineLearning/generateKernel.py).
#
#   bash llmOpt/scripts/ml-verify.sh
#
# Steps: python syntax, tracked-output drift, smoke/edges/chain/all against the
# pinned baseline, then the repo build.  Exits on the first failure.  The bench
# auto-pins the fastest free GPU, so the machine needs a working OpenCL device.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$ROOT"

step() { printf '\n[ml-verify] %s\n' "$*"; }
die() { printf '[ml-verify] FAIL: %s\n' "$*" >&2; exit 1; }

step "python syntax"
python3 -m py_compile machineLearning/generateKernel.py machineLearning/torchToJson.py \
  machineLearning/bench/reference.py llmOpt/ml_bench.py

step "tracked generator output"
python3 llmOpt/ml_bench.py --check-tracked \
  || die "machineLearning/ccnKernel2d.cl + kernelGen.h are stale - regenerate them"

for suite in smoke edges chain all; do
  step "suite $suite"
  out=$(python3 llmOpt/ml_bench.py --suite "$suite") || { printf '%s\n' "$out"; die "suite $suite"; }
  printf '%s\n' "$out"
  if printf '%s\n' "$out" | grep -q "No baseline"; then
    printf '[ml-verify] warning: %s has no baseline on this device - a modified tree\n' "$suite"
    printf '             cannot pin one; capture it after the change is committed\n'
  fi
done

step "repo build"
make -j"$(nproc)" >/dev/null || die "make"

printf '\n[ml-verify] OK\n'
