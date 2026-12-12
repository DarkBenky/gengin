#!/usr/bin/env bash
# Pre-ship gate for the ML layer kernels (machineLearning/generateKernel.py).
#
#   bash llmOpt/scripts/ml-verify.sh
#
# Steps: python syntax, tracked-output drift, smoke/edges/chain/all against the
# pinned baseline, the repo build, then whole-model parity (a real nn.Module vs
# the generated kernels).  Exits on the first failure.  The bench auto-pins the
# fastest free GPU, so the machine needs a working OpenCL device.
#
# A REGRESSED verdict is measured a second time before it fails the gate: this
# box drifts a few percent between runs, so a regression that does not reproduce
# is machine state, not the change under test.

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
  || die "machineLearning/ccnKernel2d.cl + kernelGen.h are stale - refresh with --refresh-tracked"

for suite in smoke edges chain all; do
  step "suite $suite"
  out=$(python3 llmOpt/ml_bench.py --suite "$suite") || { printf '%s\n' "$out"; die "suite $suite"; }
  printf '%s\n' "$out"
  if printf '%s\n' "$out" | grep -q "REGRESSED"; then
    step "suite $suite: regression, re-measuring once"
    out=$(python3 llmOpt/ml_bench.py --suite "$suite") || { printf '%s\n' "$out"; die "suite $suite"; }
    printf '%s\n' "$out"
    printf '%s\n' "$out" | grep -q "REGRESSED" \
      || printf '[ml-verify] the regression did not reproduce - machine drift, not a change\n'
    printf '%s\n' "$out" | grep -q "REGRESSED" && die "suite $suite regressed twice"
  fi
  if printf '%s\n' "$out" | grep -q "No baseline"; then
    printf '[ml-verify] warning: %s has no baseline on this device - a modified tree\n' "$suite"
    printf '             cannot pin one; capture it after the change is committed\n'
  fi
done

step "repo build"
make -j"$(nproc)" >/dev/null || die "make"

step "whole-model parity"
for model in demo srtail; do
  python3 machineLearning/bench/modelParity.py --model "$model" \
    || die "model parity failed for $model"
done

step "random shapes"
python3 machineLearning/bench/fuzz.py --count "${ML_FUZZ_COUNT:-3}" \
  || die "fuzz found a mismatching shape (the replay command is above)"

printf '\n[ml-verify] OK\n'
