#!/usr/bin/env bash
# Pre-ship gate for the ML layer kernels (machineLearning/generateKernel.py).
#
#   bash llmOpt/scripts/ml-verify.sh
#
# The gate is about CORRECTNESS.  Speed is reported, never gated: the desktop
# shares its GPU with the local LLM, so a suite verdict moves by 10-15% on an
# untouched tree.  Sessions use ml_bench's own pinned baselines and bands to
# decide whether a kernel change is a win.
#
# Steps, in order:
#   1. python syntax
#   2. tracked .cl/.h match the generator (--check-tracked)
#   3. the torch gate on smoke/edges/chain/batch/all (a mismatch fails the gate)
#   4. the repo build
#   5. whole-model parity (a real nn.Module vs the generated kernels)
#   6. random-shape fuzz (ML_FUZZ_COUNT shapes per kind, default 3), then a
#      batched fuzz pass (batch sizes 1..4)
# Speed verdicts from step 3 are printed and ignored.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
cd "$ROOT"

step() { printf '\n[ml-verify] %s\n' "$*"; }
die() { printf '[ml-verify] FAIL: %s\n' "$*" >&2; exit 1; }

step "python syntax"
python3 -m py_compile machineLearning/generateKernel.py machineLearning/torchToJson.py \
  machineLearning/bench/reference.py machineLearning/bench/fuzz.py \
  machineLearning/bench/modelParity.py llmOpt/ml_bench.py

step "tracked generator output"
python3 llmOpt/ml_bench.py --check-tracked \
  || die "machineLearning/ccnKernel2d.cl + kernelGen.h are stale - refresh with --refresh-tracked"

for suite in smoke edges chain batch all; do
  step "suite $suite (correctness)"
  out=$(python3 llmOpt/ml_bench.py --suite "$suite" --json) \
    || { printf '%s\n' "$out"; die "suite $suite did not run"; }
  printf '%s\n' "$out" | python3 -c '
import json, sys
doc = json.loads(sys.stdin.read())
failed = [row for row in doc["rows"] if not row["ok"]]
worst = max((row["maxAbs"] for row in doc["rows"]), default=0.0)
print("  verdict: %s (%d configs, %d passed the torch gate, worst |diff| %.3e)"
      % (doc["verdict"], len(doc["rows"]), len(doc["rows"]) - len(failed), worst))
for row in failed:
    print("  FAILED %s maxAbs %.3e firstBad %d %s"
          % (row["id"], row["maxAbs"], row["firstBad"], row["error"]))
if doc["verdict"] == "no_baseline":
    print("  note: no pinned baseline on this device - speed is not compared "
          "(capture on a clean tree after committing)")
sys.exit(1 if failed else 0)
' || die "suite $suite failed the torch gate"
done

step "repo build"
make -j"$(nproc)" >/dev/null || die "make"

step "whole-model parity"
for model in demo srtail attn; do
  python3 machineLearning/bench/modelParity.py --model "$model" \
    || die "model parity failed for $model"
done

step "random shapes"
python3 machineLearning/bench/fuzz.py --count "${ML_FUZZ_COUNT:-3}" \
  || die "fuzz found a mismatching shape (the replay command is above)"

step "random shapes (batched)"
python3 machineLearning/bench/fuzz.py --count 2 --seed 777 --batch-max 4 \
  || die "batch fuzz found a mismatching shape (the replay command is above)"

printf '\n[ml-verify] OK - kernels correct on the suites, all three models and the fuzz pass\n'
