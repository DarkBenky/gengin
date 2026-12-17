#!/usr/bin/env python3
"""Random-shape correctness fuzz for the generated kernels.

    fuzz.py [--kinds conv,pool,...] [--count 4] [--seed 12345] [--keep]

Each kind gets `count` seeded random shapes (odd sizes, degenerate sizes, channel
counts that are not multiples of four, ...), the batch is written as an ml_bench
spec file and run through the torch gate.  A failure prints the seed and the
config id, which is enough to replay the exact shape:

    python3 llmOpt/ml_bench.py --spec build/mlbench/fuzz_<seed>.json

This is the net the fixed suites cannot provide: a kernel body can be correct on
every pinned shape and still break on a width, a channel count or a pool size the
suites happen to miss.
"""
import argparse
import json
import os
import random
import subprocess
import sys

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BENCH_DIR)
LLMOPT_DIR = os.path.join(os.path.dirname(ROOT), "llmOpt")
ML_BENCH = os.path.join(LLMOPT_DIR, "ml_bench.py")
sys.path.insert(0, LLMOPT_DIR)
import ml_bench  # noqa: E402  (config_id + ACTIVATIONS stay in one place)

ACTIVATIONS = ("relu", "none", "sigmoid", "tanh", "silu", "gelu")


def shapeFor(kind, rng):
    """One random (params, activation) pair for `kind`."""
    act = rng.choice(ACTIVATIONS)
    if kind == "conv":
        k = rng.choice((1, 3, 5, 7))
        return {"width": rng.randint(1, 37), "height": rng.randint(1, 37),
                "channels": rng.randint(1, 12), "filterSize": k,
                "filters": rng.randint(1, 10)}, act
    if kind in ("pool", "avgpool"):
        # width and height must divide by the window; 1 and the size itself are
        # both genuine edge cases.
        w = rng.randint(1, 40)
        h = rng.randint(1, 40)
        p = rng.choice([d for d in (1, 2, 3, 4, 5) if d <= min(w, h)])
        return {"width": w - w % p, "height": h - h % p,
                "channels": rng.randint(1, 12), "poolSize": p}, act
    if kind == "globalavg":
        return {"width": rng.randint(1, 40), "height": rng.randint(1, 40),
                "channels": rng.randint(1, 12)}, act
    if kind == "attention":
        # rows=1 has a single score so softmax is exactly 1, dim=1 makes the
        # scale 1; both are the shapes the reduction is most likely to break on.
        return {"rows": rng.randint(1, 24), "dim": rng.randint(1, 40),
                "causal": rng.randint(0, 1)}, act
    if kind == "dense":
        return {"inputFloats": rng.randint(1, 2000),
                "outputFloats": rng.randint(1, 400)}, act
    if kind == "denseRows":
        return {"rows": rng.randint(1, 16), "inputFloats": rng.randint(1, 400),
                "outputFloats": rng.randint(1, 200)}, act
    if kind == "softmax":
        return {"count": rng.randint(1, 4000)}, act
    if kind == "softmaxRows":
        return {"rows": rng.randint(1, 8), "count": rng.randint(1, 1500)}, act
    if kind in ("layernorm", "affine"):
        return {"rows": rng.randint(1, 8), "dim": rng.randint(1, 1500)}, act
    if kind == "embedding":
        return {"vocab": rng.randint(1, 500), "dim": rng.randint(1, 64),
                "count": rng.randint(1, 64)}, act
    if kind == "shuffle":
        return {"width": rng.randint(1, 20), "height": rng.randint(1, 20),
                "channels": rng.randint(1, 8), "upscale": rng.randint(1, 4)}, act
    if kind == "bilinear":
        return {"width": rng.randint(1, 40), "height": rng.randint(1, 40),
                "channels": rng.randint(1, 8), "upscale": rng.randint(1, 4)}, act
    raise ValueError("no shape sampler for kind %r" % kind)


def specFor(kind, params, act, seed, index):
    spec = {"kind": kind, "params": params, "activation": ml_bench.ACTIVATIONS[act],
            "accumulate": 0, "seed": seed + index, "absTol": 1e-4, "relTol": 1e-3}
    # A chain of 2+ convs accumulates fp32 sum-order noise; one layer does not.
    if kind in ("conv", "dense", "layernorm", "affine") and ml_bench.ACTIVATIONS[act]:
        spec["absTol"] = 1e-4
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kinds", default=",".join(sorted(KINDS)))
    parser.add_argument("--count", type=int, default=4, help="random shapes per kind")
    parser.add_argument("--batch-max", type=int, default=1,
                        help="spread batches 1..N over the random shapes (default 1 = none)")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--keep", action="store_true", help="leave the spec file behind")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    specs = []
    for kind in [k.strip() for k in args.kinds.split(",") if k.strip()]:
        if kind not in KINDS:
            raise SystemExit("unknown kind %r (have %s)" % (kind, ", ".join(sorted(KINDS))))
        for index in range(args.count):
            params, act = shapeFor(kind, rng)
            if args.batch_max > 1:
                params = dict(params, batch=rng.randint(1, args.batch_max))
            specs.append(specFor(kind, params, act, args.seed, len(specs)))

    ids = []
    for spec in specs:
        cid = ml_bench.config_id(spec)
        if cid in ids:
            raise SystemExit("duplicate id %r from the sampler - widen the ranges" % cid)
        ids.append(cid)

    outDir = os.path.join(ROOT, "..", "build", "mlbench")
    outDir = os.path.normpath(outDir)
    os.makedirs(outDir, exist_ok=True)
    specPath = os.path.join(outDir, "fuzz_%d.json" % args.seed)
    with open(specPath, "w") as fh:
        json.dump({"configs": specs}, fh, indent=1)

    proc = subprocess.run([sys.executable, ML_BENCH, "--spec", specPath,
                           "--reps", str(args.reps), "--json"],
                          capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0 and "{" not in proc.stdout:
        print((proc.stderr or proc.stdout)[-2000:], file=sys.stderr)
        return 2
    doc = json.loads(proc.stdout[proc.stdout.index("{"):])
    failed = [row for row in doc["rows"] if not row["ok"]]

    report = {"seed": args.seed, "spec": specPath, "configs": len(doc["rows"]),
              "failed": [{"id": row["id"], "maxAbs": row["maxAbs"],
                          "firstBad": row["firstBad"], "error": row["error"]}
                         for row in failed],
              "worstMaxAbs": max((row["maxAbs"] for row in doc["rows"]), default=0.0),
              "device": doc["settings"]["device"]}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for row in failed:
            print("FAIL %-42s maxAbs %.3e firstBad %d %s"
                  % (row["id"], row["maxAbs"], row["firstBad"], row["error"]))
        print("%d random configs, %d failed, worst |diff| %.3e (%s)"
              % (report["configs"], len(failed), report["worstMaxAbs"], report["device"]))
        if failed:
            print("replay: python3 llmOpt/ml_bench.py --spec %s" % specPath)
    if not args.keep and not failed:
        os.unlink(specPath)
    return 0 if not failed else 1


KINDS = ("conv", "pool", "avgpool", "globalavg", "dense", "denseRows", "softmax",
         "softmaxRows", "layernorm", "affine", "embedding", "shuffle", "bilinear",
         "attention")

if __name__ == "__main__":
    sys.exit(main())
