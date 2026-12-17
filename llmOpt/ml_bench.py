#!/usr/bin/env python3
"""Benchmark harness for the generated CNN layer kernels (machineLearning).

    python3 llmOpt/ml_bench.py --suite core [--generator PATH] [--capture]
    python3 llmOpt/ml_bench.py --suite smoke --kind conv --reps 5
    python3 llmOpt/ml_bench.py --list

The generator under test (default `machineLearning/generateKernel.py`) is run once per
config into scratch files under `machineLearning/` (dot-prefixed, gitignored), a PyTorch
reference is written for the same seeds, a small shim is generated that binds each
config to the generated helpers, and `machineLearning/bench/kernelBench.c` is compiled
against it.  The result is per-config timing plus a correctness gate against PyTorch.

Everything the model cannot be trusted to keep honest - the config list, the seeds, the
tolerances, the reference, the bench source - is hashed into the suite key, so editing
the test invalidates the baseline instead of moving the numbers.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

LLMOPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT_DIR = os.path.dirname(LLMOPT_DIR)
PROJECT_DIR = DEFAULT_PROJECT_DIR

GENERATOR_DEFAULT = "machineLearning/generateKernel.py"
BENCH_DIR = "machineLearning/bench"
WORK_DIR = os.path.join(PROJECT_DIR, "build", "mlbench")
GEN_H = "machineLearning/.benchGen.h"
GEN_CL = "machineLearning/.benchGen.cl"
GEN_SHIM = "machineLearning/.benchShim.c"
BASELINE_FILE = os.path.join(LLMOPT_DIR, "ml_baseline.json")

REPS_DEFAULT = 20
WARMUP_DEFAULT = 2
ABS_TOL_DEFAULT = 1e-4
REL_TOL_DEFAULT = 1e-3
SUITE_VERSION = "mlbench-v1"
BENCH_MAX_CONFIGS = 256  # mirrors ML_MAX_CONFIGS in bench/kernelBench.c

# The bench and the oracle are fixed inputs: changing either invalidates a baseline.
SUITE_INPUTS = (BENCH_DIR + "/kernelBench.c", BENCH_DIR + "/kernelBench.h",
                BENCH_DIR + "/reference.py")


def rel(path):
    return os.path.join(PROJECT_DIR, path)


def setProjectDir(path):
    """Point the harness at a checkout: the supervised sandbox or the repo root.

    Relative paths resolve against llmOpt/ (the convention used by mcp_server:
    PROJECT_DIR="gengin" means llmOpt/gengin).  A checkout that predates the
    layer bench is an error, not a silent fallback to another tree."""
    global PROJECT_DIR, WORK_DIR
    resolved = (os.path.join(LLMOPT_DIR, path) if path and not os.path.isabs(path)
                else os.path.abspath(path) if path else DEFAULT_PROJECT_DIR)
    if not os.path.exists(os.path.join(resolved, BENCH_DIR, "kernelBench.c")):
        if os.path.isdir(resolved) and os.path.isdir(os.path.join(resolved, "machineLearning")):
            raise RuntimeError("%s has no %s - it predates the layer bench"
                               % (resolved, BENCH_DIR))
        resolved = DEFAULT_PROJECT_DIR
    PROJECT_DIR = resolved
    WORK_DIR = os.path.join(PROJECT_DIR, "build", "mlbench")


def run(cmd, cwd=None, timeout=600, check=True):
    result = subprocess.run(cmd, cwd=cwd or PROJECT_DIR, capture_output=True, text=True,
                            timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError("%s failed (%s):\n%s" % (" ".join(cmd), result.returncode,
                                                   (result.stderr or result.stdout)[-1500:]))
    return result


# ---------------------------------------------------------------------------
# config model
# ---------------------------------------------------------------------------

ACTIVATIONS = {"relu": 0, "sigmoid": 1, "tanh": 2, "none": 3, "silu": 4, "gelu": 5}
ACTIVATION_NAMES = ("relu", "sigmoid", "tanh", "none", "silu", "gelu")

# Init() arity per kind: 2 = weights + bias, 1 = weights only, 0 = weightless.
WEIGHT_ARITY = {"conv": 2, "dense": 2, "denseRows": 2, "embedding": 1, "layernorm": 2,
                "affine": 2, "attention": 2}
# Kinds whose Forward takes the manifest scalar as its last argument.
SCALAR_ARG = {"layernorm"}


def _withBatch(params, batch):
    """Record the compile-time batch only when it is not the default 1."""
    if batch != 1:
        params["batch"] = batch
    return params


def conv(width, height, channels, filterSize, filters=1, act="relu", acc=0, seed=None,
         absTol=None, relTol=None, inputScale=None, batch=1):
    params = _withBatch({"width": width, "height": height, "channels": channels,
                         "filterSize": filterSize, "filters": filters}, batch)
    if inputScale is not None:
        params["inputScale"] = inputScale
    return {"kind": "conv", "params": params, "activation": ACTIVATIONS[act],
            "accumulate": acc, "seed": seed, "absTol": absTol, "relTol": relTol}


def pool(width, height, channels, poolSize, seed=None, batch=1):
    return {"kind": "pool", "params": _withBatch({"width": width, "height": height,
                                                  "channels": channels, "poolSize": poolSize}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed}


def avgpool(width, height, channels, poolSize, seed=None, absTol=None, relTol=None,
            batch=1):
    """Mean over non-overlapping poolSize windows, channels-last."""
    return {"kind": "avgpool", "params": _withBatch({"width": width, "height": height,
                                                     "channels": channels,
                                                     "poolSize": poolSize}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def dense(inputFloats, outputFloats, act="relu", acc=0, seed=None, absTol=None,
          relTol=None, inputScale=None, batch=1):
    params = _withBatch({"inputFloats": inputFloats, "outputFloats": outputFloats}, batch)
    if inputScale is not None:
        params["inputScale"] = inputScale
    return {"kind": "dense", "params": params, "activation": ACTIVATIONS[act],
            "accumulate": acc, "seed": seed, "absTol": absTol, "relTol": relTol}


def denseRows(rows, inputFloats, outputFloats, act="relu", acc=0, seed=None, absTol=None,
              relTol=None, inputScale=None, batch=1):
    """One weight matrix applied to `rows` independent vectors: [rows,in] -> [rows,out]."""
    params = _withBatch({"rows": rows, "inputFloats": inputFloats,
                         "outputFloats": outputFloats}, batch)
    if inputScale is not None:
        params["inputScale"] = inputScale
    return {"kind": "denseRows", "params": params, "activation": ACTIVATIONS[act],
            "accumulate": acc, "seed": seed, "absTol": absTol, "relTol": relTol}


def softmax(count, seed=None, absTol=None, relTol=None, inputScale=None, batch=1):
    params = _withBatch({"count": count}, batch)
    if inputScale is not None:
        params["inputScale"] = inputScale
    return {"kind": "softmax", "params": params, "activation": ACTIVATIONS["none"],
            "accumulate": 0, "seed": seed, "absTol": absTol, "relTol": relTol}


def softmaxRows(rows, count, seed=None, absTol=None, relTol=None, inputScale=None,
                batch=1):
    """torch.softmax(x, dim=1) on a [rows, count] tensor."""
    params = _withBatch({"rows": rows, "count": count}, batch)
    if inputScale is not None:
        params["inputScale"] = inputScale
    return {"kind": "softmaxRows", "params": params, "activation": ACTIVATIONS["none"],
            "accumulate": 0, "seed": seed, "absTol": absTol, "relTol": relTol}


def embedding(vocab, dim, count, seed=None, absTol=None, relTol=None, batch=1):
    """F.embedding: count int32 indices -> [count, dim] rows of a [vocab, dim] table."""
    return {"kind": "embedding", "params": _withBatch({"vocab": vocab, "dim": dim,
                                                       "count": count}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def layernorm(rows, dim, eps=1e-5, seed=None, absTol=None, relTol=None, batch=1):
    """F.layer_norm over the last axis: [rows, dim], gamma/beta per dimension.

    `eps` is a runtime scalar (the C bench passes it as the kernel's float arg),
    so it travels in the manifest rather than in the generated source.
    """
    return {"kind": "layernorm",
            "params": _withBatch({"rows": rows, "dim": dim, "eps": eps}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def affine(rows, dim, seed=None, absTol=None, relTol=None, batch=1):
    """x * scale + shift per dimension: a BatchNorm folded for inference."""
    return {"kind": "affine", "params": _withBatch({"rows": rows, "dim": dim}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def globalavg(width, height, channels, seed=None, absTol=None, relTol=None, batch=1):
    """Mean over the whole map per channel: [H, W, C] -> [C]."""
    return {"kind": "globalavg",
            "params": _withBatch({"width": width, "height": height,
                                  "channels": channels}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def attention(rows, dim, causal=0, seed=None, absTol=None, relTol=None, batch=1):
    """Scaled dot-product attention over one sequence of `rows` tokens.

    The shim carries one data input and one weight/bias pair, so the queries are
    the layer input, the keys are its weights and the values are its bias.
    """
    return {"kind": "attention",
            "params": _withBatch({"rows": rows, "dim": dim, "causal": int(bool(causal))},
                                 batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def shuffle(width, height, channels, upscale=2, seed=None, absTol=None, relTol=None,
            batch=1):
    """torch.nn.PixelShuffle(upscale): (H,W,C*r^2) -> (H*r,W*r,C), channels-last."""
    return {"kind": "shuffle",
            "params": _withBatch({"width": width, "height": height, "channels": channels,
                                  "upscale": upscale}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": 0, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def bilinear(width, height, channels, upscale=2, acc=0, seed=None, absTol=None,
             relTol=None, batch=1):
    """Bilinear upscale, align_corners=false: (H,W,C) -> (H*r,W*r,C), channels-last."""
    return {"kind": "bilinear",
            "params": _withBatch({"width": width, "height": height, "channels": channels,
                                  "upscale": upscale}, batch),
            "activation": ACTIVATIONS["none"], "accumulate": acc, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def chain(*layers, seed=None, acc=0, absTol=None, relTol=None):
    return {"kind": "chain", "layers": list(layers), "accumulate": acc, "seed": seed,
            "absTol": absTol, "relTol": relTol}


def config_id(spec):
    kind = spec["kind"]
    params = spec.get("params") or {}
    if kind == "conv":
        parts = ["w%d" % params["width"], "h%d" % params["height"], "c%d" % params["channels"],
                 "k%d" % params["filterSize"], "n%d" % params["filters"]]
    elif kind == "pool":
        parts = ["w%d" % params["width"], "h%d" % params["height"],
                 "c%d" % params["channels"], "p%d" % params["poolSize"]]
    elif kind == "avgpool":
        parts = ["w%d" % params["width"], "h%d" % params["height"],
                 "c%d" % params["channels"], "p%d" % params["poolSize"]]
    elif kind == "dense":
        parts = ["i%d" % params["inputFloats"], "o%d" % params["outputFloats"]]
    elif kind == "denseRows":
        parts = ["m%d" % params["rows"], "i%d" % params["inputFloats"],
                 "o%d" % params["outputFloats"]]
    elif kind == "softmax":
        parts = ["n%d" % params["count"]]
    elif kind == "softmaxRows":
        parts = ["m%d" % params["rows"], "n%d" % params["count"]]
    elif kind == "embedding":
        parts = ["v%d" % params["vocab"], "d%d" % params["dim"],
                 "n%d" % params["count"]]
    elif kind == "layernorm":
        parts = ["m%d" % params["rows"], "d%d" % params["dim"]]
    elif kind == "affine":
        parts = ["m%d" % params["rows"], "d%d" % params["dim"]]
    elif kind == "globalavg":
        parts = ["w%d" % params["width"], "h%d" % params["height"],
                 "c%d" % params["channels"]]
    elif kind == "attention":
        parts = ["m%d" % params["rows"], "d%d" % params["dim"]]
        if params.get("causal"):
            parts.append("causal")
    elif kind in ("shuffle", "bilinear"):
        parts = ["w%d" % params["width"], "h%d" % params["height"],
                 "c%d" % params["channels"], "r%d" % params["upscale"]]
    else:
        parts = ["-".join(_layer_tag(layer) for layer in spec.get("layers") or [])]
    act = spec.get("activation", 0)
    if act and kind in ("conv", "dense", "denseRows"):
        parts.append(ACTIVATION_NAMES[act])
    if spec.get("accumulate"):
        parts.append("acc")
    if (spec.get("params") or {}).get("inputScale"):
        parts.append("s%g" % spec["params"]["inputScale"])
    batch = (spec.get("params") or {}).get("batch", 1)
    if batch != 1:
        parts.append("b%d" % batch)
    return "%s:%s" % (kind, "_".join(parts))


def _layer_tag(layer):
    """Compact per-layer tag, so chain ids stay unique and readable."""
    tag = _layer_tag_shape(layer)
    batch = layer["params"].get("batch", 1)
    return tag if batch == 1 else "%sb%d" % (tag, batch)


def _layer_tag_shape(layer):
    kind = layer["kind"]
    params = layer["params"]
    if kind == "conv":
        return "c%dx%dx%dk%dn%d" % (params["width"], params["height"], params["channels"],
                                    params["filterSize"], params["filters"])
    if kind == "pool":
        return "p%dx%dx%dq%d" % (params["width"], params["height"], params["channels"],
                                 params["poolSize"])
    if kind == "avgpool":
        return "ap%dx%dx%dq%d" % (params["width"], params["height"], params["channels"],
                                  params["poolSize"])
    if kind == "dense":
        return "d%d>%d" % (params["inputFloats"], params["outputFloats"])
    if kind == "denseRows":
        return "dr%dx%d>%d" % (params["rows"], params["inputFloats"], params["outputFloats"])
    if kind == "shuffle":
        return "ps%dx%dx%dr%d" % (params["width"], params["height"],
                                  params["channels"], params["upscale"])
    if kind == "bilinear":
        return "bl%dx%dx%dr%d" % (params["width"], params["height"],
                                  params["channels"], params["upscale"])
    if kind == "softmaxRows":
        return "sr%dx%d" % (params["rows"], params["count"])
    if kind == "embedding":
        return "e%dx%dx%d" % (params["vocab"], params["dim"], params["count"])
    if kind == "layernorm":
        return "ln%dx%d" % (params["rows"], params["dim"])
    if kind == "affine":
        return "af%dx%d" % (params["rows"], params["dim"])
    if kind == "globalavg":
        return "ga%dx%dx%d" % (params["width"], params["height"], params["channels"])
    if kind == "attention":
        return "at%dx%d%s" % (params["rows"], params["dim"],
                               "c" if params.get("causal") else "")
    return "s%d" % params["count"]


def _batch_of(params):
    return int(params.get("batch", 1))


def layer_output_floats(spec):
    """Output element count for one layer (used for chain validation)."""
    kind = spec["kind"]
    params = spec["params"]
    n = _batch_of(params)
    if kind == "conv":
        return params["width"] * params["height"] * params["filters"] * n
    if kind == "pool":
        return ((params["width"] // params["poolSize"]) *
                (params["height"] // params["poolSize"]) * params["channels"] * n)
    if kind == "avgpool":
        return ((params["width"] // params["poolSize"]) *
                (params["height"] // params["poolSize"]) * params["channels"] * n)
    if kind == "dense":
        return params["outputFloats"] * n
    if kind == "denseRows":
        return params["rows"] * params["outputFloats"] * n
    if kind == "softmax":
        return params["count"] * n
    if kind == "softmaxRows":
        return params["rows"] * params["count"] * n
    if kind == "embedding":
        return params["count"] * params["dim"] * n
    if kind == "layernorm":
        return params["rows"] * params["dim"] * n
    if kind == "affine":
        return params["rows"] * params["dim"] * n
    if kind == "globalavg":
        return params["channels"] * n
    if kind == "attention":
        return params["rows"] * params["dim"] * n
    if kind in ("shuffle", "bilinear"):
        return ((params["width"] * params["upscale"]) * (params["height"] * params["upscale"]) *
                params["channels"] * n)
    raise ValueError("no output size for kind %r" % kind)


def layer_input_floats(spec):
    kind = spec["kind"]
    params = spec["params"]
    n = _batch_of(params)
    if kind == "dense":
        return params["inputFloats"] * n
    if kind == "denseRows":
        return params["rows"] * params["inputFloats"] * n
    if kind == "softmax":
        return params["count"] * n
    if kind == "softmaxRows":
        return params["rows"] * params["count"] * n
    if kind == "embedding":
        return params["count"] * n
    if kind == "layernorm":
        return params["rows"] * params["dim"] * n
    if kind == "affine":
        return params["rows"] * params["dim"] * n
    if kind == "attention":
        return params["rows"] * params["dim"] * n
    if kind == "shuffle":
        r = params["upscale"]
        return params["width"] * params["height"] * params["channels"] * r * r * n
    return params["width"] * params["height"] * params["channels"] * n


def config_floats(spec):
    """(inFloats, outFloats) of the whole config, validating chain wiring."""
    if spec["kind"] != "chain":
        return layer_input_floats(spec), layer_output_floats(spec)
    layers = spec["layers"]
    produced = layer_input_floats(layers[0])
    for index, layer in enumerate(layers):
        want = layer_input_floats(layer)
        if want != produced:
            raise ValueError("chain layer %d wants %d inputs but the previous layer "
                             "produces %d" % (index, want, produced))
        produced = layer_output_floats(layer)
    return layer_input_floats(layers[0]), produced


def config_work(spec):
    """(flops, bytes) per call, for GFLOP/s and GB/s."""
    if spec["kind"] == "chain":
        total = 0.0
        for layer in spec["layers"]:
            total += config_work(layer)[0]
        head = layer_input_floats(spec["layers"][0])
        tail = layer_output_floats(spec["layers"][-1])
        weights = 0
        for layer in spec["layers"]:
            if layer["kind"] == "conv":
                p = layer["params"]
                weights += p["filters"] * p["filterSize"] * p["filterSize"] * p["channels"] + p["filters"]
            elif layer["kind"] in ("dense", "denseRows"):
                p = layer["params"]
                weights += p["outputFloats"] * p["inputFloats"] + p["outputFloats"]
        return total, 4.0 * (head + tail + weights)

    kind = spec["kind"]
    params = spec["params"]
    b = _batch_of(params)  # weights stay shared, inputs/outputs multiply by batch
    if kind == "conv":
        w, h, c = params["width"], params["height"], params["channels"]
        k, n = params["filterSize"], params["filters"]
        flops = 2.0 * k * k * c * w * h * n
        bytes_ = 4.0 * (b * (w * h * c + w * h * n) + n * k * k * c + n)
    elif kind == "pool":
        w, h, c, p = (params["width"], params["height"], params["channels"],
                      params["poolSize"])
        out = (w // p) * (h // p) * c
        flops = float((p * p - 1) * out)
        bytes_ = 4.0 * b * (w * h * c + out)
    elif kind == "avgpool":
        w, h, c, p = (params["width"], params["height"], params["channels"],
                      params["poolSize"])
        out = (w // p) * (h // p) * c
        flops = float((p * p - 1) * out)
        bytes_ = 4.0 * b * (w * h * c + out)
    elif kind == "dense":
        i, o = params["inputFloats"], params["outputFloats"]
        flops = 2.0 * i * o
        bytes_ = 4.0 * (b * (i + o) + o * i + o)
    elif kind == "denseRows":
        rows, i, o = params["rows"], params["inputFloats"], params["outputFloats"]
        flops = 2.0 * rows * i * o
        bytes_ = 4.0 * (b * rows * (i + o) + o * i + o)
    elif kind == "softmaxRows":
        n = params["rows"] * params["count"]
        flops = 4.0 * n
        bytes_ = 4.0 * b * (2 * n)
    elif kind == "embedding":
        v, d, n = params["vocab"], params["dim"], params["count"]
        flops = float(0)  # pure gather: one load and one store per output float
        bytes_ = 4.0 * (b * n * (1 + d) + v * d)
    elif kind == "layernorm":
        rows, d = params["rows"], params["dim"]
        flops = 6.0 * rows * d  # sum, squared deviation, normalize+affine
        bytes_ = 4.0 * (b * rows * 2 * d + 2 * d)
    elif kind == "affine":
        rows, d = params["rows"], params["dim"]
        flops = 2.0 * rows * d  # one multiply-add per element
        bytes_ = 4.0 * (b * rows * 2 * d + 2 * d)
    elif kind == "globalavg":
        w, h, c = params["width"], params["height"], params["channels"]
        out = c
        flops = float(w * h * c)
        bytes_ = 4.0 * b * (w * h * c + out)
    elif kind == "attention":
        rows, d = params["rows"], params["dim"]
        # q.k^T is rows*rows*d MACs, the weighted sum is rows*rows*d more
        flops = 4.0 * rows * rows * d + 3.0 * rows * rows
        bytes_ = 4.0 * b * (4 * rows * d + rows * rows)
    elif kind == "shuffle":
        w, h, c, r = (params["width"], params["height"], params["channels"],
                      params["upscale"])
        out = (w * r) * (h * r) * c
        flops = float(out)  # one store per output element: pure data movement
        bytes_ = 4.0 * b * (w * h * c * r * r + out)
    elif kind == "bilinear":
        w, h, c, r = (params["width"], params["height"], params["channels"],
                      params["upscale"])
        out = (w * r) * (h * r) * c
        flops = 7.0 * out  # 4 taps read, 3 lerps produced per output element
        bytes_ = 4.0 * b * (w * h * c + out)
    else:
        n = params["count"]
        flops = 4.0 * n
        bytes_ = 4.0 * b * (2 * n)
    return flops * b, bytes_


# ---------------------------------------------------------------------------
# suites
# ---------------------------------------------------------------------------

SUITES = {
    "smoke": [
        conv(28, 28, 1, 3, 16, act="relu"),
        pool(28, 28, 16, 2),
        dense(1568, 128, act="relu"),
        softmax(10),
    ],
    "core": [
        conv(28, 28, 1, 3, 16, act="relu"),
        conv(28, 28, 1, 3, 16, act="none"),
        conv(28, 28, 1, 3, 16, act="sigmoid"),
        conv(28, 28, 1, 3, 16, act="tanh"),
        conv(28, 28, 1, 3, 16, act="silu"),
        conv(28, 28, 1, 3, 16, act="gelu"),
        conv(28, 28, 4, 3, 8, act="relu"),
        conv(28, 28, 8, 3, 16, act="relu"),
        conv(28, 28, 3, 5, 4, act="relu"),
        conv(64, 64, 8, 3, 16, act="relu"),
        conv(32, 64, 16, 3, 32, act="relu"),
        conv(28, 28, 1, 3, 4, act="relu"),
        conv(28, 28, 1, 3, 16, act="relu", acc=1),
        conv(14, 14, 16, 3, 32, act="relu"),
        conv(16, 16, 6, 7, 4, act="relu"),
        conv(8, 8, 32, 1, 8, act="relu"),
        pool(28, 28, 16, 2),
        pool(28, 28, 8, 4),
        pool(54, 54, 3, 3),
        pool(14, 14, 32, 2),
        avgpool(28, 28, 16, 2),
        avgpool(28, 28, 1, 2),
        avgpool(54, 54, 3, 3),
        dense(1568, 128, act="relu"),
        dense(128, 10, act="none"),
        dense(4096, 512, act="relu"),
        dense(64, 4096, act="relu"),
        dense(1568, 128, act="gelu"),
        denseRows(8, 1568, 128, act="relu"),
        denseRows(32, 128, 10, act="none"),
        denseRows(1, 157, 13, act="sigmoid"),
        embedding(1000, 64, 32),
        embedding(50, 7, 9),
        embedding(3, 4, 1),
        layernorm(8, 768),
        layernorm(32, 128),
        layernorm(4, 7),
        layernorm(1, 4096),
        affine(32, 128),
        affine(8, 7),
        affine(1, 4096),
        globalavg(7, 7, 256),
        globalavg(28, 28, 16),
        globalavg(4, 4, 6),
        attention(8, 16),
        attention(32, 64),
        attention(16, 7),
        attention(24, 32, causal=1),
        softmax(10),
        softmax(100),
        softmaxRows(8, 10),
        softmaxRows(32, 1000, inputScale=100.0, absTol=1e-3, relTol=1e-3),
        softmaxRows(1, 4096),
    ],
    "stress": [
        conv(512, 512, 8, 9, 1, act="none"),
        conv(256, 256, 32, 5, 16, act="relu"),
        conv(64, 64, 64, 3, 64, act="relu"),
        conv(128, 128, 16, 3, 32, act="relu"),
        conv(512, 512, 16, 3, 8, act="relu"),
        conv(128, 32, 64, 3, 16, act="relu"),
        pool(512, 512, 64, 4),
        dense(4096, 4096, act="relu"),
        softmax(10000, absTol=1e-3, relTol=1e-3),
    ],
    "edges": [
        conv(5, 5, 1, 9, 1, act="none"),
        conv(27, 29, 3, 3, 4, act="relu"),
        conv(33, 65, 6, 5, 2, act="relu"),
        conv(1, 1, 1, 1, 1, act="none"),
        conv(28, 28, 1, 3, 16, act="relu", acc=1),
        conv(28, 28, 1, 1, 1, act="none"),
        pool(4, 4, 1, 4),
        pool(30, 30, 2, 3),
        dense(1, 8, act="none"),
        softmax(1000, inputScale=100.0, absTol=1e-3, relTol=1e-3),
    ],
    "chain": [
        chain(conv(28, 28, 1, 3, 16, act="relu"),
              pool(28, 28, 16, 2),
              conv(14, 14, 16, 3, 32, act="relu"),
              pool(14, 14, 32, 2),
              dense(1568, 128, act="relu"),
              dense(128, 10, act="none"),
              softmax(10)),
        chain(conv(32, 32, 3, 3, 16, act="relu"),
              pool(32, 32, 16, 2),
              conv(16, 16, 16, 5, 8, act="relu"),
              dense(2048, 10, act="none"),
              softmax(10)),
        chain(conv(64, 64, 8, 3, 32, act="relu"),
              pool(64, 64, 32, 2),
              dense(32768, 128, act="relu"),
              dense(128, 10, act="none"),
              softmax(10)),
        # The newer kinds only ever run alone above; these graphs feed each one
        # the previous layer's buffer, which is where an off-by-one in an element
        # count shows up.  Floats line up as: rows*dim for the row-wise kinds.
        chain(embedding(1000, 64, 32),
              layernorm(32, 64),
              denseRows(32, 64, 10, act="none"),
              softmaxRows(32, 10)),
        chain(conv(28, 28, 1, 3, 16, act="relu"),
              avgpool(28, 28, 16, 2),
              globalavg(14, 14, 16),
              dense(16, 10, act="none")),
        chain(conv(14, 14, 3, 3, 8, act="relu"),
              affine(49, 32),
              globalavg(7, 7, 32),
              dense(32, 10, act="none"),
              softmax(10)),
    ],
    "upscale": [
        # torch.nn.PixelShuffle: (H,W,C*r^2) -> (H*r,W*r,C), channels-last
        shuffle(14, 14, 4, 2),
        shuffle(28, 28, 1, 2),
        shuffle(32, 32, 16, 2),
        shuffle(10, 10, 3, 3),
        shuffle(7, 7, 1, 4),
        shuffle(16, 16, 8, 1),
        shuffle(1, 1, 1, 3),
        shuffle(1, 1, 2, 2),
        shuffle(3, 2, 5, 2),
        shuffle(14, 14, 1, 2),  # same block the tracked ccnKernel2d.cl carries
        # the real upscaling block: conv to C*r^2 channels, then shuffle
        chain(conv(14, 14, 4, 3, 16, act="relu"),
              shuffle(14, 14, 4, 2)),
        chain(conv(14, 14, 8, 3, 8, act="relu"),
              shuffle(14, 14, 2, 2),
              conv(28, 28, 2, 3, 1, act="none")),
        chain(conv(28, 28, 1, 3, 9, act="relu"),
              shuffle(28, 28, 1, 3),
              conv(84, 84, 1, 5, 4, act="relu")),
        # bilinear upscale, align_corners=false; acc=1 is the SR net's global skip
        # (out += bilinear(lr), out seeded from prev.bin)
        bilinear(14, 14, 3, 2),
        bilinear(64, 64, 3, 2),
        bilinear(128, 128, 3, 2),  # the kernel srnet.h uses
        bilinear(32, 32, 8, 3),
        bilinear(7, 7, 1, 4),
        bilinear(1, 1, 3, 2),
        bilinear(128, 128, 3, 2, acc=1),
        shuffle(128, 128, 3, 2),  # the kernel srnet.h uses
        # the SR net's conv variants (128x128, C=256): head, residual conv1,
        # accumulate conv2 (x + conv2(relu(conv1(x)))), tail to 3*r^2
        conv(128, 128, 3, 3, 256, act="relu"),
        conv(128, 128, 256, 3, 256, act="relu"),
        conv(128, 128, 256, 3, 256, act="none", acc=1),
        conv(128, 128, 256, 3, 12, act="none"),
        # the SR upscale tail: tail conv -> pixel shuffle
        chain(conv(128, 128, 256, 3, 12, act="none"),
              shuffle(128, 128, 3, 2)),
    ],
    # the SR upscaler training shapes (machineLearning/upscale/main.py): the
    # 64->256 scale-4 and 128->256 scale-2 nets at C=256, plus smaller-HR and
    # narrower variants; re-derive the rows and re-capture if that script changes.
    "srnet": [
        conv(64, 64, 3, 3, 256, act="relu"),           # head
        conv(64, 64, 256, 3, 256, act="relu"),         # residual conv1
        conv(64, 64, 256, 3, 256, act="none", acc=1),  # residual conv2 + add
        conv(64, 64, 256, 3, 48, act="none"),          # tail: 3 * scale^2
        chain(conv(64, 64, 256, 3, 48, act="none"),
              shuffle(64, 64, 3, 4)),
        shuffle(64, 64, 3, 4),
        bilinear(64, 64, 3, 4, acc=1),                 # global skip
        chain(conv(64, 64, 3, 3, 256, act="relu"),
              conv(64, 64, 256, 3, 256, act="relu"),
              conv(64, 64, 256, 3, 256, act="none"),
              absTol=1e-3),  # 3-deep C=256: fp32 sum-order noise composes past the 1e-4 floor
        # 128->256 scale 2 (sr_perc_128-to-256.pt); ids match the upscale suite
        conv(128, 128, 3, 3, 256, act="relu"),
        conv(128, 128, 256, 3, 256, act="relu"),
        conv(128, 128, 256, 3, 256, act="none", acc=1),
        conv(128, 128, 256, 3, 12, act="none"),
        chain(conv(128, 128, 256, 3, 12, act="none"),
              shuffle(128, 128, 3, 2)),
        shuffle(128, 128, 3, 2),
        bilinear(128, 128, 3, 2, acc=1),
        # smaller HR (LR 32, scale 4) and narrower C=128 variants
        conv(32, 32, 3, 3, 256, act="relu"),
        conv(32, 32, 256, 3, 256, act="relu"),
        conv(32, 32, 256, 3, 256, act="none", acc=1),
        conv(32, 32, 256, 3, 48, act="none"),
        conv(64, 64, 3, 3, 128, act="relu"),
        conv(64, 64, 128, 3, 128, act="relu"),
        conv(64, 64, 128, 3, 128, act="none", acc=1),
        conv(64, 64, 128, 3, 48, act="none"),
    ],
    # Compile-time batch: the same layers over `batch` independent samples, plus a
    # batch-1 control row so the batch index math is checked against the plain body.
    "batch": [
        conv(28, 28, 1, 3, 16, act="relu"),
        conv(28, 28, 1, 3, 16, act="relu", batch=4),
        conv(28, 28, 8, 3, 16, act="relu", batch=4),
        conv(14, 14, 16, 3, 32, act="relu", batch=4),
        pool(28, 28, 16, 2, batch=4),
        pool(30, 30, 3, 3, batch=4),
        avgpool(28, 28, 16, 2, batch=4),
        avgpool(30, 30, 3, 3, batch=4),
        dense(1568, 128, act="relu", batch=4),
        dense(128, 10, act="none", batch=4),
        dense(7, 5, act="relu", batch=4),
        denseRows(8, 1568, 128, act="relu", batch=4),
        softmax(10, batch=4),
        softmax(100, batch=4),
        softmaxRows(8, 10, batch=4),
        embedding(1000, 64, 32, batch=4),
        embedding(50, 7, 9, batch=4),
        layernorm(8, 768, batch=4),
        layernorm(4, 7, batch=4),
        affine(32, 128, batch=4),
        affine(8, 7, batch=4),
        globalavg(28, 28, 16, batch=4),
        globalavg(7, 7, 256, batch=4),
        attention(8, 16, batch=4),
        attention(24, 32, causal=1, batch=4),
        shuffle(14, 14, 4, 2, batch=4),
        shuffle(3, 3, 1, 3, batch=4),
        bilinear(14, 14, 3, 2, batch=4),
        bilinear(14, 14, 3, 2, acc=1, batch=4),
        bilinear(3, 3, 1, 3, batch=4),
        # batched graphs: a layer feeding the next one's buffer is where a macro
        # that forgot the batch factor shows up.
        chain(conv(28, 28, 1, 3, 16, act="relu", batch=4),
              pool(28, 28, 16, 2, batch=4),
              conv(14, 14, 16, 3, 32, act="relu", batch=4),
              pool(14, 14, 32, 2, batch=4),
              dense(1568, 128, act="relu", batch=4),
              dense(128, 10, act="none", batch=4),
              softmaxRows(1, 10, batch=4)),
        chain(embedding(1000, 64, 32, batch=4),
              layernorm(32, 64, batch=4),
              denseRows(32, 64, 10, act="none", batch=4),
              softmaxRows(32, 10, batch=4)),
        chain(conv(14, 14, 3, 3, 8, act="relu", batch=4),
              pool(14, 14, 8, 2, batch=4),
              affine(49, 8, batch=4),
              globalavg(7, 7, 8, batch=4),
              dense(8, 10, act="none", batch=4),
              softmaxRows(1, 10, batch=4)),
    ],
}
def _merge(*suite_names):
    """Concatenate suites, keeping the first config for each id."""
    merged, seen = [], set()
    for name in suite_names:
        for spec in SUITES[name]:
            cid = config_id(spec)
            if cid in seen:
                continue
            seen.add(cid)
            merged.append(spec)
    return merged


SUITES["all"] = _merge("core", "stress", "edges", "chain", "upscale", "srnet", "batch")


def select_configs(suite="core", configs=None, kind=None, specFile=None):
    """Resolve a spec file / suite name / explicit id list / kind filter into configs."""
    if specFile:
        with open(specFile) as fh:
            document = json.load(fh)
        specs = document["configs"] if isinstance(document, dict) else document
        chosen, seen = [], set()
        for spec in specs:
            cid = config_id(spec)
            if cid in seen:
                raise ValueError("duplicate config id %r in %s" % (cid, specFile))
            seen.add(cid)
            chosen.append((cid, spec))
        suite = "spec"
    elif configs:
        pool_ = {config_id(spec): spec for items in SUITES.values() for spec in items}
        chosen = []
        for name in configs:
            if name not in pool_:
                raise ValueError("unknown config %r (see --list)" % name)
            chosen.append((name, pool_[name]))
    else:
        items = SUITES.get(suite)
        if items is None:
            raise ValueError("unknown suite %r (have %s)" % (suite, ", ".join(sorted(SUITES))))
        chosen = []
        seen = set()
        for index, spec in enumerate(items):
            cid = config_id(spec)
            if cid in seen:
                raise ValueError("duplicate config id %r in suite %s" % (cid, suite))
            seen.add(cid)
            chosen.append((cid, spec))
    if kind:
        chosen = [(cid, spec) for cid, spec in chosen
                  if (spec["kind"] == kind or
                      (spec["kind"] == "chain" and any(l["kind"] == kind
                                                       for l in spec["layers"])))]
        if not chosen:
            raise ValueError("no %s configs in suite %s (suites carry only their own "
                             "layers - try --suite all or --suite upscale/srnet)"
                             % (kind, suite))
    resolved = []
    for index, (cid, spec) in enumerate(chosen):
        item = dict(spec)
        item["id"] = cid
        item["seed"] = spec.get("seed") or (1000 + index * 7)
        item["absTol"] = spec.get("absTol") or ABS_TOL_DEFAULT
        item["relTol"] = spec.get("relTol") or REL_TOL_DEFAULT
        resolved.append(item)
    return resolved


# ---------------------------------------------------------------------------
# generation
# ---------------------------------------------------------------------------

def _helper_names(spec):
    """(prefix, weightMacro, biasMacro) exactly as generateKernel.py names them."""
    prefix, weight_macro, bias_macro = _helper_names_shape(spec)
    batch = _batch_of(spec["params"])
    if batch == 1:
        return prefix, weight_macro, bias_macro

    def _batch_macro(macro):
        if macro is None:
            return None
        head, role, floats = macro.rsplit("_", 2)
        return "%s_B%d_%s_%s" % (head, batch, role, floats)

    return prefix + "_b%d" % batch, _batch_macro(weight_macro), _batch_macro(bias_macro)


def _helper_names_shape(spec):
    kind = spec["kind"]
    params = spec["params"]
    if kind == "conv":
        tag = "W%d_H%d_C%d_F%d" % (params["width"], params["height"], params["channels"],
                                   params["filterSize"])
        prefix = "KGen_w%d_h%d_c%d_f%d" % (params["width"], params["height"],
                                           params["channels"], params["filterSize"])
        if params["filters"] > 1:
            tag += "_N%d" % params["filters"]
            prefix += "_n%d" % params["filters"]
        return prefix, "KGEN_%s_WEIGHT_FLOATS" % tag, "KGEN_%s_BIAS_FLOATS" % tag
    if kind == "pool":
        return ("KGenPool_w%d_h%d_c%d_p%d" % (params["width"], params["height"],
                                              params["channels"], params["poolSize"]),
                None, None)
    if kind == "avgpool":
        return ("KGenAvgPool_w%d_h%d_c%d_p%d" % (params["width"], params["height"],
                                                 params["channels"], params["poolSize"]),
                None, None)
    if kind == "dense":
        tag = "I%d_O%d" % (params["inputFloats"], params["outputFloats"])
        return ("KGenDense_i%d_o%d" % (params["inputFloats"], params["outputFloats"]),
                "KGENDENSE_%s_WEIGHT_FLOATS" % tag, "KGENDENSE_%s_BIAS_FLOATS" % tag)
    if kind == "denseRows":
        tag = "M%d_I%d_O%d" % (params["rows"], params["inputFloats"], params["outputFloats"])
        return ("KGenDenseRows_m%d_i%d_o%d" % (params["rows"], params["inputFloats"],
                                               params["outputFloats"]),
                "KGENDR_%s_WEIGHT_FLOATS" % tag, "KGENDR_%s_BIAS_FLOATS" % tag)
    if kind == "softmaxRows":
        return ("KGenSoftmaxRows_m%d_n%d" % (params["rows"], params["count"]),
                None, None)
    if kind == "embedding":
        tag = "V%d_D%d_N%d" % (params["vocab"], params["dim"], params["count"])
        return ("KGenEmbedding_v%d_d%d_n%d" % (params["vocab"], params["dim"],
                                              params["count"]),
                "KGENEMBED_%s_TABLE_FLOATS" % tag, None)
    if kind == "layernorm":
        tag = "M%d_D%d" % (params["rows"], params["dim"])
        return ("KGenLayerNorm_m%d_d%d" % (params["rows"], params["dim"]),
                "KGENLN_%s_GAMMA_FLOATS" % tag, "KGENLN_%s_BETA_FLOATS" % tag)
    if kind == "affine":
        tag = "M%d_D%d" % (params["rows"], params["dim"])
        return ("KGenAffine_m%d_d%d" % (params["rows"], params["dim"]),
                "KGENAFFINE_%s_SCALE_FLOATS" % tag, "KGENAFFINE_%s_SHIFT_FLOATS" % tag)
    if kind == "globalavg":
        return ("KGenGlobalAvg_w%d_h%d_c%d" % (params["width"], params["height"],
                                              params["channels"]), None, None)
    if kind == "attention":
        tag = "M%d_D%d" % (params["rows"], params["dim"]) + (
            "_CAUSAL" if params.get("causal") else "")
        return ("KGenAttention_m%d_d%d%s" % (params["rows"], params["dim"],
                                             "_causal" if params.get("causal") else ""),
                "KGENATTN_%s_K_FLOATS" % tag, "KGENATTN_%s_V_FLOATS" % tag)
    if kind == "shuffle":
        return ("KGenPixelShuffle_w%d_h%d_c%d_r%d" % (params["width"], params["height"],
                                                       params["channels"], params["upscale"]),
                None, None)
    if kind == "bilinear":
        return ("KGenBilinear_w%d_h%d_c%d_r%d" % (params["width"], params["height"],
                                                   params["channels"], params["upscale"]),
                None, None)
    tag = "N%d" % params["count"]
    return "KGenSoftmax_n%d" % params["count"], None, None


def _generator_args(spec):
    kind = spec["kind"]
    params = spec["params"]
    if kind == "conv":
        args = ["conv", str(params["width"]), str(params["height"]),
                str(params["channels"]), str(params["filterSize"]), str(params["filters"])]
    elif kind == "pool":
        args = ["pool", str(params["width"]), str(params["height"]),
                str(params["channels"]), str(params["poolSize"])]
    elif kind == "avgpool":
        args = ["avgpool", str(params["width"]), str(params["height"]),
                str(params["channels"]), str(params["poolSize"])]
    elif kind == "dense":
        args = ["dense", str(params["inputFloats"]), str(params["outputFloats"])]
    elif kind == "denseRows":
        args = ["denserows", str(params["rows"]), str(params["inputFloats"]),
                str(params["outputFloats"])]
    elif kind == "softmaxRows":
        args = ["softmaxrows", str(params["rows"]), str(params["count"])]
    elif kind == "embedding":
        args = ["embedding", str(params["vocab"]), str(params["dim"]),
                str(params["count"])]
    elif kind == "layernorm":
        args = ["layernorm", str(params["rows"]), str(params["dim"])]
    elif kind == "affine":
        args = ["affine", str(params["rows"]), str(params["dim"])]
    elif kind == "globalavg":
        args = ["globalavg", str(params["width"]), str(params["height"]),
                str(params["channels"])]
    elif kind == "attention":
        args = ["attention", str(params["rows"]), str(params["dim"]),
                str(int(bool(params.get("causal"))))]
    elif kind == "shuffle":
        args = ["pixelshuffle", str(params["width"]), str(params["height"]),
                str(params["channels"]), str(params["upscale"])]
    elif kind == "bilinear":
        args = ["bilinear", str(params["width"]), str(params["height"]),
                str(params["channels"]), str(params["upscale"])]
    else:
        args = ["softmax", str(params["count"])]
    batch = _batch_of(params)
    if batch != 1:
        args = args + ["--batch", str(batch)]
    return args


def generate_kernels(generator, configs):
    """Run the generator once per layer, writing scratch header/kernel files."""
    if not os.path.exists(rel(generator)):
        raise RuntimeError("generator not found: %s" % generator)
    layers = []
    for spec in configs:
        layers.extend(spec["layers"] if spec["kind"] == "chain" else [spec])
    written = 0
    for index, layer in enumerate(layers):
        cmd = [sys.executable, rel(generator)] + _generator_args(layer) + [
            "--out-cl", rel(GEN_CL), "--out-hdr", rel(GEN_H), "--print-json"]
        if index == 0:
            cmd.append("--fresh")
        result = run(cmd, timeout=600)
        info = json.loads(result.stdout.strip().splitlines()[-1])
        written += 1 if info.get("kernelAdded") else 0
    return {"layers": len(layers), "regenerated": written}


def write_shim(configs):
    """Emit the C glue that binds each config id to the generated helpers."""
    lines = [
        "// generated by llmOpt/ml_bench.py - binds config ids to the generated helpers",
        '#include "bench/kernelBench.h"',
        '#include ".benchGen.h"',
        "",
    ]
    entries, inits, runs, destroys = [], [], [], []
    for index, spec in enumerate(configs):
        layers = spec["layers"] if spec["kind"] == "chain" else [spec]
        in_floats, out_floats = config_floats(spec)
        if in_floats <= 0 or out_floats <= 0:
            raise ValueError("config %s has empty buffers" % spec["id"])
        states, mids = [], []
        for li, layer in enumerate(layers):
            prefix, weight_macro, bias_macro = _helper_names(layer)
            struct = {"conv": "KGenConvLayer", "pool": "KGenPoolLayer",
                      "avgpool": "KGenAvgPoolLayer",
                      "dense": "KGenDenseLayer", "denseRows": "KGenDenseRowsLayer",
                      "embedding": "KGenEmbeddingLayer",
                      "layernorm": "KGenLayerNormLayer",
                      "affine": "KGenAffineLayer",
                      "globalavg": "KGenGlobalAvgLayer",
                      "attention": "KGenAttentionLayer",
                      "softmax": "KGenSoftmaxLayer",
                      "softmaxRows": "KGenSoftmaxRowsLayer",
                      "shuffle": "KGenPixelShuffleLayer",
                      "bilinear": "KGenBilinearLayer"}[layer["kind"]]
            var = "s%d_%d" % (index, li)
            lines.append("static %s %s;" % (struct, var))
            states.append((layer, prefix, weight_macro, bias_macro, var))
            if li + 1 < len(layers):
                mid = "m%d_%d" % (index, li)
                lines.append("static CL_Buffer %s;" % mid)
                mids.append((mid, layer_output_floats(layer)))
        lines.append("")

        lines.append("static int init_%d(CL_Context *ctx, const char *clPath, const MlEntry *e) {" % index)
        for li, (layer, prefix, weight_macro, bias_macro, var) in enumerate(states):
            suffix = "" if len(states) == 1 else str(li)
            arity = WEIGHT_ARITY.get(layer["kind"], 0)
            if arity == 2:
                lines.append("    static float w%d_%d[%s];" % (index, li, weight_macro))
                lines.append("    static float b%d_%d[%s];" % (index, li, bias_macro))
                lines.append('    MlLoadFloats(e->dataDir, "w%s.bin", w%d_%d, %s);'
                             % (suffix, index, li, weight_macro))
                lines.append('    MlLoadFloats(e->dataDir, "b%s.bin", b%d_%d, %s);'
                             % (suffix, index, li, bias_macro))
                lines.append("    %s = %s_Init(ctx, clPath, w%d_%d, b%d_%d);"
                             % (var, prefix, index, li, index, li))
            elif arity == 1:
                lines.append("    static float w%d_%d[%s];" % (index, li, weight_macro))
                lines.append('    MlLoadFloats(e->dataDir, "w%s.bin", w%d_%d, %s);'
                             % (suffix, index, li, weight_macro))
                lines.append("    %s = %s_Init(ctx, clPath, w%d_%d);"
                             % (var, prefix, index, li))
            else:
                lines.append("    %s = %s_Init(ctx, clPath);" % (var, prefix))
            lines.append("    if (%s.pip.kernel == NULL) return 1;" % var)
        for mid, mid_floats in mids:
            lines.append("    %s = CL_Buffer_Create(ctx, %d * sizeof(float), CL_MEM_READ_WRITE);"
                         % (mid, mid_floats))
            lines.append("    if (%s.buf == NULL) return 1;" % mid)
        lines.append("    return 0;")
        lines.append("}")
        lines.append("")

        lines.append("static int run_%d(CL_Context *ctx, const MlEntry *e, CL_Buffer *in, CL_Buffer *out) {" % index)
        lines.append("    (void)ctx;")
        sources = ["in"] + ["&%s" % mid for mid, _ in mids]
        for li, (layer, prefix, weight_macro, bias_macro, var) in enumerate(states):
            last = li + 1 == len(states)
            src = sources[li]
            dst = "out" if last else "&m%d_%d" % (index, li)
            if layer["kind"] in ("conv", "dense", "denseRows"):
                activation = layer.get("activation", 0)
                accumulate = 1 if (last and spec.get("accumulate")) else 0
                lines.append("    %s_Forward(ctx, &%s, %s, %s, %d, %d);"
                             % (prefix, var, src, dst, activation, accumulate))
            elif layer["kind"] == "bilinear":
                accumulate = 1 if (last and spec.get("accumulate")) else 0
                lines.append("    %s_Forward(ctx, &%s, %s, %s, %d);"
                             % (prefix, var, src, dst, accumulate))
            elif layer["kind"] in SCALAR_ARG:
                lines.append("    %s_Forward(ctx, &%s, %s, %s, e->scalar);"
                             % (prefix, var, src, dst))
            else:
                lines.append("    %s_Forward(ctx, &%s, %s, %s);" % (prefix, var, src, dst))
        lines.append("    return 0;")
        lines.append("}")
        lines.append("")

        lines.append("static void destroy_%d(void) {" % index)
        for li, (layer, prefix, weight_macro, bias_macro, var) in enumerate(states):
            lines.append("    %s_Destroy(&%s);" % (prefix, var))
        for mid, _ in mids:
            lines.append("    CL_Buffer_Destroy(&%s);" % mid)
        lines.append("}")
        lines.append("")

        entries.append('    {"%s", "%s", "%s", %d, %d, %d, %d, 0, %gf, %gf, ""}'
                       % (spec["id"], _shape_text(spec), spec["kind"], in_floats, out_floats,
                          spec.get("activation", 0), 1 if spec.get("accumulate") else 0,
                          spec["absTol"], spec["relTol"]))
        inits.append("init_%d" % index)
        runs.append("run_%d" % index)
        destroys.append("destroy_%d" % index)

    lines.append("MlEntry kMlEntries[] = {")
    for position, entry in enumerate(entries):
        lines.append(entry + ("," if position + 1 < len(entries) else ""))
    lines.append("};")
    lines.append("const int kMlEntryCount = %d;" % len(configs))
    lines.append("const MlInitFn kMlInit[] = {%s};" % ", ".join(inits))
    lines.append("const MlRunFn kMlRun[] = {%s};" % ", ".join(runs))
    lines.append("const MlDestroyFn kMlDestroy[] = {%s};" % ", ".join(destroys))
    lines.append("")

    os.makedirs(os.path.dirname(rel(GEN_SHIM)), exist_ok=True)
    with open(rel(GEN_SHIM), "w") as fh:
        fh.write("\n".join(lines))
    return len(configs)


def _shape_text(spec):
    if spec["kind"] == "chain":
        # No spaces: the C bench parses the manifest with sscanf("%s").
        return "->".join(config_id(l) for l in spec["layers"])
    return config_id(spec).split(":", 1)[1]


def _scalar_of(spec):
    """Runtime float handed to the kernels: a layernorm's eps (chain: its ln layer)."""
    if spec["kind"] != "chain":
        return (spec.get("params") or {}).get("eps", 0.0)
    eps = None
    for layer in spec["layers"]:
        if layer["kind"] != "layernorm":
            continue
        value = (layer.get("params") or {}).get("eps", 0.0)
        if eps is not None and value != eps:
            raise ValueError("chain %s has layernorm layers with different eps" % spec["id"])
        eps = value
    return 0.0 if eps is None else eps


def write_manifest(configs, data_root):
    os.makedirs(WORK_DIR, exist_ok=True)
    path = os.path.join(WORK_DIR, "manifest.tsv")
    with open(path, "w") as fh:
        fh.write("# id\tkind\tshape\tinFloats\toutFloats\tflops\tbytes\tactivation\t"
                 "accumulate\treps\tabsTol\trelTol\tdataDir\tscalar\n")
        for spec in configs:
            in_floats, out_floats = config_floats(spec)
            flops, bytes_ = config_work(spec)
            data_dir = os.path.join(data_root, spec["id"].replace(":", "_"))
            scalar = _scalar_of(spec)
            fh.write("%s\t%s\t%s\t%d\t%d\t%.6f\t%.6f\t%d\t%d\t0\t%g\t%g\t%s\t%.9g\n"
                     % (spec["id"], spec["kind"], _shape_text(spec), in_floats, out_floats,
                        flops, bytes_, spec.get("activation", 0),
                        1 if spec.get("accumulate") else 0, spec["absTol"], spec["relTol"],
                        data_dir, scalar))
    return path


# ---------------------------------------------------------------------------
# build + run
# ---------------------------------------------------------------------------

def compile_bench():
    binary = os.path.join(WORK_DIR, "kernelBench")
    os.makedirs(WORK_DIR, exist_ok=True)
    cmd = ["/usr/bin/clang", "-O2", "-Wall", "-march=native",
           "-I", rel("machineLearning"), "-I", PROJECT_DIR,
           rel(BENCH_DIR + "/kernelBench.c"), rel(GEN_SHIM), rel("render/gpu/format.c"),
           "-o", binary,
           "-Wl,--disable-new-dtags", "-Wl,-rpath,/usr/lib/x86_64-linux-gnu",
           "--ld-path=/usr/bin/ld", "-L/usr/lib/x86_64-linux-gnu", "-lOpenCL", "-lm"]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR, timeout=600)
    if result.returncode != 0:
        raise RuntimeError("bench build failed:\n%s" % (result.stderr or result.stdout)[-2000:])
    return binary, (result.stderr or "").strip()


def _pick_opencl_gpu():
    """GPU (index, name, free MiB) for the bench, or None to inherit the env.

    OpenCL init fails when the chosen device is saturated, so prefer the
    fastest free GPU (largest total memory wins, i.e. the 3090 whenever it has
    room) and fall back to the most-free one.  An explicit CUDA_VISIBLE_DEVICES
    wins; hosts without nvidia-smi (the VM) are untouched.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    best = fallback = None
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5 or not parts[0].isdigit():
            continue
        try:
            total = int(parts[2])
            free = total - int(parts[3])
            busy = int(parts[4])
        except ValueError:
            continue
        if free >= 2048 and (best is None or total > best[3]):
            best = (parts[0], parts[1], free, total, busy)
        if fallback is None or free > fallback[2]:
            fallback = (parts[0], parts[1], free, total, busy)
    pick = best or fallback
    return None if pick is None else (pick[0], pick[1], pick[2], pick[4])


def run_bench(binary, manifest, cl_path, reps, warmup):
    result_path = os.path.join(WORK_DIR, "result.json")
    if os.path.exists(result_path):
        os.unlink(result_path)  # never analyse a previous run's report
    cmd = [binary, "--manifest", manifest, "--cl", cl_path,
           "--reps", str(reps), "--warmup", str(warmup), "--json", result_path]
    env = os.environ.copy()
    gpu = _pick_opencl_gpu()
    if gpu is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = gpu[0]
        print("[ml] bench GPU: %s (%s, %d MiB free, %d%% busy)"
              % (gpu[0], gpu[1], gpu[2], gpu[3]), file=sys.stderr)
        if gpu[3] >= 20:
            print("[ml] warning: GPU %s is already %d%% busy - another process shares it, so"
                  " timings can read 10-40%% off their pinned baseline" % (gpu[0], gpu[3]),
                  file=sys.stderr)
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR,
                            timeout=3600, env=env)
    stderr = (result.stderr or "").strip()
    if not os.path.exists(result_path) or os.path.getsize(result_path) == 0:
        raise RuntimeError("bench produced no result (exit %s):\n%s"
                           % (result.returncode, (stderr or result.stdout)[-2000:]))
    with open(result_path) as fh:
        raw = fh.read()
    # CL_Pipeline_FromFile logs to stdout before the report starts.
    start = raw.find("{")
    if start < 0:
        raise RuntimeError("bench result has no JSON: %s" % raw[-500:])
    doc = json.loads(raw[start:])
    doc["exitCode"] = result.returncode
    doc["stderr"] = stderr[-4000:]
    # Contention is device state, not a verdict: keep it with the settings so a pin
    # captured on a shared GPU is recognisable when its numbers stop matching.
    doc.setdefault("settings", {})["gpuBusy"] = -1 if gpu is None else gpu[3]
    return doc


# ---------------------------------------------------------------------------
# suite identity + baseline
# ---------------------------------------------------------------------------

def _file_hash(path):
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError:
        return "missing"


def suite_hash(configs):
    digest = hashlib.sha256()
    digest.update(SUITE_VERSION.encode())
    digest.update(json.dumps([[c["id"], c["seed"], c["absTol"], c["relTol"]]
                              for c in configs], sort_keys=True).encode())
    for path in SUITE_INPUTS:
        digest.update(_file_hash(rel(path)).encode())
    return digest.hexdigest()[:8]


def generator_hash(generator):
    return _file_hash(rel(generator))


def _baseline_read():
    if not os.path.exists(BASELINE_FILE):
        return {}
    try:
        with open(BASELINE_FILE) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def load_baseline(suite_key, doc=None):
    """Pinned baseline for this suite key, or None when absent or from another device."""
    entry = (_baseline_read().get("suites") or {}).get(suite_key) or {}
    if not entry.get("configs"):
        return None
    if doc is not None:
        want = entry.get("settings") or {}
        got = doc.get("settings") or {}
        for field in ("device", "platform"):
            if want.get(field) and want.get(field) != got.get(field):
                return None
    return entry


def save_baseline(suite_key, generator, doc):
    cache = _baseline_read()
    suites = cache.get("suites")
    if not isinstance(suites, dict):
        suites = {}
    cache["version"] = 1
    cache["suites"] = suites
    suites[suite_key] = {
        "generator": generator,
        "generatorHash": generator_hash(generator),
        "capturedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "configs": doc["configs"],
        "settings": doc["settings"],
        "aggregate": doc["aggregate"],
    }
    tmp = BASELINE_FILE + ".tmp.%d" % os.getpid()
    with open(tmp, "w") as fh:
        json.dump(cache, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, BASELINE_FILE)


def _family(kind):
    return kind if kind in ("conv", "pool", "avgpool", "globalavg", "dense", "denseRows",
                            "softmax", "softmaxRows", "shuffle", "bilinear", "embedding",
                            "layernorm", "affine", "attention", "chain") else "other"


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def _spread(row):
    median = row.get("medianMs") or 0.0
    if median <= 0.0:
        return 0.0
    return (row.get("p90Ms", 0.0) - row.get("p10Ms", 0.0)) / median


def summarize(doc, baseline, generator, previous_hash=None, captured=False):
    """Return (human text, verdict code)."""
    rows = doc["configs"]
    failed = [r for r in rows if not r["ok"]]
    worst_diff = max((r["maxAbs"] for r in rows), default=0.0)
    lines = []
    if baseline is None:
        lines.append("No baseline for this suite and device - this run captured it."
                     if captured else
                     "No baseline for this suite and device, and none was captured "
                     "(pass capture_baseline=True on a clean tree to pin one).")
        lines.append("  configs: %d, passed the torch gate: %d, worst |diff| %.3e"
                     % (len(rows), len(rows) - len(failed), worst_diff))
        return "\n".join(lines), ("correctness_failure" if failed else
                                  "baseline_captured" if captured else "no_baseline")

    base = {r["id"]: r for r in baseline.get("configs") or []}
    deltas = {}
    bands = {}
    for row in rows:
        old = base.get(row["id"])
        # Compare the fastest decile, not the median: contention from another
        # process on the same card only ever adds time, so p10 approximates the
        # uncontended cost while the median drifts 10-15% when the memory bus is
        # shared.  A large memory-bound config is the first to show that drift.
        if old and old.get("p10Ms") and row.get("p10Ms"):
            deltas[row["id"]] = (old["p10Ms"] - row["p10Ms"]) / old["p10Ms"] * 100.0
            spread = max(_spread(row), _spread(old))
            bands[row["id"]] = max(3.0, 200.0 * spread)
    families = {}
    for row in rows:
        if row["id"] in deltas:
            families.setdefault(_family(row["kind"]), []).append(
                (1.0 + deltas[row["id"]] / 100.0, bands[row["id"]]))
    # A family holding one measured config has no geomean to speak of, and the
    # machine drifts a few percent between runs, so only a family that averages
    # at least two configs can decide the verdict.  A lone config still reports
    # through the per-config rule below, which is band-gated.
    fam_gain = {name: (math.prod(v for v, _ in values) ** (1.0 / len(values)) - 1.0) * 100.0
                for name, values in families.items() if values}
    fam_counts = {name: len(values) for name, values in families.items()}
    fam_band = {name: sum(b for _, b in values) / len(values)
                for name, values in families.items()}

    lines.append("bench vs baseline (device %s, baseline device %s)"
                 % (doc.get("settings", {}).get("device", "?"),
                    baseline.get("settings", {}).get("device", "?")))
    busy = (doc.get("settings") or {}).get("gpuBusy", -1)
    base_busy = (baseline.get("settings") or {}).get("gpuBusy", -1)
    if busy >= 0 or base_busy >= 0:
        lines.append("  gpu busy: now %d%%, baseline %d%%%s"
                     % (max(busy, 0), max(base_busy, 0),
                        " (a shared GPU makes these numbers incomparable)"
                        if max(busy, base_busy) >= 20 else ""))
    if previous_hash and previous_hash != generator_hash(generator):
        lines.append("  generator %s -> %s" % (previous_hash, generator_hash(generator)))
    lines.append("  configs: %d, passed the torch gate: %d, worst |diff| %.3e"
                 % (len(rows), len(rows) - len(failed), worst_diff))
    if fam_gain:
        lines.append("  family geomean: " + ", ".join(
            "%s %+.1f%%" % (name, gain) for name, gain in sorted(fam_gain.items())))
    if deltas:
        best = [kv for kv in sorted(deltas.items(), key=lambda kv: -kv[1])
                if kv[1] >= bands.get(kv[0], 3.0)][:4]
        slow = [kv for kv in sorted(deltas.items(), key=lambda kv: kv[1])
                if kv[1] <= -bands.get(kv[0], 3.0)][:4]
        if best:
            lines.append("  fastest movers: " + ", ".join("%s %+.1f%%" % kv for kv in best))
        if slow:
            lines.append("  slowest movers: " + ", ".join("%s %+.1f%%" % kv for kv in slow))
        if not best and not slow:
            lines.append("  every config within its noise band of the baseline")
    if failed:
        first = failed[0]
        lines.append("  CORRECTNESS: %d config(s) failed, first: %s (maxAbs %.3e, firstBad %d)"
                     % (len(failed), first["id"], first["maxAbs"], first["firstBad"]))

    hurt = [name for name, gain in fam_gain.items()
            if fam_counts[name] >= 2 and gain < -max(5.0, fam_band[name])]
    worst_cfg = min((deltas[k] for k in deltas if deltas[k] <= -bands.get(k, 3.0)), default=0.0)
    improved_fams = [name for name, gain in fam_gain.items()
                     if fam_counts[name] >= 2 and gain > max(3.0, fam_band[name])]
    if failed:
        verdict, text = "correctness_failure", "CORRECTNESS FAILURE - fix the math before reading speed"
    elif worst_cfg < -10.0:
        worst_id = min(deltas, key=lambda k: deltas[k])
        verdict, text = "regressed", "REGRESSED - %s lost %.1f%%" % (worst_id, -worst_cfg)
    elif hurt:
        verdict, text = ("regressed",
                         "REGRESSED - family %s lost more than its band"
                         % ",".join(hurt))
    elif len(improved_fams) >= 2:
        verdict, text = "improved", "IMPROVED - %s faster (geomean %+.1f%%)" % (", ".join(sorted(improved_fams)), min(fam_gain.values()) if fam_gain else 0.0)
    else:
        verdict, text = "same", "no significant change"
    lines.append("=> OVERALL: %s" % text)
    return "\n".join(lines), verdict


# ---------------------------------------------------------------------------
# public entry points
# ---------------------------------------------------------------------------

def runBench(generator=GENERATOR_DEFAULT, suite="core", configs=None, kind=None,
             reps=REPS_DEFAULT, warmup=WARMUP_DEFAULT, capture_baseline=False,
             specFile=None):
    """Run the layer suite for one generator and compare against the pinned baseline."""
    configs = select_configs(suite=suite, configs=configs, kind=kind, specFile=specFile)
    if not configs:
        raise RuntimeError("no configs selected for suite %r kind %r" % (suite, kind))
    if len(configs) > BENCH_MAX_CONFIGS:
        raise RuntimeError("%d configs exceeds the bench cap of %d (ML_MAX_CONFIGS in %s)"
                           % (len(configs), BENCH_MAX_CONFIGS, BENCH_DIR + "/kernelBench.c"))
    data_root = os.path.join(WORK_DIR, "data", suite)
    os.makedirs(data_root, exist_ok=True)

    gen_info = generate_kernels(generator, configs)
    shim_entries = write_shim(configs)
    manifest = write_manifest(configs, data_root)
    configs_path = os.path.join(WORK_DIR, "configs.json")
    with open(configs_path, "w") as fh:
        json.dump([{k: v for k, v in spec.items() if k not in ("absTol", "relTol")}
                   for spec in configs], fh, indent=1)

    ref = run([sys.executable, rel(BENCH_DIR + "/reference.py"),
               "--configs", configs_path, "--data", data_root], timeout=1800)
    reference = json.loads(ref.stdout[ref.stdout.index("{"):])

    binary, build_warnings = compile_bench()
    key = suite_hash(configs)
    doc = run_bench(binary, manifest, rel(GEN_CL), reps, warmup)

    baseline = load_baseline(key, doc)
    previous_hash = (baseline or {}).get("generatorHash")
    captured = False
    if capture_baseline or (baseline is None and configs is None and not kind):
        if clean_for_capture(generator):
            save_baseline(key, generator, doc)
            captured = True
            baseline = None  # a fresh capture is a new reference point, not a comparison

    summary, verdict = summarize(doc, baseline, generator, previous_hash=previous_hash,
                                 captured=captured)
    return {
        "summary": summary,
        "verdict": verdict,
        "suite": key,
        "configs": len(configs),
        "generator": generator,
        "generatorHash": generator_hash(generator),
        "regenerated": gen_info,
        "reference": {"written": reference.get("written")},
        "buildWarnings": build_warnings[-500:],
        "settings": doc.get("settings"),
        "rows": doc["configs"],
        "aggregate": doc["aggregate"],
        "capturedBaseline": captured,
        "baseline": None if baseline is None else {
            "device": (baseline.get("settings") or {}).get("device"),
            "geomeanMs": (baseline.get("aggregate") or {}).get("geomeanMs")},
        "workDir": WORK_DIR,
    }


def clean_for_capture(generator):
    """True when the generator and the tracked artifacts are unmodified."""
    paths = [generator, "machineLearning/ccnKernel2d.cl", "machineLearning/kernelGen.h"]
    result = subprocess.run(["git", "status", "--porcelain", "--"] + paths,
                            capture_output=True, text=True, cwd=PROJECT_DIR)
    return not result.stdout.strip()


def listConfigs():
    """Suite inventory: ids, shapes and whether a baseline exists per suite."""
    out = {}
    for name, items in SUITES.items():
        if name == "all":
            continue
        out[name] = [{"id": config_id(spec), "kind": spec["kind"],
                      "shape": _shape_text(spec)} for spec in items]
    keys = {}
    for name in out:
        key = suite_hash(select_configs(suite=name))
        entry = load_baseline(key) or {}
        keys[name] = {"suiteKey": key,
                      "baseline": bool(entry),
                      "device": (entry.get("settings") or {}).get("device", ""),
                      "generatorHash": entry.get("generatorHash", "")}
    return {"suites": out, "keys": keys, "defaults": {
        "reps": REPS_DEFAULT, "warmup": WARMUP_DEFAULT,
        "absTol": ABS_TOL_DEFAULT, "relTol": REL_TOL_DEFAULT},
        "generator": GENERATOR_DEFAULT, "workDir": WORK_DIR}


def baselineReport():
    """Per-suite baseline inventory plus the stored keys no current suite uses.

    A key is derived from the config list and the bench/oracle sources, so editing
    any of those orphans every pin captured before the edit; stale keys accumulate
    forever because nothing prunes them.
    """
    cache = _baseline_read()
    stored = cache.get("suites") or {}
    current = {}
    rows = []
    for name in SUITES:
        key = suite_hash(select_configs(suite=name))
        current[key] = name
        entry = stored.get(key) or {}
        rows.append({"suite": name, "key": key, "baseline": bool(entry.get("configs")),
                     "device": (entry.get("settings") or {}).get("device", ""),
                     "capturedAt": entry.get("capturedAt", ""),
                     "generatorHash": entry.get("generatorHash", "")})
    return {"generator": GENERATOR_DEFAULT, "generatorHash": generator_hash(GENERATOR_DEFAULT),
            "storedKeys": len(stored), "suites": rows,
            "staleKeys": sorted(key for key in stored if key not in current)}


def checkTracked(generator=GENERATOR_DEFAULT):
    """Regenerate the tracked kernel pair into scratch and diff it block by block.

    The tracked .cl/.h are generator output.  A generator edit that is not followed
    by a refresh leaves the C consumers on stale kernels, and every suite still
    passes because the bench regenerates its own copy into the scratch pair.
    """
    tracked_cl = rel("machineLearning/ccnKernel2d.cl")
    argv_list = _trackedBlockArgs(tracked_cl)
    out_cl = os.path.join(WORK_DIR, "trackedCheck.cl")
    out_hdr = os.path.join(WORK_DIR, "trackedCheck.h")
    os.makedirs(WORK_DIR, exist_ok=True)
    for index, argv in enumerate(argv_list):
        cmd = [sys.executable, rel(generator)] + argv + [
            "--out-cl", out_cl, "--out-hdr", out_hdr, "--print-json"]
        if index == 0:
            cmd.append("--fresh")
        run(cmd, timeout=600)

    report = {"generator": generator, "kernels": len(argv_list), "drift": []}
    for tracked, regenerated in ((tracked_cl, out_cl),
                                 (rel("machineLearning/kernelGen.h"), out_hdr)):
        want = _generatedBlocks(tracked)
        got = _generatedBlocks(regenerated)
        for head in sorted(set(want) | set(got)):
            if head not in got:
                report["drift"].append("%s: missing from the generator output" % head)
            elif head not in want:
                report["drift"].append("%s: not in the tracked file" % head)
            elif want[head] != got[head]:
                report["drift"].append("%s: tracked block differs from the generator" % head)
    report["ok"] = not report["drift"]
    return report


GENERATED_BLOCK_START = re.compile(
    r"(?m)^// -{10,}\n(?=// \S+ -- generated by generateKernel\.py)")


def _generatedBlocks(path):
    """Banner-headed generated blocks of a .cl/.h, keyed by the banner's head line.

    A block is banner + head + a second banner + the body, so the split anchors on a
    banner that is immediately followed by a generated head: splitting on any banner
    line truncates each block to its 3-line header and compares nothing.
    """
    with open(path) as fh:
        text = fh.read()
    blocks = {}
    for chunk in GENERATED_BLOCK_START.split(text)[1:]:
        blocks[chunk.split("\n", 1)[0]] = chunk
    return blocks


def _trackedBlockArgs(cl_path):
    """Generator argv for every generated block in a tracked .cl, in file order."""
    argv_list = []
    for head, chunk in _generatedBlocks(cl_path).items():
        fields = dict(re.findall(r"(\w+)=(\d+)", chunk.split("\n\n", 1)[0]))
        name = head.split()[1]
        if name.startswith("cnn2dFilter"):
            argv = ["conv", fields["width"], fields["height"], fields["channels"],
                    fields["filterSize"], fields.get("filters", "1")]
        elif name.startswith("cnn2dMaxPool"):
            argv = ["pool", fields["width"], fields["height"], fields["channels"],
                    fields["poolSize"]]
        elif name.startswith("cnn2dAvgPool"):
            argv = ["avgpool", fields["width"], fields["height"], fields["channels"],
                    fields["poolSize"]]
        elif name.startswith("cnn2dDenseRows"):
            argv = ["denserows", fields["rows"], fields["inputFloats"],
                    fields["outputFloats"]]
        elif name.startswith("cnn2dDense"):
            argv = ["dense", fields["inputFloats"], fields["outputFloats"]]
        elif name.startswith("cnn2dSoftmaxRows"):
            argv = ["softmaxrows", fields["rows"], fields["count"]]
        elif name.startswith("cnn2dSoftmax"):
            argv = ["softmax", fields["count"]]
        elif name.startswith("cnn2dPixelShuffle"):
            argv = ["pixelshuffle", fields["width"], fields["height"],
                    fields["channels"], fields["upscale"]]
        elif name.startswith("cnn2dBilinear"):
            argv = ["bilinear", fields["width"], fields["height"],
                    fields["channels"], fields["upscale"]]
        elif name.startswith("cnn2dEmbedding"):
            argv = ["embedding", fields["vocab"], fields["dim"], fields["count"]]
        elif name.startswith("cnn2dLayerNorm"):
            argv = ["layernorm", fields["rows"], fields["dim"]]
        elif name.startswith("cnn2dAffine"):
            argv = ["affine", fields["rows"], fields["dim"]]
        elif name.startswith("cnn2dGlobalAvg"):
            argv = ["globalavg", fields["width"], fields["height"], fields["channels"]]
        elif name.startswith("cnn2dAttention"):
            argv = ["attention", fields["rows"], fields["dim"],
                    "1" if fields.get("causal") == "1" else "0"]
        else:
            # Silently skipping a block would let refresh drop it from the tracked pair.
            raise RuntimeError("no generator arguments for tracked kernel %s" % name)
        argv_list.append(argv)
    return argv_list


def refreshTracked(generator=GENERATOR_DEFAULT):
    """Re-emit every generated block of the tracked pair from the generator.

    Generation used to be append-only, so an emitter change left the blocks already
    on disk stale: the bench kept passing because it regenerates its own copy.  This
    replays the tracked block list through the generator into scratch files that keep
    only the hand-written preamble, then swaps the result in.
    """
    tracked_cl = rel("machineLearning/ccnKernel2d.cl")
    tracked_hdr = rel("machineLearning/kernelGen.h")
    argv_list = _trackedBlockArgs(tracked_cl)
    if not argv_list:
        raise RuntimeError("no generated blocks found in %s" % tracked_cl)
    os.makedirs(WORK_DIR, exist_ok=True)
    out_cl = os.path.join(WORK_DIR, "refresh.cl")
    out_hdr = os.path.join(WORK_DIR, "refresh.h")
    _stripGenerated(tracked_cl, out_cl, keep_marker=None)
    _stripGenerated(tracked_hdr, out_hdr, keep_marker="#endif // KERNELGEN_H")
    for argv in argv_list:
        run([sys.executable, rel(generator)] + argv
            + ["--out-cl", out_cl, "--out-hdr", out_hdr, "--print-json"], timeout=600)
    shutil.copyfile(out_cl, tracked_cl)
    shutil.copyfile(out_hdr, tracked_hdr)
    return checkTracked(generator)


def _stripGenerated(source, target, keep_marker):
    """Copy `source` to `target` without its generated blocks, keeping the marker tail."""
    with open(source) as fh:
        text = fh.read()
    match = re.search(r"(?m)^// -{10,}\n(?:// \S+ -- generated by generateKernel\.py)", text)
    if match is None:
        raise RuntimeError("%s has no generated blocks" % source)
    head = text[:match.start()].rstrip("\n") + "\n"
    tail = ""
    if keep_marker is not None:
        index = text.rfind(keep_marker)
        if index < 0:
            raise RuntimeError("%s has no %r marker" % (source, keep_marker))
        tail = "\n" + text[index:]
    with open(target, "w") as fh:
        fh.write(head + tail)


def traceConfig(config, generator=GENERATOR_DEFAULT, reps=0):
    """Run ONE config with more reps and return the full row plus the device info."""
    doc = runBench(generator=generator, suite="trace", configs=[config],
                   reps=reps or 50)
    row = doc["rows"][0] if doc["rows"] else None
    return {"summary": doc["summary"], "verdict": doc["verdict"], "settings": doc["settings"],
            "row": row, "generatorHash": doc["generatorHash"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default="core",
                        help="smoke|core|stress|edges|chain|upscale|srnet|all (default core)")
    parser.add_argument("--configs", default="", help="comma separated config ids")
    parser.add_argument("--spec", default="",
                        help="JSON file of config specs to run instead of a suite")
    parser.add_argument("--kind", default="", help="filter by layer kind")
    parser.add_argument("--generator", default=GENERATOR_DEFAULT)
    parser.add_argument("--reps", type=int, default=REPS_DEFAULT)
    parser.add_argument("--warmup", type=int, default=WARMUP_DEFAULT)
    parser.add_argument("--capture", action="store_true", help="capture the baseline")
    parser.add_argument("--list", action="store_true", help="list suites and exit")
    parser.add_argument("--baseline-report", action="store_true",
                        help="which suites have a usable baseline, and which stored keys are stale")
    parser.add_argument("--check-tracked", action="store_true",
                        help="regenerate the tracked .cl/.h into scratch and diff the generated blocks")
    parser.add_argument("--refresh-tracked", action="store_true",
                        help="re-emit every generated block of the tracked .cl/.h from the generator")
    parser.add_argument("--json", action="store_true", help="print the full JSON result")
    args = parser.parse_args(argv)

    if args.refresh_tracked:
        report = refreshTracked()
        for line in report["drift"]:
            print("drift: %s" % line)
        print("refreshed %d generated blocks, %s"
              % (report["kernels"], "identical" if report["ok"] else "DRIFT"))
        return 0 if report["ok"] else 1

    if args.check_tracked:
        report = checkTracked()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for line in report["drift"]:
                print("drift: %s" % line)
            print("%d generated blocks, %s" % (report["kernels"],
                                               "identical" if report["ok"] else "DRIFT"))
        return 0 if report["ok"] else 1

    if args.baseline_report:
        report = baselineReport()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            for row in report["suites"]:
                print("%-8s key=%-8s baseline=%-5s device=%-26s generator=%s"
                      % (row["suite"], row["key"], row["baseline"],
                         row["device"] or "-", row["generatorHash"] or "-"))
            print("generator %s, stored keys %d, stale %s"
                  % (report["generatorHash"], report["storedKeys"],
                     ", ".join(report["staleKeys"]) or "none"))
        return 0

    if args.list:
        print(json.dumps(listConfigs(), indent=2))
        return 0

    configs = [c.strip() for c in args.configs.split(",") if c.strip()] or None
    try:
        result = runBench(generator=args.generator, suite=args.suite, configs=configs,
                          kind=args.kind or None, reps=args.reps, warmup=args.warmup,
                          capture_baseline=args.capture, specFile=args.spec or None)
    except (RuntimeError, ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["summary"])
        print("  device: %s | %s | geomean %.4f ms | generator %s"
              % (result["settings"]["device"], result["settings"]["platform"],
                 result["aggregate"]["geomeanMs"], result["generatorHash"]))
    return 0 if result["verdict"] != "correctness_failure" else 1


if __name__ == "__main__":
    sys.exit(main())
