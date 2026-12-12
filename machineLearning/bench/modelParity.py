#!/usr/bin/env python3
"""Whole-model parity: a real nn.Module against the generated OpenCL kernels.

    modelParity.py --model demo [--reps 10] [--json]

The layer suites validate one kernel at a time; this checks a *graph*.  For each
architecture below the model is written twice - once as an nn.Module and once as
the equivalent ml_bench chain spec - and three things must agree:

  1. the module's forward,
  2. the PyTorch oracle over the same spec (reference.py layer by layer),
  3. the generated kernels over the same spec (ml_bench --spec).

(1) vs (2) proves the translation, (2) vs (3) proves the kernels.  Random seeded
weights are deliberate: parity is a numeric property, not a trained one, so a
checkpoint cannot hide a layout mistake behind a low-but-plausible accuracy.

Channels-last is the convention throughout: the kernels flatten [H][W][C], so the
torch reference permutes to NHWC before its first Linear instead of permuting the
weight columns.
"""
import argparse
import json
import os
import subprocess
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BENCH_DIR)
ML_BENCH = os.path.join(os.path.dirname(ROOT), "llmOpt", "ml_bench.py")
sys.path.insert(0, BENCH_DIR)
import reference  # noqa: E402  (the same oracle ml_bench uses)

ACTIVATIONS = {"relu": 0, "sigmoid": 1, "tanh": 2, "none": 3, "silu": 4, "gelu": 5}
TORCH_ACTIVATION = {
    "relu": F.relu,
    "sigmoid": torch.sigmoid,
    "tanh": torch.tanh,
    "none": lambda t: t,
    "silu": F.silu,
    "gelu": F.gelu,
}


class DemoNet(nn.Module):
    """tests/main.c: conv 3x3 -> pool -> conv 3x3 -> pool -> flatten -> dense."""

    def __init__(self, act="relu"):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.act = act

    def forward(self, x):
        a = TORCH_ACTIVATION[self.act]
        y = F.max_pool2d(a(self.conv1(x)), 2)
        y = F.max_pool2d(a(self.conv2(y)), 2)
        y = y.permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1)  # NHWC, like the kernels
        y = a(self.fc1(y))
        return self.fc2(y)


class SrTailNet(nn.Module):
    """SR-net shape without the residual adds: conv -> conv -> conv -> shuffle."""

    def __init__(self, channels=32, scale=2):
        super().__init__()
        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.Conv2d(channels, channels, 3, padding=1)
        self.tail = nn.Conv2d(channels, 3 * scale * scale, 3, padding=1)
        self.scale = scale

    def forward(self, x):
        y = F.relu(self.head(x))
        y = F.relu(self.body(y))
        y = self.tail(y)
        return F.pixel_shuffle(y, self.scale)


class AttnNet(nn.Module):
    """conv -> project to `rows` query vectors -> causal attention -> head.

    Keys and values are free parameters instead of projections: the generated
    kernel takes them as its weight/bias slots, and parity is a numeric check,
    not an architecture one.
    """

    def __init__(self, channels=3, size=8, rows=4, dim=16):
        super().__init__()
        self.conv = nn.Conv2d(channels, 16, 3, padding=1)
        self.proj = nn.Linear(16 * size * size, rows * dim)
        self.keys = nn.Parameter(torch.zeros(rows, dim))
        self.values = nn.Parameter(torch.zeros(rows, dim))
        self.head = nn.Linear(rows * dim, 8)
        self.register_buffer("mask", torch.triu(torch.ones(rows, rows, dtype=torch.bool),
                                                diagonal=1))
        self.rows, self.dim = rows, dim

    def forward(self, x):
        y = F.relu(self.conv(x))
        q = self.proj(y.permute(0, 2, 3, 1).contiguous().view(x.shape[0], -1))
        q = q.view(-1, self.rows, self.dim)
        scores = (q @ self.keys.t()) / (self.dim ** 0.5)
        scores = scores.masked_fill(self.mask, float("-inf"))
        return self.head((torch.softmax(scores, dim=2) @ self.values).reshape(-1))


ARCH = {
    "demo": {
        "module": lambda: DemoNet(),
        "input": (1, 28, 28),
        "spatialOutput": False,
        "layers": [
            {"kind": "conv", "params": {"width": 28, "height": 28, "channels": 1,
                                        "filterSize": 3, "filters": 16}, "activation": 0},
            {"kind": "pool", "params": {"width": 28, "height": 28, "channels": 16,
                                        "poolSize": 2}, "activation": 3},
            {"kind": "conv", "params": {"width": 14, "height": 14, "channels": 16,
                                        "filterSize": 3, "filters": 32}, "activation": 0},
            {"kind": "pool", "params": {"width": 14, "height": 14, "channels": 32,
                                        "poolSize": 2}, "activation": 3},
            {"kind": "dense", "params": {"inputFloats": 1568, "outputFloats": 128},
             "activation": 0},
            {"kind": "dense", "params": {"inputFloats": 128, "outputFloats": 10},
             "activation": 3},
        ],
    },
    "srtail": {
        "module": lambda: SrTailNet(),
        "input": (3, 16, 16),
        "spatialOutput": True,
        "layers": [
            {"kind": "conv", "params": {"width": 16, "height": 16, "channels": 3,
                                        "filterSize": 3, "filters": 32}, "activation": 0},
            {"kind": "conv", "params": {"width": 16, "height": 16, "channels": 32,
                                        "filterSize": 3, "filters": 32}, "activation": 0},
            {"kind": "conv", "params": {"width": 16, "height": 16, "channels": 32,
                                        "filterSize": 3, "filters": 12}, "activation": 3},
            {"kind": "shuffle", "params": {"width": 16, "height": 16, "channels": 3,
                                           "upscale": 2}, "activation": 3},
        ],
    },
    "attn": {
        "module": lambda: AttnNet(),
        "input": (3, 8, 8),
        "spatialOutput": False,
        "layers": [
            {"kind": "conv", "params": {"width": 8, "height": 8, "channels": 3,
                                        "filterSize": 3, "filters": 16}, "activation": 0},
            {"kind": "dense", "params": {"inputFloats": 1024, "outputFloats": 64},
             "activation": 3},
            {"kind": "attention", "params": {"rows": 4, "dim": 16, "causal": 1},
             "activation": 3},
            {"kind": "dense", "params": {"inputFloats": 64, "outputFloats": 8},
             "activation": 3},
        ],
    },
}

# Parameter order of an nn.Module's conv/linear stack, as the spec lists them.
TORCH_WEIGHT_NAME = {"conv": "weight", "dense": "weight"}


def moduleForward(name, module, x):
    """The module's output in the kernels' layout: NHWC when it stays spatial."""
    out = module(x)
    if ARCH[name].get("spatialOutput"):
        out = out.permute(0, 2, 3, 1)
    return out.reshape(-1)


def checkModuleOrder(name, module):
    """The spec must visit the module's weighted layers in the same order."""
    expected = []
    for layer in ARCH[name]["layers"]:
        kind = layer["kind"]
        if kind == "conv":
            expected.append(("conv", layer["params"]["filters"]))
        elif kind == "dense":
            expected.append(("dense", layer["params"]["outputFloats"]))
    actual = []
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            actual.append(("conv", child.out_channels))
        elif isinstance(child, nn.Linear):
            actual.append(("dense", child.out_features))
    if expected != actual:
        raise SystemExit("modelParity: the spec for %r does not match the module: %r vs %r"
                         % (name, expected, actual))


def buildWeights(name, module):
    """Seeded weights for the module, plus the same numbers in generator layout."""
    checkModuleOrder(name, module)
    torch.manual_seed(1234)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.normal_(0.0, 0.1)
        for child in module.modules():
            if isinstance(child, nn.Conv2d) or isinstance(child, nn.Linear):
                child.bias.normal_(0.0, 0.05)
    modules = [child for child in module.modules()
               if isinstance(child, (nn.Conv2d, nn.Linear))]
    weighted = [layer for layer in ARCH[name]["layers"]
                if layer["kind"] in ("conv", "dense")]
    if len(modules) != len(weighted):
        raise SystemExit("modelParity: %d weighted layers in the spec, %d in the module"
                         % (len(weighted), len(modules)))
    table = {}
    for layer, child in zip(weighted, modules):
        if isinstance(child, nn.Conv2d):
            # torch [N][C][KH][KW] -> the generator's [N][KH][KW][C]
            table[id(layer)] = (child.weight.detach().permute(0, 2, 3, 1).contiguous(),
                                child.bias.detach().reshape(-1))
        else:
            table[id(layer)] = (child.weight.detach().contiguous(),
                                child.bias.detach().reshape(-1))
    # Attention has no nn.Module counterpart in the list above: its K and V are
    # plain parameters so they can feed the kernel's weight and bias slots.
    for layer in ARCH[name]["layers"]:
        if layer["kind"] == "attention":
            table[id(layer)] = (module.keys.detach(), module.values.detach())
    # One entry per layer, weightless layers included, so the oracle walks the
    # same graph the spec describes.
    return [(layer,) + table.get(id(layer), (None, None)) for layer in ARCH[name]["layers"]]


def oracleForward(name, weights, x):
    """reference.py's own layer functions, fed the module's weights.

    The kernels are channels-last, and a 1-channel input hides the difference, so
    the input is permuted to NHWC explicitly rather than relying on the shape.
    """
    state = x.permute(0, 2, 3, 1).contiguous().reshape(-1)
    for layer, weight, bias in weights:
        state = reference.run_layer(layer, state, weight, bias)
    return state


def moduleForward(name, module, x):
    """The module's output in the kernels' layout: NHWC when it stays spatial."""
    out = module(x)
    if ARCH[name].get("spatialOutput"):
        out = out.permute(0, 2, 3, 1)
    return out.reshape(-1)


def writeSpec(name, path):
    chain = {"kind": "chain", "layers": ARCH[name]["layers"], "accumulate": 0,
             "seed": 1000, "absTol": 1e-3, "relTol": 1e-3}
    with open(path, "w") as fh:
        json.dump({"configs": [chain]}, fh, indent=1)
    return chain


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="demo", choices=sorted(ARCH))
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    module = ARCH[args.model]["module"]()
    module.eval()
    weights = buildWeights(args.model, module)

    torch.manual_seed(99)
    c, h, w = ARCH[args.model]["input"]
    x = torch.randn(1, c, h, w)

    with torch.no_grad():
        want = moduleForward(args.model, module, x)
        got = oracleForward(args.model, weights, x)
    if want.numel() != got.numel():
        raise SystemExit("modelParity: module produced %d values, the spec %d - the graph "
                         "shapes disagree" % (want.numel(), got.numel()))
    translation = (want - got).abs().max().item()

    worst = os.path.join(BENCH_DIR, "..", "..", "build", "mlbench")
    os.makedirs(worst, exist_ok=True)

    report = {"model": args.model, "translationMaxAbs": translation,
              "oracleFloats": int(want.numel()), "gpu": None}
    if translation > 1e-4:
        report["verdict"] = "translation_mismatch"
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print("translation maxAbs %.3e - the spec does not reproduce the module"
                  % translation)
        return 1

    spec_path = os.path.join(worst, "modelParity_%s.json" % args.model)
    writeSpec(args.model, spec_path)
    proc = subprocess.run([sys.executable, ML_BENCH, "--spec", spec_path,
                           "--reps", str(args.reps), "--json"],
                          capture_output=True, text=True, timeout=3600)
    if proc.returncode != 0 or "{" not in proc.stdout:
        report["verdict"] = "gpu_run_failed"
        report["stderr"] = (proc.stderr or proc.stdout)[-800:]
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(report["stderr"])
        return 2

    doc = json.loads(proc.stdout[proc.stdout.index("{"):])
    row = doc["rows"][0]
    report["gpu"] = {"ok": row["ok"], "maxAbs": row["maxAbs"], "maxRel": row["maxRel"],
                     "firstBad": row["firstBad"], "medianMs": row["medianMs"],
                     "device": doc["settings"]["device"]}
    report["verdict"] = "parity" if row["ok"] else "kernel_mismatch"
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print("%-8s translation maxAbs %.3e (%d floats) | %s kernels maxAbs %.3e, "
              "firstBad %d | %s"
              % (args.model, translation, report["oracleFloats"],
                 report["gpu"]["device"], row["maxAbs"], row["firstBad"],
                 "PARITY" if row["ok"] else "MISMATCH"))
    return 0 if row["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
