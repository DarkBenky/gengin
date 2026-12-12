#!/usr/bin/env python3
"""PyTorch oracle for the generated OpenCL kernels.

    reference.py --configs build/mlbench/configs.json --data build/mlbench/data

For every config in the list it writes float32 binaries into <data>/<id>/:

    in.bin    layer input            [inFloats]
    w.bin     weights (conv/dense)   [out][k][k][in] / [out][in]
    b.bin     bias                   [out]
    prev.bin  only when accumulate=1 [outFloats]
    ref.bin   expected output        [outFloats]

Everything is seeded per config, so the C bench compares against exactly the same
numbers the model would see on any machine.  Chains are evaluated layer by layer
(the bench runs the same sequence through the generated forwards).
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F


def activation(t, kind):
    if kind == 1:
        return torch.sigmoid(t)
    if kind == 2:
        return torch.tanh(t)
    if kind == 3:
        return t
    if kind == 4:
        return t * torch.sigmoid(t)
    if kind == 5:
        return 0.5 * t * (1.0 + torch.erf(t * 0.7071067811865476))
    return torch.clamp(t, min=0.0)


def conv_forward(x, w, b, params, act):
    """x: [H,W,C] weights: [N,K,K,C] (generator layout) -> [H,W,N]"""
    size = params["filterSize"]
    pad = size // 2
    x_t = x.permute(2, 0, 1).unsqueeze(0)                    # [1,C,H,W]
    w_t = w.permute(0, 3, 1, 2).contiguous()                 # [N,C,K,K]
    y = F.conv2d(x_t, w_t, b, padding=pad)
    return activation(y.squeeze(0).permute(1, 2, 0), act)     # [H,W,N]


def pool_forward(x, params):
    size = params["poolSize"]
    x_t = x.permute(2, 0, 1).unsqueeze(0)
    y = F.max_pool2d(x_t, size)
    return y.squeeze(0).permute(1, 2, 0)


def avg_pool_forward(x, params):
    """Non-overlapping mean pool: stride == kernel, no padding."""
    size = params["poolSize"]
    x_t = x.permute(2, 0, 1).unsqueeze(0)
    y = F.avg_pool2d(x_t, size)
    return y.squeeze(0).permute(1, 2, 0)


def pixel_shuffle_forward(x, params):
    """torch.nn.PixelShuffle(r) on a channels-last tensor: [H,W,C*r^2] -> [H*r,W*r,C]."""
    r = params["upscale"]
    c = params["channels"]
    x_t = (x.view(params["height"], params["width"], c * r * r)
           .permute(2, 0, 1).unsqueeze(0).contiguous())
    y = F.pixel_shuffle(x_t, r)
    return y.squeeze(0).permute(1, 2, 0).reshape(-1)


def bilinear_forward(x, params):
    """F.interpolate(mode="bilinear", align_corners=false): [H,W,C] -> [H*r,W*r,C]."""
    r = params["upscale"]
    c = params["channels"]
    x_t = (x.view(params["height"], params["width"], c)
           .permute(2, 0, 1).unsqueeze(0).contiguous())
    y = F.interpolate(x_t, scale_factor=r, mode="bilinear")
    return y.squeeze(0).permute(1, 2, 0).reshape(-1)


def dense_forward(x, w, b, act):
    return activation(w @ x + b, act)


def dense_rows_forward(x, w, b, params, act):
    """x: [rows, in] -> [rows, out]; one weight matrix shared by every row."""
    return activation(x.view(params["rows"], params["inputFloats"]) @ w.t() + b, act)


def embedding_forward(indices, table, params):
    """[count] int32 indices -> [count, dim] rows gathered from [vocab, dim]."""
    return F.embedding(indices.view(params["count"]).long(), table).reshape(-1)


def layer_norm_forward(x, gamma, beta, params):
    """F.layer_norm over the last axis: [rows, dim] with per-dimension affine."""
    rows, dim = params["rows"], params["dim"]
    return F.layer_norm(x.view(rows, dim), (dim,), gamma, beta,
                        float(params.get("eps", 1e-5)))


def affine_forward(x, scale, shift, params):
    """x * scale + shift per dimension: what F.batch_norm folds to at inference."""
    rows, dim = params["rows"], params["dim"]
    return x.view(rows, dim) * scale + shift


def global_avg_forward(x, params):
    """mean over the whole map per channel: [H, W, C] -> [C]."""
    h, w, c = params["height"], params["width"], params["channels"]
    return x.view(h, w, c).mean(dim=(0, 1))


def attention_forward(q, keys, values, params):
    """Scaled dot-product attention: softmax(q k^T / sqrt(dim)) v, one sequence.

    `causal` masks keys s > r, i.e. the same upper-triangular mask the kernel gets
    at generation time.
    """
    rows, dim = params["rows"], params["dim"]
    q_t = q.view(rows, dim)
    scores = (q_t @ keys.t()) / (float(dim) ** 0.5)
    if params.get("causal"):
        mask = torch.triu(torch.ones(rows, rows, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores, dim=1) @ values


def softmax_forward(x):
    return torch.softmax(x, dim=0)


def softmax_rows_forward(x, params):
    """[rows, count] -> [rows, count], normalized along dim=1."""
    return torch.softmax(x.view(params["rows"], params["count"]), dim=1).reshape(-1)


def run_layer(layer, x, weights, bias):
    """Returns the layer output as a flat float32 tensor (accumulate is added by the caller)."""
    kind = layer["kind"]
    params = layer.get("params") or {}
    act = layer.get("activation", 0)
    if kind == "conv":
        return conv_forward(x.view(params["height"], params["width"], params["channels"]),
                            weights, bias, params, act).reshape(-1)
    if kind == "pool":
        return pool_forward(x.view(params["height"], params["width"], params["channels"]),
                            params).reshape(-1)
    if kind == "avgpool":
        return avg_pool_forward(x.view(params["height"], params["width"], params["channels"]),
                                params).reshape(-1)
    if kind == "dense":
        return dense_forward(x, weights, bias, act)
    if kind == "denseRows":
        return dense_rows_forward(x, weights, bias, params, act).reshape(-1)
    if kind == "embedding":
        return embedding_forward(x, weights, params)
    if kind == "layernorm":
        return layer_norm_forward(x, weights, bias, params).reshape(-1)
    if kind == "affine":
        return affine_forward(x, weights, bias, params).reshape(-1)
    if kind == "globalavg":
        return global_avg_forward(x, params)
    if kind == "attention":
        return attention_forward(x, weights, bias, params).reshape(-1)
    if kind == "softmax":
        return softmax_forward(x)
    if kind == "softmaxRows":
        return softmax_rows_forward(x, params)
    if kind == "shuffle":
        return pixel_shuffle_forward(x, params)
    if kind == "bilinear":
        return bilinear_forward(x, params)
    raise ValueError(f"unknown layer kind {kind!r}")


def write_bin(path, tensor):
    """Raw little-endian bytes; int32 tensors stay int32 (embedding indices)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    raw = tensor if tensor.dtype == torch.int32 else tensor.detach().to(torch.float32)
    with open(path, "wb") as fh:
        fh.write(raw.contiguous().numpy().tobytes())


def make_input(kind, params, gen):
    """Random input for a layer, scaled by params['inputScale'] when present."""
    scale = float(params.get("inputScale", 1.0))
    if kind == "embedding":
        # int32 indices; build_config writes their raw bytes into in.bin, and the
        # C bench uploads that file verbatim, so the kernel sees real int32 values.
        return torch.randint(0, params["vocab"], (params["count"],), generator=gen,
                             dtype=torch.int32)
    if kind == "dense":
        count = params["inputFloats"]
    elif kind == "denseRows":
        count = params["rows"] * params["inputFloats"]
    elif kind == "softmax":
        count = params["count"]
    elif kind == "softmaxRows":
        count = params["rows"] * params["count"]
    elif kind == "layernorm":
        count = params["rows"] * params["dim"]
    elif kind == "affine":
        count = params["rows"] * params["dim"]
    elif kind == "attention":
        count = params["rows"] * params["dim"]
    elif kind == "shuffle":
        count = (params["width"] * params["height"] * params["channels"] *
                 params["upscale"] ** 2)
    else:
        count = params["width"] * params["height"] * params["channels"]
    return torch.randn(count, generator=gen, dtype=torch.float32) * scale


def make_weights(kind, params, gen):
    """(weights, bias) in the generator's layout, or (None, None) when weightless."""
    if kind == "conv":
        n, k, c = params["filters"], params["filterSize"], params["channels"]
        return (torch.randn(n, k, k, c, generator=gen, dtype=torch.float32) * 0.2,
                torch.randn(n, generator=gen, dtype=torch.float32) * 0.1)
    if kind in ("dense", "denseRows"):
        return (torch.randn(params["outputFloats"], params["inputFloats"], generator=gen,
                            dtype=torch.float32) * 0.1,
                torch.randn(params["outputFloats"], generator=gen, dtype=torch.float32) * 0.1)
    if kind == "embedding":
        return (torch.randn(params["vocab"], params["dim"], generator=gen,
                            dtype=torch.float32) * 0.1,
                None)
    if kind == "layernorm":
        # torch's defaults are ones/zeros; perturb both so the affine path matters.
        return (1.0 + torch.randn(params["dim"], generator=gen, dtype=torch.float32) * 0.1,
                torch.randn(params["dim"], generator=gen, dtype=torch.float32) * 0.1)
    if kind == "affine":
        # a folded BatchNorm's scale sits near 1 and its shift near 0
        return (1.0 + torch.randn(params["dim"], generator=gen, dtype=torch.float32) * 0.2,
                torch.randn(params["dim"], generator=gen, dtype=torch.float32) * 0.2)
    if kind == "attention":
        # keys ride in w.bin and values in b.bin: the layer has three inputs and
        # the shim only has slots for an input, a weight array and a bias array.
        shape = (params["rows"], params["dim"])
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5,
                torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5)
    return None, None


def build_config(cfg, data_root):
    """Write input/weights/prev/reference binaries for one config."""
    gen = torch.Generator(device="cpu").manual_seed(int(cfg.get("seed", 1)))
    layers = cfg.get("layers") or [dict(cfg)]
    single = len(layers) == 1
    out_dir = os.path.join(data_root, cfg["id"].replace(":", "_"))
    os.makedirs(out_dir, exist_ok=True)

    state = None
    flat_out = None
    first_in_floats = 0
    for index, layer in enumerate(layers):
        kind = layer["kind"]
        params = layer.get("params") or {}
        weights, bias = make_weights(kind, params, gen)
        if index == 0:
            state = make_input(kind, params, gen)
            first_in_floats = int(state.numel())
            write_bin(os.path.join(out_dir, "in.bin"), state)
        if weights is not None:
            suffix = "" if single else str(index)
            write_bin(os.path.join(out_dir, f"w{suffix}.bin"), weights)
            if bias is not None:
                write_bin(os.path.join(out_dir, f"b{suffix}.bin"), bias)

        out = run_layer(layer, state, weights, bias)
        if index + 1 < len(layers):
            state = out
            continue
        if cfg.get("accumulate"):
            prev = torch.randn(out.numel(), generator=gen, dtype=torch.float32)
            write_bin(os.path.join(out_dir, "prev.bin"), prev)
            out = prev + out
        write_bin(os.path.join(out_dir, "ref.bin"), out)
        flat_out = out

    return {"id": cfg["id"], "layers": len(layers),
            "inFloats": first_in_floats, "outFloats": int(flat_out.numel()),
            "dir": out_dir}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    with open(args.configs) as fh:
        specs = json.load(fh)
    torch.manual_seed(0)
    summary = [build_config(cfg, args.data) for cfg in specs]
    print(json.dumps({"written": len(summary), "configs": summary}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
