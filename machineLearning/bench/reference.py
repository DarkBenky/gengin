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


def batch_of(params):
    """Samples per call; batch is the outermost axis of every layer."""
    return int(params.get("batch", 1))


def conv_forward(x, w, b, params, act):
    """x: [B,H,W,C] weights: [N,K,K,C] (generator layout) -> [B,H,W,N]"""
    size = params["filterSize"]
    pad = size // 2
    n = batch_of(params)
    x_t = x.view(n, params["height"], params["width"], params["channels"])
    x_t = x_t.permute(0, 3, 1, 2)                            # [B,C,H,W]
    w_t = w.permute(0, 3, 1, 2).contiguous()                 # [N,C,K,K]
    y = F.conv2d(x_t, w_t, b, padding=pad)
    return activation(y.permute(0, 2, 3, 1), act)            # [B,H,W,N]


def pool_forward(x, params):
    size = params["poolSize"]
    n = batch_of(params)
    x_t = x.view(n, params["height"], params["width"], params["channels"]).permute(0, 3, 1, 2)
    y = F.max_pool2d(x_t, size)
    return y.permute(0, 2, 3, 1)


def avg_pool_forward(x, params):
    """Non-overlapping mean pool: stride == kernel, no padding."""
    size = params["poolSize"]
    n = batch_of(params)
    x_t = x.view(n, params["height"], params["width"], params["channels"]).permute(0, 3, 1, 2)
    y = F.avg_pool2d(x_t, size)
    return y.permute(0, 2, 3, 1)


def pixel_shuffle_forward(x, params):
    """torch.nn.PixelShuffle(r) on a channels-last tensor: [B,H,W,C*r^2] -> [B,H*r,W*r,C]."""
    r = params["upscale"]
    c = params["channels"]
    n = batch_of(params)
    x_t = (x.view(n, params["height"], params["width"], c * r * r)
           .permute(0, 3, 1, 2).contiguous())
    y = F.pixel_shuffle(x_t, r)
    return y.permute(0, 2, 3, 1).reshape(-1)


def bilinear_forward(x, params):
    """F.interpolate(mode="bilinear", align_corners=false): [B,H,W,C] -> [B,H*r,W*r,C]."""
    r = params["upscale"]
    c = params["channels"]
    n = batch_of(params)
    x_t = (x.view(n, params["height"], params["width"], c)
           .permute(0, 3, 1, 2).contiguous())
    y = F.interpolate(x_t, scale_factor=r, mode="bilinear")
    return y.permute(0, 2, 3, 1).reshape(-1)


def dense_forward(x, w, b, params, act):
    return activation(x.view(batch_of(params), params["inputFloats"]) @ w.t() + b, act)


def dense_rows_forward(x, w, b, params, act):
    """x: [batch*rows, in] -> [batch*rows, out]; one weight matrix shared by every row."""
    rows = params["rows"] * batch_of(params)
    return activation(x.view(rows, params["inputFloats"]) @ w.t() + b, act)


def embedding_forward(indices, table, params):
    """[batch*count] int32 indices -> [batch*count, dim] rows gathered from [vocab, dim]."""
    count = params["count"] * batch_of(params)
    return F.embedding(indices.view(count).long(), table).reshape(-1)


def layer_norm_forward(x, gamma, beta, params):
    """F.layer_norm over the last axis: [batch*rows, dim] with per-dimension affine."""
    rows, dim = params["rows"] * batch_of(params), params["dim"]
    return F.layer_norm(x.view(rows, dim), (dim,), gamma, beta,
                        float(params.get("eps", 1e-5)))


def affine_forward(x, scale, shift, params):
    """x * scale + shift per dimension: what F.batch_norm folds to at inference."""
    rows, dim = params["rows"] * batch_of(params), params["dim"]
    return x.view(rows, dim) * scale + shift


def global_avg_forward(x, params):
    """mean over the whole map per channel: [B, H, W, C] -> [B, C]."""
    n, h, w, c = batch_of(params), params["height"], params["width"], params["channels"]
    return x.view(n, h, w, c).mean(dim=(1, 2))


def attention_forward(q, keys, values, params):
    """Scaled dot-product attention: softmax(q k^T / sqrt(dim)) v, B sequences.

    Keys and values are per batch sample like every other layer input; `causal`
    masks keys s > r, the same upper-triangular mask the kernel gets at generation
    time.
    """
    rows, dim = params["rows"], params["dim"]
    n = batch_of(params)
    q_t = q.view(n, rows, dim)
    k_t = keys.view(n, rows, dim)
    v_t = values.view(n, rows, dim)
    scores = torch.matmul(q_t, k_t.transpose(1, 2)) / (float(dim) ** 0.5)
    if params.get("causal"):
        mask = torch.triu(torch.ones(rows, rows, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=2), v_t)


def softmax_forward(x, params):
    return torch.softmax(x.view(batch_of(params), params["count"]), dim=1).reshape(-1)


def softmax_rows_forward(x, params):
    """[batch*rows, count] -> [batch*rows, count], normalized along dim=1."""
    rows = params["rows"] * batch_of(params)
    return torch.softmax(x.view(rows, params["count"]), dim=1).reshape(-1)


def run_layer(layer, x, weights, bias):
    """Returns the layer output as a flat float32 tensor (accumulate is added by the caller)."""
    kind = layer["kind"]
    params = layer.get("params") or {}
    act = layer.get("activation", 0)
    if kind == "conv":
        return conv_forward(x, weights, bias, params, act).reshape(-1)
    if kind == "pool":
        return pool_forward(x, params).reshape(-1)
    if kind == "avgpool":
        return avg_pool_forward(x, params).reshape(-1)
    if kind == "dense":
        return dense_forward(x, weights, bias, params, act)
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
        return softmax_forward(x, params)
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
    n = batch_of(params)
    if kind == "embedding":
        # int32 indices; build_config writes their raw bytes into in.bin, and the
        # C bench uploads that file verbatim, so the kernel sees real int32 values.
        return torch.randint(0, params["vocab"], (params["count"] * n,), generator=gen,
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
    return torch.randn(count * n, generator=gen, dtype=torch.float32) * scale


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
        shape = (params["rows"] * batch_of(params), params["dim"])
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
