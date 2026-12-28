#!/usr/bin/env python3

import argparse
import json
import re
import sys
from pathlib import Path

KERNEL_FILE = Path(__file__).resolve().parent / "ccnKernel2d.cl"
C_HEADER_FILE = Path(__file__).resolve().parent / "kernelGen.h"
CORE_END_MARKER = "#endif // KERNELGEN_H"

# Preamble written by --fresh: lets a bench generate a complete, self-contained
# header/kernel pair into scratch paths instead of appending to the tracked ones.
# Keep in sync with the tracked ccnKernel2d.cl / kernelGen.h preamble.
SKELETON_CL = """enum ActivationFunction {
    ReLU,
    Sigmoid,
    Tanh,
    None,
    SiLU,
    GELU,
};
"""

SKELETON_H = """#ifndef KERNELGEN_H
#define KERNELGEN_H

#include "../render/gpu/format.h" // CL_Context, CL_Pipeline, CL_Buffer, CL_SetArg*, CL_Dispatch2D

typedef enum { KGEN_RELU = 0, KGEN_SIGMOID = 1, KGEN_TANH = 2, KGEN_NONE = 3, KGEN_SILU = 4, KGEN_GELU = 5 } KGenActivation; // mirrors the enum in ccnKernel2d.cl

typedef struct {
	CL_Pipeline pip;
	CL_Buffer weights;    // N*F*F*C floats
	CL_Buffer inputBuf;   // scratch for the host-array _Run path
	CL_Buffer outputBuf;
	float *hostWeights;   // owned CPU copy, kept in sync by SetWeights/Mutate
	CL_Buffer bias;       // N floats (one per filter)
	int width;
	int height;
	int channels;
	int filterSize;
	size_t localX;
	size_t localY;
} KGenConvLayer;

typedef struct {
	CL_Pipeline pip;
	CL_Buffer inputBuf;
	CL_Buffer outputBuf;
	int width;
	int height;
	int channels;
	int poolSize;
	int outWidth;
	int outHeight;
	size_t localX;
	size_t localY;
} KGenPoolLayer;

typedef struct {
	CL_Pipeline pip;
	CL_Buffer weights;    // OUT*IN floats
	CL_Buffer bias;       // OUT floats
	CL_Buffer inputBuf;
	CL_Buffer outputBuf;
	float *hostWeights;
	int inputFloats;
	int outputFloats;
	size_t local;
} KGenDenseLayer;

typedef struct {
	CL_Pipeline pip;
	CL_Buffer inputBuf;
	CL_Buffer outputBuf;
	int count;
} KGenSoftmaxLayer;

// PixelShuffle has its own block (see generateCPixelShuffle): it is emitted with
// the kernels so the same text can be appended to an existing header, guarded so
// the struct is defined exactly once either way.
#ifndef KGEN_PIXELSHUFFLE_LAYER_DEFINED
#define KGEN_PIXELSHUFFLE_LAYER_DEFINED
typedef struct {
	CL_Pipeline pip;
	CL_Buffer inputBuf;
	CL_Buffer outputBuf;
	int width;        // input width (output width = width * upscale)
	int height;       // input height (output height = height * upscale)
	int channels;     // output channels (input channels = channels * upscale^2)
	int upscale;
	int outWidth;
	int outHeight;
	size_t localX;
	size_t localY;
} KGenPixelShuffleLayer;
#endif

#ifndef KGEN_BILINEAR_LAYER_DEFINED
#define KGEN_BILINEAR_LAYER_DEFINED
typedef struct {
	CL_Pipeline pip;
	CL_Buffer inputBuf;
	CL_Buffer outputBuf;
	int width;        // input width (output width = width * upscale)
	int height;       // input height (output height = height * upscale)
	int channels;     // channels (same in and out)
	int upscale;
	int outWidth;
	int outHeight;
	size_t localX;
	size_t localY;
} KGenBilinearLayer;
#endif

static inline void KGen_MutateWeights(float *weights, int count, float amount) {
	for (int i = 0; i < count; i++)
		weights[i] += amount * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);
}
"""

_QUIET = False

# One case per ActivationFunction value; every activation-bearing kernel body emits
# this exact switch so a new activation cannot exist in only some of them.
ACTIVATION_CASES = (
    "case ReLU:    value = max(sum, 0.0f); break;",
    "case Sigmoid: value = 1.0f / (1.0f + exp(-sum)); break;",
    "case Tanh:    value = tanh(sum); break;",
    "case SiLU:    value = sum / (1.0f + exp(-sum)); break;",
    "case GELU:    value = 0.5f * sum * (1.0f + erf(sum * 0.70710678f)); break;",
    "case None:    value = sum; break;",
)


def activationCases(indent):
    return [indent + line for line in ACTIVATION_CASES]


def announce(message):
    if not _QUIET:
        print(message)


# Batch is compile-time: a batched layer gets its own kernel and helper names
# (`_b{B}` / `_B{B}`) and batch 1 stays byte-identical to the unbatched output.
def batchMark(batch):
    return "" if batch == 1 else f"_b{batch}"


def batchTag(batch):
    return "" if batch == 1 else f"_B{batch}"


def writeSkeleton(cl_path, hdr_path):
    """Write the shared preamble into scratch output paths (see --fresh)."""
    for path in (cl_path, hdr_path):
        parent = path.parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
    cl_path.write_text(SKELETON_CL)
    hdr_path.write_text(SKELETON_H + "\n" + CORE_END_MARKER + "\n")


def kernelName(width, height, channels, filterSize, filters=1, batch=1):
    base = f"cnn2dFilter_w{width}_h{height}_c{channels}_f{filterSize}"
    return (base if filters == 1 else f"{base}_n{filters}") + batchMark(batch)


def offsetTerm(var, delta):
    if delta == 0:
        return var
    op = "+" if delta > 0 else "-"
    return f"({var} {op} {abs(delta)})"


def tapGuard(dy, dx, width, height):
    conds = []
    if dy < 0:
        conds.append(f"y >= {-dy}")
    elif dy > 0:
        conds.append(f"y < {height - dy}")
    if dx < 0:
        conds.append(f"x >= {-dx}")
    elif dx > 0:
        conds.append(f"x < {width - dx}")
    return " && ".join(conds)


# Conv generation-time plan.  Historically the emitted kernel was exactly one
# work item per output pixel, which leaves the GPU almost idle on the small
# feature maps this suite is full of (14x14x32 = 196 threads on an 82-SM part).
# The plan therefore has two knobs, both resolved at generation time:
#   * `perItem` filters are accumulated in registers per work item, so a tap's
#     input value is loaded once and reused across all of them instead of being
#     re-read (and re-guarded) once per filter;
#   * when the image alone cannot fill the device, `groups` filter blocks are
#     spread over global_id(0) (`x + width * group`), multiplying the thread
#     count by `groups`.
CONV_SPLIT_TARGET = 16384   # work items we would like in flight
CONV_SPLIT_FLOOR = 2560     # below this many work items the per-item floor starves the device
CONV_MIN_PER_ITEM = 4       # never block fewer filters than this
CONV_MAX_PER_ITEM = 16      # register budget for the accumulator array
CONV_WIDE_PIXELS = 16384    # from this map size up a doubled filter block still fills the device
CONV_MAX_WIDE_PER_ITEM = 32
CONV_BLOCK_COLUMNS = 8      # output columns a work item may accumulate
CONV_BLOCK_BUDGET = 32      # accumulators per work item (filters x columns)
CONV_BLOCK_LOCAL_X = 32     # work-group shape of the column-blocked body
CONV_BLOCK_LOCAL_Y = 4


def convBlockX(width, channels, filterSize, filters, perItem):
    """Output columns per work item for the register-blocked conv body, or 1.

    A work item streams `perItem` filters x k*k x channels weights and spends
    every load on one output, so the weight loads per output stay at `k*k *
    channels` however the filters are blocked.  Accumulating `blockX` adjacent
    columns amortizes one weight load (and the input load beside it) over
    `blockX` outputs.  The columns pay before the filters do: 8 columns x 4
    filters beats the even 4 x 4 split by 27-30% once the work group is widened
    to match (see generateC), and 32 accumulators still fit without spilling.

    Only the scalar body gets the columns: it keeps one register per
    accumulator, where the float4 body already spends four on each of its
    `perItem` accumulators and spills when the columns are added.
    """
    if filterSize != 3 or (channels % 4) == 0:
        return 1
    if filters < 2 * CONV_MIN_PER_ITEM or perItem < 2 * CONV_MIN_PER_ITEM:
        return 1
    blockX = min(CONV_BLOCK_COLUMNS, perItem)
    while blockX > 1 and width % blockX:
        blockX //= 2
    return blockX

# Staged plan.  On a wide-channel conv the per-work-item weight stream is the
# whole cost: `perItem` filters x k*k taps x channels is 147 KB at C=256, which
# no L1 holds, so every weight load goes to L2 and the kernel runs at a third of
# its FMA rate.  When one tap's weights fit in __local the work group loads them
# once and shares them, which turns that stream into a compute-bound kernel.
CONV_STAGE_QUADS_MIN = 16   # channels >= 64: a thinner tile is not worth a barrier
CONV_STAGE_QUADS_NARROW = 4  # channels >= 16, only once the weight stream outgrows the caches
CONV_STAGE_WEIGHT_MIN = 128 << 20  # weight bytes one call re-reads before staging pays
CONV_STAGE_TILE_MAX = 2048  # float4 of weights staged per tap (32 KB)
CONV_STAGE_BLOCK_X = 64
CONV_STAGE_BLOCK_Y = 2
CONV_STAGE_GROUP_MIN = 32   # a group this small cannot feed a whole tile
CONV_STAGE_COLUMNS = 2      # output pixels sharing one staged weight load
CONV_STAGE_ACCUM_MAX = 32   # float4 accumulators per work item, columns included
CONV_STAGE_COLUMN_MIN = 64  # narrower images leave the halved x-block short of lanes


def stagedConvPlan(width, height, channels, filterSize, filters, perItem):
    """(perItem, groups, blockX, blockY, perThread, columns) for the __local body, or None.

    Only a float4-aligned channel count and k >= 3 are staged: the tile has to be
    shared by enough work items to pay for the two barriers per tap, and the
    per-thread staging slice has to divide evenly (see generateKernelStaged).
    A narrow tile pays only on a map big enough that the direct body's per-output
    weight re-reads stop hitting L1, so below CONV_STAGE_QUADS_MIN the plan is
    gated on that re-read volume instead.
    `perItem` stays the direct body's so the two plans put the same number of
    work items in flight.
    """
    if filterSize < 3 or channels % 4:
        return None
    quads = channels // 4
    if quads < CONV_STAGE_QUADS_NARROW:
        return None
    if (quads < CONV_STAGE_QUADS_MIN
            and (width * height * filters * filterSize * filterSize * channels * 4
                 < CONV_STAGE_WEIGHT_MIN)):
        return None
    tile = perItem * quads
    if tile > CONV_STAGE_TILE_MAX:
        return None
    columns = 1
    if (quads >= 2 * CONV_STAGE_QUADS_MIN and width >= CONV_STAGE_COLUMN_MIN
            and width % CONV_STAGE_COLUMNS == 0
            and perItem * CONV_STAGE_COLUMNS <= CONV_STAGE_ACCUM_MAX):
        columns = CONV_STAGE_COLUMNS
    span = width // columns
    blockX = CONV_STAGE_BLOCK_X if span >= CONV_STAGE_BLOCK_X else -(-span // 32) * 32
    blockY = CONV_STAGE_BLOCK_Y
    while blockY > 1 and tile % (blockX * blockY):
        blockY //= 2
    while blockX > CONV_STAGE_GROUP_MIN and tile % (blockX * blockY):
        blockX //= 2
    threads = blockX * blockY
    if tile % threads:
        return None
    return (perItem, -(-filters // perItem), blockX, blockY, tile // threads, columns)


CONV_TILE_BLOCK_X = 16
CONV_TILE_BLOCK_Y = 8       # 16x8 = 128 lanes, the narrowest group that fills an SM
CONV_TILE_COLUMNS = 2       # output pixels sharing one staged weight load
CONV_TILE_SLICE = 4         # channel quads staged per pass
CONV_TILE_LOCAL_MAX = 3072  # float4 of __local one block may take (48 KB on this driver)
CONV_TILE_GROUPS_MIN = 32   # below this the tile's halo re-reads outweigh the shared loads
CONV_TILE_BLOCKS_MIN = 96   # work groups that fill the device: 3 blocks per SM here
CONV_TILE_SPLIT_PIXELS = 1024  # below this map size a narrower tile costs more halo than it buys
CONV_TILE_OCCUPANCY_QUADS = 64  # where 32 float4 accumulators cap occupancy, a thinner block buys waves
CONV_TILE_OCCUPANCY_PIXELS = 4096  # 209 registers cap the 16-filter block at 2/SM; 8 filters fit 3 from a 64x64 map up


def tiledConvPlan(width, height, channels, filterSize, filters, perItem):
    """(perItem, groups, blockX, blockY, columns, sliceQuads, tilePixels) for the tiled body, or None.

    Staging the input quad-major is what makes a warp's input reads run along
    pixels instead of down a `channels`-float stride; both tiles then have to
    fit in one block's __local, which caps the slice, and the tile's halo caps
    how few work groups are still worth having.
    """
    if filterSize < 3 or channels % 4:
        return None
    quads = channels // 4
    if quads < CONV_STAGE_QUADS_NARROW:
        return None
    if width % CONV_TILE_COLUMNS or width < CONV_TILE_COLUMNS * CONV_TILE_BLOCK_X:
        return None
    perItem = min(perItem, CONV_MAX_PER_ITEM)
    if quads >= CONV_TILE_OCCUPANCY_QUADS and width * height >= CONV_TILE_OCCUPANCY_PIXELS:
        perItem = min(perItem, CONV_MAX_PER_ITEM // 2)
    pad = filterSize // 2
    tilePixels = (CONV_TILE_BLOCK_X * CONV_TILE_COLUMNS + 2 * pad + 2) * (CONV_TILE_BLOCK_Y + 2 * pad)
    planeBlocks = (-(-width // (CONV_TILE_COLUMNS * CONV_TILE_BLOCK_X))
                   * -(-height // CONV_TILE_BLOCK_Y))
    # A thin filter block leaves too few groups to fill the device; a narrower
    # one buys waves of parallelism the wider register block cannot pay for.
    if width * height >= CONV_TILE_SPLIT_PIXELS:
        for candidate in (CONV_MAX_PER_ITEM // 2, CONV_MIN_PER_ITEM):
            if perItem <= candidate or planeBlocks * -(-filters // perItem) >= CONV_TILE_BLOCKS_MIN:
                break
            perItem = candidate
    # A full 16-filter block on a narrow tile stages its whole weight set for
    # one slice; the staged body's per-tap reads stay L1-resident and win.
    if filterSize == 3 and quads < CONV_STAGE_QUADS_MIN and perItem > CONV_MAX_PER_ITEM // 2:
        return None
    sliceQuads = min(CONV_TILE_SLICE, quads)
    while sliceQuads and (tilePixels + perItem * filterSize * filterSize) * sliceQuads > CONV_TILE_LOCAL_MAX:
        sliceQuads //= 2
    if not sliceQuads or quads % sliceQuads:
        return None
    groups = -(-filters // perItem)                    # ceil
    blocks = planeBlocks * groups
    if blocks < CONV_TILE_GROUPS_MIN:
        return None
    return (perItem, groups, CONV_TILE_BLOCK_X, CONV_TILE_BLOCK_Y,
            CONV_TILE_COLUMNS, sliceQuads, tilePixels)


def convPlan(width, height, channels, filterSize, filters):
    """(groups, perItem, blockX, vectorized, channelQuads) for one conv config."""
    vectorized = (channels % 4) == 0
    quads = channels // 4
    if filters <= 1:
        return 1, 1, 1, vectorized, quads
    want = max(1, CONV_SPLIT_TARGET // max(1, width * height))
    want = min(want, filters)
    perItem = -(-filters // want)                      # ceil
    staged = vectorized and filterSize == 3 and quads >= CONV_STAGE_QUADS_MIN
    perItem = min(perItem, CONV_MAX_WIDE_PER_ITEM if staged and width * height >= CONV_WIDE_PIXELS
                  else CONV_MAX_PER_ITEM)
    perItem = max(CONV_MIN_PER_ITEM, perItem)
    perItem = min(perItem, filters)
    groups = -(-filters // perItem)                    # ceil
    # The floor above buys tap amortisation at the cost of grid width: it caps
    # the plan at `groups` rows per pixel, which on a small image is next to
    # nothing to run (a 14x14 map with 8 groups is 49 warps on a 30-SM part).
    # Below ~2.5k items the idle SMs cost more than the extra tap re-reads a
    # per-filter split buys (14x14x16->32 -32%, 28x28x1->16 at 3136 +10%).
    if width * height * groups < CONV_SPLIT_FLOOR:
        perItem = 1
        groups = filters
    blockX = convBlockX(width, channels, filterSize, filters, perItem)
    if blockX > 1:
        perItem = max(1, CONV_BLOCK_BUDGET // blockX)  # columns share the same budget
        groups = -(-filters // perItem)                # ceil
    return groups, perItem, blockX, vectorized, quads

# Row-blocked plan.  The direct body walks output taps, so a work item reads
# `filterSize` input rows per output row.  Walking input rows instead reads
# `rows + filterSize - 1` input rows for `rows` output rows, which at a tall
# filter cuts the input stream several-fold; the weight stream is unchanged, so
# the win is only as large as the input stream is.  The cost is `rows`
# accumulator sets on top of what the filter block already needs, and past a
# couple of filters per item the kernel spills instead.
CONV_ROWS_FILTER_MIN = 5    # a 3x3 halo re-read costs more than one row saves
CONV_ROWS_FILTER_MAX = 2    # more filters per item and the accumulators win
CONV_ROWS_ACCUM_MAX = 16    # float4 accumulators per work item, rows included


def rowBlockedConvPlan(width, height, channels, filterSize, filters, perItem):
    """Output rows one work item accumulates, 1 for the direct body."""
    # `perItem * rows` accumulator sets is the budget that keeps the register
    # count down, and it only leaves room while one work item owns the whole
    # filter block: no filter groups and no column blocks.
    if (channels % 4) != 0 or filters != perItem:
        return 1
    if filters > CONV_ROWS_FILTER_MAX or filterSize < CONV_ROWS_FILTER_MIN:
        return 1
    rows = 1
    while (rows * 2 <= filterSize
           and perItem * rows * 2 <= CONV_ROWS_ACCUM_MAX
           and width * (-(-height // (rows * 2))) >= CONV_SPLIT_TARGET):
        rows *= 2
    return rows


def generateKernelRowBlocked(width, height, channels, filterSize, filters, rows, batch=1):
    """Conv body accumulating `rows` output rows per work item off one input row.

    Each input row the work item loads is multiplied into every output row whose
    filter window covers it, so the input rows and the filter block are read
    `rows + filterSize - 1` times per `rows` outputs instead of
    `rows * filterSize`.  Each accumulator still sees its taps in (row, column)
    order, so the output is bit-identical to the direct body.
    """
    pad = filterSize // 2
    rowStride = width * channels
    planeStride = filterSize * channels
    filterStride = filterSize * filterSize * channels
    quads = channels // 4
    perItem = filters
    name = kernelName(width, height, channels, filterSize, filters, batch)

    def rowGuard(dy):
        if dy < 0:
            return f"y0 >= {-dy}"
        if dy > 0:
            return f"y0 < {height - dy}"
        return ""

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (kernelGen v2, do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} filterSize={filterSize} filters={filters}"
               + (f" batch={batch}" if batch > 1 else ""))
    batchDims = f"{batch}x" if batch > 1 else ""
    out.append(f"// dims: in {batchDims}{width}x{height}x{channels} -> out {batchDims}{width}x{height}x{filters} (output channels = {filters}) | weights [{filters}][{filterSize}][{filterSize}][{channels}] | bias [{filters}]")
    out.append(f"// plan: {perItem} filter(s) x {rows} output rows in registers, float4 channel loads"
               + (", batch over global_id(2)" if batch > 1 else ""))
    out.append("// params: input, filterWeights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* filterWeights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    out.append("    const int x = get_global_id(0);")
    out.append(f"    const int y0 = get_global_id(1) * {rows};")
    out.append(f"    if (x >= {width} || y0 >= {height}) return;")
    if batch > 1:
        out.append(f"    const int bn = get_global_id(2);")
    out.append("")
    inBase = f"bn * {width * height * channels} + " if batch > 1 else ""
    outBase = f"bn * {width * height * filters} + " if batch > 1 else ""

    body = "    "
    for r in range(rows):
        for b in range(perItem):
            out.append(f"{body}float4 a{r}_{b} = (float4)(0.0f);")
    out.append("")

    for r in range(rows + filterSize - 1):
        dy = r - pad
        rowCond = rowGuard(dy)
        out.append(f"{body}// input row {dy}")
        if rowCond:
            out.append(f"{body}if ({rowCond})")
        out.append(f"{body}{{")
        inner = body + "    "
        for i in range(filterSize):
            dx = i - pad
            colCond = tapGuard(0, dx, width, height)
            tapInner = inner
            if colCond:
                out.append(f"{inner}if ({colCond})")
                out.append(f"{inner}{{")
                tapInner = inner + "    "
            base = f"base_{r}_{i}"
            out.append(f"{tapInner}const int {base} = {offsetTerm('y0', dy)} * {rowStride}"
                       f" + {offsetTerm('x', dx)} * {channels};")
            for q in range(quads):
                out.append(f"{tapInner}const float4 v{q} = *(__global const float4*)(input + {inBase}{base} + {4 * q});")
                for rr in range(max(0, r - 2 * pad), min(rows - 1, r) + 1):
                    filterBase = (r - rr) * planeStride + i * channels
                    for b in range(perItem):
                        out.append(f"{tapInner}a{rr}_{b} += v{q} * *(__global const float4*)"
                                   f"(filterWeights + {b * filterStride + filterBase + 4 * q});")
            if colCond:
                out.append(f"{inner}}}")
            out.append("")
        out.append(f"{body}}}")
        out.append("")

    for r in range(rows):
        storeIndent = body + ("    " if r else "")
        if r:
            out.append(f"{body}if (y0 + {r} < {height})")
            out.append(f"{body}{{")
        storeY = "y0" if r == 0 else f"(y0 + {r})"
        for b in range(perItem):
            out.append(f"{storeIndent}{{")
            inner = storeIndent + "    "
            acc = f"(a{r}_{b}.x + a{r}_{b}.y) + (a{r}_{b}.z + a{r}_{b}.w)"
            out.append(f"{inner}float sum = {acc} + bias[{b}];")
            out.append("")
            out.append(f"{inner}float value = sum;")
            out.append(f"{inner}switch (activation)")
            out.append(f"{inner}{{")
            out.extend(activationCases(inner + "    "))
            out.append(f"{inner}}}")
            out.append("")
            out.append(f"{inner}const int idx = {outBase}({storeY} * {width} + x) * {filters} + {b};")
            out.append(f"{inner}output[idx] = accumulate ? output[idx] + value : value;")
            out.append(f"{storeIndent}}}")
        if r:
            out.append(f"{body}}}")
        out.append("")

    out.append("}")
    return "\n".join(out) + "\n"


def generateKernelStaged(width, height, channels, filterSize, filters, perItem,
                         groups, blockX, blockY, perThread, columns):
    """Conv body with one tap's weights staged in __local by the whole group.

    Every work item still accumulates `perItem` filters over `columns` output
    pixels, but it reads the weights from a tile the group loaded once, so the
    group streams a tap's weights from memory once instead of once per warp.
    The accumulation order is the same as the direct body, so the output is
    bit-identical.
    """
    pad = filterSize // 2
    rowStride = width * channels
    planeStride = filterSize * channels
    filterStride = filterSize * filterSize * channels
    quads = channels // 4
    span = width // columns
    name = kernelName(width, height, channels, filterSize, filters)
    blockXCount = -(-span // blockX)
    threads = blockX * blockY
    tile = perItem * quads
    wholeGroup = perItem * groups == filters

    def accName(p, b):
        return f"a{b}" if columns == 1 else f"a{p}_{b}"

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (kernelGen v2, do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} filterSize={filterSize} filters={filters}")
    out.append(f"// dims: in {width}x{height}x{channels} -> out {width}x{height}x{filters} (output channels = {filters}) | weights [{filters}][{filterSize}][{filterSize}][{channels}] | bias [{filters}]")
    plan = (f"// plan: {perItem} filter(s) in registers, {blockX}x{blockY} work group,"
            f" {tile} weight quads staged in __local per tap, {blockXCount} x-block(s) x {groups} filter groups")
    if columns > 1:
        plan += f", {columns} output columns per work item"
    out.append(plan)
    out.append("// params: input, filterWeights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* filterWeights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    out.append(f"    const int bx = get_group_id(0) % {blockXCount};")
    out.append(f"    const int n0 = (get_group_id(0) / {blockXCount}) * {perItem};")
    out.append(f"    const int y0 = get_group_id(1) * {blockY};")
    out.append("    const int tx = get_local_id(0);")
    out.append("    const int ty = get_local_id(1);")
    out.append(f"    const int tid = ty * {blockX} + tx;")
    if columns == 1:
        out.append(f"    const int x = bx * {blockX} + tx;")
    else:
        out.append(f"    const int x = (bx * {blockX} + tx) * {columns};")
    out.append("    const int y = y0 + ty;")
    out.append(f"    const int ok = (x < {width} && y < {height});")
    out.append("")
    out.append(f"    __local float4 weightsLocal[{tile}];")
    out.append("")
    for p in range(columns):
        for b in range(perItem):
            out.append(f"    float4 {accName(p, b)} = (float4)(0.0f);")
    out.append("")

    for j in range(filterSize):
        dy = j - pad
        for i in range(filterSize):
            dx = i - pad
            filterBase = j * planeStride + i * channels
            guard = tapGuard(dy, dx, width, height) if columns == 1 else tapGuard(dy, 0, width, height)
            out.append(f"    // tap ({j}, {i})")
            for t in range(perThread):
                idx = "tid" if t == 0 else f"tid + {t * threads}"
                load = (f"*(__global const float4*)(filterWeights + (n0 + ({idx}) / {quads}) * {filterStride}"
                        f" + {filterBase} + 4 * (({idx}) % {quads}))")
                if not wholeGroup:
                    load = f"(n0 + ({idx}) / {quads} < {filters}) ? {load} : (float4)(0.0f)"
                out.append(f"    weightsLocal[{idx}] = {load};")
            out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
            out.append("")
            out.append(f"    if (ok{(' && ' + guard) if guard else ''})")
            out.append("    {")
            inner = "        "
            for p in range(columns):
                base = f"base_{j}_{i}" if columns == 1 else f"base_{j}_{i}_{p}"
                out.append(f"{inner}const int {base} = {offsetTerm('y', dy)} * {rowStride}"
                           f" + {offsetTerm('x', p + dx)} * {channels};")
            # A real loop over the channel quads: emitted inline per tap this body
            # is already long, and unrolling the quad loop too is 1.3x slower on
            # the wide srnet convs (a 46000-instruction kernel no longer fits).
            out.append(f"{inner}for (int q = 0; q < {quads}; q++)")
            out.append(f"{inner}{{")
            for p in range(columns):
                base = f"base_{j}_{i}" if columns == 1 else f"base_{j}_{i}_{p}"
                vName = "v" if columns == 1 else f"v{p}"
                load = f"*(__global const float4*)(input + {base} + 4 * q)"
                xGuard = "" if columns == 1 else tapGuard(0, p + dx, width, height)
                if xGuard:
                    load = f"({xGuard}) ? {load} : (float4)(0.0f)"
                out.append(f"{inner}    const float4 {vName} = {load};")
            for b in range(perItem):
                for p in range(columns):
                    vName = "v" if columns == 1 else f"v{p}"
                    out.append(f"{inner}    {accName(p, b)} += {vName} * weightsLocal[{b * quads} + q];")
            out.append(f"{inner}}}")
            out.append("    }")
            out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
            out.append("")

    pack = 4 if (filters % 4) == 0 and (perItem % 4) == 0 else 1

    for p in range(columns):
        storeX = "x" if p == 0 else f"x + {p}"
        for first in range(0, perItem, pack):
            cond = "ok" if wholeGroup else f"ok && n0 + {first} < {filters}"
            out.append(f"    if ({cond})")
            out.append("    {")
            inner = "        "
            if pack > 1:
                out.append(f"{inner}float4 value4 = (float4)(0.0f);")
                out.append("")
            for b in range(first, first + pack):
                if pack > 1:
                    out.append(f"{inner}{{")
                    line = inner + "    "
                else:
                    line = inner
                acc = accName(p, b)
                out.append(f"{line}float sum = ({acc}.x + {acc}.y) + ({acc}.z + {acc}.w) + bias[n0 + {b}];")
                out.append("")
                out.append(f"{line}float value = sum;")
                out.append(f"{line}switch (activation)")
                out.append(f"{line}{{")
                out.extend(activationCases(line + "    "))
                out.append(f"{line}}}")
                out.append("")
                if pack > 1:
                    out.append(f"{line}value4.s{b - first} = value;")
                    out.append(f"{inner}}}")
                    out.append("")
                else:
                    out.append(f"{line}const int idx = (y * {width} + {storeX}) * {filters} + n0 + {b};")
                    out.append(f"{line}output[idx] = accumulate ? output[idx] + value : value;")
            if pack > 1:
                out.append(f"{inner}const int idx = (y * {width} + {storeX}) * {filters} + n0 + {first};")
                out.append(f"{inner}*(__global float4*)(output + idx) = accumulate ? *(__global float4*)(output + idx) + value4 : value4;")
            out.append("    }")
            out.append("")

    out.append("}")
    return "\n".join(out) + "\n"


def generateKernelTiled(width, height, channels, filterSize, filters, perItem, groups,
                        blockX, blockY, columns, sliceQuads, tilePixels):
    """Conv body with an input slice and the filter block staged in __local.

    Like the staged body, but the input tile is staged quad-major and read back
    with the lanes running along pixels, and the weights are staged once per
    slice instead of once per tap.
    """
    pad = filterSize // 2
    taps = filterSize * filterSize
    planeStride = filterSize * channels
    filterStride = filterSize * filterSize * channels
    quads = channels // 4
    name = kernelName(width, height, channels, filterSize, filters)
    tileWidth = blockX * columns + 2 * pad + 2
    blockXCount = -(-width // (blockX * columns))
    threads = blockX * blockY
    slices = quads // sliceQuads
    weightTile = perItem * sliceQuads * taps
    wholeGroup = perItem * groups == filters

    def accName(p, b):
        return f"a{b}" if columns == 1 else f"a{p}_{b}"

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (kernelGen v2, do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} filterSize={filterSize} filters={filters}")
    out.append(f"// dims: in {width}x{height}x{channels} -> out {width}x{height}x{filters} (output channels = {filters}) | weights [{filters}][{filterSize}][{filterSize}][{channels}] | bias [{filters}]")
    out.append(f"// plan: {perItem} filter(s) in registers, {blockX}x{blockY} work group, "
               f"{sliceQuads}-quad input + weight slices in __local, {slices} slice(s), "
               f"{blockXCount} x-block(s) x {groups} filter groups")
    out.append("// params: input, filterWeights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* filterWeights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    out.append(f"    const int bx = get_group_id(0) % {blockXCount};")
    out.append(f"    const int n0 = (get_group_id(0) / {blockXCount}) * {perItem};")
    out.append(f"    const int y0 = get_group_id(1) * {blockY};")
    out.append("    const int tx = get_local_id(0);")
    out.append("    const int ty = get_local_id(1);")
    out.append(f"    const int tid = ty * {blockX} + tx;")
    out.append(f"    const int x0 = bx * {blockX * columns};")
    out.append(f"    const int x = x0 + tx * {columns};")
    out.append("    const int y = y0 + ty;")
    out.append(f"    const int ok = (x < {width} && y < {height});")
    out.append("")
    out.append(f"    __local float4 inputLocal[{sliceQuads * tilePixels}];")
    out.append(f"    __local float4 weightsLocal[{weightTile}];")
    out.append("")
    for p in range(columns):
        for b in range(perItem):
            out.append(f"    float4 {accName(p, b)} = (float4)(0.0f);")
    out.append("")
    out.append(f"    for (int s = 0; s < {slices}; s++)")
    out.append("    {")
    out.append(f"        for (int i = tid; i < {sliceQuads * tilePixels}; i += {threads})")
    out.append("        {")
    # Quad-major staging order: consecutive lanes then cover consecutive quads of
    # one pixel (64 B runs) instead of one quad of 32 pixels strided by `channels`.
    out.append(f"            const int q = i % {sliceQuads};")
    out.append(f"            const int p = i / {sliceQuads};")
    out.append(f"            const int col = p % {tileWidth};")
    out.append(f"            const int row = p / {tileWidth};")
    out.append(f"            const int gx = x0 - {pad} + col;")
    out.append(f"            const int gy = y0 - {pad} + row;")
    out.append(f"            inputLocal[q * {tilePixels} + p] = (gx >= 0 && gx < {width} && gy >= 0 && gy < {height})")
    out.append(f"                ? *(__global const float4*)(input + (gy * {width} + gx) * {channels}"
               f" + 4 * (s * {sliceQuads} + q))")
    out.append("                : (float4)(0.0f);")
    out.append("        }")
    out.append(f"        for (int i = tid; i < {weightTile}; i += {threads})")
    out.append("        {")
    out.append(f"            const int tap = i / {perItem * sliceQuads};")
    out.append(f"            const int r = i - tap * {perItem * sliceQuads};")
    out.append(f"            const int f = r / {sliceQuads};")
    out.append(f"            const int q = r - f * {sliceQuads};")
    load = (f"*(__global const float4*)(filterWeights + (n0 + f) * {filterStride}"
            f" + (tap / {filterSize}) * {planeStride} + (tap % {filterSize}) * {channels}"
            f" + 4 * (s * {sliceQuads} + q))")
    if not wholeGroup:
        load = f"(n0 + f < {filters}) ? {load} : (float4)(0.0f)"
    out.append(f"            weightsLocal[i] = {load};")
    out.append("        }")
    out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("")
    for j in range(filterSize):
        dy = j - pad
        for i in range(filterSize):
            dx = i - pad
            tap = j * filterSize + i
            out.append(f"        // tap ({j}, {i})")
            out.append(f"        {{ const int pTap = (ty + {pad + dy}) * {tileWidth} + tx * {columns} + {pad + dx};")
            out.append(f"        for (int q = 0; q < {sliceQuads}; q++)")
            out.append("        {")
            for p in range(columns):
                out.append(f"            const float4 v{p} = inputLocal[q * {tilePixels} + pTap + {p}];")
            for b in range(perItem):
                for p in range(columns):
                    out.append(f"            {accName(p, b)} += v{p} * weightsLocal[{(tap * perItem + b) * sliceQuads} + q];")
            out.append("        }")
            out.append("        }")
            out.append("")
    out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("    }")
    out.append("")
    pack = 4 if (filters % 4) == 0 and (perItem % 4) == 0 else 1
    for p in range(columns):
        storeX = "x" if p == 0 else f"x + {p}"
        for first in range(0, perItem, pack):
            cond = "ok" if wholeGroup else f"ok && n0 + {first} < {filters}"
            out.append(f"    if ({cond})")
            out.append("    {")
            inner = "        "
            if pack > 1:
                out.append(f"{inner}float4 value4 = (float4)(0.0f);")
                out.append("")
            for b in range(first, first + pack):
                acc = accName(p, b)
                if pack > 1:
                    out.append(f"{inner}{{")
                line = f"{inner}    " if pack > 1 else inner
                out.append(f"{line}float sum = ({acc}.x + {acc}.y) + ({acc}.z + {acc}.w) + bias[n0 + {b}];")
                out.append("")
                out.append(f"{line}float value = sum;")
                out.append(f"{line}switch (activation)")
                out.append(f"{line}{{")
                out.extend(activationCases(line + "    "))
                out.append(f"{line}}}")
                out.append("")
                if pack > 1:
                    out.append(f"{line}value4.s{b - first} = value;")
                    out.append(f"{inner}}}")
                    out.append("")
                else:
                    out.append(f"{line}const int idx = (y * {width} + {storeX}) * {filters} + n0 + {b};")
                    out.append(f"{line}output[idx] = accumulate ? output[idx] + value : value;")
            if pack > 1:
                out.append(f"{inner}const int idx = (y * {width} + {storeX}) * {filters} + n0 + {first};")
                out.append(f"{inner}*(__global float4*)(output + idx) = accumulate ? *(__global float4*)(output + idx) + value4 : value4;")
            out.append("    }")
            out.append("")

    out.append("}")
    return "\n".join(out) + "\n"


def generateKernel(width, height, channels, filterSize, filters=1, batch=1):
    if min(width, height, channels, filterSize, filters, batch) < 1:
        raise ValueError("width, height, channels, filterSize and filters must be >= 1")

    perItem = convPlan(width, height, channels, filterSize, filters)[1]
    # The tiled and staged bodies are single-image; a batched conv that is not
    # row-blocked runs the direct body over a third grid axis instead.
    tiled = None if batch > 1 else tiledConvPlan(width, height, channels, filterSize, filters, perItem)
    if tiled:
        return generateKernelTiled(width, height, channels, filterSize, filters, *tiled)
    staged = None if batch > 1 else stagedConvPlan(width, height, channels, filterSize, filters, perItem)
    if staged:
        return generateKernelStaged(width, height, channels, filterSize, filters, *staged)

    pad = filterSize // 2
    rowStride = width * channels
    planeStride = filterSize * channels
    filterStride = filterSize * filterSize * channels
    name = kernelName(width, height, channels, filterSize, filters, batch)
    groups, perItem, blockX, vec, quads = convPlan(width, height, channels, filterSize, filters)
    rows = rowBlockedConvPlan(width, height, channels, filterSize, filters, perItem)
    if rows > 1:
        return generateKernelRowBlocked(width, height, channels, filterSize, filters, rows, batch)
    inPlane = width * height * channels
    outPlane = width * height * filters
    split = groups > 1
    wholeBlock = perItem == filters          # one block holds every filter
    looped = (not split) and (not wholeBlock)
    guarded = (not wholeBlock) and (filters % perItem) != 0
    ind = "    "

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (kernelGen v2, do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} filterSize={filterSize} filters={filters} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{width}x{height}x{filters} (output channels = {filters}) | weights [{filters}][{filterSize}][{filterSize}][{channels}] | bias [{filters}]")
    plan = f"// plan: {perItem} filter(s) in registers"
    if blockX > 1:
        plan += f", {blockX} output columns per work item"
    if split:
        plan += f", {groups} filter groups over global_id(0)"
    if batch > 1:
        plan += ", batch over global_id(2)"
    plan += ", float4 channel loads" if vec else ", scalar channel loads"
    out.append(plan)
    out.append("// params: input, filterWeights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* filterWeights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    if split:
        out.append("    const int g0 = get_global_id(0);")
        if blockX > 1:
            out.append(f"    const int x = (g0 % {width // blockX}) * {blockX};")
            out.append(f"    const int n0 = (g0 / {width // blockX}) * {perItem};")
        else:
            out.append(f"    const int x = g0 % {width};")
            out.append(f"    const int n0 = (g0 / {width}) * {perItem};")
        out.append("    const int y = get_global_id(1);")
        out.append(f"    if (x >= {width} || y >= {height} || n0 >= {filters}) return;")
    else:
        if blockX > 1:
            out.append(f"    const int x = get_global_id(0) * {blockX};")
        else:
            out.append("    const int x = get_global_id(0);")
        out.append("    const int y = get_global_id(1);")
        out.append(f"    if (x >= {width} || y >= {height}) return;")
    out.append("    const int bn = get_global_id(2);")
    out.append("")

    body = ind
    if looped:
        out.append(f"    for (int n0 = 0; n0 < {filters}; n0 += {perItem})")
        out.append("    {")
        body = "        "

    def nTerm(b):
        return str(b) if wholeBlock else f"(n0 + {b})"

    def wIndex(b, offset):
        return (str(b * filterStride + offset) if wholeBlock
                else f"{nTerm(b)} * {filterStride} + {offset}")

    def accName(p, b):
        return f"a{b}" if blockX == 1 else f"a{p}_{b}"

    for p in range(blockX):
        for b in range(perItem):
            name = accName(p, b)
            out.append(f"{body}float4 {name} = (float4)(0.0f);" if vec
                       else f"{body}float {name} = 0.0f;")
    out.append("")

    for j in range(filterSize):
        dy = j - pad
        # Every tap of a row shares its row guard, so one branch covers the
        # whole row instead of one per (tap, column).
        rowGuard = tapGuard(dy, 0, width, height)
        rowInd = body + "    "
        if rowGuard:
            out.append(f"{body}if ({rowGuard})")
            out.append(f"{body}{{")
        else:
            rowInd = body
        for i in range(filterSize):
            dx = i - pad
            yTerm = offsetTerm("y", dy)
            filterBase = j * planeStride + i * channels

            out.append(f"{rowInd}// tap ({j}, {i})")
            if not vec and blockX > 1:
                # one weight block per tap feeds every column scope
                for b in range(perItem):
                    for k in range(channels):
                        out.append(f"{rowInd}const float w{j}_{i}_{b}_{k} = filterWeights[{wIndex(b, filterBase + k)}];")
                out.append("")
            for p in range(blockX):
                # column p owns output x + p, so this tap lands on x + p + dx
                col = p + dx
                base = f"base_{j}_{i}" if blockX == 1 else f"base_{j}_{i}_{p}"
                guard = tapGuard(0, col, width, height)
                xTerm = offsetTerm("x", col)
                inner = rowInd
                if guard:
                    out.append(f"{rowInd}if ({guard})")
                if guard or blockX > 1:
                    # sibling column blocks need their own scope for v{q}
                    out.append(f"{rowInd}{{")
                    inner = rowInd + "    "
                out.append(f"{inner}const int {base} = bn * {inPlane} + {yTerm} * {rowStride} + {xTerm} * {channels};")
                if vec:
                    for q in range(quads):
                        off = f"{base}" if q == 0 else f"{base} + {4 * q}"
                        out.append(f"{inner}const float4 v{q} = *(__global const float4*)(input + {off});")
                        for b in range(perItem):
                            out.append(f"{inner}{accName(p, b)} += v{q} * *(__global const float4*)(filterWeights + {wIndex(b, filterBase + 4 * q)});")
                else:
                    for k in range(channels):
                        inIndex = f"[{base}]" if k == 0 else f"[{base} + {k}]"
                        out.append(f"{inner}const float v{k} = input{inIndex};")
                        for b in range(perItem):
                            wTerm = (f"w{j}_{i}_{b}_{k}" if (not vec and blockX > 1)
                                     else f"filterWeights[{wIndex(b, filterBase + k)}]")
                            out.append(f"{inner}{accName(p, b)} += v{k} * {wTerm};")
                if guard or blockX > 1:
                    out.append(f"{rowInd}}}")
                out.append("")
        if rowGuard:
            if out[-1] == "":
                out.pop()
            out.append(f"{body}}}")
            out.append("")

    # Lane neighbours own separate pixels, so a scalar store wastes a sector
    # each; the filter block is contiguous, so four values go out as one float4.
    pack = 4 if (filters % 4) == 0 and (perItem % 4) == 0 else 1

    for p in range(blockX):
        storeX = "x" if p == 0 else f"x + {p}"
        for first in range(0, perItem, pack):
            if guarded:
                out.append(f"{body}if (n0 + {first} < {filters})")
            out.append(f"{body}{{")
            inner = body + "    "
            if pack > 1:
                out.append(f"{inner}float4 value4 = (float4)(0.0f);")
                out.append("")
            for b in range(first, first + pack):
                name = accName(p, b)
                acc = f"({name}.x + {name}.y) + ({name}.z + {name}.w)" if vec else name
                if pack > 1:
                    out.append(f"{inner}{{")
                line = f"{inner}    " if pack > 1 else inner
                out.append(f"{line}float sum = {acc} + bias[{nTerm(b)}];")
                out.append("")
                out.append(f"{line}float value = sum;")
                out.append(f"{line}switch (activation)")
                out.append(f"{line}{{")
                out.extend(activationCases(line + "    "))
                out.append(f"{line}}}")
                out.append("")
                if pack > 1:
                    out.append(f"{line}value4.s{b - first} = value;")
                    out.append(f"{inner}}}")
                    out.append("")
                else:
                    out.append(f"{line}const int idx = bn * {outPlane} + (y * {width} + {storeX}) * {filters} + {nTerm(b)};")
                    out.append(f"{line}output[idx] = accumulate ? output[idx] + value : value;")
            if pack > 1:
                out.append(f"{inner}const int idx = bn * {outPlane} + (y * {width} + {storeX}) * {filters} + {nTerm(first)};")
                out.append(f"{inner}*(__global float4*)(output + idx) = accumulate ? *(__global float4*)(output + idx) + value4 : value4;")
            out.append(f"{body}}}")
            out.append("")

    if looped:
        out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


def cFunctionPrefix(width, height, channels, filterSize, filters=1, batch=1):
    base = f"KGen_w{width}_h{height}_c{channels}_f{filterSize}"
    return (base if filters == 1 else f"{base}_n{filters}") + batchMark(batch)


def roundUp(value, multiple):
    return ((value + multiple - 1) // multiple) * multiple


def nextPow2(value):
    p = 1
    while p < value:
        p *= 2
    return p


def generateC(width, height, channels, filterSize, filters=1, batch=1):
    baseTag = f"W{width}_H{height}_C{channels}_F{filterSize}"
    tag = (baseTag if filters == 1 else f"{baseTag}_N{filters}") + batchTag(batch)
    pref = cFunctionPrefix(width, height, channels, filterSize, filters, batch)
    name = kernelName(width, height, channels, filterSize, filters, batch)
    groups, perItem, blockX, _vec, _quads = convPlan(width, height, channels, filterSize, filters)
    staged = None if batch > 1 else stagedConvPlan(width, height, channels, filterSize, filters, perItem)
    tiled = None if batch > 1 else tiledConvPlan(width, height, channels, filterSize, filters, perItem)
    if tiled:
        groups, blockX, blockY, columns = tiled[1], tiled[2], tiled[3], tiled[4]
        gx = -(-width // (columns * blockX)) * groups * blockX
        gy = roundUp(height, blockY)
        localX, localY = blockX, blockY
    elif staged:
        groups, blockX, blockY, columns = staged[1], staged[2], staged[3], staged[5]
        # The kernel reads its filter group from get_group_id(0) and covers
        # blockX work items of `columns` x-values each per group, so the grid is
        # the image padded to whole work groups on both axes (see generateKernelStaged).
        gx = -(-(width // columns) // blockX) * groups * blockX
        gy = roundUp(height, blockY)
        localX, localY = blockX, blockY
    else:
        # One work item per (output column block, filter group): the kernel's
        # global_id(0) carries `x + (width / blockX) * group` (see generateKernel),
        # so the grid is `groups` times wider than the image.  The blocked body
        # runs a wide, shallow group: 32 lanes over `width / blockX` block
        # columns put two filter blocks of one pixel in one warp, and 4 rows
        # bound the group's footprint in an output whose writes are strided by
        # `filters` floats (27-30% at 8 columns, 7-25% at 4, over 16x16).
        localX, localY = (CONV_BLOCK_LOCAL_X, CONV_BLOCK_LOCAL_Y) if blockX > 1 else (16, 16)
        gx = roundUp((width // blockX) * groups, localX)
        # A row-blocked item owns `rows` output rows, so global_id(1) only has to
        # reach every `rows`-th row (see generateKernelRowBlocked).
        rows = rowBlockedConvPlan(width, height, channels, filterSize, filters, perItem)
        gy = roundUp(-(-height // rows), localY)
    initBound = (6.0 / (filterSize * filterSize * channels)) ** 0.5
    dispatch = (f"\tCL_Dispatch2D(ctx, &layer->pip, {gx}, {gy}, layer->localX, layer->localY);" if batch == 1 else
                f"\tCL_Dispatch3D(ctx, &layer->pip, {gx}, {gy}, {batch}, layer->localX, layer->localY, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} filterSize={filterSize} filters={filters} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{width}x{height}x{filters} (output channels = {filters}) | weights [{filters}][{filterSize}][{filterSize}][{channels}] | bias [{filters}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGEN_{tag}_IN_FLOATS     ({batch} * {width} * {height} * {channels})")
    out.append(f"#define KGEN_{tag}_OUT_FLOATS    ({batch} * {width} * {height} * {filters})")
    out.append(f"#define KGEN_{tag}_WEIGHT_FLOATS ({filters} * {filterSize} * {filterSize} * {channels})")
    out.append(f"#define KGEN_{tag}_BIAS_FLOATS   ({filters})")
    out.append("")
    out.append("// Init: builds the kernel; weights NULL = random (kaiming-uniform), bias NULL = zeros; allocates the buffers")
    out.append(f"static inline KGenConvLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *weights, const float *bias) {{")
    out.append("\tKGenConvLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.filterSize = {filterSize};")
    out.append(f"\tlayer.localX = {localX};")
    out.append(f"\tlayer.localY = {localY};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostWeights = malloc(KGEN_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostWeights == NULL) {")
    out.append('\t\tprintf("[KGen] weights allocation failed\\n");')
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("\tif (weights != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostWeights, weights, KGEN_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGEN_{tag}_WEIGHT_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostWeights[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append(f"\tlayer.weights = CL_Buffer_CreateFromData(ctx, KGEN_{tag}_WEIGHT_FLOATS * sizeof(float), (void *)layer.hostWeights, CL_MEM_READ_ONLY);")
    out.append("")
    out.append("\tif (bias != NULL) {")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGEN_{tag}_BIAS_FLOATS * sizeof(float), (void *)bias, CL_MEM_READ_ONLY);")
    out.append("\t} else {")
    out.append(f"\t\tfloat *zeroBias = calloc(KGEN_{tag}_BIAS_FLOATS, sizeof(float));")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGEN_{tag}_BIAS_FLOATS * sizeof(float), (void *)zeroBias, CL_MEM_READ_ONLY);")
    out.append("\t\tfree(zeroBias);")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGEN_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGEN_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads weights (and bias when not NULL)")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenConvLayer *layer, const float *weights, const float *bias) {{")
    out.append(f"\tmemcpy(layer->hostWeights, weights, KGEN_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGEN_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (bias != NULL)")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->bias, (void *)bias, KGEN_{tag}_BIAS_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenConvLayer *layer, CL_Buffer *input, CL_Buffer *output, int activation, int accumulate) {{")
    out.append(f"\tif (input->size < KGEN_{tag}_IN_FLOATS * sizeof(float) || output->size < KGEN_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->weights);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->bias);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append("\tCL_SetArgInt(&layer->pip, 4, activation);")
    out.append("\tCL_SetArgInt(&layer->pip, 5, accumulate);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenConvLayer *layer, const float *input, float *output, int activation, int accumulate) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGEN_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf, activation, accumulate);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGEN_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostWeights += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenConvLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostWeights, KGEN_{tag}_WEIGHT_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGEN_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostWeights, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenConvLayer *layer) {{")
    out.append("\tfree(layer->hostWeights);")
    out.append("\tCL_Buffer_Destroy(&layer->weights);")
    out.append("\tCL_Buffer_Destroy(&layer->bias);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def poolKernelName(width, height, channels, poolSize, batch=1):
    return f"cnn2dMaxPool_w{width}_h{height}_c{channels}_p{poolSize}" + batchMark(batch)


def poolCPrefix(width, height, channels, poolSize, batch=1):
    return f"KGenPool_w{width}_h{height}_c{channels}_p{poolSize}" + batchMark(batch)


def poolPlan(width, height, channels, poolSize):
    """(groups, vectorized, outWidth, outHeight) for one pool config.

    Max pooling only ever compares, so vectorising it changes nothing
    numerically.  With channels % 4 == 0 the emitted kernel works on float4
    channel quads and spreads `channels / 4` channel groups over global_id(0);
    the historical one-thread-per-output-pixel mapping leaves a 14x14 output
    map with 196 live threads.
    """
    outW = width // poolSize
    outH = height // poolSize
    vectorized = (channels % 4) == 0
    groups = channels // 4 if vectorized else 1
    return groups, vectorized, outW, outH


def generateKernelPool(width, height, channels, poolSize, batch=1):
    if min(width, height, channels, poolSize) < 1:
        raise ValueError("width, height, channels and poolSize must be >= 1")
    if width % poolSize != 0 or height % poolSize != 0:
        raise ValueError("width and height must be divisible by poolSize")

    outW = width // poolSize
    outH = height // poolSize
    name = poolKernelName(width, height, channels, poolSize, batch)
    groups, vec, _, _ = poolPlan(width, height, channels, poolSize)
    inPlane = width * height * channels
    outPlane = outW * outH * channels

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} poolSize={poolSize} batch={batch} -> {outW}x{outH}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (max pool {poolSize}x{poolSize}, per channel)")
    out.append("// plan: float4 channel quads, %d channel groups over global_id(0)" % groups
               if vec else "// plan: scalar channels")
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    if vec:
        out.append("    const int g0 = get_global_id(0);")
        out.append(f"    const int ox = g0 / {groups};")
        out.append(f"    const int cq = g0 % {groups};")
        out.append("    const int oy = get_global_id(1);")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (ox >= {outW} || oy >= {outH}) return;")
        out.append("")
        out.append(f"    const int base = bn * {inPlane} + ((oy * {poolSize}) * {width} + (ox * {poolSize})) * {channels} + cq * 4;")
        out.append("")
        out.append("    // one float4 covers 4 adjacent channels: max is exact, so the")
        out.append("    // vectorised reduction is bit-identical to the scalar one")
        out.append("    float4 m = (float4)(-INFINITY);")
        for j in range(poolSize):
            for i in range(poolSize):
                offset = j * width * channels + i * channels
                index = "input + base" if offset == 0 else f"input + base + {offset}"
                out.append(f"    m = max(m, *(__global const float4*)({index}));")
        out.append("")
        out.append(f"    *(__global float4*)(output + bn * {outPlane} + (oy * {outW} + ox) * {channels} + cq * 4) = m;")
        out.append("}")
        return "\n".join(out) + "\n"

    out.append("    const int ox = get_global_id(0);")
    out.append("    const int oy = get_global_id(1);")
    out.append("    const int bn = get_global_id(2);")
    out.append(f"    if (ox >= {outW} || oy >= {outH}) return;")
    out.append("")
    out.append(f"    const int base = bn * {inPlane} + ((oy * {poolSize}) * {width} + (ox * {poolSize})) * {channels};")
    out.append("")

    for c in range(channels):
        out.append(f"    // channel {c}")
        out.append(f"    float m{c} = -INFINITY;")
        for j in range(poolSize):
            for i in range(poolSize):
                offset = j * width * channels + i * channels + c
                index = "input[base]" if offset == 0 else f"input[base + {offset}]"
                out.append(f"    m{c} = max(m{c}, {index});")
        out.append(f"    output[bn * {outPlane} + (oy * {outW} + ox) * {channels} + {c}] = m{c};")
        out.append("")

    out.append("}")
    return "\n".join(out) + "\n"


def generateCPool(width, height, channels, poolSize, batch=1):
    tag = f"W{width}_H{height}_C{channels}_P{poolSize}" + batchTag(batch)
    pref = poolCPrefix(width, height, channels, poolSize, batch)
    name = poolKernelName(width, height, channels, poolSize, batch)
    outW = width // poolSize
    outH = height // poolSize
    groups, _vec, _ow, _oh = poolPlan(width, height, channels, poolSize)
    # global_id(0) carries the channel group (see generateKernelPool), so the
    # grid is `groups` times wider than the output map.
    gx = roundUp(outW * groups, 16)
    gy = roundUp(outH, 16)
    dispatch = (f"\tCL_Dispatch2D(ctx, &layer->pip, {gx}, {gy}, layer->localX, layer->localY);" if batch == 1 else
                f"\tCL_Dispatch3D(ctx, &layer->pip, {gx}, {gy}, {batch}, layer->localX, layer->localY, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} poolSize={poolSize} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (max pool {poolSize}x{poolSize}, per channel)")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENPOOL_{tag}_IN_FLOATS  ({batch} * {width} * {height} * {channels})")
    out.append(f"#define KGENPOOL_{tag}_OUT_FLOATS ({batch} * {outW} * {outH} * {channels})")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenPoolLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenPoolLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.poolSize = {poolSize};")
    out.append(f"\tlayer.outWidth = {outW};")
    out.append(f"\tlayer.outHeight = {outH};")
    out.append("\tlayer.localX = 16;")
    out.append("\tlayer.localY = 16;")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENPOOL_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENPOOL_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenPoolLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENPOOL_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENPOOL_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenPoolLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENPOOL_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENPOOL_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenPoolLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def avgPoolKernelName(width, height, channels, poolSize, batch=1):
    return f"cnn2dAvgPool_w{width}_h{height}_c{channels}_p{poolSize}" + batchMark(batch)


def avgPoolCPrefix(width, height, channels, poolSize, batch=1):
    return f"KGenAvgPool_w{width}_h{height}_c{channels}_p{poolSize}" + batchMark(batch)


def generateKernelAvgPool(width, height, channels, poolSize, batch=1):
    """Mean over each non-overlapping poolSize window, per channel."""
    if min(width, height, channels, poolSize) < 1:
        raise ValueError("width, height, channels and poolSize must be >= 1")
    if width % poolSize != 0 or height % poolSize != 0:
        raise ValueError("width and height must be divisible by poolSize")

    outW = width // poolSize
    outH = height // poolSize
    name = avgPoolKernelName(width, height, channels, poolSize, batch)
    groups, vec, _, _ = poolPlan(width, height, channels, poolSize)
    area = poolSize * poolSize
    inPlane = width * height * channels
    outPlane = outW * outH * channels

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} poolSize={poolSize} batch={batch} -> {outW}x{outH}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (mean pool {poolSize}x{poolSize}, per channel)")
    out.append("// plan: float4 channel quads, %d channel groups over global_id(0)" % groups
               if vec else "// plan: scalar channels")
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    if vec:
        out.append("    const int g0 = get_global_id(0);")
        out.append(f"    const int ox = g0 / {groups};")
        out.append(f"    const int cq = g0 % {groups};")
        out.append("    const int oy = get_global_id(1);")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (ox >= {outW} || oy >= {outH}) return;")
        out.append("")
        out.append(f"    const int base = bn * {inPlane} + ((oy * {poolSize}) * {width} + (ox * {poolSize})) * {channels} + cq * 4;")
        out.append("")
        out.append("    float4 s = (float4)(0.0f);")
        for j in range(poolSize):
            for i in range(poolSize):
                offset = j * width * channels + i * channels
                index = "input + base" if offset == 0 else f"input + base + {offset}"
                out.append(f"    s += *(__global const float4*)({index});")
        out.append("")
        out.append(f"    *(__global float4*)(output + bn * {outPlane} + (oy * {outW} + ox) * {channels} + cq * 4) = s / (float4)({area}.0f);")
        out.append("}")
        return "\n".join(out) + "\n"

    out.append("    const int ox = get_global_id(0);")
    out.append("    const int oy = get_global_id(1);")
    out.append("    const int bn = get_global_id(2);")
    out.append(f"    if (ox >= {outW} || oy >= {outH}) return;")
    out.append("")
    out.append(f"    const int base = bn * {inPlane} + ((oy * {poolSize}) * {width} + (ox * {poolSize})) * {channels};")
    out.append("")

    for c in range(channels):
        terms = []
        for j in range(poolSize):
            for i in range(poolSize):
                offset = j * width * channels + i * channels + c
                terms.append("input[base]" if offset == 0 else f"input[base + {offset}]")
        out.append(f"    // channel {c}")
        out.append(f"    const float s{c} = " + " + ".join(terms) + ";")
        out.append(f"    output[bn * {outPlane} + (oy * {outW} + ox) * {channels} + {c}] = s{c} / {area}.0f;")
        out.append("")

    out.append("}")
    return "\n".join(out) + "\n"


def generateCAvgPool(width, height, channels, poolSize, batch=1):
    tag = f"W{width}_H{height}_C{channels}_P{poolSize}" + batchTag(batch)
    pref = avgPoolCPrefix(width, height, channels, poolSize, batch)
    name = avgPoolKernelName(width, height, channels, poolSize, batch)
    outW = width // poolSize
    outH = height // poolSize
    groups, vec, _, _ = poolPlan(width, height, channels, poolSize)
    inFloats = width * height * channels * batch
    outFloats = outW * outH * channels * batch
    dispatch = (f"\tCL_Dispatch2D(ctx, &layer->pip, {roundUp(outW * groups, 16)}, {roundUp(outH, 16)}, layer->localX, layer->localY);" if batch == 1 else
                f"\tCL_Dispatch3D(ctx, &layer->pip, {roundUp(outW * groups, 16)}, {roundUp(outH, 16)}, {batch}, layer->localX, layer->localY, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} poolSize={poolSize} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (mean pool)")
    out.append("// ---------------------------------------------------------------------------")
    out.append("#ifndef KGEN_AVGPOOL_LAYER_DEFINED")
    out.append("#define KGEN_AVGPOOL_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer inputBuf;")
    out.append("\tCL_Buffer outputBuf;")
    out.append("\tint width;")
    out.append("\tint height;")
    out.append("\tint channels;")
    out.append("\tint poolSize;")
    out.append("\tint outWidth;")
    out.append("\tint outHeight;")
    out.append("\tsize_t localX;")
    out.append("\tsize_t localY;")
    out.append("} KGenAvgPoolLayer;")
    out.append("#endif")
    out.append("")
    out.append(f"#define KGENAVGPOOL_{tag}_IN_FLOATS  ({inFloats})")
    out.append(f"#define KGENAVGPOOL_{tag}_OUT_FLOATS ({outFloats})")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenAvgPoolLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenAvgPoolLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.poolSize = {poolSize};")
    out.append(f"\tlayer.outWidth = {outW};")
    out.append(f"\tlayer.outHeight = {outH};")
    out.append("\tlayer.localX = 16;")
    out.append("\tlayer.localY = 16;")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENAVGPOOL_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENAVGPOOL_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenAvgPoolLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENAVGPOOL_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENAVGPOOL_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenAvgPoolLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENAVGPOOL_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENAVGPOOL_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenAvgPoolLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def denseKernelName(inputFloats, outputFloats, batch=1):
    return f"cnn2dDense_i{inputFloats}_o{outputFloats}" + batchMark(batch)


def denseCPrefix(inputFloats, outputFloats, batch=1):
    return f"KGenDense_i{inputFloats}_o{outputFloats}" + batchMark(batch)


DENSE_GROUP_LANES = 64       # work items sharing one output row in the grouped form


def densePlan(inputFloats, outputFloats):
    """(vectorized, quads, lanes) for one dense config.

    Every work item streams a private weight row, so one item per output leaves
    the device short of threads (4096 outputs is 1.5 warps per SM on an 82-SM
    part) and reads the rows uncoalesced, lane `o` starting at row `o`.  `lanes`
    work items share one output row instead, each reading a contiguous slice of
    it, and tree-reduce in __local.
    """
    vectorized = (inputFloats % 4) == 0
    quads = inputFloats // 4
    lanes = 1
    if vectorized and quads >= DENSE_GROUP_LANES:
        lanes = DENSE_GROUP_LANES
    return vectorized, quads, lanes


def generateKernelDense(inputFloats, outputFloats, batch=1):
    if min(inputFloats, outputFloats) < 1:
        raise ValueError("inputFloats and outputFloats must be >= 1")

    name = denseKernelName(inputFloats, outputFloats, batch)
    # Every thread streams its own weight row, so the kernel is load-latency
    # bound long before it is FLOP bound: one float4 load per four MACs (and
    # four independent accumulator lanes) is worth several times a scalar chain.
    vectorized, quads, lanes = densePlan(inputFloats, outputFloats)
    grouped = lanes > 1
    total = outputFloats * batch

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// inputFloats={inputFloats} outputFloats={outputFloats} batch={batch}")
    out.append(f"// dims: in {batch}x{inputFloats} -> out {batch}x{outputFloats} | weights [{outputFloats}][{inputFloats}] | bias [{outputFloats}]")
    if grouped:
        out.append(f"// plan: float4 loads, {lanes} work items per output, __local tree reduce")
    else:
        out.append("// plan: float4 input/weight loads, 4 accumulator lanes" if vectorized
                   else "// plan: scalar loads")
    out.append("// params: input, weights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* weights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    if grouped:
        out.append(f"    const int ro = get_global_id(0) / {lanes};")
        out.append(f"    const int lid = get_global_id(0) % {lanes};")
    else:
        out.append("    const int ro = get_global_id(0);")
    out.append(f"    if (ro >= {total}) return;")
    out.append(f"    const int o = ro % {outputFloats};")
    out.append(f"    const int inBase = (ro / {outputFloats}) * {inputFloats};")
    out.append(f"    const int wBase = o * {inputFloats};")
    out.append("")
    if grouped:
        out.append("    float4 a = (float4)(0.0f);")
        out.append(f"    for (int i = lid; i < {quads}; i += {lanes})")
        out.append("        a += *(__global const float4*)(input + inBase + 4 * i) * *(__global const float4*)(weights + wBase + 4 * i);")
        out.append("")
        out.append(f"    __local float part[{lanes}];")
        out.append("    part[lid] = (a.x + a.y) + (a.z + a.w);")
        out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
        out.append("")
        out.append("    if (lid != 0) return;")
        out.append("")
        out.append("    float sum = part[0];")
    elif vectorized:
        out.append("    float4 a = (float4)(0.0f);")
        out.append(f"    for (int i = 0; i < {quads}; i++)")
        out.append("        a += *(__global const float4*)(input + inBase + 4 * i) * *(__global const float4*)(weights + wBase + 4 * i);")
        out.append("")
        out.append("    float sum = (a.x + a.y) + (a.z + a.w);")
    else:
        out.append("    float sum = 0.0f;")
        out.append(f"    for (int i = 0; i < {inputFloats}; i++)")
        out.append("        sum += input[inBase + i] * weights[wBase + i];")
    out.append("    sum += bias[o];")
    out.append("")
    out.append("    float value = sum;")
    out.append("    switch (activation)")
    out.append("    {")
    out.extend(activationCases("        "))
    out.append("    }")
    out.append("")
    out.append("    output[ro] = accumulate ? output[ro] + value : value;")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCDense(inputFloats, outputFloats, batch=1):
    tag = f"I{inputFloats}_O{outputFloats}" + batchTag(batch)
    pref = denseCPrefix(inputFloats, outputFloats, batch)
    name = denseKernelName(inputFloats, outputFloats, batch)
    _vectorized, _quads, lanes = densePlan(inputFloats, outputFloats)
    # The grouped form dispatches one work group per output (see generateKernelDense).
    grouped = lanes > 1
    total = outputFloats * batch
    localSize = lanes if grouped else min(64, nextPow2(total))
    gOut = total * localSize if grouped else roundUp(total, localSize)
    initBound = (6.0 / inputFloats) ** 0.5

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   inputFloats={inputFloats} outputFloats={outputFloats} batch={batch}")
    out.append(f"// dims: in {batch}x{inputFloats} -> out {batch}x{outputFloats} | weights [{outputFloats}][{inputFloats}] | bias [{outputFloats}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENDENSE_{tag}_IN_FLOATS     ({batch} * {inputFloats})")
    out.append(f"#define KGENDENSE_{tag}_OUT_FLOATS    ({batch} * {outputFloats})")
    out.append(f"#define KGENDENSE_{tag}_WEIGHT_FLOATS ({outputFloats} * {inputFloats})")
    out.append(f"#define KGENDENSE_{tag}_BIAS_FLOATS   ({outputFloats})")
    out.append("")
    out.append("// Init: builds the kernel; weights NULL = random (kaiming-uniform), bias NULL = zeros; allocates the buffers")
    out.append(f"static inline KGenDenseLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *weights, const float *bias) {{")
    out.append("\tKGenDenseLayer layer = {0};")
    out.append(f"\tlayer.inputFloats = {inputFloats};")
    out.append(f"\tlayer.outputFloats = {outputFloats};")
    out.append(f"\tlayer.local = {localSize};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostWeights = malloc(KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostWeights == NULL) {")
    out.append('\t\tprintf("[KGen] weights allocation failed\\n");')
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("\tif (weights != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostWeights, weights, KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGENDENSE_{tag}_WEIGHT_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostWeights[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append(f"\tlayer.weights = CL_Buffer_CreateFromData(ctx, KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float), (void *)layer.hostWeights, CL_MEM_READ_ONLY);")
    out.append("")
    out.append("\tif (bias != NULL) {")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGENDENSE_{tag}_BIAS_FLOATS * sizeof(float), (void *)bias, CL_MEM_READ_ONLY);")
    out.append("\t} else {")
    out.append(f"\t\tfloat *zeroBias = calloc(KGENDENSE_{tag}_BIAS_FLOATS, sizeof(float));")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGENDENSE_{tag}_BIAS_FLOATS * sizeof(float), (void *)zeroBias, CL_MEM_READ_ONLY);")
    out.append("\t\tfree(zeroBias);")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENDENSE_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENDENSE_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads weights (and bias when not NULL)")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenDenseLayer *layer, const float *weights, const float *bias) {{")
    out.append(f"\tmemcpy(layer->hostWeights, weights, KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (bias != NULL)")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->bias, (void *)bias, KGENDENSE_{tag}_BIAS_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenDenseLayer *layer, CL_Buffer *input, CL_Buffer *output, int activation, int accumulate) {{")
    out.append(f"\tif (input->size < KGENDENSE_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENDENSE_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->weights);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->bias);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append("\tCL_SetArgInt(&layer->pip, 4, activation);")
    out.append("\tCL_SetArgInt(&layer->pip, 5, accumulate);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {gOut}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenDenseLayer *layer, const float *input, float *output, int activation, int accumulate) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENDENSE_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf, activation, accumulate);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENDENSE_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostWeights += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenDenseLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostWeights, KGENDENSE_{tag}_WEIGHT_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGENDENSE_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostWeights, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenDenseLayer *layer) {{")
    out.append("\tfree(layer->hostWeights);")
    out.append("\tCL_Buffer_Destroy(&layer->weights);")
    out.append("\tCL_Buffer_Destroy(&layer->bias);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def denseRowsKernelName(rows, inputFloats, outputFloats, batch=1):
    return f"cnn2dDenseRows_m{rows}_i{inputFloats}_o{outputFloats}" + batchMark(batch)


def denseRowsCPrefix(rows, inputFloats, outputFloats, batch=1):
    return f"KGenDenseRows_m{rows}_i{inputFloats}_o{outputFloats}" + batchMark(batch)


def denseRowsPlan(rows, inputFloats, outputFloats):
    """(vectorized, quads, lanes) for the batched dense kernel.

    Same trade as densePlan: one item per (row, output) leaves the device short
    of threads and reads each weight row uncoalesced, so a wide enough dot
    product splits across `lanes` work items that tree-reduce in __local.
    """
    vectorized = (inputFloats % 4) == 0
    quads = inputFloats // 4
    span = quads if vectorized else inputFloats
    lanes = 1
    if span >= DENSE_GROUP_LANES:
        lanes = DENSE_GROUP_LANES
    return vectorized, quads, lanes


def generateKernelDenseRows(rows, inputFloats, outputFloats, batch=1):
    """y[r][o] = sum_i w[o][i] * x[r][i] + b[o], one work item per (r, o)."""
    if min(rows, inputFloats, outputFloats) < 1:
        raise ValueError("rows, inputFloats and outputFloats must be >= 1")

    name = denseRowsKernelName(rows, inputFloats, outputFloats, batch)
    rows *= batch  # batch is a flat row axis, so the body is unchanged
    vectorized, quads, lanes = denseRowsPlan(rows, inputFloats, outputFloats)
    grouped = lanes > 1
    total = rows * outputFloats

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// rows={rows} inputFloats={inputFloats} outputFloats={outputFloats}")
    out.append(f"// dims: in {rows}x{inputFloats} -> out {rows}x{outputFloats} | weights [{outputFloats}][{inputFloats}] | bias [{outputFloats}]")
    if grouped:
        out.append(f"// plan: {'float4' if vectorized else 'scalar'} loads, {lanes} work items per output, __local tree reduce")
    elif vectorized:
        out.append("// plan: one work item per output element, float4 loads")
    else:
        out.append("// plan: one work item per output element, scalar loads")
    out.append("// params: input, weights, bias, output, activation, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* weights,")
    out.append("    __global const float* bias,")
    out.append("    __global float* output,")
    out.append("    const int activation,")
    out.append("    const int accumulate)")
    out.append("{")
    if grouped:
        out.append(f"    const int ro = get_global_id(0) / {lanes};")
        out.append(f"    const int lid = get_global_id(0) % {lanes};")
        out.append(f"    if (ro >= {total}) return;")
        out.append(f"    const int o = ro % {outputFloats};")
        out.append(f"    const int inBase = (ro / {outputFloats}) * {inputFloats};")
        out.append(f"    const int wBase = o * {inputFloats};")
        out.append("")
        if vectorized:
            out.append("    float4 a = (float4)(0.0f);")
            out.append(f"    for (int i = lid; i < {quads}; i += {lanes})")
            out.append("        a += *(__global const float4*)(input + inBase + 4 * i) * *(__global const float4*)(weights + wBase + 4 * i);")
            out.append("")
            partial = "(a.x + a.y) + (a.z + a.w)"
        else:
            out.append("    float s = 0.0f;")
            out.append(f"    for (int i = lid; i < {inputFloats}; i += {lanes})")
            out.append("        s += input[inBase + i] * weights[wBase + i];")
            out.append("")
            partial = "s"
        out.append(f"    __local float part[{lanes}];")
        out.append(f"    part[lid] = {partial};")
        out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
        out.append("")
        out.append("    if (lid != 0) return;")
        out.append("")
        out.append("    float sum = part[0];")
    else:
        out.append("    const int flat = get_global_id(0);")
        out.append(f"    if (flat >= {total}) return;")
        out.append(f"    const int o = flat % {outputFloats};")
        out.append(f"    const int inBase = (flat / {outputFloats}) * {inputFloats};")
        out.append(f"    const int wBase = o * {inputFloats};")
        out.append("")
        if vectorized:
            out.append("    float4 a = (float4)(0.0f);")
            out.append(f"    for (int i = 0; i < {quads}; i++)")
            out.append("        a += *(__global const float4*)(input + inBase + 4 * i) * *(__global const float4*)(weights + wBase + 4 * i);")
            out.append("")
            out.append("    float sum = (a.x + a.y) + (a.z + a.w);")
        else:
            out.append("    float sum = 0.0f;")
            out.append(f"    for (int i = 0; i < {inputFloats}; i++)")
            out.append("        sum += input[inBase + i] * weights[wBase + i];")
    out.append("    sum += bias[o];")
    out.append("")
    out.append("    float value = sum;")
    out.append("    switch (activation)")
    out.append("    {")
    out.extend(activationCases("        "))
    out.append("    }")
    out.append("")
    store = "ro" if grouped else "flat"
    out.append(f"    output[{store}] = accumulate ? output[{store}] + value : value;")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCDenseRows(rows, inputFloats, outputFloats, batch=1):
    tag = f"M{rows}_I{inputFloats}_O{outputFloats}" + batchTag(batch)
    pref = denseRowsCPrefix(rows, inputFloats, outputFloats, batch)
    name = denseRowsKernelName(rows, inputFloats, outputFloats, batch)
    rows *= batch
    _vectorized, _quads, lanes = denseRowsPlan(rows, inputFloats, outputFloats)
    # The grouped form dispatches one work group per (row, output), like dense.
    grouped = lanes > 1
    localSize = lanes if grouped else min(64, nextPow2(outputFloats))
    gOut = rows * outputFloats * localSize if grouped else roundUp(rows * outputFloats, localSize)
    initBound = (6.0 / inputFloats) ** 0.5

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   rows={rows} inputFloats={inputFloats} outputFloats={outputFloats}")
    out.append(f"// dims: in {rows}x{inputFloats} -> out {rows}x{outputFloats} | weights [{outputFloats}][{inputFloats}] | bias [{outputFloats}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENDR_{tag}_IN_FLOATS     ({rows} * {inputFloats})")
    out.append(f"#define KGENDR_{tag}_OUT_FLOATS    ({rows} * {outputFloats})")
    out.append(f"#define KGENDR_{tag}_WEIGHT_FLOATS ({outputFloats} * {inputFloats})")
    out.append(f"#define KGENDR_{tag}_BIAS_FLOATS   ({outputFloats})")
    out.append("")
    out.append("#ifndef KGEN_DENSEROWS_LAYER_DEFINED")
    out.append("#define KGEN_DENSEROWS_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer weights;    // OUT*IN floats, shared by every row")
    out.append("\tCL_Buffer bias;       // OUT floats")
    out.append("\tCL_Buffer inputBuf;   // rows*IN floats, scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;  // rows*OUT floats")
    out.append("\tfloat *hostWeights;   // owned CPU copy, kept in sync by SetWeights/Mutate")
    out.append("\tint rows;")
    out.append("\tint inputFloats;")
    out.append("\tint outputFloats;")
    out.append("\tsize_t local;")
    out.append("} KGenDenseRowsLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel; weights NULL = random (kaiming-uniform), bias NULL = zeros; allocates the buffers")
    out.append(f"static inline KGenDenseRowsLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *weights, const float *bias) {{")
    out.append("\tKGenDenseRowsLayer layer = {0};")
    out.append(f"\tlayer.rows = {rows};")
    out.append(f"\tlayer.inputFloats = {inputFloats};")
    out.append(f"\tlayer.outputFloats = {outputFloats};")
    out.append(f"\tlayer.local = {localSize};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostWeights = malloc(KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostWeights == NULL) {")
    out.append('\t\tprintf("[KGen] weights allocation failed\\n");')
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("\tif (weights != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostWeights, weights, KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGENDR_{tag}_WEIGHT_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostWeights[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append(f"\tlayer.weights = CL_Buffer_CreateFromData(ctx, KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float), (void *)layer.hostWeights, CL_MEM_READ_ONLY);")
    out.append("")
    out.append("\tif (bias != NULL) {")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGENDR_{tag}_BIAS_FLOATS * sizeof(float), (void *)bias, CL_MEM_READ_ONLY);")
    out.append("\t} else {")
    out.append(f"\t\tfloat *zeroBias = calloc(KGENDR_{tag}_BIAS_FLOATS, sizeof(float));")
    out.append(f"\t\tlayer.bias = CL_Buffer_CreateFromData(ctx, KGENDR_{tag}_BIAS_FLOATS * sizeof(float), (void *)zeroBias, CL_MEM_READ_ONLY);")
    out.append("\t\tfree(zeroBias);")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENDR_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENDR_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads weights (and bias when not NULL)")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenDenseRowsLayer *layer, const float *weights, const float *bias) {{")
    out.append(f"\tmemcpy(layer->hostWeights, weights, KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("\tif (bias != NULL)")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->bias, (void *)bias, KGENDR_{tag}_BIAS_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenDenseRowsLayer *layer, CL_Buffer *input, CL_Buffer *output, int activation, int accumulate) {{")
    out.append(f"\tif (input->size < KGENDR_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENDR_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->weights);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->bias);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append("\tCL_SetArgInt(&layer->pip, 4, activation);")
    out.append("\tCL_SetArgInt(&layer->pip, 5, accumulate);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {gOut}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenDenseRowsLayer *layer, const float *input, float *output, int activation, int accumulate) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENDR_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf, activation, accumulate);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENDR_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostWeights += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenDenseRowsLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostWeights, KGENDR_{tag}_WEIGHT_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->weights, (void *)layer->hostWeights, KGENDR_{tag}_WEIGHT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostWeights, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenDenseRowsLayer *layer) {{")
    out.append("\tfree(layer->hostWeights);")
    out.append("\tCL_Buffer_Destroy(&layer->weights);")
    out.append("\tCL_Buffer_Destroy(&layer->bias);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


SOFTMAX_MAX_LANES = 256   # work items sharing one softmax reduction


def softmaxKernelName(count, batch=1):
    return f"cnn2dSoftmax_n{count}" + batchMark(batch)


def softmaxCPrefix(count, batch=1):
    return f"KGenSoftmax_n{count}" + batchMark(batch)


def softmaxPlan(count):
    """lanes for one softmax config.

    The historical body walked the whole vector on a single work item, so a wide
    softmax (`n10000` is ~0.8 ms) ran on one thread out of an 82-SM part.  `count`
    is known at generation time, so `lanes` work items of one work group share
    the max and the sum reduction instead.
    """
    return nextPow2(min(count, SOFTMAX_MAX_LANES))


def generateKernelSoftmax(count, batch=1):
    if count < 1:
        raise ValueError("count must be >= 1")

    name = softmaxKernelName(count, batch)
    lanes = softmaxPlan(count)
    vec = (count % 4) == 0
    units = count // 4 if vec else count

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// count={count} batch={batch} (softmax over the whole vector, one group per sample)")
    out.append(f"// dims: in {batch}x{count} -> out {batch}x{count} (probability distribution, sums to 1)")
    out.append(f"// plan: {lanes} work item(s) share the max/sum reduction in __local"
               + (", float4 loads" if vec else ""))
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    out.append(f"    __local float part[{lanes}];")
    out.append("    const int lid = get_local_id(0);")
    out.append(f"    const int base = get_global_id(1) * {count};")
    out.append("")
    if vec:
        out.append("    float4 m4 = (float4)(-INFINITY);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        m4 = max(m4, *(__global const float4*)(input + base + 4 * i));")
        out.append("    float m = max(max(m4.x, m4.y), max(m4.z, m4.w));")
    else:
        out.append("    float m = -INFINITY;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        m = max(m, input[base + i]);")
    out.append("    part[lid] = m;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] = max(part[lid], part[lid + step]);")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    m = part[0];")
    out.append("")
    if vec:
        out.append("    float4 s4 = (float4)(0.0f);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("    {")
        out.append("        const float4 e = exp(*(__global const float4*)(input + base + 4 * i) - (float4)(m));")
        out.append("        *(__global float4*)(output + base + 4 * i) = e;")
        out.append("        s4 += e;")
        out.append("    }")
        out.append("    float s = (s4.x + s4.y) + (s4.z + s4.w);")
    else:
        out.append("    float s = 0.0f;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        s += exp(input[base + i] - m);")
    out.append("    part[lid] = s;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    s = part[0];")
    out.append("")
    if vec:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        *(__global float4*)(output + base + 4 * i) = *(__global const float4*)(output + base + 4 * i) / (float4)(s);")
    else:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        output[base + i] = exp(input[base + i] - m) / s;")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCSoftmax(count, batch=1):
    tag = f"N{count}" + batchTag(batch)
    pref = softmaxCPrefix(count, batch)
    name = softmaxKernelName(count, batch)
    lanes = softmaxPlan(count)
    dispatch = (f"\tCL_Dispatch1D(ctx, &layer->pip, {lanes}, {lanes});" if batch == 1 else
                f"\tCL_Dispatch2D(ctx, &layer->pip, {lanes}, {batch}, {lanes}, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   count={count} batch={batch}")
    out.append(f"// dims: in {batch}x{count} -> out {batch}x{count} (softmax, sums to 1)")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENSOFTMAX_{tag}_COUNT ({batch} * {count})")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenSoftmaxLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenSoftmaxLayer layer = {0};")
    out.append(f"\tlayer.count = {count};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENSOFTMAX_{tag}_COUNT * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENSOFTMAX_{tag}_COUNT * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (one work group of `lanes`)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenSoftmaxLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENSOFTMAX_{tag}_COUNT * sizeof(float) || output->size < KGENSOFTMAX_{tag}_COUNT * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenSoftmaxLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENSOFTMAX_{tag}_COUNT * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENSOFTMAX_{tag}_COUNT * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenSoftmaxLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def softmaxRowsKernelName(rows, count, batch=1):
    return f"cnn2dSoftmaxRows_m{rows}_n{count}" + batchMark(batch)


def softmaxRowsCPrefix(rows, count, batch=1):
    return f"KGenSoftmaxRows_m{rows}_n{count}" + batchMark(batch)


def softmaxRowsPlan(count):
    """Lanes per row for the batched softmax (same cap as the flat softmax).

    One work group reduces one row, so the rows supply the parallelism and the
    lanes only bound the reduction cost of a single row.
    """
    return nextPow2(min(count, SOFTMAX_MAX_LANES))


def generateKernelSoftmaxRows(rows, count, batch=1):
    """Row-wise softmax: out[r][i] = exp(in[r][i] - max) / sum, one group per row."""
    if min(rows, count) < 1:
        raise ValueError("rows and count must be >= 1")

    name = softmaxRowsKernelName(rows, count, batch)
    rows *= batch  # batch is a flat row axis, so the body is unchanged
    lanes = softmaxRowsPlan(count)
    vec = (count % 4) == 0
    units = count // 4 if vec else count

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// rows={rows} count={count} (softmax over the last axis, one row per work group)")
    out.append(f"// dims: in {rows}x{count} -> out {rows}x{count} (row-wise softmax, each row sums to 1)")
    out.append(f"// plan: {lanes} work item(s) per row share the max/sum reduction"
               + (", float4 loads" if vec else ""))
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    out.append(f"    __local float part[{lanes}];")
    out.append(f"    const int rowBase = (get_global_id(0) / {lanes}) * {count};")
    out.append("    const int lid = get_local_id(0);")
    out.append("")
    if vec:
        out.append("    float4 m4 = (float4)(-INFINITY);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        m4 = max(m4, *(__global const float4*)(input + rowBase + 4 * i));")
        out.append("    float m = max(max(m4.x, m4.y), max(m4.z, m4.w));")
    else:
        out.append("    float m = -INFINITY;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        m = max(m, input[rowBase + i]);")
    out.append("    part[lid] = m;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] = max(part[lid], part[lid + step]);")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    m = part[0];")
    out.append("")
    if vec:
        out.append("    float4 s4 = (float4)(0.0f);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("    {")
        out.append("        const float4 e = exp(*(__global const float4*)(input + rowBase + 4 * i) - (float4)(m));")
        out.append("        *(__global float4*)(output + rowBase + 4 * i) = e;")
        out.append("        s4 += e;")
        out.append("    }")
        out.append("    float s = (s4.x + s4.y) + (s4.z + s4.w);")
    else:
        out.append("    float s = 0.0f;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        s += exp(input[rowBase + i] - m);")
    out.append("    part[lid] = s;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    s = part[0];")
    out.append("")
    if vec:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        *(__global float4*)(output + rowBase + 4 * i) = *(__global const float4*)(output + rowBase + 4 * i) / (float4)(s);")
    else:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        output[rowBase + i] = exp(input[rowBase + i] - m) / s;")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCSoftmaxRows(rows, count, batch=1):
    tag = f"M{rows}_N{count}" + batchTag(batch)
    pref = softmaxRowsCPrefix(rows, count, batch)
    name = softmaxRowsKernelName(rows, count, batch)
    rows *= batch
    lanes = softmaxRowsPlan(count)
    total = rows * count

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   rows={rows} count={count}")
    out.append(f"// dims: in {rows}x{count} -> out {rows}x{count} (row-wise softmax)")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENSR_{tag}_FLOATS ({total})")
    out.append("")
    out.append("#ifndef KGEN_SOFTMAXROWS_LAYER_DEFINED")
    out.append("#define KGEN_SOFTMAXROWS_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer inputBuf;")
    out.append("\tCL_Buffer outputBuf;")
    out.append("\tint rows;")
    out.append("\tint count;")
    out.append("\tsize_t local;")
    out.append("} KGenSoftmaxRowsLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenSoftmaxRowsLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenSoftmaxRowsLayer layer = {0};")
    out.append(f"\tlayer.rows = {rows};")
    out.append(f"\tlayer.count = {count};")
    out.append(f"\tlayer.local = {lanes};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENSR_{tag}_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENSR_{tag}_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append(f"// Forward: one work group of {lanes} per row")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenSoftmaxRowsLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENSR_{tag}_FLOATS * sizeof(float) || output->size < KGENSR_{tag}_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {rows * lanes}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenSoftmaxRowsLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENSR_{tag}_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENSR_{tag}_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenSoftmaxRowsLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def layerNormKernelName(rows, dim, batch=1):
    return f"cnn2dLayerNorm_m{rows}_d{dim}" + batchMark(batch)


def layerNormCPrefix(rows, dim, batch=1):
    return f"KGenLayerNorm_m{rows}_d{dim}" + batchMark(batch)


def layerNormPlan(dim):
    """Work items sharing one row's mean/variance reduction (same cap as softmax)."""
    return nextPow2(min(dim, SOFTMAX_MAX_LANES))


def generateKernelLayerNorm(rows, dim, batch=1):
    """out[r][i] = (x[r][i] - mean_r) * rsqrt(var_r + eps) * gamma[i] + beta[i].

    Two passes over the row (sum, then squared deviation) is the numerically safe
    form; the one-pass sum-of-squares shortcut loses precision on wide rows.
    """
    if min(rows, dim) < 1:
        raise ValueError("rows and dim must be >= 1")

    name = layerNormKernelName(rows, dim, batch)
    rows *= batch  # batch is a flat row axis, so the body is unchanged
    lanes = layerNormPlan(dim)
    vec = (dim % 4) == 0
    units = dim // 4 if vec else dim

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// rows={rows} dim={dim} (layer norm over the last axis, one row per work group)")
    out.append(f"// dims: in {rows}x{dim} -> out {rows}x{dim} | gamma [{dim}] | beta [{dim}]")
    out.append(f"// plan: {lanes} work item(s) per row, two-pass mean/variance reduction"
               + (", float4 loads" if vec else ""))
    out.append("// params: input, gamma, beta, output, eps")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* gamma,")
    out.append("    __global const float* beta,")
    out.append("    __global float* output,")
    out.append("    const float eps)")
    out.append("{")
    out.append(f"    __local float part[{lanes}];")
    out.append(f"    const int rowBase = (get_global_id(0) / {lanes}) * {dim};")
    out.append("    const int lid = get_local_id(0);")
    out.append("")
    if vec:
        out.append("    float4 s4 = (float4)(0.0f);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        s4 += *(__global const float4*)(input + rowBase + 4 * i);")
        out.append("    float sum = (s4.x + s4.y) + (s4.z + s4.w);")
    else:
        out.append("    float sum = 0.0f;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        sum += input[rowBase + i];")
    out.append("    part[lid] = sum;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append(f"    const float mean = part[0] / {dim}.0f;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("")
    if vec:
        out.append("    float4 q4 = (float4)(0.0f);")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("    {")
        out.append("        const float4 d = *(__global const float4*)(input + rowBase + 4 * i) - (float4)(mean);")
        out.append("        q4 += d * d;")
        out.append("    }")
        out.append("    float sq = (q4.x + q4.y) + (q4.z + q4.w);")
    else:
        out.append("    float sq = 0.0f;")
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("    {")
        out.append("        const float d = input[rowBase + i] - mean;")
        out.append("        sq += d * d;")
        out.append("    }")
    out.append("    part[lid] = sq;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append(f"    const float rstd = rsqrt(part[0] / {dim}.0f + eps);")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("")
    if vec:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("    {")
        out.append("        const int o = 4 * i;")
        out.append("        const float4 x = *(__global const float4*)(input + rowBase + o);")
        out.append("        *(__global float4*)(output + rowBase + o) =")
        out.append("            (x - (float4)(mean)) * (float4)(rstd)")
        out.append("            * *(__global const float4*)(gamma + o) + *(__global const float4*)(beta + o);")
        out.append("    }")
    else:
        out.append(f"    for (int i = lid; i < {units}; i += {lanes})")
        out.append("        output[rowBase + i] = (input[rowBase + i] - mean) * rstd * gamma[i] + beta[i];")
    out.append("}")
    return "\n".join(out) + "\n"


def affineKernelName(rows, dim, batch=1):
    return f"cnn2dAffine_m{rows}_d{dim}" + batchMark(batch)


def affineCPrefix(rows, dim, batch=1):
    return f"KGenAffine_m{rows}_d{dim}" + batchMark(batch)


def generateKernelAffine(rows, dim, batch=1):
    """out[r][i] = x[r][i] * scale[i] + shift[i], one work item per output float.

    A BatchNorm in inference mode folds into exactly this: scale = gamma/sqrt(var +
    eps) and shift = beta - mean*scale, so the kernel keeps no statistics.
    """
    if min(rows, dim) < 1:
        raise ValueError("rows and dim must be >= 1")

    name = affineKernelName(rows, dim, batch)
    rows *= batch  # batch is a flat row axis, so the body is unchanged
    vec = (dim % 4) == 0
    units = rows * (dim // 4) if vec else rows * dim

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// rows={rows} dim={dim}")
    out.append(f"// dims: in {rows}x{dim} -> out {rows}x{dim} | scale [{dim}] | shift [{dim}]")
    out.append("// plan: float4 loads" if vec else "// plan: scalar loads")
    out.append("// params: input, scale, shift, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global const float* scale,")
    out.append("    __global const float* shift,")
    out.append("    __global float* output)")
    out.append("{")
    out.append("    const int g = get_global_id(0);")
    out.append(f"    if (g >= {units}) return;")
    if vec:
        out.append(f"    const int r = g / {dim // 4};")
        out.append(f"    const int q = g % {dim // 4};")
        out.append("    *(__global float4*)(output + r * " + str(dim) + " + q * 4) =")
        out.append("        *(__global const float4*)(input + r * " + str(dim) + " + q * 4)")
        out.append("        * *(__global const float4*)(scale + q * 4)")
        out.append("        + *(__global const float4*)(shift + q * 4);")
    else:
        out.append(f"    const int i = g % {dim};")
        out.append("    output[g] = input[g] * scale[i] + shift[i];")
    out.append("}")
    return "\n".join(out) + "\n"


def attentionKernelName(rows, dim, causal, batch=1):
    return f"cnn2dAttention_m{rows}_d{dim}" + ("_causal" if causal else "") + batchMark(batch)


def attentionCPrefix(rows, dim, causal, batch=1):
    return f"KGenAttention_m{rows}_d{dim}" + ("_causal" if causal else "") + batchMark(batch)


def attentionPlan(rows):
    """Work items sharing one row's score reduction, capped like softmax."""
    return nextPow2(min(rows, SOFTMAX_MAX_LANES))


def generateKernelAttention(rows, dim, causal, batch=1):
    """Scaled dot-product attention over one sequence: (Q, K, V) -> [rows, dim].

    One work group per query row.  The scores of that row are reduced twice in
    __local (max, then the exponential sum) and the exponentiated weights stay
    in a __local slice of the row, because the output pass needs all of them at
    once and recomputing a score is a full dot product.  `causal` restricts row r
    to keys s <= r; it is a generation-time switch so the kernel carries no branch.
    Batch runs B independent sequences: every q/k/v/out/scratch slice is offset
    by the batch plane, so keys and values are per-sample like every other layer.
    """
    if min(rows, dim) < 1:
        raise ValueError("rows and dim must be >= 1")

    name = attentionKernelName(rows, dim, causal, batch)
    lanes = attentionPlan(rows)
    scale = 1.0 / (float(dim) ** 0.5)
    limit = "r + 1" if causal else str(rows)

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// rows={rows} dim={dim} causal={int(bool(causal))} batch={batch}")
    out.append(f"// dims: batch {batch} x (q [{rows}][{dim}], k [{rows}][{dim}], v [{rows}][{dim}] -> out [{rows}][{dim}])")
    out.append(f"// plan: one work group per row, {lanes} work item(s) per score reduction,"
               + (" causal mask" if causal else ""))
    out.append("// params: q, k, v, output, scratch (rows*rows weights)")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* q,")
    out.append("    __global const float* k,")
    out.append("    __global const float* v,")
    out.append("    __global float* output,")
    out.append("    __global float* scratch)")
    out.append("{")
    out.append(f"    __local float part[{lanes}];")
    out.append(f"    const int r = get_global_id(0) / {lanes};")
    out.append("    const int lid = get_local_id(0);")
    out.append(f"    const int atBase = get_global_id(1) * {rows * dim};")
    out.append(f"    const int qBase = atBase + r * {dim};")
    out.append(f"    __local float w[{rows}];")
    out.append(f"    const int limit = {limit};")
    out.append("")
    out.append("    // pass 1: score every key into the local slice and keep the max")
    out.append("    float m = -INFINITY;")
    out.append("    for (int s = lid; s < limit; s += " + str(lanes) + ")")
    out.append("    {")
    if (dim % 4) == 0:
        out.append(f"        float4 dot4 = (float4)(0.0f);")
        out.append(f"        for (int d = 0; d < {dim // 4}; d++)")
        out.append(f"            dot4 += *(__global const float4*)(q + qBase + 4 * d)"
                   f" * *(__global const float4*)(k + atBase + s * {dim} + 4 * d);")
        out.append(f"        const float score = ((dot4.x + dot4.y) + (dot4.z + dot4.w)) * {scale:.9f}f;")
    else:
        out.append(f"        float dot = 0.0f;")
        out.append(f"        for (int d = 0; d < {dim}; d++)")
        out.append(f"            dot += q[qBase + d] * k[atBase + s * {dim} + d];")
        out.append(f"        const float score = dot * {scale:.9f}f;")
    out.append("        w[s] = score;")
    out.append("        m = max(m, score);")
    out.append("    }")
    out.append("    part[lid] = m;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] = max(part[lid], part[lid + step]);")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    m = part[0];")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("")
    out.append("    // pass 2: exponentiate against the max and sum for the normaliser")
    out.append("    float sum = 0.0f;")
    out.append("    for (int s = lid; s < limit; s += " + str(lanes) + ")")
    out.append("    {")
    out.append("        const float e = exp(w[s] - m);")
    out.append("        w[s] = e;")
    out.append("        sum += e;")
    out.append("    }")
    out.append("    part[lid] = sum;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    sum = part[0];")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    out.append("")
    out.append("    // pass 3: one lane per output column, weighted sum over the keys")
    out.append(f"    for (int d = lid; d < {dim}; d += {lanes})")
    out.append("    {")
    out.append("        float acc = 0.0f;")
    out.append("        for (int s = 0; s < limit; s++)")
    out.append(f"            acc += w[s] * v[atBase + s * {dim} + d];")
    out.append("        output[qBase + d] = acc / sum;")
    out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCAttention(rows, dim, causal, batch=1):
    tag = f"M{rows}_D{dim}" + ("_CAUSAL" if causal else "") + batchTag(batch)
    pref = attentionCPrefix(rows, dim, causal, batch)
    name = attentionKernelName(rows, dim, causal, batch)
    lanes = attentionPlan(rows)
    kFloats = rows * dim
    scratchFloats = rows * rows
    initBound = (6.0 / dim) ** 0.5
    dispatch = (f"\tCL_Dispatch1D(ctx, &layer->pip, {rows * lanes}, layer->local);" if batch == 1 else
                f"\tCL_Dispatch2D(ctx, &layer->pip, {rows * lanes}, {batch}, layer->local, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   rows={rows} dim={dim} causal={int(bool(causal))} batch={batch}")
    out.append(f"// dims: batch {batch} x (q,k,v [{rows}][{dim}] -> out [{rows}][{dim}]) | scratch [{batch}][{rows}][{rows}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENATTN_{tag}_Q_FLOATS       ({batch} * {rows} * {dim})")
    out.append(f"#define KGENATTN_{tag}_K_FLOATS       ({batch} * {rows} * {dim})")
    out.append(f"#define KGENATTN_{tag}_V_FLOATS       ({batch} * {rows} * {dim})")
    out.append(f"#define KGENATTN_{tag}_SCRATCH_FLOATS ({batch} * {rows} * {rows})")
    out.append("")
    out.append("#ifndef KGEN_ATTENTION_LAYER_DEFINED")
    out.append("#define KGEN_ATTENTION_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer keys;        // rows*DIM floats")
    out.append("\tCL_Buffer values;      // rows*DIM floats")
    out.append("\tCL_Buffer scratch;     // rows*rows float attention weights")
    out.append("\tCL_Buffer inputBuf;    // rows*DIM float queries, scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;   // rows*DIM floats")
    out.append("\tfloat *hostKeys;       // owned CPU copies, kept in sync by SetWeights")
    out.append("\tfloat *hostValues;")
    out.append("\tint rows;")
    out.append("\tint dim;")
    out.append("\tint causal;")
    out.append("\tsize_t local;")
    out.append("} KGenAttentionLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel; keys/values NULL = random (kaiming-uniform)")
    out.append(f"static inline KGenAttentionLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *keys, const float *values) {{")
    out.append("\tKGenAttentionLayer layer = {0};")
    out.append(f"\tlayer.rows = {rows};")
    out.append(f"\tlayer.dim = {dim};")
    out.append(f"\tlayer.causal = {int(bool(causal))};")
    out.append(f"\tlayer.local = {lanes};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostKeys = malloc(KGENATTN_{tag}_K_FLOATS * sizeof(float));")
    out.append(f"\tlayer.hostValues = malloc(KGENATTN_{tag}_V_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostKeys == NULL || layer.hostValues == NULL) {")
    out.append('\t\tprintf("[KGen] keys/values allocation failed\\n");')
    out.append("\t\tfree(layer.hostKeys);")
    out.append("\t\tfree(layer.hostValues);")
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("\tif (keys != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostKeys, keys, KGENATTN_{tag}_K_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGENATTN_{tag}_K_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostKeys[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append("\tif (values != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostValues, values, KGENATTN_{tag}_V_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGENATTN_{tag}_V_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostValues[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append(f"\tlayer.keys = CL_Buffer_CreateFromData(ctx, KGENATTN_{tag}_K_FLOATS * sizeof(float), (void *)layer.hostKeys, CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.values = CL_Buffer_CreateFromData(ctx, KGENATTN_{tag}_V_FLOATS * sizeof(float), (void *)layer.hostValues, CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.scratch = CL_Buffer_Create(ctx, KGENATTN_{tag}_SCRATCH_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENATTN_{tag}_Q_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENATTN_{tag}_Q_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads keys (and values when not NULL)")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenAttentionLayer *layer, const float *keys, const float *values) {{")
    out.append("\tif (keys != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostKeys, keys, KGENATTN_{tag}_K_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->keys, (void *)layer->hostKeys, KGENATTN_{tag}_K_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("\tif (values != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostValues, values, KGENATTN_{tag}_V_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->values, (void *)layer->hostValues, KGENATTN_{tag}_V_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenAttentionLayer *layer, CL_Buffer *q, CL_Buffer *output) {{")
    out.append(f"\tif (q->size < KGENATTN_{tag}_Q_FLOATS * sizeof(float) || output->size < KGENATTN_{tag}_Q_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, q);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->keys);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->values);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 4, &layer->scratch);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenAttentionLayer *layer, const float *q, float *output) {{")
    out.append("\tif (q == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)q, KGENATTN_{tag}_Q_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENATTN_{tag}_Q_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostKeys/hostValues += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenAttentionLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostKeys, KGENATTN_{tag}_K_FLOATS, amount);")
    out.append(f"\tKGen_MutateWeights(layer->hostValues, KGENATTN_{tag}_V_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->keys, (void *)layer->hostKeys, KGENATTN_{tag}_K_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->values, (void *)layer->hostValues, KGENATTN_{tag}_V_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostKeys/hostValues, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenAttentionLayer *layer) {{")
    out.append("\tfree(layer->hostKeys);")
    out.append("\tfree(layer->hostValues);")
    out.append("\tCL_Buffer_Destroy(&layer->keys);")
    out.append("\tCL_Buffer_Destroy(&layer->values);")
    out.append("\tCL_Buffer_Destroy(&layer->scratch);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCAffine(rows, dim, batch=1):
    tag = f"M{rows}_D{dim}" + batchTag(batch)
    pref = affineCPrefix(rows, dim, batch)
    name = affineKernelName(rows, dim, batch)
    rows *= batch
    local = min(64, nextPow2(rows * dim))
    gOut = roundUp(rows * dim, local)
    total = rows * dim
    # gamma=1 / beta=0 keeps an untrained layer an identity, matching BatchNorm's
    # fresh-model behaviour (scale 1 = gamma/sqrt(1 + eps) ~ 1).
    initGamma = 1.0 / (1.00001 ** 0.5)

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   rows={rows} dim={dim}")
    out.append(f"// dims: in {rows}x{dim} -> out {rows}x{dim} | scale [{dim}] | shift [{dim}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENAFFINE_{tag}_FLOATS       ({total})")
    out.append(f"#define KGENAFFINE_{tag}_SCALE_FLOATS  ({dim})")
    out.append(f"#define KGENAFFINE_{tag}_SHIFT_FLOATS  ({dim})")
    out.append("")
    out.append("#ifndef KGEN_AFFINE_LAYER_DEFINED")
    out.append("#define KGEN_AFFINE_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer scale;      // DIM floats (folded gamma/sqrt(var+eps))")
    out.append("\tCL_Buffer shift;      // DIM floats (folded beta - mean*scale)")
    out.append("\tCL_Buffer inputBuf;   // rows*DIM floats, scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;  // rows*DIM floats")
    out.append("\tfloat *hostScale;     // owned CPU copies, kept in sync by SetWeights")
    out.append("\tfloat *hostShift;")
    out.append("\tint rows;")
    out.append("\tint dim;")
    out.append("\tsize_t local;")
    out.append("} KGenAffineLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel; scale NULL = 1/sqrt(1+eps), shift NULL = zeros")
    out.append(f"static inline KGenAffineLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *scale, const float *shift) {{")
    out.append("\tKGenAffineLayer layer = {0};")
    out.append(f"\tlayer.rows = {rows};")
    out.append(f"\tlayer.dim = {dim};")
    out.append(f"\tlayer.local = {local};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostScale = malloc(KGENAFFINE_{tag}_SCALE_FLOATS * sizeof(float));")
    out.append(f"\tlayer.hostShift = malloc(KGENAFFINE_{tag}_SHIFT_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostScale == NULL || layer.hostShift == NULL) {")
    out.append('\t\tprintf("[KGen] scale/shift allocation failed\\n");')
    out.append("\t\tfree(layer.hostScale);")
    out.append("\t\tfree(layer.hostShift);")
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append(f"\tfor (int i = 0; i < KGENAFFINE_{tag}_SCALE_FLOATS; i++)")
    out.append(f"\t\tlayer.hostScale[i] = scale != NULL ? scale[i] : {initGamma:.6f}f;")
    out.append(f"\tfor (int i = 0; i < KGENAFFINE_{tag}_SHIFT_FLOATS; i++)")
    out.append("\t\tlayer.hostShift[i] = shift != NULL ? shift[i] : 0.0f;")
    out.append(f"\tlayer.scale = CL_Buffer_CreateFromData(ctx, KGENAFFINE_{tag}_SCALE_FLOATS * sizeof(float), (void *)layer.hostScale, CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.shift = CL_Buffer_CreateFromData(ctx, KGENAFFINE_{tag}_SHIFT_FLOATS * sizeof(float), (void *)layer.hostShift, CL_MEM_READ_ONLY);")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENAFFINE_{tag}_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENAFFINE_{tag}_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads the folded scale and shift")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenAffineLayer *layer, const float *scale, const float *shift) {{")
    out.append("\tif (scale != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostScale, scale, KGENAFFINE_{tag}_SCALE_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->scale, (void *)layer->hostScale, KGENAFFINE_{tag}_SCALE_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("\tif (shift != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostShift, shift, KGENAFFINE_{tag}_SHIFT_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->shift, (void *)layer->hostShift, KGENAFFINE_{tag}_SHIFT_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenAffineLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENAFFINE_{tag}_FLOATS * sizeof(float) || output->size < KGENAFFINE_{tag}_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->scale);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->shift);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {gOut}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenAffineLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENAFFINE_{tag}_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENAFFINE_{tag}_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostScale/hostShift += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenAffineLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostScale, KGENAFFINE_{tag}_SCALE_FLOATS, amount);")
    out.append(f"\tKGen_MutateWeights(layer->hostShift, KGENAFFINE_{tag}_SHIFT_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->scale, (void *)layer->hostScale, KGENAFFINE_{tag}_SCALE_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->shift, (void *)layer->hostShift, KGENAFFINE_{tag}_SHIFT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostScale/hostShift, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenAffineLayer *layer) {{")
    out.append("\tfree(layer->hostScale);")
    out.append("\tfree(layer->hostShift);")
    out.append("\tCL_Buffer_Destroy(&layer->scale);")
    out.append("\tCL_Buffer_Destroy(&layer->shift);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def globalAvgKernelName(width, height, channels, batch=1):
    return f"cnn2dGlobalAvg_w{width}_h{height}_c{channels}" + batchMark(batch)


def globalAvgCPrefix(width, height, channels, batch=1):
    return f"KGenGlobalAvg_w{width}_h{height}_c{channels}" + batchMark(batch)


def globalAvgPlan(width, height, channels):
    """(groups, vectorized, lanes): one group per channel quad (per channel when scalar),
    each reduced by `lanes` work items over the pixels."""
    vectorized = (channels % 4) == 0
    groups = channels // 4 if vectorized else channels
    lanes = nextPow2(min(width * height, SOFTMAX_MAX_LANES))
    return groups, vectorized, lanes


def generateKernelGlobalAvg(width, height, channels, batch=1):
    """out[c] = mean over all pixels of channel c: [H, W, C] -> [C].

    The vectorised plan keeps a float4 accumulator along the channel axis, so the
    four components are four different channels: they are reduced separately
    (lanes 0..lanes-1 hold component 0, +lanes component 1, and so on) instead of
    being summed together.
    """
    if min(width, height, channels) < 1:
        raise ValueError("width, height and channels must be >= 1")

    name = globalAvgKernelName(width, height, channels, batch)
    groups, vec, lanes = globalAvgPlan(width, height, channels)
    pixels = width * height
    comps = 4 if vec else 1
    meanDiv = float(pixels)

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{channels} (mean over the whole map, per channel)")
    out.append(f"// plan: {lanes} work item(s) per channel group over {pixels} pixels"
               + (", float4 channel quads" if vec else ""))
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    out.append(f"    __local float part[{comps * lanes}];")
    out.append(f"    const int cq = get_global_id(0) / {lanes};")
    out.append("    const int lid = get_local_id(0);")
    out.append(f"    const int inBase = get_global_id(1) * {pixels * channels};")
    out.append(f"    const int outBase = get_global_id(1) * {channels};")
    out.append("")
    if vec:
        out.append("    float4 a = (float4)(0.0f);")
        out.append(f"    for (int p = lid; p < {pixels}; p += {lanes})")
        out.append(f"        a += *(__global const float4*)(input + inBase + p * {channels} + cq * 4);")
        out.append(f"    part[lid] = a.x;")
        out.append(f"    part[{lanes} + lid] = a.y;")
        out.append(f"    part[{2 * lanes} + lid] = a.z;")
        out.append(f"    part[{3 * lanes} + lid] = a.w;")
    else:
        out.append("    float sum = 0.0f;")
        out.append(f"    for (int p = lid; p < {pixels}; p += {lanes})")
        out.append(f"        sum += input[inBase + p * {channels} + cq];")
        out.append("    part[lid] = sum;")
    out.append("    barrier(CLK_LOCAL_MEM_FENCE);")
    if lanes > 1:
        out.append(f"    for (int step = {lanes // 2}; step > 0; step >>= 1)")
        out.append("    {")
        if vec:
            out.append("        if (lid < step)")
            out.append("        {")
            for comp in range(comps):
                base = comp * lanes
                out.append(f"            part[{base} + lid] += part[{base} + lid + step];")
            out.append("        }")
        else:
            out.append("        if (lid < step) part[lid] += part[lid + step];")
        out.append("        barrier(CLK_LOCAL_MEM_FENCE);")
        out.append("    }")
    out.append("    if (lid != 0) return;")
    out.append("")
    if vec:
        out.append(f"    *(__global float4*)(output + outBase + cq * 4) = (float4)(")
        for comp in range(comps):
            sep = "," if comp < comps - 1 else ");"
            out.append(f"        part[{comp * lanes}] / {meanDiv:.1f}f{sep}")
    else:
        out.append(f"    output[outBase + cq] = part[0] / {meanDiv:.1f}f;")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCGlobalAvg(width, height, channels, batch=1):
    tag = f"W{width}_H{height}_C{channels}" + batchTag(batch)
    pref = globalAvgCPrefix(width, height, channels, batch)
    name = globalAvgKernelName(width, height, channels, batch)
    groups, vec, lanes = globalAvgPlan(width, height, channels)
    inFloats = width * height * channels * batch
    gOut = groups * lanes
    dispatch = (f"\tCL_Dispatch1D(ctx, &layer->pip, {gOut}, layer->local);" if batch == 1 else
                f"\tCL_Dispatch2D(ctx, &layer->pip, {gOut}, {batch}, layer->local, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{channels} (global average)")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENGLOBALAVG_{tag}_IN_FLOATS  ({inFloats})")
    out.append(f"#define KGENGLOBALAVG_{tag}_OUT_FLOATS ({channels * batch})")
    out.append("")
    out.append("#ifndef KGEN_GLOBALAVG_LAYER_DEFINED")
    out.append("#define KGEN_GLOBALAVG_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer inputBuf;   // scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;  // channels floats")
    out.append("\tint width;")
    out.append("\tint height;")
    out.append("\tint channels;")
    out.append("\tsize_t local;")
    out.append("} KGenGlobalAvgLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenGlobalAvgLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenGlobalAvgLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.local = {lanes};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENGLOBALAVG_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENGLOBALAVG_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenGlobalAvgLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENGLOBALAVG_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENGLOBALAVG_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenGlobalAvgLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENGLOBALAVG_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENGLOBALAVG_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenGlobalAvgLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCLayerNorm(rows, dim, batch=1):
    tag = f"M{rows}_D{dim}" + batchTag(batch)
    pref = layerNormCPrefix(rows, dim, batch)
    name = layerNormKernelName(rows, dim, batch)
    rows *= batch
    lanes = layerNormPlan(dim)
    total = rows * dim

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   rows={rows} dim={dim}")
    out.append(f"// dims: in {rows}x{dim} -> out {rows}x{dim} | gamma [{dim}] | beta [{dim}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENLN_{tag}_FLOATS       ({total})")
    out.append(f"#define KGENLN_{tag}_GAMMA_FLOATS ({dim})")
    out.append(f"#define KGENLN_{tag}_BETA_FLOATS  ({dim})")
    out.append("")
    out.append("#ifndef KGEN_LAYERNORM_LAYER_DEFINED")
    out.append("#define KGEN_LAYERNORM_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer gamma;      // DIM floats")
    out.append("\tCL_Buffer beta;       // DIM floats")
    out.append("\tCL_Buffer inputBuf;   // rows*DIM floats, scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;  // rows*DIM floats")
    out.append("\tfloat *hostGamma;     // owned CPU copies, kept in sync by SetWeights")
    out.append("\tfloat *hostBeta;")
    out.append("\tint rows;")
    out.append("\tint dim;")
    out.append("\tsize_t local;")
    out.append("} KGenLayerNormLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel; gamma NULL = ones, beta NULL = zeros; allocates the buffers")
    out.append(f"static inline KGenLayerNormLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *gamma, const float *beta) {{")
    out.append("\tKGenLayerNormLayer layer = {0};")
    out.append(f"\tlayer.rows = {rows};")
    out.append(f"\tlayer.dim = {dim};")
    out.append(f"\tlayer.local = {lanes};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostGamma = malloc(KGENLN_{tag}_GAMMA_FLOATS * sizeof(float));")
    out.append(f"\tlayer.hostBeta = malloc(KGENLN_{tag}_BETA_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostGamma == NULL || layer.hostBeta == NULL) {")
    out.append('\t\tprintf("[KGen] gamma/beta allocation failed\\n");')
    out.append("\t\tfree(layer.hostGamma);")
    out.append("\t\tfree(layer.hostBeta);")
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append(f"\tfor (int i = 0; i < KGENLN_{tag}_GAMMA_FLOATS; i++)")
    out.append("\t\tlayer.hostGamma[i] = gamma != NULL ? gamma[i] : 1.0f;")
    out.append(f"\tfor (int i = 0; i < KGENLN_{tag}_BETA_FLOATS; i++)")
    out.append("\t\tlayer.hostBeta[i] = beta != NULL ? beta[i] : 0.0f;")
    out.append(f"\tlayer.gamma = CL_Buffer_CreateFromData(ctx, KGENLN_{tag}_GAMMA_FLOATS * sizeof(float), (void *)layer.hostGamma, CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.beta = CL_Buffer_CreateFromData(ctx, KGENLN_{tag}_BETA_FLOATS * sizeof(float), (void *)layer.hostBeta, CL_MEM_READ_ONLY);")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENLN_{tag}_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENLN_{tag}_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads gamma and beta")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenLayerNormLayer *layer, const float *gamma, const float *beta) {{")
    out.append("\tif (gamma != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostGamma, gamma, KGENLN_{tag}_GAMMA_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->gamma, (void *)layer->hostGamma, KGENLN_{tag}_GAMMA_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("\tif (beta != NULL) {")
    out.append(f"\t\tmemcpy(layer->hostBeta, beta, KGENLN_{tag}_BETA_FLOATS * sizeof(float));")
    out.append(f"\t\tCL_Buffer_Write(ctx, &layer->beta, (void *)layer->hostBeta, KGENLN_{tag}_BETA_FLOATS * sizeof(float));")
    out.append("\t}")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenLayerNormLayer *layer, CL_Buffer *input, CL_Buffer *output, float eps) {{")
    out.append(f"\tif (input->size < KGENLN_{tag}_FLOATS * sizeof(float) || output->size < KGENLN_{tag}_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->gamma);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, &layer->beta);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 3, output);")
    out.append("\tCL_SetArgFloat(&layer->pip, 4, eps);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {rows * lanes}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenLayerNormLayer *layer, const float *input, float *output, float eps) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENLN_{tag}_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf, eps);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENLN_{tag}_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostGamma/hostBeta += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenLayerNormLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostGamma, KGENLN_{tag}_GAMMA_FLOATS, amount);")
    out.append(f"\tKGen_MutateWeights(layer->hostBeta, KGENLN_{tag}_BETA_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->gamma, (void *)layer->hostGamma, KGENLN_{tag}_GAMMA_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->beta, (void *)layer->hostBeta, KGENLN_{tag}_BETA_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostGamma/hostBeta, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenLayerNormLayer *layer) {{")
    out.append("\tfree(layer->hostGamma);")
    out.append("\tfree(layer->hostBeta);")
    out.append("\tCL_Buffer_Destroy(&layer->gamma);")
    out.append("\tCL_Buffer_Destroy(&layer->beta);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def pixelShuffleKernelName(width, height, channels, upscale, batch=1):
    return f"cnn2dPixelShuffle_w{width}_h{height}_c{channels}_r{upscale}" + batchMark(batch)


def pixelShuffleCPrefix(width, height, channels, upscale, batch=1):
    return f"KGenPixelShuffle_w{width}_h{height}_c{channels}_r{upscale}" + batchMark(batch)


def embeddingKernelName(vocab, dim, count, batch=1):
    return f"cnn2dEmbedding_v{vocab}_d{dim}_n{count}" + batchMark(batch)


def embeddingCPrefix(vocab, dim, count, batch=1):
    return f"KGenEmbedding_v{vocab}_d{dim}_n{count}" + batchMark(batch)


def generateKernelEmbedding(vocab, dim, count, batch=1):
    """out[i][:] = table[indices[i]][:], one work item per output float (or float4).

    The indices buffer is int32.  The bench feeds it through the same float slot
    every other config uses, which is safe because the bytes are uploaded verbatim.
    """
    if min(vocab, dim, count) < 1:
        raise ValueError("vocab, dim and count must be >= 1")

    name = embeddingKernelName(vocab, dim, count, batch)
    count *= batch  # batch is a longer index list, so the body is unchanged
    vec = (dim % 4) == 0
    quads = dim // 4 if vec else 0
    units = count * quads if vec else count * dim

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// vocab={vocab} dim={dim} count={count}")
    out.append(f"// dims: {count} int32 indices -> out {count}x{dim} rows of a [{vocab}][{dim}] table")
    out.append("// plan: float4 row copies" if vec else "// plan: scalar row copies")
    out.append("// params: indices, table, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const int* indices,")
    out.append("    __global const float* table,")
    out.append("    __global float* output)")
    out.append("{")
    out.append("    const int g = get_global_id(0);")
    out.append(f"    if (g >= {units}) return;")
    if vec:
        out.append(f"    const int i = g / {quads};")
        out.append(f"    const int q = g % {quads};")
        out.append("    const int row = indices[i];")
        out.append(f"    if (row < 0 || row >= {vocab}) return;")
        out.append("    *(__global float4*)(output + i * " + str(dim) + " + q * 4) =")
        out.append(f"        *(__global const float4*)(table + row * {dim} + q * 4);")
    else:
        out.append(f"    const int i = g / {dim};")
        out.append(f"    const int c = g % {dim};")
        out.append("    const int row = indices[i];")
        out.append(f"    if (row < 0 || row >= {vocab}) return;")
        out.append(f"    output[g] = table[row * {dim} + c];")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCEmbedding(vocab, dim, count, batch=1):
    tag = f"V{vocab}_D{dim}_N{count}" + batchTag(batch)
    pref = embeddingCPrefix(vocab, dim, count, batch)
    name = embeddingKernelName(vocab, dim, count, batch)
    count *= batch
    local = min(64, nextPow2(count * dim))
    gOut = roundUp(count * dim, local)
    initBound = (6.0 / dim) ** 0.5

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   vocab={vocab} dim={dim} count={count}")
    out.append(f"// dims: {count} int32 indices -> out {count}x{dim} | table [{vocab}][{dim}]")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"#define KGENEMBED_{tag}_INDEX_COUNT   ({count})")
    out.append(f"#define KGENEMBED_{tag}_OUT_FLOATS    ({count} * {dim})")
    out.append(f"#define KGENEMBED_{tag}_TABLE_FLOATS  ({vocab} * {dim})")
    out.append("")
    out.append("#ifndef KGEN_EMBEDDING_LAYER_DEFINED")
    out.append("#define KGEN_EMBEDDING_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer table;      // VOCAB*DIM floats")
    out.append("\tCL_Buffer inputBuf;   // COUNT int32 indices, scratch for the host-array _Run path")
    out.append("\tCL_Buffer outputBuf;  // COUNT*DIM floats")
    out.append("\tfloat *hostTable;     // owned CPU copy, kept in sync by SetWeights")
    out.append("\tint vocab;")
    out.append("\tint dim;")
    out.append("\tint count;")
    out.append("\tsize_t local;")
    out.append("} KGenEmbeddingLayer;")
    out.append("#endif")
    out.append("")
    out.append("// Init: builds the kernel; table NULL = random (kaiming-uniform); allocates the buffers")
    out.append(f"static inline KGenEmbeddingLayer {pref}_Init(CL_Context *ctx, const char *clPath, const float *table) {{")
    out.append("\tKGenEmbeddingLayer layer = {0};")
    out.append(f"\tlayer.vocab = {vocab};")
    out.append(f"\tlayer.dim = {dim};")
    out.append(f"\tlayer.count = {count};")
    out.append(f"\tlayer.local = {local};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.hostTable = malloc(KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float));")
    out.append("\tif (layer.hostTable == NULL) {")
    out.append('\t\tprintf("[KGen] table allocation failed\\n");')
    out.append("\t\tCL_Pipeline_Destroy(&layer.pip);")
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("\tif (table != NULL) {")
    out.append(f"\t\tmemcpy(layer.hostTable, table, KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float));")
    out.append("\t} else {")
    out.append(f"\t\tfor (int i = 0; i < KGENEMBED_{tag}_TABLE_FLOATS; i++)")
    out.append(f"\t\t\tlayer.hostTable[i] = {initBound:.6f}f * (2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f);")
    out.append("\t}")
    out.append(f"\tlayer.table = CL_Buffer_CreateFromData(ctx, KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float), (void *)layer.hostTable, CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENEMBED_{tag}_INDEX_COUNT * sizeof(int), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENEMBED_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// SetWeights: uploads the embedding table")
    out.append(f"static inline void {pref}_SetWeights(CL_Context *ctx, KGenEmbeddingLayer *layer, const float *table) {{")
    out.append(f"\tmemcpy(layer->hostTable, table, KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float));")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->table, (void *)layer->hostTable, KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenEmbeddingLayer *layer, CL_Buffer *indices, CL_Buffer *output) {{")
    out.append(f"\tif (indices->size < KGENEMBED_{tag}_INDEX_COUNT * sizeof(int) || output->size < KGENEMBED_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, indices);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, &layer->table);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 2, output);")
    out.append(f"\tCL_Dispatch1D(ctx, &layer->pip, {gOut}, layer->local);")
    out.append("}")
    out.append("")
    out.append("// Run: host indices -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenEmbeddingLayer *layer, const int *indices, float *output) {{")
    out.append("\tif (indices == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)indices, KGENEMBED_{tag}_INDEX_COUNT * sizeof(int));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENEMBED_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Mutate: hostTable += amount * U[-1, 1], then re-uploads")
    out.append(f"static inline void {pref}_Mutate(CL_Context *ctx, KGenEmbeddingLayer *layer, float amount) {{")
    out.append(f"\tKGen_MutateWeights(layer->hostTable, KGENEMBED_{tag}_TABLE_FLOATS, amount);")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->table, (void *)layer->hostTable, KGENEMBED_{tag}_TABLE_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases hostTable, GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenEmbeddingLayer *layer) {{")
    out.append("\tfree(layer->hostTable);")
    out.append("\tCL_Buffer_Destroy(&layer->table);")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def pixelShufflePlan(channels):
    """channel groups per output pixel, laid out over global_id(0)."""
    return channels // 4 if channels % 4 == 0 else 1


def outputQuadItems(outFloats):
    """Work items when each stores four consecutive output floats, or 0.

    A channels-last body that steps one channel at a time writes `channels`
    scalars per pixel, which is a partial sector per lane whenever the channel
    count is not a multiple of four.  Four consecutive output floats are
    contiguous whatever the channel count, so one item can own a whole float4.
    """
    return outFloats // 4 if outFloats % 4 == 0 else 0


STORE_QUAD_GROUP = 128   # work items per group in the float4-store output form


def generateKernelPixelShuffle(width, height, channels, upscale, batch=1):
    """torch.nn.PixelShuffle(upscale): (H,W,C*r^2) -> (H*r,W*r,C), channels-last.

    The r*r sub-images packed in the channel dimension become an r-times denser
    spatial grid: out[y*r + i][x*r + j][c] = in[y][x][c*r*r + i*r + j].
    """
    if min(width, height, channels, upscale) < 1:
        raise ValueError("width, height, channels and upscale must be >= 1")

    outW = width * upscale
    outH = height * upscale
    inChannels = channels * upscale * upscale
    name = pixelShuffleKernelName(width, height, channels, upscale, batch)
    vec = (channels % 4) == 0
    groups = pixelShufflePlan(channels)
    outFloats = outW * outH * channels
    quads = 0 if vec else outputQuadItems(outFloats)
    inPlane = width * height * inChannels

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} upscale={upscale} batch={batch} -> {outW}x{outH}")
    out.append(f"// dims: in {batch}x{width}x{height}x{inChannels} -> out {batch}x{outW}x{outH}x{channels} | pixel shuffle x{upscale}, channels-last")
    out.append(f"// out[y*{upscale} + i][x*{upscale} + j][c] = in[y][x][c*{upscale * upscale} + i*{upscale} + j]")
    if vec:
        out.append(f"// plan: {groups} channel group(s) over global_id(0), float4 stores")
    elif quads:
        out.append(f"// plan: {quads} output float4(s) over global_id(0)")
    out.append("// params: input, output")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output)")
    out.append("{")
    if vec:
        out.append("    const int g0 = get_global_id(0);")
        out.append(f"    const int x = g0 / {groups};")
        out.append(f"    const int cq = g0 % {groups};")
        out.append("    const int y = get_global_id(1);")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (x >= {outW} || y >= {outH}) return;")
        out.append("")
        out.append(f"    const int sub = (y % {upscale}) * {upscale} + (x % {upscale});")
        out.append(f"    const int src = bn * {inPlane} + ((y / {upscale}) * {width} + (x / {upscale})) * {inChannels}"
                   f" + sub + cq * {4 * upscale * upscale};")
        out.append(f"    const int dst = bn * {outFloats} + (y * {outW} + x) * {channels} + cq * 4;")
        out.append("")
        out.append("    float4 v;")
        for c in range(4):
            offset = "" if c == 0 else f" + {c * upscale * upscale}"
            out.append(f"    v.{'xyzw'[c]} = input[src{offset}];")
        out.append("    *(__global float4*)(output + dst) = v;")
    elif quads:
        rowFloats = outW * channels
        out.append("    const int f0 = get_global_id(0) * 4;")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (f0 >= {outFloats}) return;")
        out.append("")
        out.append("    float4 v;")
        for j, comp in enumerate("xyzw"):
            out.append("    {")
            out.append(f"        const int f = f0{'' if j == 0 else f' + {j}'};")
            out.append(f"        const int y = f / {rowFloats};")
            out.append(f"        const int x = f / {channels} - y * {outW};")
            out.append(f"        const int sub = (y % {upscale}) * {upscale} + (x % {upscale});")
            out.append(f"        const int src = ((y / {upscale}) * {width} + (x / {upscale})) * {inChannels}"
                       f" + sub + (f - (y * {outW} + x) * {channels}) * {upscale * upscale};")
            out.append(f"        v.{comp} = input[bn * {inPlane} + src];")
            out.append("    }")
        out.append("")
        out.append(f"    *(__global float4*)(output + bn * {outFloats} + f0) = v;")
    else:
        out.append("    const int x = get_global_id(0);")
        out.append("    const int y = get_global_id(1);")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (x >= {outW} || y >= {outH}) return;")
        out.append("")
        out.append(f"    const int sub = (y % {upscale}) * {upscale} + (x % {upscale});")
        out.append(f"    const int src = bn * {inPlane} + ((y / {upscale}) * {width} + (x / {upscale})) * {inChannels} + sub;")
        out.append(f"    const int dst = bn * {outFloats} + (y * {outW} + x) * {channels};")
        out.append(f"    for (int c = 0; c < {channels}; c++)")
        out.append(f"        output[dst + c] = input[src + c * {upscale * upscale}];")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCPixelShuffle(width, height, channels, upscale, batch=1):
    tag = f"W{width}_H{height}_C{channels}_R{upscale}" + batchTag(batch)
    pref = pixelShuffleCPrefix(width, height, channels, upscale, batch)
    name = pixelShuffleKernelName(width, height, channels, upscale, batch)
    outW = width * upscale
    outH = height * upscale
    inChannels = channels * upscale * upscale
    groups = pixelShufflePlan(channels)
    quads = 0 if channels % 4 == 0 else outputQuadItems(outW * outH * channels)
    if quads:
        gx = roundUp(quads, STORE_QUAD_GROUP)
        gy = 1
        localX, localY = STORE_QUAD_GROUP, 1
    else:
        gx = roundUp(outW * groups, 16)
        gy = roundUp(outH, 16)
        localX, localY = 16, 16
    dispatch = (f"\tCL_Dispatch2D(ctx, &layer->pip, {gx}, {gy}, layer->localX, layer->localY);" if batch == 1 else
                f"\tCL_Dispatch3D(ctx, &layer->pip, {gx}, {gy}, {batch}, layer->localX, layer->localY, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} upscale={upscale} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{inChannels} -> out {batch}x{outW}x{outH}x{channels} (pixel shuffle x{upscale}, channels-last)")
    out.append("// ---------------------------------------------------------------------------")
    out.append("// Guarded: the struct is also in the skeleton preamble, and this block may be")
    out.append("// appended to a header that already has it.")
    out.append("#ifndef KGEN_PIXELSHUFFLE_LAYER_DEFINED")
    out.append("#define KGEN_PIXELSHUFFLE_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer inputBuf;")
    out.append("\tCL_Buffer outputBuf;")
    out.append("\tint width;        // input width (output width = width * upscale)")
    out.append("\tint height;       // input height (output height = height * upscale)")
    out.append("\tint channels;     // output channels (input channels = channels * upscale^2)")
    out.append("\tint upscale;")
    out.append("\tint outWidth;")
    out.append("\tint outHeight;")
    out.append("\tsize_t localX;")
    out.append("\tsize_t localY;")
    out.append("} KGenPixelShuffleLayer;")
    out.append("#endif")
    out.append("")
    out.append(f"#define KGENPIXELSHUFFLE_{tag}_IN_FLOATS  ({batch} * {width} * {height} * {inChannels})")
    out.append(f"#define KGENPIXELSHUFFLE_{tag}_OUT_FLOATS ({batch} * {outW} * {outH} * {channels})")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenPixelShuffleLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenPixelShuffleLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.upscale = {upscale};")
    out.append(f"\tlayer.outWidth = {outW};")
    out.append(f"\tlayer.outHeight = {outH};")
    out.append(f"\tlayer.localX = {localX};")
    out.append(f"\tlayer.localY = {localY};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENPIXELSHUFFLE_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENPIXELSHUFFLE_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenPixelShuffleLayer *layer, CL_Buffer *input, CL_Buffer *output) {{")
    out.append(f"\tif (input->size < KGENPIXELSHUFFLE_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENPIXELSHUFFLE_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenPixelShuffleLayer *layer, const float *input, float *output) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENPIXELSHUFFLE_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENPIXELSHUFFLE_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenPixelShuffleLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def bilinearKernelName(width, height, channels, upscale, batch=1):
    return f"cnn2dBilinear_w{width}_h{height}_c{channels}_r{upscale}" + batchMark(batch)


def bilinearCPrefix(width, height, channels, upscale, batch=1):
    return f"KGenBilinear_w{width}_h{height}_c{channels}_r{upscale}" + batchMark(batch)


def generateKernelBilinear(width, height, channels, upscale, batch=1):
    """Bilinear upscale x`upscale` for a (H,W,C) channels-last tensor, align_corners=false.

    Matches torch.nn.functional.interpolate(mode="bilinear", align_corners=False):
    src = max((dst + 0.5) / r - 0.5, 0) with the far tap clamped to the last pixel.
    """
    if min(width, height, channels, upscale) < 1:
        raise ValueError("width, height, channels and upscale must be >= 1")

    outW = width * upscale
    outH = height * upscale
    name = bilinearKernelName(width, height, channels, upscale, batch)
    outFloats = outW * outH * channels
    quads = outputQuadItems(outFloats)
    inPlane = width * height * channels

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {name} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// width={width} height={height} channels={channels} upscale={upscale} batch={batch} -> {outW}x{outH}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (bilinear x{upscale}, align_corners=false, channels-last)")
    if quads:
        out.append(f"// plan: {quads} output float4(s) over global_id(0)")
    out.append("// params: input, output, accumulate")
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"__kernel void {name}(")
    out.append("    __global const float* input,")
    out.append("    __global float* output,")
    out.append("    const int accumulate)")
    out.append("{")
    if quads:
        rowFloats = outW * channels
        rowStride = width * channels
        out.append("    const int f0 = get_global_id(0) * 4;")
        out.append("    const int bn = get_global_id(2);")
        out.append(f"    if (f0 >= {outFloats}) return;")
        out.append(f"    const int inBase = bn * {inPlane};")
        out.append(f"    const int outBase = bn * {outFloats};")
        out.append("")
        out.append("    float4 v;")
        for j, comp in enumerate("xyzw"):
            out.append("    {")
            out.append(f"        const int f = f0{'' if j == 0 else f' + {j}'};")
            out.append(f"        const int y = f / {rowFloats};")
            out.append(f"        const int x = f / {channels} - y * {outW};")
            out.append(f"        const int c = f - (y * {outW} + x) * {channels};")
            out.append(f"        const float sx = max((x + 0.5f) / {upscale} - 0.5f, 0.0f);")
            out.append(f"        const float sy = max((y + 0.5f) / {upscale} - 0.5f, 0.0f);")
            out.append("        const int x0 = (int)sx;")
            out.append("        const int y0 = (int)sy;")
            out.append(f"        const int x1 = (x0 + 1 < {width}) ? (x0 + 1) : x0;")
            out.append(f"        const int y1 = (y0 + 1 < {height}) ? (y0 + 1) : y0;")
            out.append("        const float tx = sx - (float)x0;")
            out.append("        const float ty = sy - (float)y0;")
            out.append("")
            out.append(f"        const int row0 = y0 * {rowStride};")
            out.append(f"        const int row1 = y1 * {rowStride};")
            out.append(f"        const int col0 = x0 * {channels};")
            out.append(f"        const int col1 = x1 * {channels};")
            out.append("        const float v00 = input[inBase + row0 + col0 + c];")
            out.append("        const float v01 = input[inBase + row0 + col1 + c];")
            out.append("        const float v10 = input[inBase + row1 + col0 + c];")
            out.append("        const float v11 = input[inBase + row1 + col1 + c];")
            out.append("        const float top = v00 + (v01 - v00) * tx;")
            out.append("        const float bottom = v10 + (v11 - v10) * tx;")
            out.append(f"        v.{comp} = top + (bottom - top) * ty;")
            out.append("    }")
        out.append("")
        out.append("    *(__global float4*)(output + outBase + f0) = accumulate ? *(__global const float4*)(output + outBase + f0) + v : v;")
        out.append("}")
        return "\n".join(out) + "\n"

    out.append("    const int x = get_global_id(0);")
    out.append("    const int y = get_global_id(1);")
    out.append("    const int bn = get_global_id(2);")
    out.append(f"    if (x >= {outW} || y >= {outH}) return;")
    out.append("")
    out.append(f"    const float sx = max((x + 0.5f) / {upscale} - 0.5f, 0.0f);")
    out.append(f"    const float sy = max((y + 0.5f) / {upscale} - 0.5f, 0.0f);")
    out.append("    const int x0 = (int)sx;")
    out.append("    const int y0 = (int)sy;")
    out.append(f"    const int x1 = (x0 + 1 < {width}) ? (x0 + 1) : x0;")
    out.append(f"    const int y1 = (y0 + 1 < {height}) ? (y0 + 1) : y0;")
    out.append("    const float tx = sx - (float)x0;")
    out.append("    const float ty = sy - (float)y0;")
    out.append(f"    const int inBase = bn * {inPlane};")
    out.append("")
    out.append(f"    const int row0 = inBase + y0 * {width} * {channels};")
    out.append(f"    const int row1 = inBase + y1 * {width} * {channels};")
    out.append(f"    const int col0 = x0 * {channels};")
    out.append(f"    const int col1 = x1 * {channels};")
    out.append(f"    const int dst = bn * {outFloats} + (y * {outW} + x) * {channels};")
    out.append(f"    for (int c = 0; c < {channels}; c++)")
    out.append("    {")
    out.append("        const float v00 = input[row0 + col0 + c];")
    out.append("        const float v01 = input[row0 + col1 + c];")
    out.append("        const float v10 = input[row1 + col0 + c];")
    out.append("        const float v11 = input[row1 + col1 + c];")
    out.append("        const float top = v00 + (v01 - v00) * tx;")
    out.append("        const float bottom = v10 + (v11 - v10) * tx;")
    out.append("        const float value = top + (bottom - top) * ty;")
    out.append("        output[dst + c] = accumulate ? output[dst + c] + value : value;")
    out.append("    }")
    out.append("}")
    return "\n".join(out) + "\n"


def generateCBilinear(width, height, channels, upscale, batch=1):
    tag = f"W{width}_H{height}_C{channels}_R{upscale}" + batchTag(batch)
    pref = bilinearCPrefix(width, height, channels, upscale, batch)
    name = bilinearKernelName(width, height, channels, upscale, batch)
    outW = width * upscale
    outH = height * upscale
    quads = outputQuadItems(outW * outH * channels)
    if quads:
        gx = roundUp(quads, STORE_QUAD_GROUP)
        gy = 1
        localX, localY = STORE_QUAD_GROUP, 1
    else:
        gx = roundUp(outW, 16)
        gy = roundUp(outH, 16)
        localX, localY = 16, 16
    dispatch = (f"\tCL_Dispatch2D(ctx, &layer->pip, {gx}, {gy}, layer->localX, layer->localY);" if batch == 1 else
                f"\tCL_Dispatch3D(ctx, &layer->pip, {gx}, {gy}, {batch}, layer->localX, layer->localY, 1);")

    out = []
    out.append("// ---------------------------------------------------------------------------")
    out.append(f"// {pref} -- generated by generateKernel.py (do not edit by hand)")
    out.append(f"// kernel: {name}   width={width} height={height} channels={channels} upscale={upscale} batch={batch}")
    out.append(f"// dims: in {batch}x{width}x{height}x{channels} -> out {batch}x{outW}x{outH}x{channels} (bilinear x{upscale}, align_corners=false, channels-last)")
    out.append("// ---------------------------------------------------------------------------")
    out.append("// Guarded: the struct is also in the skeleton preamble, and this block may be")
    out.append("// appended to a header that already has it.")
    out.append("#ifndef KGEN_BILINEAR_LAYER_DEFINED")
    out.append("#define KGEN_BILINEAR_LAYER_DEFINED")
    out.append("typedef struct {")
    out.append("\tCL_Pipeline pip;")
    out.append("\tCL_Buffer inputBuf;")
    out.append("\tCL_Buffer outputBuf;")
    out.append("\tint width;        // input width (output width = width * upscale)")
    out.append("\tint height;       // input height (output height = height * upscale)")
    out.append("\tint channels;     // channels (same in and out)")
    out.append("\tint upscale;")
    out.append("\tint outWidth;")
    out.append("\tint outHeight;")
    out.append("\tsize_t localX;")
    out.append("\tsize_t localY;")
    out.append("} KGenBilinearLayer;")
    out.append("#endif")
    out.append("")
    out.append(f"#define KGENBILINEAR_{tag}_IN_FLOATS  ({batch} * {width} * {height} * {channels})")
    out.append(f"#define KGENBILINEAR_{tag}_OUT_FLOATS ({batch} * {outW} * {outH} * {channels})")
    out.append("")
    out.append("// Init: builds the kernel and the scratch buffers (no weights)")
    out.append(f"static inline KGenBilinearLayer {pref}_Init(CL_Context *ctx, const char *clPath) {{")
    out.append("\tKGenBilinearLayer layer = {0};")
    out.append(f"\tlayer.width = {width};")
    out.append(f"\tlayer.height = {height};")
    out.append(f"\tlayer.channels = {channels};")
    out.append(f"\tlayer.upscale = {upscale};")
    out.append(f"\tlayer.outWidth = {outW};")
    out.append(f"\tlayer.outHeight = {outH};")
    out.append(f"\tlayer.localX = {localX};")
    out.append(f"\tlayer.localY = {localY};")
    out.append("")
    out.append(f'\tlayer.pip = CL_Pipeline_FromFile(ctx, clPath, "{name}", NULL);')
    out.append("\tif (layer.pip.kernel == NULL) {")
    out.append(f'\t\tprintf("[KGen] failed to build kernel {name} from %s\\n", clPath);')
    out.append("\t\treturn layer;")
    out.append("\t}")
    out.append("")
    out.append(f"\tlayer.inputBuf = CL_Buffer_Create(ctx, KGENBILINEAR_{tag}_IN_FLOATS * sizeof(float), CL_MEM_READ_ONLY);")
    out.append(f"\tlayer.outputBuf = CL_Buffer_Create(ctx, KGENBILINEAR_{tag}_OUT_FLOATS * sizeof(float), CL_MEM_READ_WRITE);")
    out.append("\treturn layer;")
    out.append("}")
    out.append("")
    out.append("// Forward: dispatches on CL buffers (zero-copy chaining; accumulate adds into the existing output)")
    out.append(f"static inline void {pref}_Forward(CL_Context *ctx, KGenBilinearLayer *layer, CL_Buffer *input, CL_Buffer *output, int accumulate) {{")
    out.append(f"\tif (input->size < KGENBILINEAR_{tag}_IN_FLOATS * sizeof(float) || output->size < KGENBILINEAR_{tag}_OUT_FLOATS * sizeof(float)) {{")
    out.append(f'\t\tprintf("[KGen] buffer too small for {name}\\n");')
    out.append("\t\treturn;")
    out.append("\t}")
    out.append("\tCL_SetArgBuffer(&layer->pip, 0, input);")
    out.append("\tCL_SetArgBuffer(&layer->pip, 1, output);")
    out.append("\tCL_SetArgInt(&layer->pip, 2, accumulate);")
    out.append(dispatch)
    out.append("}")
    out.append("")
    out.append("// Run: host input -> scratch buffers -> Forward -> host output")
    out.append(f"static inline void {pref}_Run(CL_Context *ctx, KGenBilinearLayer *layer, const float *input, float *output, int accumulate) {{")
    out.append("\tif (input == NULL || output == NULL) return;")
    out.append(f"\tCL_Buffer_Write(ctx, &layer->inputBuf, (void *)input, KGENBILINEAR_{tag}_IN_FLOATS * sizeof(float));")
    out.append(f"\t{pref}_Forward(ctx, layer, &layer->inputBuf, &layer->outputBuf, accumulate);")
    out.append(f"\tCL_Buffer_Read(ctx, &layer->outputBuf, output, KGENBILINEAR_{tag}_OUT_FLOATS * sizeof(float));")
    out.append("}")
    out.append("")
    out.append("// Destroy: releases GPU buffers and the pipeline")
    out.append(f"static inline void {pref}_Destroy(KGenBilinearLayer *layer) {{")
    out.append("\tCL_Buffer_Destroy(&layer->inputBuf);")
    out.append("\tCL_Buffer_Destroy(&layer->outputBuf);")
    out.append("\tCL_Pipeline_Destroy(&layer->pip);")
    out.append("}")
    return "\n".join(out) + "\n"


def appendC(path, anchor, source):
    if not path.exists():
        raise FileNotFoundError(f"C header not found: {path}")
    text = path.read_text()
    if re.search(rf"\b{re.escape(anchor)}\b", text):
        return False
    idx = text.rfind(CORE_END_MARKER)
    if idx == -1:
        raise ValueError(f"marker '{CORE_END_MARKER}' not found in {path}")
    path.write_text(text[:idx] + "\n" + source + "\n" + text[idx:])
    return True


def appendKernel(path, name, source):
    if not path.exists():
        raise FileNotFoundError(f"kernel file not found: {path}")
    text = path.read_text()
    if re.search(rf"\b{re.escape(name)}\b", text):
        return False
    with path.open("a") as fh:
        if text and not text.endswith("\n"):
            fh.write("\n")
        fh.write("\n" + source)
    return True


def promptInt(label, minimum=1, default=None):
    prompt = f"{label} [{default}]: " if default is not None else f"{label}: "
    while True:
        raw = input(prompt).strip()
        if raw == "" and default is not None:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("please enter an integer")
            continue
        if value < minimum:
            print(f"must be >= {minimum}")
            continue
        return value


def interactive():
    print("KernelGen interactive mode (press Ctrl+C to cancel)")
    mode = ""
    while mode not in ("conv", "pool", "avgpool", "globalavg", "dense", "denserows", "softmax", "softmaxrows", "pixelshuffle", "bilinear", "embedding", "layernorm", "affine", "attention"):
        mode = input("layer type (conv/pool/avgpool/globalavg/dense/denserows/softmax/softmaxrows/pixelshuffle/bilinear/embedding/layernorm/affine/attention): ").strip().lower()
    if mode == "dense":
        inputFloats = promptInt("inputFloats")
        outputFloats = promptInt("outputFloats")
        return mode, (inputFloats, outputFloats)
    if mode == "denserows":
        rows = promptInt("rows")
        inputFloats = promptInt("inputFloats")
        outputFloats = promptInt("outputFloats")
        return mode, (rows, inputFloats, outputFloats)
    if mode == "softmaxrows":
        rows = promptInt("rows")
        return mode, (rows, promptInt("count"))
    if mode == "embedding":
        return mode, (promptInt("vocab"), promptInt("dim"), promptInt("count"))
    if mode == "layernorm":
        return mode, (promptInt("rows"), promptInt("dim"))
    if mode == "affine":
        return mode, (promptInt("rows"), promptInt("dim"))
    if mode == "globalavg":
        return mode, (promptInt("width"), promptInt("height"), promptInt("channels"))
    if mode == "attention":
        return mode, (promptInt("rows"), promptInt("dim"), promptInt("causal (0/1)", minimum=0, default=0))
    if mode == "softmax":
        return mode, (promptInt("count"),)
    if mode in ("pixelshuffle", "bilinear"):
        width = promptInt("width")
        height = promptInt("height")
        channels = promptInt("channels (output; input = channels * upscale^2)" if mode == "pixelshuffle" else "channels")
        return mode, (width, height, channels, promptInt("upscale", default=2))
    width = promptInt("width")
    height = promptInt("height")
    channels = promptInt("channels")
    if mode == "conv":
        return mode, (width, height, channels, promptInt("filterSize"), promptInt("filters", default=1))
    return mode, (width, height, channels, promptInt("poolSize"))


def applyOutputOverrides(args):
    """Point KERNEL_FILE / C_HEADER_FILE at the requested scratch paths."""
    global KERNEL_FILE, C_HEADER_FILE
    if args.out_cl:
        KERNEL_FILE = Path(args.out_cl).resolve()
    if args.out_hdr:
        C_HEADER_FILE = Path(args.out_hdr).resolve()
    if args.fresh:
        writeSkeleton(KERNEL_FILE, C_HEADER_FILE)


def emitConv(width, height, channels, filterSize, filters=1, batch=1):
    name = kernelName(width, height, channels, filterSize, filters, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernel(width, height, channels, filterSize, filters, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = cFunctionPrefix(width, height, channels, filterSize, filters, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateC(width, height, channels, filterSize, filters, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "conv", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": width * height * channels * batch, "outFloats": width * height * filters * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "filterSize": filterSize, "filters": filters, "batch": batch}}


def emitPool(width, height, channels, poolSize, batch=1):
    name = poolKernelName(width, height, channels, poolSize, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelPool(width, height, channels, poolSize, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = poolCPrefix(width, height, channels, poolSize, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCPool(width, height, channels, poolSize, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "pool", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": width * height * channels * batch,
            "outFloats": (width // poolSize) * (height // poolSize) * channels * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "poolSize": poolSize, "batch": batch}}


def emitAvgPool(width, height, channels, poolSize, batch=1):
    name = avgPoolKernelName(width, height, channels, poolSize, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelAvgPool(width, height, channels, poolSize, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = avgPoolCPrefix(width, height, channels, poolSize, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCAvgPool(width, height, channels, poolSize, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "avgpool", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": width * height * channels * batch,
            "outFloats": (width // poolSize) * (height // poolSize) * channels * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "poolSize": poolSize, "batch": batch}}


def emitDense(inputFloats, outputFloats, batch=1):
    name = denseKernelName(inputFloats, outputFloats, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelDense(inputFloats, outputFloats, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = denseCPrefix(inputFloats, outputFloats, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCDense(inputFloats, outputFloats, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "dense", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": inputFloats * batch, "outFloats": outputFloats * batch,
            "params": {"inputFloats": inputFloats, "outputFloats": outputFloats, "batch": batch}}


def emitDenseRows(rows, inputFloats, outputFloats, batch=1):
    """Batched dense: one weight matrix applied to `rows` independent vectors."""
    name = denseRowsKernelName(rows, inputFloats, outputFloats, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelDenseRows(rows, inputFloats, outputFloats, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = denseRowsCPrefix(rows, inputFloats, outputFloats, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCDenseRows(rows, inputFloats, outputFloats, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "denseRows", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": rows * inputFloats * batch,
            "outFloats": rows * outputFloats * batch,
            "params": {"rows": rows, "inputFloats": inputFloats,
                       "outputFloats": outputFloats, "batch": batch}}


def emitSoftmax(count, batch=1):
    name = softmaxKernelName(count, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelSoftmax(count, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = softmaxCPrefix(count, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCSoftmax(count, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "softmax", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": count * batch, "outFloats": count * batch,
            "params": {"count": count, "batch": batch}}


def emitSoftmaxRows(rows, count, batch=1):
    """Row-wise softmax over the last axis of a [rows, count] tensor."""
    name = softmaxRowsKernelName(rows, count, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelSoftmaxRows(rows, count, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = softmaxRowsCPrefix(rows, count, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCSoftmaxRows(rows, count, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "softmaxRows", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": rows * count * batch, "outFloats": rows * count * batch,
            "params": {"rows": rows, "count": count, "batch": batch}}


def emitEmbedding(vocab, dim, count, batch=1):
    """Gather rows of a [vocab][dim] table by int32 indices."""
    name = embeddingKernelName(vocab, dim, count, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelEmbedding(vocab, dim, count, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = embeddingCPrefix(vocab, dim, count, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCEmbedding(vocab, dim, count, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "embedding", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": count * batch, "outFloats": count * dim * batch,
            "params": {"vocab": vocab, "dim": dim, "count": count, "batch": batch}}


def emitPixelShuffle(width, height, channels, upscale, batch=1):
    """torch.nn.PixelShuffle(upscale) for a (H,W,C*r^2) channels-last tensor."""
    name = pixelShuffleKernelName(width, height, channels, upscale, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelPixelShuffle(width, height, channels, upscale, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = pixelShuffleCPrefix(width, height, channels, upscale, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCPixelShuffle(width, height, channels, upscale, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "shuffle", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": width * height * channels * upscale * upscale * batch,
            "outFloats": (width * upscale) * (height * upscale) * channels * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "upscale": upscale, "batch": batch}}


def emitBilinear(width, height, channels, upscale, batch=1):
    """Align-corners-free bilinear upscale for a (H,W,C) channels-last tensor."""
    name = bilinearKernelName(width, height, channels, upscale, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelBilinear(width, height, channels, upscale, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = bilinearCPrefix(width, height, channels, upscale, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCBilinear(width, height, channels, upscale, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "bilinear", "kernel": name, "kernelAdded": kernelAdded, "cAdded": cAdded,
            "inFloats": width * height * channels * batch,
            "outFloats": (width * upscale) * (height * upscale) * channels * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "upscale": upscale, "batch": batch}}


def emitLayerNorm(rows, dim, batch=1):
    """Layer normalization over the last axis of a [rows, dim] tensor."""
    name = layerNormKernelName(rows, dim, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelLayerNorm(rows, dim, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = layerNormCPrefix(rows, dim, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCLayerNorm(rows, dim, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "layernorm", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": rows * dim * batch, "outFloats": rows * dim * batch,
            "params": {"rows": rows, "dim": dim, "batch": batch}}


def emitAffine(rows, dim, batch=1):
    """Per-channel scale/shift, i.e. a BatchNorm folded for inference."""
    name = affineKernelName(rows, dim, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name, generateKernelAffine(rows, dim, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = affineCPrefix(rows, dim, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init", generateCAffine(rows, dim, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "affine", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": rows * dim * batch, "outFloats": rows * dim * batch,
            "params": {"rows": rows, "dim": dim, "batch": batch}}


def emitGlobalAvg(width, height, channels, batch=1):
    """Mean over the whole map per channel: [H, W, C] -> [C]."""
    name = globalAvgKernelName(width, height, channels, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelGlobalAvg(width, height, channels, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = globalAvgCPrefix(width, height, channels, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCGlobalAvg(width, height, channels, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "globalavg", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": width * height * channels * batch,
            "outFloats": channels * batch,
            "params": {"width": width, "height": height, "channels": channels,
                       "batch": batch}}


def emitAttention(rows, dim, causal=False, batch=1):
    """Scaled dot-product attention over one sequence: (Q, K, V) -> [rows, dim]."""
    name = attentionKernelName(rows, dim, causal, batch)
    kernelAdded = appendKernel(KERNEL_FILE, name,
                               generateKernelAttention(rows, dim, causal, batch))
    announce(f"appended {name} to {KERNEL_FILE}" if kernelAdded
             else f"{name} already exists in {KERNEL_FILE}, nothing to do")

    pref = attentionCPrefix(rows, dim, causal, batch)
    cAdded = appendC(C_HEADER_FILE, f"{pref}_Init",
                     generateCAttention(rows, dim, causal, batch))
    announce(f"appended C helpers for {name} to {C_HEADER_FILE}" if cAdded
             else f"C helpers for {name} already exist in {C_HEADER_FILE}, nothing to do")
    return {"kind": "attention", "kernel": name, "kernelAdded": kernelAdded,
            "cAdded": cAdded, "inFloats": rows * dim * batch, "outFloats": rows * dim * batch,
            "params": {"rows": rows, "dim": dim, "causal": int(bool(causal)),
                       "batch": batch}}


def addIoArgs(parser):
    """Scratch-output options shared by every subcommand.

    --out-cl/--out-hdr redirect generation (default: the tracked files next to
    this script); --fresh rewrites the shared preamble first, so a bench can
    measure exactly this generator's output instead of a stale tracked file;
    --print-json replaces the human log with one machine-readable object.
    --batch B repeats the layer over B independent samples at compile time.
    """
    parser.add_argument("--batch", type=int, default=1,
                        help="independent samples per call, folded into the kernel (default 1)")
    parser.add_argument("--out-cl", metavar="PATH", default=None,
                        help="write kernels to PATH instead of ./ccnKernel2d.cl")
    parser.add_argument("--out-hdr", metavar="PATH", default=None,
                        help="write C helpers to PATH instead of ./kernelGen.h")
    parser.add_argument("--fresh", action="store_true",
                        help="rewrite the shared preamble in both outputs first")
    parser.add_argument("--print-json", action="store_true",
                        help="print one JSON object instead of the human log")


def main():
    global _QUIET
    argv = sys.argv[1:]
    if argv and argv[0].lstrip("+-").isdigit():
        argv = ["conv"] + argv

    if not argv:
        mode, params = interactive()
        params = params + (1,)
        emit = None
        args = None
    else:
        parser = argparse.ArgumentParser(usage="%(prog)s conv|pool|avgpool|globalavg|dense|denserows|softmax|softmaxrows|pixelshuffle|bilinear|embedding|layernorm|affine|attention ...")
        sub = parser.add_subparsers(dest="mode", required=True)

        p = sub.add_parser("conv", usage="%(prog)s conv width height channels filterSize [filters]")
        p.add_argument("width", type=int)
        p.add_argument("height", type=int)
        p.add_argument("channels", type=int)
        p.add_argument("filterSize", type=int)
        p.add_argument("filters", type=int, nargs="?", default=1)
        addIoArgs(p)

        p = sub.add_parser("pool", usage="%(prog)s pool width height channels poolSize")
        p.add_argument("width", type=int)
        p.add_argument("height", type=int)
        p.add_argument("channels", type=int)
        p.add_argument("poolSize", type=int)
        addIoArgs(p)

        p = sub.add_parser("avgpool", usage="%(prog)s avgpool width height channels poolSize")
        p.add_argument("width", type=int)
        p.add_argument("height", type=int)
        p.add_argument("channels", type=int)
        p.add_argument("poolSize", type=int)
        addIoArgs(p)

        p = sub.add_parser("dense", usage="%(prog)s dense inputFloats outputFloats")
        p.add_argument("inputFloats", type=int)
        p.add_argument("outputFloats", type=int)
        addIoArgs(p)

        p = sub.add_parser("denserows", usage="%(prog)s denserows rows inputFloats outputFloats")
        p.add_argument("rows", type=int, help="independent input vectors sharing one weight matrix")
        p.add_argument("inputFloats", type=int)
        p.add_argument("outputFloats", type=int)
        addIoArgs(p)

        p = sub.add_parser("softmax", usage="%(prog)s softmax count")
        p.add_argument("count", type=int)
        addIoArgs(p)

        p = sub.add_parser("softmaxrows", usage="%(prog)s softmaxrows rows count")
        p.add_argument("rows", type=int, help="rows normalized independently over count")
        p.add_argument("count", type=int, help="softmax width (sums to 1 per row)")
        addIoArgs(p)

        p = sub.add_parser("embedding", usage="%(prog)s embedding vocab dim count")
        p.add_argument("vocab", type=int, help="rows of the embedding table")
        p.add_argument("dim", type=int, help="floats per embedding row")
        p.add_argument("count", type=int, help="int32 indices to look up")
        addIoArgs(p)

        p = sub.add_parser("layernorm", usage="%(prog)s layernorm rows dim")
        p.add_argument("rows", type=int, help="rows normalized independently")
        p.add_argument("dim", type=int, help="floats per row (eps is a runtime arg)")
        addIoArgs(p)

        p = sub.add_parser("affine", usage="%(prog)s affine rows dim")
        p.add_argument("rows", type=int, help="rows of scale/shift application")
        p.add_argument("dim", type=int, help="floats per row (per-dimension scale/shift)")
        addIoArgs(p)

        p = sub.add_parser("globalavg", usage="%(prog)s globalavg width height channels")
        p.add_argument("width", type=int)
        p.add_argument("height", type=int)
        p.add_argument("channels", type=int)
        addIoArgs(p)

        p = sub.add_parser("attention", usage="%(prog)s attention rows dim [causal]")
        p.add_argument("rows", type=int, help="sequence length (queries = keys)")
        p.add_argument("dim", type=int, help="floats per query/key/value")
        p.add_argument("causal", type=int, nargs="?", default=0,
                       help="1 = row r may only attend to keys s <= r")
        addIoArgs(p)

        p = sub.add_parser("pixelshuffle",
                           usage="%(prog)s pixelshuffle width height channels upscale")
        p.add_argument("width", type=int, help="input width")
        p.add_argument("height", type=int, help="input height")
        p.add_argument("channels", type=int, help="output channels (input = channels * upscale^2)")
        p.add_argument("upscale", type=int, nargs="?", default=2, help="r of torch.nn.PixelShuffle(r)")
        addIoArgs(p)

        p = sub.add_parser("bilinear",
                           usage="%(prog)s bilinear width height channels upscale")
        p.add_argument("width", type=int, help="input width")
        p.add_argument("height", type=int, help="input height")
        p.add_argument("channels", type=int, help="channels (same in and out)")
        p.add_argument("upscale", type=int, nargs="?", default=2, help="upscale factor")
        addIoArgs(p)

        args = parser.parse_args(argv)
        if args.mode == "conv":
            params = (args.width, args.height, args.channels, args.filterSize, args.filters)
        elif args.mode == "pool":
            params = (args.width, args.height, args.channels, args.poolSize)
        elif args.mode == "avgpool":
            params = (args.width, args.height, args.channels, args.poolSize)
        elif args.mode == "dense":
            params = (args.inputFloats, args.outputFloats)
        elif args.mode == "denserows":
            params = (args.rows, args.inputFloats, args.outputFloats)
        elif args.mode in ("pixelshuffle", "bilinear"):
            params = (args.width, args.height, args.channels, args.upscale)
        elif args.mode == "softmax":
            params = (args.count,)
        elif args.mode == "softmaxrows":
            params = (args.rows, args.count)
        elif args.mode == "embedding":
            params = (args.vocab, args.dim, args.count)
        elif args.mode == "layernorm":
            params = (args.rows, args.dim)
        elif args.mode == "affine":
            params = (args.rows, args.dim)
        elif args.mode == "globalavg":
            params = (args.width, args.height, args.channels)
        elif args.mode == "attention":
            params = (args.rows, args.dim, args.causal)
        params = params + (args.batch,)
        mode = args.mode

    if args is not None:
        _QUIET = bool(args.print_json)
        applyOutputOverrides(args)

    if mode == "conv":
        info = emitConv(*params)
    elif mode == "pool":
        info = emitPool(*params)
    elif mode == "avgpool":
        info = emitAvgPool(*params)
    elif mode == "dense":
        info = emitDense(*params)
    elif mode == "denserows":
        info = emitDenseRows(*params)
    elif mode == "pixelshuffle":
        info = emitPixelShuffle(*params)
    elif mode == "bilinear":
        info = emitBilinear(*params)
    elif mode == "softmaxrows":
        info = emitSoftmaxRows(*params)
    elif mode == "embedding":
        info = emitEmbedding(*params)
    elif mode == "layernorm":
        info = emitLayerNorm(*params)
    elif mode == "affine":
        info = emitAffine(*params)
    elif mode == "globalavg":
        info = emitGlobalAvg(*params)
    elif mode == "attention":
        info = emitAttention(*params)
    else:
        info = emitSoftmax(*params)

    if args is not None and args.print_json:
        info["mode"] = mode
        info["cl"] = str(KERNEL_FILE)
        info["hdr"] = str(C_HEADER_FILE)
        info["fresh"] = bool(args.fresh)
        print(json.dumps(info))


if __name__ == "__main__":
    main()
