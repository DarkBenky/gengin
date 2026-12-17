"""gengin-optimizer MCP server (stdio).

Deterministic build/bench/profile/PR tools for the llmOpt/gengin sandbox.
File editing, code search, and terminal work are provided by the driving
harness (dsh, or the legacy Hermes Agent) — this server only exposes what
the harness cannot do itself: sandbox lifecycle, make/flame/bench
orchestration, perf annotation, regression bisection, clangd semantic
queries, the cheap advisory quick_ask classifier (Jev decisions), and
one-shot delegation to the small local code model.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

# Ensure the llmOpt directory is on the path so we can import sibling modules
_llmOpt_dir = os.path.dirname(os.path.abspath(__file__))
if _llmOpt_dir not in sys.path:
    sys.path.insert(0, _llmOpt_dir)

from mcp.server.fastmcp import FastMCP

import asm_tools as _asm
import getFunc as _gf
import main as _main
import quick_ask as _qa
import small_model as _sm

# All tools operate on llmOpt/gengin/ — a sandboxed copy of the renderer.
_gengin_dir = os.path.join(_llmOpt_dir, "gengin")
os.makedirs(_gengin_dir, exist_ok=True)
_main.PROJECT_DIR = _gengin_dir
_gf.init(base_dir=_gengin_dir)

mcp = FastMCP("gengin-optimizer")

# clangd needs compile_commands.json; generate it for a fresh sandbox.
_cc_json = os.path.join(_gengin_dir, "compile_commands.json")
if not os.path.exists(_cc_json):
    try:
        import contextlib
        import gen_compile_commands as _gcc
        with contextlib.redirect_stdout(sys.stderr):
            _gcc.generate(_gengin_dir)
    except Exception as e:
        print(f"[lsp] compile_commands.json generation skipped: {e}", file=sys.stderr)


# --- LSP helpers ---

def _getLspClient():
    """Lazily get or create the clangd client singleton."""
    import lsp_client as _lsp
    return _lsp.getClient(_gengin_dir)


def _symRange(sym: dict) -> dict:
    loc = sym.get("location", {})
    return sym.get("range") or loc.get("range") or sym.get("selectionRange", {})


def _symName(sym: dict) -> str:
    return sym.get("name", "?")


def _fmtLocation(uri: str, rng: dict) -> str:
    start = rng.get('start', {})
    end = rng.get('end', {})
    sl = start.get('line', 0) + 1
    el = end.get('line', 0) + 1
    fname = uri.replace('file://', '')
    return f"{fname}:{sl}" if sl == el else f"{fname}:{sl}-{el}"


def _fmtSeverity(sev: int) -> str:
    if sev == 1:
        return "ERROR"
    if sev == 2:
        return "WARN"
    if sev == 3:
        return "INFO"
    return f"SEV{sev}"


def _symbolPosition(symbol: str, rel_path: str | None = None) -> tuple[str, int, int] | None:
    """Resolve a symbol to (rel_path, line_0, char_0) via clangd, falling back
    to the getFunc index.  The file is re-indexed first because the harness may
    have edited it since the last index build."""
    funcs = _gf._functions
    structs = _gf._structs
    if rel_path is None:
        if symbol in funcs:
            rel_path = funcs[symbol]['file']
        elif symbol in structs:
            rel_path = structs[symbol]['file']
        else:
            return None

    _gf.refreshFile(rel_path)

    try:
        syms = _getLspClient().documentSymbol(rel_path)
        if syms:
            for s in syms:
                if _symName(s) == symbol:
                    start = _symRange(s).get("start", {})
                    return (rel_path, start.get("line", 0), start.get("character", 0))
    except Exception:
        pass

    funcs = _gf._functions
    structs = _gf._structs
    if symbol in funcs:
        info = funcs[symbol]
        col = info.get('sig', '').find(symbol)
        return (info['file'], info['start'] - 1, max(col, 0))
    if symbol in structs:
        info = structs[symbol]
        col = info.get('full', '').find(symbol)
        return (info['file'], info['start'] - 1, max(col, 0))
    return None


# ===================================================================
# Build & profiling
# ===================================================================

def _targetSha():
    """The commit the sandbox must be pinned to.

    In supervised sessions the supervisor sets GENGIN_TARGET_SHA so the agent
    can never rebase onto a later main commit. For manual use, fall back to
    the sandbox's current HEAD.
    """
    sha = os.environ.get("GENGIN_TARGET_SHA", "")
    if re.fullmatch(r"[0-9a-f]{40}", sha):
        return sha
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=_gengin_dir,
        ).stdout.strip()
        if re.fullmatch(r"[0-9a-f]{40}", head):
            return head
    except (subprocess.SubprocessError, OSError):
        pass
    raise RuntimeError(
        "GENGIN_TARGET_SHA is not set and the sandbox has no HEAD; "
        "cannot determine the target commit"
    )


@mcp.tool()
def git_pull_project() -> str:
    """Re-prepare the llmOpt/gengin sandbox at the pinned target commit
    (GENGIN_TARGET_SHA, or the sandbox HEAD for manual use), sync
    manifest-verified inputs, and re-index source files. The replacement is
    atomic: a failed preparation leaves the previous sandbox intact."""
    repo_url = os.environ.get("GENGIN_REPO_URL", "git@github.com:DarkBenky/gengin.git")
    branch = os.environ.get("GENGIN_TARGET_BRANCH", "main")
    target = _targetSha()
    inputs_dir = os.environ.get("GENGIN_INPUTS_DIR", "")
    old_cwd = os.getcwd()
    try:
        os.chdir(_llmOpt_dir)
        _main.PROJECT_DIR = "gengin"  # relative to llmOpt/
        _main.git_pull_project(
            repo_url, branch, target,
            inputs_dir=inputs_dir or None,
            session_id=os.environ.get("GENGIN_SESSION_ID", "manual"),
        )
        _main.PROJECT_DIR = _gengin_dir
    finally:
        os.chdir(old_cwd)
    _gf.init(base_dir=_gengin_dir)
    _main.BASELINE_RESULTS = None
    _main._clearEditStack()
    return f"Project prepared at {target} in llmOpt/gengin/ and indexed."


@mcp.tool()
def build_project() -> str:
    """Run `make clean && make` in the sandbox, after a fast `gcc -fsyntax-only`
    pass over changed .c files.  Raises on compilation failure.  Records an
    edit snapshot for bisect_regression()."""
    _main._captureEditSnapshot("edits before build_project")
    return _main.buildProject()


@mcp.tool()
def make_bench(allow_visual_change: bool = False) -> str:
    """Run `make bench` 5 times (median-aggregated) and compare against the
    baseline.  Returns JSON with `summary` (comparison; includes an
    auto-restore notice when a visual regression was detected), `bench_results`
    (scalar metrics), `visual` (per-frame SSIM/MSE when allow_visual_change)
    and `raw_stdout_preview`.  The first call establishes the baseline.

    Exact mode (default) auto-restores all sandbox changes on a significant
    MSE regression.  Set allow_visual_change=True only for a deliberate
    algorithm variation: the gate becomes SSIM (auto-restore below 0.85), the
    change is kept when frames stay similar, and the metrics feed the visual
    PR evidence.  Records an edit snapshot for bisect_regression()."""
    _main._captureEditSnapshot("edits before make_bench")
    result = _main.makeBench(allow_visual_change=allow_visual_change)
    _SESSION_STATE["bench_calls"] += 1
    results = {k: v for k, v in result["results"].items()
               if k not in ("frame_images", "frame_hashes")}
    payload = {
        "summary": result["summary"],
        "bench_results": results,
        "raw_stdout_preview": (result["stdout"] or "")[:2000],
    }
    if result.get("visual"):
        payload["visual"] = result["visual"]
    return json.dumps(payload, indent=2)


@mcp.tool()
def compare_bench_frames(label: str) -> str:
    """Compare the current bench frames against the pinned clean baseline and
    write visual evidence: full-size `before | after | diff(x4)` PNG
    composites plus metrics.json (MSE, RMSE, PSNR, SSIM, abs-diff stats)
    under screenshots/visual/<label>/ in the sandbox.

    Use after make_bench(allow_visual_change=true) for a visual PR, then pass
    the composite paths to create_pr(compareImagePaths=[...]).  Returns JSON
    with `out_dir` (sandbox-relative) and the metrics summary; `min_ssim` is
    the PR gate (>= 0.95)."""
    summary, out_dir = _main.compareBenchFrames(label)
    rel = os.path.relpath(out_dir, _main.PROJECT_DIR)
    per_frame = [
        {k: f[k] for k in ("index", "ssim", "mse", "psnr",
                           "pct_pixels_gt8", "composite")}
        for f in summary.get("per_frame", [])
    ]
    return json.dumps({
        "out_dir": rel,
        "min_ssim": summary["min_ssim"],
        "max_mse": summary["max_mse"],
        "frames": summary["frames"],
        "per_frame": per_frame,
    }, indent=2)


@mcp.tool()
def compare_images(before: str, after: str, label: str) -> str:
    """Compare two image files (BMP or PNG; sandbox-relative or absolute
    paths) and write a `before | after | diff(x4)` composite plus metrics.json
    under screenshots/visual/<label>/.

    Same metrics shape as compare_bench_frames.  Use for ad-hoc visual checks
    (e.g. tests/img screenshots); pass the composite to
    create_pr(compareImagePaths=[...]) when opening a visual PR."""
    summary, out_dir = _main.compareImages(before, after, label)
    rel = os.path.relpath(out_dir, _main.PROJECT_DIR)
    return json.dumps({"out_dir": rel, "summary": summary}, indent=2)


@mcp.tool()
def make_flame() -> dict:
    """Run `make flame` (perf record + flamegraph) and return total_samples,
    hot_functions (top 25) and hot_paths (top 20).  Prerequisite for
    hot_annotate_func / hot_annotate_file."""
    return _main.makeFlame()


@mcp.tool()
def machine_info() -> str:
    """Describe the machine running the benchmarks: hostname (the identity
    record in PR Environment sections), CPU, GPU(s), OpenCL device, compiler
    and kernel.

    Compare it against a PR's `machine` field (from list_pull_requests /
    fetch_pull_request): a different value means the PR was measured on
    another host and can be re-verified locally (see VERIFY in the prompt)."""
    return json.dumps(_main.machineInfo(), indent=2)


@mcp.tool()
def list_pull_requests(state: str = "all", limit: int = 10, page: int = 1) -> str:
    """List repository pull requests, their category labels and changed paths
    without modifying GitHub.

    state is all, open, closed, or merged. limit is 1-20. For merged results,
    page refers to GitHub's closed-PR pages and may return fewer than limit;
    sourcePageHasMore indicates whether another source page may have results.
    Every PR carries `labels` — the category label rules (see the prompt's
    PR CATEGORIES AND LABELS section); an empty list means the PR is
    unlabeled and needs backfilling. `machine` is the Environment marker
    (hostname) the PR's numbers were measured on; empty = created before the
    marker existed.
    """
    return json.dumps(_main.listPullRequests(state=state, limit=limit, page=page),
                      indent=2)


@mcp.tool()
def create_pr(title: str, body: str, imageOutputChange: bool,
              branch: str = "", commit_msg: str = "",
              compareImagePaths: list[str] | None = None,
              label: str = "") -> str:
    """Commit sandbox changes, push one focused branch, and open a GitHub PR
    via the REST API (requires GITHUB_TOKEN).

    label is REQUIRED by the workflow rules: exactly one category from
    Render Improvements, Render Improvements [Visual change / Performance],
    Render Improvements Visual [No/Minimal Cost], Flight Controller, Missile
    Controller, General Improvements, Readability Refactor, ML Improvements.
    One PR = one category; never fold two categories into one PR. General
    Improvements and Readability Refactor are additionally soft-locked to ONE
    system: such a PR never spans two module/directory families, and PRs from
    different systems are never folded together. A Readability Refactor PR
    claims NO speedup — its numbers only prove parity (make_bench not
    REGRESSED, image_mse 0.00). An unknown name is rejected.

    imageOutputChange is required: False for exact-match optimizations
    (screenshots/ is never staged); True for a deliberate visual change —
    then compareImagePaths must list the composite PNGs written by
    compare_bench_frames / compare_images (each needs a sibling metrics.json
    with min SSIM >= 0.95), the title is prefixed with "[visual] " and a
    Visual evidence section is appended to the body.

    Guards reject empty diffs, forbidden staged paths (logs/state/secrets),
    and non-descendant bases.  In supervised sessions the branch is derived
    automatically (llmopt/<short-sha>/<session-id>); pass it explicitly only
    to reuse an existing branch or in a manual session, e.g.
    "llmopt/<8-hex-sha>/<topic>" (7-40 hex accepted).  On credential errors
    (401/403) report `blocked`; do not hunt for other credentials.  Returns
    the PR URL."""
    return _main.createPR(title, body, branch, commit_msg or title,
                          image_output_change=imageOutputChange,
                          compare_image_paths=compareImagePaths,
                          label=label)


@mcp.tool()
def fetch_pull_request(number: int) -> str:
    """Fetch one pull request's head into the sandbox and report how it can be
    verified: title, labels, mergeable, files, diffstat, merge-base, and
    whether the diff applies to the current tree (`git apply --check`, dry
    run — the working tree is untouched).

    Use during PR consolidation to pick which open PRs to apply as uncommitted
    edits for individual make_bench / flight_bench runs while HEAD stays at the
    prepared SHA. `labels` shows the category (empty = unlabeled, backfill it
    with label_pull_request); `mergeable: false` flags a PR that needs the
    REPAIR triage (close it when the change is already at HEAD or no longer
    needed, port the conflicts when it still is). `body` carries the claimed
    numbers and the auto-appended `## Environment` section; `machine` is its
    marker — when it differs from `machine_info`, the PR was measured on
    another host and is a VERIFY candidate."""
    return json.dumps(_main.fetchPullRequest(number), indent=2)


@mcp.tool()
def label_pull_request(number: int, labels: list[str]) -> str:
    """Set the category label(s) on ONE open pull request (replace-semantics:
    the PR ends up with exactly these labels — normally exactly one).

    Names must come from the PR CATEGORIES AND LABELS list in the prompt.
    Refuses merged PRs. Use for: labeling a PR you just opened when
    create_pr's label param was not honored, backfilling unlabeled open PRs,
    and correcting a mis-categorized PR during untangling."""
    return json.dumps(_main.labelPullRequest(number, labels), indent=2)


@mcp.tool()
def close_pull_request(number: int, comment: str) -> str:
    """Close ONE open pull request with a mandatory evidence comment, e.g.
    "Consolidated into <PR-URL> after individual verification on <sha>: ...".

    Refuses merged or already-closed PRs.  Never for review feedback: the
    comment carries the evidence, and the PR must be folded into a
    consolidation PR, split out by untangle, broken under a local VERIFY gate,
    or diagnosed by REPAIR as already at HEAD / no longer needed."""
    return json.dumps(_main.closePullRequest(number, comment), indent=2)


@mcp.tool()
def comment_pull_request(number: int, comment: str) -> str:
    """Post ONE evidence comment on an open pull request without closing it.

    Use it for verification results on a foreign PR (VERIFY in the prompt):
    the verifying machine, the SHA, the local numbers, and the verdict
    (reproduced / not reproduced: host-specific / not reproduced: broken).
    Refuses merged or closed PRs. A BROKEN claim additionally gets
    close_pull_request with the same evidence; every other verdict only
    comments."""
    return json.dumps(_main.commentPullRequest(number, comment), indent=2)


@mcp.tool()
def flight_bench(steps: int = 0, capture_baseline: bool = False,
                 model: str = "", missile: str = "") -> str:
    """Run the flight-controller suite (deterministic, ~20 s) and compare it
    against the pinned baseline.  Metrics per tier - static, drift, weave, step,
    jink (moving targets that change direction and speed) - plus an aggregate:
    miss (closest-approach distance), hit rate against the hit radius, mean time
    to target over the scenarios that hit (tHitMean, -1 = no hits), control
    effort, saturation steps, and median controller cost in microseconds per
    step.  The first call on a clean controller captures the baseline; pass
    capture_baseline=True to re-capture it.  `steps` overrides the rollout
    length (a non-default length has no baseline and only reports absolute
    numbers).  `model` flies another simModels plane preset instead of the
    F-16C; `missile` runs the point-mass missile model instead (its guidance
    lives in flightControl.c).  Every vehicle is its own suite hash with its
    own pinned baseline."""
    result = _main.flightBench(steps=steps, capture_baseline=capture_baseline,
                               model=model, missile=missile)
    _SESSION_STATE["flight_calls"] += 1
    return json.dumps(result, indent=2)


@mcp.tool()
def flight_scenarios(model: str = "", missile: str = "") -> str:
    """List the flight suite: settings, tier list, scenario ids, and whether a
    baseline exists for the current HEAD and suite hash (model/missile select
    the vehicle, as in flight_bench)."""
    return json.dumps(_main.flightScenarios(model=model, missile=missile), indent=2)


@mcp.tool()
def flight_trace(scenario: str, steps: int = 0, label: str = "",
                 model: str = "", missile: str = "") -> str:
    """Run ONE flight scenario (id like "weave:2" from flight_scenarios) and
    write its trajectory to bench/results/flight_trace_<label>.csv (inside the
    sandbox, never staged), returning the metric block plus the first and last
    rows.  Use it to see how a controller change actually flies; model/missile
    as in flight_bench."""
    return json.dumps(_main.flightTrace(scenario, steps=steps, label=label,
                                        model=model, missile=missile), indent=2)


@mcp.tool()
def ml_bench(generator: str = "", suite: str = "core", configs: str = "",
             kind: str = "", reps: int = 0, capture_baseline: bool = False) -> str:
    """Run the generated-layer benchmark (machineLearning/generateKernel.py vs a
    seeded PyTorch reference).  Suites: smoke (4 cheap configs), core (53,
    default), stress (9 large shapes), edges (10 awkward ones), chain (6
    multi-layer graphs, three mixing the newer kinds), upscale (26, pixel
    shuffle, bilinear upscale and the
    SR net's 128x128 upscaler layers), srnet (23, the two SR upscaler training
    nets: 64->256 scale 4 and 128->256 scale 2 at C=256, plus smaller-HR and
    C=128 variants), batch (33, compile-time batch variants of every layer
    family at batch 4 plus batched chains and a batch-1 conv control), all
    (151, no duplicates).  Layer families: conv, pool,
    avgpool, globalavg, dense, denseRows (one weight matrix over N rows),
    softmax, softmaxRows (one row per work group), layernorm (eps is a runtime
    scalar), affine (folded BatchNorm), embedding (int32 gather), attention
    (keys in the weight slot, values in the bias slot, optional causal mask),
    shuffle,
    bilinear, chain; activations relu/sigmoid/tanh/silu/gelu/none.  Every
    config is compared against
    reference.bin before speed is reported; any deviation makes the verdict
    correctness_failure, so fix the math first.  Speed is compared with the
    pinned baseline for this suite and GPU: verdict is baseline_captured when
    this run wrote the baseline (clean tree only), no_baseline when there is
    none, otherwise improved/regressed/same.  `configs` is a comma separated
    list of ids from ml_scenarios instead of the suite, `kind` filters to one
    layer family, `reps` overrides the 20 reps, `quick=True` style fast
    coverage is `--suite smoke --reps 8`."""
    ids = [c.strip() for c in configs.split(",") if c.strip()] or None
    result = _main.mlBench(generator=generator, suite=suite, configs=ids,
                           kind=kind, reps=reps,
                           capture_baseline=capture_baseline)
    _SESSION_STATE["ml_bench_calls"] += 1
    return json.dumps(result, indent=2)


@mcp.tool()
def ml_scenarios() -> str:
    """List the layer suites: per config id/kind/shape, the suite hash, whether
    a baseline exists for it on this GPU, and the default reps/tolerances."""
    return json.dumps(_main.mlScenarios(), indent=2)


@mcp.tool()
def ml_trace(config: str, reps: int = 0) -> str:
    """Run ONE layer config (id from ml_scenarios) with 50 reps and return the
    full row: init ms, median/p10/p90 ms, GFLOP/s, GB/s, the deviation against
    the reference and the first bad element.  Use it when one config in a suite
    looks suspicious."""
    return json.dumps(_main.mlTrace(config, reps=reps), indent=2)


@mcp.tool()
def ml_parity(suite: str = "edges") -> str:
    """Run the shape-parity suite: odd widths/heights, 1x1 taps, 5x5 and 9x9
    kernels, channel and filter counts that are not multiples of four, pooling
    with stride 2 and 3, dense 1..4096 and softmax with large logits.  Any
    generation-time specialisation must keep all of these matching the
    reference."""
    return json.dumps(_main.mlBench(suite=suite), indent=2)


@mcp.tool()
def ml_model_parity(model: str = "demo", reps: int = 10) -> str:
    """Run ONE whole-model parity check: a real nn.Module and the equivalent
    chain spec are compared three ways - the module's forward, the PyTorch
    oracle over the spec, and the generated kernels.  `translationMaxAbs` is
    module-vs-oracle (it must be ~0; otherwise the spec does not describe the
    model), and `gpu.maxAbs` is oracle-vs-kernels.  Models: demo (conv, pool,
    conv, pool, dense, dense), srtail (conv, conv, conv, pixel shuffle) and
    attn (conv, dense, causal attention, dense; keys and values are free
    parameters so they can occupy the kernel's weight and bias slots).
    This is the only tool that validates a GRAPH rather than one kernel, so run
    it after any change that touches chaining, layout or element counts."""
    return json.dumps(_main.mlModelParity(model, reps=reps), indent=2)


@mcp.tool()
def ml_fuzz(kinds: str = "", count: int = 3, seed: int = 12345,
            reps: int = 5, batch_max: int = 1) -> str:
    """Run the random-shape correctness fuzz: `count` seeded random shapes per
    layer kind (odd and degenerate sizes, channel counts that are not multiples
    of four, awkward pool sizes, ...) checked against the PyTorch oracle.  A
    failure prints the exact config id and leaves the spec file behind, and the
    same seed reproduces the batch.  Use it after a kernel change to catch a
    break the fixed suites happen to miss; `kinds` is a comma separated subset
    (conv,pool,avgpool,globalavg,dense,denseRows,softmax,softmaxRows,
    layernorm,affine,embedding,shuffle,bilinear,attention), `batch_max > 1`
    spreads random batch sizes 1..batch_max over the shapes."""
    return json.dumps(_main.mlFuzz(kinds, count=count, seed=seed, reps=reps,
                                   batch_max=batch_max), indent=2)


_SESSION_STATUSES = ("pr_created", "no_change", "blocked", "failed")

# A no_change with too few measured runs is the failure mode the proxy coach
# cannot reach (the give-up wording only appears after the report).  Refuse it
# up to the cap, then accept, so a stubborn model cannot loop forever.
_NO_CHANGE_GUARD = os.environ.get("GENGIN_NO_CHANGE_GUARD", "1") != "0"
_NO_CHANGE_REFUSAL_CAP = int(os.environ.get("GENGIN_NO_CHANGE_GUARD_MAX", "2") or 2)
_NO_CHANGE_MIN_RUNS = int(os.environ.get("GENGIN_NO_CHANGE_MIN_RUNS", "3") or 3)
_SESSION_STATE = {"bench_calls": 0, "flight_calls": 0, "func_bench_calls": 0,
                  "ml_bench_calls": 0, "no_change_refusals": 0}


def _measuredRuns():
    return (_SESSION_STATE["bench_calls"] + _SESSION_STATE["flight_calls"]
            + _SESSION_STATE["func_bench_calls"]
            + _SESSION_STATE["ml_bench_calls"])


@mcp.tool()
def report_session_result(status: str, summary: str, pr_url: str = "") -> str:
    """Report the final session outcome to the supervisor. Call exactly once
    before exit. status must be one of: pr_created, no_change, blocked, failed.
    pr_url is required for pr_created and must be a GitHub pull URL. A
    no_change report is refused while the session has fewer than
    GENGIN_NO_CHANGE_MIN_RUNS (default 3) measured runs - follow the refusal
    and report again after more measured work."""
    if status not in _SESSION_STATUSES:
        return f"error: status must be one of {list(_SESSION_STATUSES)}, got {status!r}"
    if status == "pr_created" and not pr_url.startswith("https://github.com/"):
        return "error: pr_created requires a https://github.com/... pull URL"
    if status != "pr_created" and pr_url:
        return "error: pr_url is only valid with status=pr_created"

    if (status == "no_change" and _NO_CHANGE_GUARD
            and _measuredRuns() < _NO_CHANGE_MIN_RUNS
            and _SESSION_STATE["no_change_refusals"] < _NO_CHANGE_REFUSAL_CAP):
        _SESSION_STATE["no_change_refusals"] += 1
        return (
            "error: no_change refused - only %d measured run(s) this session "
            "(make_bench %d, flight_bench %d, run_func_bench %d, ml_bench %d; "
            "minimum %d). "
            "Keep working the CATEGORY LADDER from the prompt: re-seed the "
            "## Node map from a fresh make_flame, attempt the next untried row, "
            "or walk the flight / housekeeping / consolidation / "
            "general-improvements rungs. Refusal %d/%d."
            % (_measuredRuns(), _SESSION_STATE["bench_calls"],
               _SESSION_STATE["flight_calls"],
               _SESSION_STATE["func_bench_calls"],
               _SESSION_STATE["ml_bench_calls"], _NO_CHANGE_MIN_RUNS,
               _SESSION_STATE["no_change_refusals"], _NO_CHANGE_REFUSAL_CAP)
        )

    result_path = os.environ.get("GENGIN_SESSION_RESULT_PATH", "")
    if not result_path:
        return "error: GENGIN_SESSION_RESULT_PATH is not set (not a supervised session)"
    payload = {
        "schemaVersion": 1,
        "status": status,
        "summary": summary[:4000],
        "prUrl": pr_url,
        "targetSha": os.environ.get("GENGIN_TARGET_SHA", ""),
        "reportedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    tmp = result_path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, result_path)
    return f"session result recorded: {status}"


@mcp.tool()
def bisect_regression() -> str:
    """Find which recorded edit caused a benchmark regression by replaying the
    edit snapshots (recorded before build_project / make_bench) and
    re-benchmarking each.  Restores the sandbox afterwards.
    Requires a baseline (make_bench ran) and at least one edit snapshot."""
    return _main.bisectRegression()


# ===================================================================
# Micro-benchmark sandbox
# ===================================================================

@mcp.tool()
def create_func_bench(func_name: str, header_code: str, impl_code: str) -> str:
    """Create bench/<func_name>.h and bench/<func_name>.c for standalone
    micro-benchmarking.  header_code should hold the original function plus
    optimized variants; impl_code must implement main() that times each variant
    with clock_gettime, prints ns/call, and validates variants against the
    original."""
    return _main.createFuncBench(func_name, header_code, impl_code)


@mcp.tool()
def run_func_bench(func_name: str) -> str:
    """Build bench/<func_name>.c and run the binary.  Returns stdout with
    timing and validation output."""
    result = _main.runFuncBench(func_name)
    _SESSION_STATE["func_bench_calls"] += 1
    return result


@mcp.tool()
def run_perf_stat(func_name: str) -> str:
    """Run `perf stat` on the bench binary (cache-misses, cycles, instructions,
    branches, branch-misses) and return parsed counters with IPC, cache-miss
    rate, branch-miss rate, and interpretation guidance.  Call after
    run_func_bench."""
    return _main.runPerfStat(func_name)


@mcp.tool()
def delete_func_bench(func_name: str) -> str:
    """Remove bench/<func_name>.h, bench/<func_name>.c and the compiled binary."""
    return _main.deleteFuncBench(func_name)


# ===================================================================
# Assembly inspection (Godbolt-style)
# ===================================================================

@mcp.tool()
def show_asm(rel_path: str, func: str = "", extra_flags: str = "") -> str:
    """Compile one translation unit with the project's codegen flags and return
    Intel-syntax assembly.  Pass func to extract a single function; omit it for
    the whole file.  extra_flags adds target-specific defines such as
    -DFLIGHT_BENCH or -DBENCH_MODE.  This is per-TU clang -S output (LTO and PGO
    flags stripped), so use it as supporting evidence for vectorization, spills,
    hoisted loads, or branch removal -- not as a performance gate."""
    try:
        result = _asm.showAsm(_main.PROJECT_DIR, rel_path, func, extra_flags)
    except (_asm.AsmError, OSError, ValueError) as exc:
        result = {"error": str(exc)}
    return json.dumps(result, indent=2)


@mcp.tool()
def compare_asm(rel_path: str, func: str = "", base_ref: str = "HEAD",
                extra_flags: str = "") -> str:
    """Diff normalized assembly between the current working tree and base_ref
    (default HEAD).  Pass func to compare one function; omit it for the whole
    file.  extra_flags adds target-specific defines such as -DFLIGHT_BENCH or
    -DBENCH_MODE.  Returns a unified diff plus instruction/vector/branch deltas.
    Use it to confirm the mechanism of a candidate change; bench results and
    flight gates remain authoritative."""
    try:
        result = _asm.compareAsm(
            _main.PROJECT_DIR, rel_path, func, base_ref, extra_flags)
    except (_asm.AsmError, OSError, ValueError) as exc:
        result = {"error": str(exc)}
    return json.dumps(result, indent=2)


# ===================================================================
# Perf hotspot annotation
# ===================================================================

@mcp.tool()
def hot_annotate_func(func_name: str, threshold: float = 0.5) -> str:
    """Return func_name's source annotated with /* HOT X.X% */ markers on lines
    consuming >= threshold% of perf samples.  Requires perf.data from a previous
    make_flame() run."""
    return _gf.hotAnnotateFunc(func_name, threshold=threshold)


@mcp.tool()
def hot_annotate_file(rel_path: str, threshold: float = 0.5) -> str:
    """Return an entire source file annotated with per-line perf hotness merged
    across all its functions.  Requires perf.data from a previous make_flame()
    run."""
    return _gf.hotAnnotateFile(rel_path, threshold=threshold)


# ===================================================================
# LSP / clangd (read-only semantic queries)
# ===================================================================

@mcp.tool()
def lsp_definition(symbol: str, rel_path: str) -> str:
    """Go to the AST-exact definition of a symbol using clangd."""
    pos = _symbolPosition(symbol, rel_path)
    if pos is None:
        return f"Symbol '{symbol}' not found in the codebase index."
    f, line, char = pos
    defs = _getLspClient().definition(f, line, char)
    if defs is None:
        return "LSP: clangd not available or request failed."
    if not defs:
        return f"No definition found for '{symbol}'."
    return "\n".join([f"Definition of '{symbol}':"] +
                     [f"  {_fmtLocation(d['uri'], d['range'])}" for d in defs])


@mcp.tool()
def lsp_references(symbol: str, rel_path: str) -> str:
    """Find all semantic references to a symbol using clangd (more accurate
    than text search).  Returns file:line for every reference."""
    pos = _symbolPosition(symbol, rel_path)
    if pos is None:
        return f"Symbol '{symbol}' not found in the codebase index."
    f, line, char = pos
    refs = _getLspClient().references(f, line, char)
    if refs is None:
        return "LSP: clangd not available or request failed."
    if not refs:
        return f"No references found for '{symbol}'."
    return "\n".join([f"{len(refs)} reference(s) to '{symbol}':"] +
                     [f"  {_fmtLocation(r['uri'], r['range'])}" for r in refs])


@mcp.tool()
def lsp_call_hierarchy(symbol: str, rel_path: str, direction: str = "incoming") -> str:
    """Show the call hierarchy for a function: direction='incoming' lists who
    calls it, 'outgoing' lists what it calls.  Understand the blast radius
    before editing hot-path code."""
    pos = _symbolPosition(symbol, rel_path)
    if pos is None:
        return f"Symbol '{symbol}' not found in the codebase index."
    if direction not in ("incoming", "outgoing"):
        return f"direction must be 'incoming' or 'outgoing', got {direction!r}."
    f, line, char = pos
    calls = _getLspClient().callHierarchy(f, line, char, direction)
    if calls is None:
        return f"Call hierarchy not available for '{symbol}'."
    if not calls:
        label = "callers" if direction == "incoming" else "callees"
        return f"No {label} found for '{symbol}'."
    label = f"Callers of '{symbol}'" if direction == "incoming" else f"Functions called by '{symbol}'"
    lines = [f"{label} ({len(calls)}):"]
    for c in calls:
        node = c.get("from", {}) if direction == "incoming" else c.get("to", {})
        lines.append(f"  {node.get('name', '?')}  ({_fmtLocation(node.get('uri', ''), node.get('range', {}))})")
    return "\n".join(lines)


@mcp.tool()
def lsp_diagnostics(rel_path: str) -> str:
    """Compiler warnings/errors for a file via clangd publishDiagnostics
    (~1s vs ~30s for a full build).  Call before build_project."""
    diags = _getLspClient().diagnostics(rel_path)
    if diags is None:
        return "LSP: clangd not available."
    if not diags:
        return f"No diagnostics for {rel_path} — file is clean."
    lines = [f"Diagnostics for {rel_path} ({len(diags)} issue(s)):"]
    for d in sorted(diags, key=lambda x: (x.get('range', {}).get('start', {}).get('line', 0), x.get('severity', 4))):
        sev = _fmtSeverity(d.get("severity", 4))
        line = d.get("range", {}).get("start", {}).get("line", 0) + 1
        lines.append(f"  {rel_path}:{line}: [{sev}] {d.get('message', '')}")
    return "\n".join(lines)


@mcp.tool()
def lsp_diagnostics_all() -> str:
    """Diagnostics for every file clangd has parsed so far."""
    all_diags = _getLspClient().diagnosticsAll()
    if all_diags is None:
        return "No diagnostics — no files parsed yet."
    lines = [f"Diagnostics across {len(all_diags)} file(s):"]
    for fname, diags in sorted(all_diags.items()):
        fname_short = fname.replace('file://', '')
        for d in sorted(diags, key=lambda x: x.get('range', {}).get('start', {}).get('line', 0)):
            sev = _fmtSeverity(d.get("severity", 4))
            line = d.get("range", {}).get("start", {}).get("line", 0) + 1
            lines.append(f"  {fname_short}:{line}: [{sev}] {d.get('message', '')}")
    return "\n".join(lines)


@mcp.tool()
def quick_ask(question: str = "", context: str = "",
              choices: list[str] | None = None,
              yes_no: bool = False,
              questions: dict | None = None) -> str:
    """Ask a cheap, fast decision model (Jev) a narrow question over text
    YOU provide. Stateless and typed: it returns calibrated answers, never
    generated text, and knows nothing about the repo or this session.

    Modes (pass exactly one of choices, yes_no or questions):
      choices=[...]      -> {"choice": ..., "confidence"?, "probabilities"?}
      yes_no=True        -> {"noul": <P(yes), 0..1>}
      questions={name: {"type": "noul"|"choice"|"score",
                 "instructions": ..., "criteria": ...}}
                         -> {"answers": {name: ...}}  (answered in parallel,
                            one request - the cheapest way to ask several
                            judgments over the same context)

    Use it for classification, relevance, yes/no and other bulk judgments
    (e.g. "Is this idea already implemented?" with PR summaries as context).
    Limits: no multi-step reasoning, no code generation, no free text, no
    knowledge beyond the context. Verdicts can be wrong - check the
    confidence/probabilities and decide yourself. Identical calls are cached;
    every call is logged for audit. On failure returns {"error": ...} - retry
    once or decide yourself."""
    return json.dumps(_qa.quick_ask(question, context=context, choices=choices,
                                    yes_no=yes_no, questions=questions),
                      indent=2)


if _sm.is_enabled():
    # Local runs only (`gengin-opt.sh local` exports the flag): on cloud
    # presets the tool is not registered, so the session sees no stray tool.
    @mcp.tool()
    def delegate_to_small_model(task: str, context: str = "",
                                max_tokens: int = 0) -> str:
        """Hand ONE narrow, mechanical text job to the small local code model
        (Qwen2.5-Coder-7B, the same llama-server that serves FIM).

        This tool exists only on local runs (the small model shares this
        machine with the local main model, so a call is free and fast). The
        job must be bulk/mechanical: rename, reformat, extract fields, rewrite
        a snippet, or write one small function body from a spec you already
        have.

        IT IS A REALLY SMALL, DUMB MODEL: no planning, no repo access, no
        tools, no reasoning about the system - it only sees `task` +
        `context`. Its output is often subtly wrong, so give it the exact
        input text and then diff/compile/test whatever comes back. Never
        delegate design decisions, review, profiling or anything that needs
        judgement.

        Returns {"output": ...} (plus finish_reason / tokens / ms, and
        insufficient_context=true if it asked for more input) or
        {"error": ...}; finish_reason == "length" means the answer was cut
        off."""
        return json.dumps(
            _sm.delegate(task, context=context, max_tokens=max_tokens),
            indent=2)


if __name__ == "__main__":
    harness = (os.environ.get("GENGIN_HARNESS") or "dsh").strip().lower()
    setup_script = "setup-hermes.sh" if harness == "hermes" else "setup-dsh.sh"
    print(f"gengin-optimizer MCP server (stdio) — sandbox: {_gengin_dir}", file=sys.stderr)
    print(f"Indexed {len(_gf._functions)} functions in {len(_gf._sources)} source files.", file=sys.stderr)
    print("Domain tools; file editing/navigation is provided by the harness.", file=sys.stderr)
    print(f"Configure: llmOpt/scripts/{setup_script} — run: llmOpt/scripts/gengin-opt.sh", file=sys.stderr)
    mcp.run()
