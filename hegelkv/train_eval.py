"""Train one MEIS v3 arm and evaluate it on paired, held-out episodes."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, fields, replace
import inspect
from itertools import accumulate
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import time
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .interface import Config, ForwardResult, Kind, PublicBatch, ROLES, SLUGS, Trace
from .metrics import (
    TelemetryAccumulator,
    compute_summary_metrics,
    edge_single_summary,
    interchange_summary,
    pareto_hypervolume_3d,
    r3_causal_contrast,
    rand50_reference,
    worst_goal_floor,
)

if TYPE_CHECKING:
    from .bench_suite import Targets


REGIMES = ("r1", "r2", "r3", "r4", "r5")
_QUOTIENT_ARMS = ("m4_quotient_glued", "m4_quotient_portal")
ARMS = ("b0_flat", "b1_symtree", *SLUGS, "m6_unified", *_QUOTIENT_ARMS)
_R5_EVAL_PREFERENCES = (
    (1., 0., 0.), (0., 1., 0.), (0., 0., 1.),
    (.5, .5, 0.), (.5, 0., .5), (0., .5, .5), (1 / 3, 1 / 3, 1 / 3),
)


def _candidate_spans(
    trace: Trace, cfg: Config, public: PublicBatch, topology: str, *,
    allow_public_stop: bool = False, targets: Targets | None = None,
) -> Tensor:
    """Decode the native directories' stable IDs outside the forward pass.

    The executor reports physical page ordinals for leaves. Interior IDs
    instead describe the entire continuation, which can contain a gold page
    even when the router never reaches that page.
    """
    ids = trace.ids.clamp_min(0)
    if topology == "m2_vanilla":
        # Triangular numbering: id = end * (end - 1) // 2 + start.
        end = ((8 * ids + 1).double().sqrt() + 1).div(2).long()
        start = ids - end * (end - 1) // 2
    elif topology == "m2_hegel":
        # Low 24 bits encode start, next 24 encode length. An edge to a
        # physical page is normalized by the executor to a bare page ID.
        mask = (1 << 24) - 1
        start = ids & mask
        end = start + ((ids >> 24) & mask).clamp_min(1)
    else:
        # Balanced directory, numbered level by level starting at the leaves.
        pages = max(1, int(public.archive_end.max()) // cfg.page)
        count, offsets, widths = pages, [0], [1]
        while count > 1:
            offsets.append(offsets[-1] + count)
            widths.append(widths[-1] * cfg.fanout)
            count = (count + cfg.fanout - 1) // cfg.fanout
        offsets = ids.new_tensor(offsets)
        level = torch.bucketize(ids, offsets[1:], right=True)
        width = ids.new_tensor(widths)[level]
        start = (ids - offsets[level]) * width
        end = (start + width).clamp_max(pages)
    leaf = trace.kind == Kind.LEAF
    bounds = torch.stack((torch.where(leaf, ids, start), torch.where(leaf, ids + 1, end)), -1)
    bounds = bounds * cfg.page
    reads = leaf | (trace.kind == Kind.CHILD) | (trace.kind == Kind.EDGE)
    if allow_public_stop and targets is not None:
        # A continuation needs only overlap. A summary must be wholly inside
        # a single public evidence span and can never supply private bytes.
        cand_lo, cand_hi = bounds.unbind(-1)
        sp_lo, sp_hi = targets.accept_spans[:, :, None, None].unbind(-1)
        contained = (
            targets.is_public[:, :, None, None, None]
            & (sp_lo >= 0) & (sp_hi > sp_lo)
            & (cand_lo[..., None] >= sp_lo) & (cand_hi[..., None] <= sp_hi)
        ).any(-1)
        reads = reads | ((trace.kind == Kind.STOP) & contained)
    return bounds.masked_fill(~reads[..., None], -1)


def _route_loss(trace: Trace, spans: Tensor, page: int, candidate_spans: Tensor | None) -> Tensor:
    """Sum supervised decisions along a path, then average across queries."""
    # The native leaf IDs are zero-based page ordinals. Both extents are
    # half-open token intervals. Padding (-1, -1) never admits a candidate.
    if candidate_spans is None:
        start = trace.ids * page
        end = start + page
    else:
        start, end = candidate_spans.unbind(-1)
    lo, hi = spans[:, :, None, None].unbind(-1)
    overlap = (lo >= 0) & (hi > lo) & (start[..., None] < hi) & (end[..., None] > lo)
    accept = trace.valid & (trace.ids >= 0) & overlap.any(-1)
    active = accept.any(-1)

    # Drop misses and empty slates *before* logsumexp. A masked -inf minus
    # -inf would leave NaNs in the backward pass even with a zero loss weight.
    scores = trace.scores.float()[active]
    valid_lse = scores.masked_fill(~trace.valid[active], -torch.inf).logsumexp(-1)
    accept_lse = scores.masked_fill(~accept[active], -torch.inf).logsumexp(-1)
    return (valid_lse - accept_lse).sum() / active.any(-1).sum().clamp_min(1)


def coverage_loss(scores: Tensor, valid: Tensor, acceptable: Tensor, required: Tensor) -> tuple[Tensor, Tensor]:
    """Average log loss per reachable required role, preserving the miss mask."""
    accept = valid & acceptable
    has = accept.any(-1)
    active = required & has
    z = scores.float()[active]
    num = z.masked_fill(~accept[active], -torch.inf).logsumexp(-1)
    den = z.masked_fill(~valid[active], -torch.inf).logsumexp(-1)
    return (den - num).sum() / active.sum().clamp_min(1), required & ~has


def _role_loss(trace: Trace, spans: Tensor, required: Tensor, page: int, candidates: Tensor | None) -> Tensor:
    # [N,Q,R,2] or [N,Q,R,M,2] with M interchangeable spans within a role.
    if spans.ndim == 4:
        spans = spans.unsqueeze(-2)
    if candidates is None:
        start = trace.ids * page
        end = start + page
    else:
        start, end = candidates.unbind(-1)
    lo, hi = spans[:, :, None, :, None].unbind(-1)
    overlap = ((lo >= 0) & (hi > lo) & (start[..., None, :, None] < hi)
               & (end[..., None, :, None] > lo))
    acceptable = overlap.any(-1) & (trace.ids.unsqueeze(-2) >= 0)
    scores = trace.scores.unsqueeze(-2).expand_as(acceptable)
    valid = trace.valid.unsqueeze(-2).expand_as(acceptable)
    roles = required.bool().unsqueeze(2).expand(scores.shape[:-1])
    return coverage_loss(scores, valid, acceptable, roles)[0]


def r5_goal_loss(logits: Tensor, target: Tensor, preference: Tensor, valid: Tensor) -> Tensor:
    """Mean slot CE per goal, then preference-weighted CE per budget group."""
    keep = target.ne(-100)
    z = logits.float().masked_fill(~keep[..., None], 0)
    ce = F.cross_entropy(z.flatten(0, 2), target.flatten(), reduction="none",
                         ignore_index=-100).view_as(target)
    per_goal = ce.sum(-1) / keep.sum(-1).clamp_min(1)
    w = (0.9 * preference.float() + 0.1 / 3) * valid * keep.any(-1)
    return ((per_goal * w).sum(-1) / w.sum(-1).clamp_min(1e-8)).mean()


def _group_goal_loss(logits: Tensor, answers: Tensor, public: PublicBatch) -> Tensor:
    """Pack the three goals by sequence, exclusive cut and local group ID."""
    row, col = public.valid.nonzero(as_tuple=True)
    if not row.numel():
        return logits.flatten()[:0].sum()
    keys = torch.stack((row, public.cut[row, col], public.group_id[row, col]), -1)
    groups, group = torch.unique(keys, dim=0, return_inverse=True)
    goal = public.goal_id[row, col]
    shape = (len(groups), 3)
    packed = logits.new_zeros(*shape, *logits.shape[-2:])
    target = answers.new_full((*shape, answers.size(-1)), -100)
    preference = public.preference.new_zeros(shape)
    packed[group, goal] = logits[row, col]
    target[group, goal] = answers[row, col]
    preference[group, goal] = public.preference[row, col, goal]
    return r5_goal_loss(packed, target, preference, target.ne(-100).any(-1))


def compute_total_loss(
    result: ForwardResult,
    targets: Targets,
    cfg: Config,
    *,
    lambda_route: float = 0.3,
    lambda_event: float = 0.2,
    lambda_aux: float = 1.0,
    candidate_spans: Tensor | None = None,
    public: PublicBatch | None = None,
    use_r5_goal_loss: bool = False,
) -> Tensor:
    """Compute the supervised scalar without passing targets to the model.

    Page-only traces use physical page IDs. For a tree, candidate_spans
    supplies half-open token intervals with shape [N, Q, S, C, 2].
    """
    answers = targets.answers.masked_fill(~targets.slot_mask, -100)
    if use_r5_goal_loss:
        if public is None:
            raise ValueError("R5 goal loss requires the public preference and budget groups")
        task_ce = _group_goal_loss(result.logits, answers, public)
    else:
        ignored = answers == -100
        # An ignored slot can have an entirely masked vocabulary.
        logits = result.logits.float().masked_fill(ignored[..., None], 0.0)
        task_ce = F.cross_entropy(
            logits.flatten(0, 2), answers.flatten(), ignore_index=-100, reduction="sum"
        ) / (~ignored).sum().clamp_min(1)

    route_lse = task_ce.new_zeros(())
    if result.route is not None:
        meta = getattr(targets, "meta", None) or {}
        spans, required = meta.get("role_spans"), meta.get("role_required")
        if spans is not None and required is not None:
            route_lse = _role_loss(result.route, spans, required, cfg.page, candidate_spans)
        elif targets.accept_spans is not None:
            route_lse = _route_loss(result.route, targets.accept_spans, cfg.page, candidate_spans)

    event_bce = task_ce.new_zeros(())
    if result.event_logits is not None and targets.event_labels is not None:
        logits = result.event_logits.float()
        labels = targets.event_labels.float()
        if result.event_pos is not None:
            # Compacted rows may have different numbers of events.
            pos = result.event_pos
            labels = labels.gather(1, pos.clamp_min(0))
            logits, labels = logits[pos >= 0], labels[pos >= 0]
        event_bce = F.binary_cross_entropy_with_logits(
            logits, labels, reduction="sum"
        ) / max(1, logits.numel())

    return task_ce + lambda_route * route_lse + lambda_event * event_bce + lambda_aux * result.aux_loss


def build_arm(
    arm: str, cfg: Config, ablation_flags: dict | None = None, *, use_reopen: bool = False,
    use_address_sketch: bool = False, stop_cost: float = 0.0, uniform_page_pool: bool = False,
) -> nn.Module:
    """Import just the requested arm's dependencies, including on partial checkouts."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm in ("b0_flat", "b1_symtree"):
        if arm == "b0_flat":
            from .baselines import build_b0_flat as build
        else:
            from .baselines import build_b1_symtree as build

        model = build(cfg)
        if use_reopen:
            model.use_reopen = True
        if use_address_sketch:
            model.use_address_sketch = True
        if uniform_page_pool:
            model.uniform_page_pool = True
            with torch.no_grad():
                model.page_pool.zero_()
        return model

    from .executor import HegelKVExecutor
    from .interface import build_plugin

    flags = dict(ablation_flags or {})
    if arm in _QUOTIENT_ARMS:
        from .quotient.m4_quotient import build_quotient_arm

        return build_quotient_arm(
            arm, cfg, flags, use_reopen=use_reopen, use_address_sketch=use_address_sketch,
            stop_cost=stop_cost, uniform_page_pool=uniform_page_pool,
        )
    components = [arm]
    if arm == "m6_unified":
        components = flags.pop("components", [slug for slug in SLUGS if slug.endswith("_hegel")])
        if isinstance(components, str):
            components = [slug.strip() for slug in components.split(",")]

    hooks = {}
    for slug in components:
        if slug not in SLUGS:
            raise ValueError(f"unknown component {slug!r}")
        role = ROLES[int(slug[1]) - 1]
        if role in hooks:
            raise ValueError(f"multiple components for role {role}")
        kwargs = flags.get(slug, {}) if arm == "m6_unified" else flags
        hooks[role] = build_plugin(slug, cfg, **kwargs)
    if "geometry" in hooks and "topology" not in hooks:
        hooks["enable_lateral_scaffold"] = "m4_hegel" in components
    if use_reopen:
        hooks["use_reopen"] = True
    if use_address_sketch:
        hooks["use_address_sketch"] = True
    if stop_cost:
        hooks["stop_cost"] = stop_cost
    if uniform_page_pool:
        hooks["uniform_page_pool"] = True
    return HegelKVExecutor(cfg, **hooks)


@contextmanager
def _atomic_output(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_checkpoint(
    path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer,
    step: int, elapsed_sec: float, *, scaler: torch.amp.GradScaler | None = None,
) -> None:
    """Atomically publish a completed optimizer step, including RNG streams."""
    # Keep the payload loadable with weights_only=True (no pickled ndarray).
    algorithm, keys, *rest = np.random.get_state()
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "elapsed_sec": elapsed_sec,
        "python_rng": random.getstate(),
        "numpy_rng": (algorithm, keys.tolist(), *rest),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }
    with _atomic_output(Path(path)) as tmp:
        torch.save(state, tmp)


def load_checkpoint(
    path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer,
    *, scaler: torch.amp.GradScaler | None = None,
) -> tuple[int, float]:
    """Restore after constructing the model so initialization cannot perturb resume."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"][:torch.cuda.device_count()])
    return state["step"], state["elapsed_sec"]


def _parse_phases(value: str) -> list[tuple[int, int, str | None]]:
    phases = []
    for item in value.split(","):
        parts = [part.strip() for part in item.split(":")]
        if len(parts) not in (2, 3) or not all(parts):
            raise argparse.ArgumentTypeError("expected steps:length[:phase] separated by commas")
        count, length = map(int, parts[:2])
        if min(count, length) < 1:
            raise argparse.ArgumentTypeError("phase steps and sequence lengths must be positive")
        phases.append((count, length, parts[2] if len(parts) == 3 else None))
    return phases


def _sample(regime: str, *, variant: str, phase: str | None = None, **kwargs):
    """Keep the pre-curriculum sampler usable in standalone checkouts."""
    from .bench_suite import sample_batch

    # In a mixed run only the corresponding regime changes format. The
    # length schedule is universal, the named relation phases are R3-only.
    if (regime, variant) not in (("r1", "early_stop"), ("r3", "compact"), ("r5", "packed")):
        variant = "native"
    params = inspect.signature(sample_batch).parameters
    if "variant" in params:
        kwargs["variant"] = variant
    if variant == "compact" and phase is not None and "curriculum_phase" in params:
        kwargs["curriculum_phase"] = phase
    return sample_batch(regime, **kwargs)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--regime", choices=(*REGIMES, "all"), default="all")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--eval-split", choices=("dev", "test", "ood"), default="test")
    parser.add_argument("--variant", choices=("native", "compact", "packed", "early_stop"), default="native")
    parser.add_argument("--stop-cost", type=float, default=0.0,
                        help="penalty for continuing when a summary stop is feasible")
    parser.add_argument("--uniform-page-pool", action="store_true",
                        help="initialize page_pool uniformly instead of peaked at token offset 2")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--phases", type=_parse_phases,
                        help="comma-separated steps:length[:phase], named phases apply to compact R3")
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-route", type=float, default=1.0)
    parser.add_argument("--lambda-event", type=float, default=0.2)
    parser.add_argument("--r5-goal-loss", action="store_true")
    parser.add_argument("--r5-eval-all-prefs", action="store_true",
                        help="evaluate each held-out R5 scene at all seven simplex preferences")
    parser.add_argument("--eval-pairs", type=int, default=256)
    parser.add_argument("--diag-prefix-pairs", type=int, default=64)
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--ablation-flags", type=json.loads, default="{}")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--page", type=int, default=16)
    parser.add_argument("--top-pages", type=int, default=1)
    parser.add_argument("--use-reopen", action="store_true")
    parser.add_argument("--public-address-sketch", action="store_true",
                        help="boost directory and page matches on public entity/relation headers")
    parser.add_argument("--interchange-pairs", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args(argv)
    if args.phases:
        args.steps = sum(count for count, _, _ in args.phases)
        args.train_len = args.phases[-1][1]
    if args.top_pages < 1 or not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        parser.error("--top-pages and --grad-clip must be positive")
    if not math.isfinite(args.stop_cost) or args.stop_cost < 0:
        parser.error("--stop-cost must be finite and nonnegative")
    if not isinstance(args.ablation_flags, dict):
        parser.error("--ablation-flags must be a JSON object")
    if min(args.train_len, *args.eval_lens, args.batch_pairs, args.eval_pairs) < 1:
        parser.error("sequence lengths, batch size and evaluation size must be positive")
    if min(args.steps, args.diag_prefix_pairs, args.interchange_pairs, args.save_every) < 0:
        parser.error("step, diagnostic, interchange and save counts must be nonnegative")
    if args.ckpt_dir is None:
        args.ckpt_dir = Path("runs") / f"{args.arm}_{args.regime}_seed{args.seed}"
    if args.output_json is None:
        args.output_json = args.ckpt_dir / "results.json"
    return args


def _resolve_amp(device: torch.device, requested: str) -> str:
    if requested != "auto":
        return requested
    if device.type == "cuda":
        capability = torch.cuda.get_device_capability(device)
        if capability[0] >= 8:
            return "bf16"
        if capability == (7, 5):
            return "fp16"
    return "none"


def _autocast(device: torch.device, amp: str):
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device.type, dtype=dtype, enabled=amp != "none")


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _commit_sha() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip() or os.getenv("HEGELKV_COMMIT_SHA")
    except (OSError, subprocess.SubprocessError):
        return os.getenv("HEGELKV_COMMIT_SHA")


def _train(model, cfg, args, regimes, device, amp) -> tuple[int, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=amp == "fp16")
    step, elapsed = 0, 0.0
    if args.resume_from:
        step, elapsed = load_checkpoint(args.resume_from, model, optimizer, scaler=scaler)
        args.lr = optimizer.param_groups[0]["lr"]
    topology = type(getattr(model, "topology", None)).__module__.rsplit(".", 1)[-1]
    model.train()
    start = _clock(device)
    # One optimizer and a deterministic round-robin schedule across regimes.
    # Resume uses the completed step count for both the regime and data seed.
    phases = args.phases or [(args.steps, args.train_len, None)]
    ends = list(accumulate(count for count, _, _ in phases))
    while step < args.steps:
        _, length, phase = phases[bisect_right(ends, step)]
        regime = regimes[step % len(regimes)]
        batch = _sample(
            regime, variant=args.variant, phase=phase, batch_pairs=args.batch_pairs, seq_len=length,
            cfg=cfg, seed=(args.seed << 32) + step, split="train", device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, amp):
            result = model(batch.public, return_trace=True)
            spans = None
            if result.route is not None and args.arm != "b0_flat":
                spans = _candidate_spans(
                    result.route, cfg, batch.public, topology,
                    allow_public_stop=args.stop_cost > 0 or args.variant == "early_stop",
                    targets=batch.targets,
                )
            loss = compute_total_loss(
                result, batch.targets, cfg, candidate_spans=spans, public=batch.public,
                lambda_route=args.lambda_route, lambda_event=args.lambda_event,
                use_r5_goal_loss=args.r5_goal_loss and regime == "r5",
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step == 1 or step % 10 == 0 or step in ends:
            print(f"SCHEDULEURM_PROGRESS step={step}/{args.steps} loss={loss.item():.7g} "
                  f"seq_len={length} phase={phase} lr={optimizer.param_groups[0]['lr']}", flush=True)
        if step == args.steps or (args.save_every and step % args.save_every == 0):
            save_checkpoint(
                args.ckpt_dir / "ckpt_latest.pt", model, optimizer, step,
                elapsed + (_clock(device) - start), scaler=scaler,
            )
    return step, elapsed + (_clock(device) - start)


def _accuracy(hits: Tensor) -> float:
    return hits.sum().item() / max(1, hits.numel())


def _r3_indicators(pred, labels, hit, branch, crossed, live_path) -> dict[str, Tensor]:
    """Compare B and E across the source edit, holding the local edit fixed."""
    source, local = crossed.unbind(-1)
    # The generator permutes the prompts. Match by branch and edit, not position.
    probe = (branch == 0) | (branch == 1)
    valid = probe & (labels != -100).any(-1)
    match = (
        (valid & (source == 0))[:, :, None] & (valid & (source == 1))[:, None, :]
        & (local[:, :, None] == local[:, None, :])
        & (branch[:, :, None] == branch[:, None, :])
    )
    row, before, after = match.nonzero(as_tuple=True)
    live = live_path[row, after].bool()
    # R3 has one scalar answer. Count a live change only if both endpoints
    # are right. D/F controls enter joint correctness, never the copy rate.
    changed = labels[row, before, 0] != labels[row, after, 0]
    flipped = pred[row, before, 0] != pred[row, after, 0]
    return {
        "live": (hit[row, before] & hit[row, after])[live & changed],
        "copy": flipped[~live & ~changed],
    }


def _r3_hybrids(host: PublicBatch, targets: Targets, labels: Tensor, first_row: int):
    """Simulator-only counterfactuals, evaluated after the model has run.

    The paired row reverses AB and may also reverse BE. Its B value is
    therefore the AB intervention, but its E value is generally unsuitable.
    Recompute the queried E coordinate using the matched B change and the
    simulator's signed scale. The benchmark follows that role back to B.
    """
    from .bench_suite import REL

    rows = slice(first_row, first_row + len(labels))
    branch = targets.slice_id[rows]
    world = targets.meta["crossed_sl"][rows]
    live_be = targets.meta["edge_live"][rows, 1:2].bool()
    initial = (world == 0).all(-1)
    b0 = labels.gather(1, (initial & (branch == 0)).long().argmax(1, keepdim=True))
    e0 = labels.gather(1, (initial & (branch == 1)).long().argmax(1, keepdim=True))
    role = host.tokens.gather(1, (host.cut - 2).clamp_min(0)) - REL
    gain = targets.meta["scale"][rows, 1].gather(1, role.clamp(0, 3))

    def matched_b(index):
        same = (world[:, :, None] == world[index, None]).all(-1)
        match = same & (branch[index, None] == 0)
        return labels[index].gather(1, match.long().argmax(-1))

    index = torch.arange(len(labels), device=labels.device)
    b, flipped_b = matched_b(index), matched_b(index ^ 1)
    ab = torch.where(branch == 0, flipped_b, labels)
    ab = torch.where(branch == 1, e0 + live_be * gain * (flipped_b - b0), ab)
    be = torch.where(branch == 1, e0 + (~live_be) * gain * (b - b0), labels)
    return branch, {"ab": ab, "be": be}


def _r5_metrics(hit: Tensor, goal: Tensor, preference: Tensor) -> dict:
    # Aggregate *within* a preference over all scenes before forming triples.
    # Mixing different preferences could create an unattainable Pareto point.
    points = []
    by_preference = []
    for pref in preference.unique(dim=0):
        group = (preference == pref).all(-1)
        samples = [hit[group & (goal == g)] for g in range(3)]
        if all(sample.numel() for sample in samples):
            point = tuple(_accuracy(sample) for sample in samples)
            points.append(point)
            by_preference.append({"preference": pref.tolist(), "accuracy": point})
    return {
        **rand50_reference(),
        "goal_accuracy": [_accuracy(hit[goal == g]) for g in range(3)],
        "by_preference": by_preference,
        "pareto_hypervolume_3d": pareto_hypervolume_3d(points),
        "worst_goal_floor": worst_goal_floor(points),
    }


def _rows(public: PublicBatch, index: Tensor | slice) -> PublicBatch:
    """Select whole native episodes, preserving per-query cuts and budgets."""
    return replace(public, **{
        field.name: getattr(public, field.name)[index]
        for field in fields(public) if isinstance(getattr(public, field.name), Tensor)
    })


_SWAPS = ("edge", "state", "kv", "state+kv", "identity", "zero", "sham")


class _Evaluation:
    """One length/regime cell. Keep small indicators, never logits or traces."""

    def __init__(self, regime: str, *, r5_eval_all_prefs: bool = False):
        self.regime = regime
        self.preferences = _R5_EVAL_PREFERENCES if regime == "r5" and r5_eval_all_prefs else (None,)
        self.pair_evaluations = 0
        self.telemetry = TelemetryAccumulator()
        self.columns = defaultdict(list)
        self.swap_pairs = 0
        self.unaligned_pairs = 0

    @property
    def pairs(self) -> int:
        """Count distinct scenes for sample offsets and diagnostic prefixes."""
        return self.pair_evaluations // len(self.preferences)

    def record(self, **columns: Tensor) -> None:
        for key, values in columns.items():
            self.columns[key].append(values.cpu())

    def update(
        self, public: PublicBatch, targets: Targets, result: ForwardResult, first_row: int = 0,
    ) -> tuple[Tensor, Tensor]:
        self.telemetry.update(result.telemetry)
        pred = result.logits.argmax(-1)
        mask = targets.slot_mask[first_row:] & public.valid[..., None]
        labels = targets.answers[first_row:].masked_fill(~mask, -100)
        branch = targets.slice_id[first_row:]
        slots = labels != -100
        valid = slots.any(-1)
        hit = ((pred == labels) | ~slots).all(-1)
        pairs = len(labels) // 2
        self.pair_evaluations += pairs
        scene_valid = valid.reshape(pairs, -1).any(-1)
        self.record(
            hit=hit[valid], slot_hit=(pred == labels)[slots],
            public=targets.is_public[first_row:][valid], slice_id=branch[valid],
            joint=hit.reshape(pairs, -1).all(-1)[scene_valid],
        )
        if result.route is not None:
            trace = result.route
            chosen = trace.valid & trace.chosen
            stopped = (chosen & (trace.kind == Kind.STOP)).any((-1, -2))
            leaf_reads = (chosen & (trace.kind == Kind.LEAF)).sum((-1, -2)).float()
            query_depth = trace.valid.any(-1).sum(-1).float()
            self.record(stopped=stopped[valid], leaf_reads=leaf_reads[valid], query_depth=query_depth[valid])
        diagnostics = result.telemetry.extra
        if "type_private" in diagnostics:
            private = ~targets.is_public[first_row:]
            gold = targets.gold_pages[first_row:]
            page_hit = (diagnostics["paid_pages"] == gold[..., None]).any(-1) & (gold >= 0)
            record_hit = (diagnostics["record_page"] == gold) & page_hit
            self.record(
                pg_hit=page_hit[valid], record_hit=record_hit[valid],
                type_hit=(diagnostics["type_private"] == private)[valid],
            )
        if self.regime == "r3":
            self.record(**_r3_indicators(
                pred, labels, hit, branch, targets.meta["crossed_sl"][first_row:],
                targets.meta["live_vs_copy"][first_row:],
            ))
        if self.regime == "r5":
            self.record(goal=public.goal_id[valid], preference=public.preference[valid])
        return pred, labels

    def interchange(self, model, public, pred, labels, pairs, seed=-1, *, cfg=None,
                    targets=None, first_row=0, variant="native", split="test") -> None:
        host = _rows(public, slice(2 * pairs))
        if self.regime == "r3" and targets is not None and hasattr(model, "compute_physical_edge_drop"):
            drop = model.compute_physical_edge_drop(host)
            if drop is not None:
                # Use the matched read for the baseline, even when the
                # interchange prefix is smaller than the evaluation batch.
                truth = labels[:2 * pairs, :, 0]
                valid = host.valid & truth.ne(-100)
                branch = targets.slice_id[first_row:first_row + len(host.cut)]
                self.record(
                    physical_hop=drop["has_hop"][valid],
                    physical_paid=drop["paid_changed"][valid],
                    physical_flip=drop["before"].ne(drop["after"])[valid],
                    physical_df=((branch == 2) | (branch == 3))[valid],
                    physical_before=drop["before"].eq(truth)[valid],
                    physical_after=drop["after"].eq(truth)[valid],
                    physical_off=drop["all_off"].eq(truth)[valid],
                    physical_off_flip=drop["before"].ne(drop["all_off"])[valid],
                )
        # This intervention needs no donor. It remains valid even if an
        # independently sampled archive cannot be aligned to the host.
        if self.regime == "r3" and targets is not None and hasattr(model, "compute_edge_single"):
            single = model.compute_edge_single(host)
            if single is not None:
                original = labels[:2 * pairs, :, 0]
                branch, expected = _r3_hybrids(host, targets, original, first_row)
                for edge, counterfactual in expected.items():
                    self.record(
                        single_base=pred[:2 * pairs, :, 0].flatten(),
                        single_pred=single[edge][:, :, 0].argmax(-1).flatten(),
                        single_host=original.flatten(), single_expected=counterfactual.flatten(),
                        single_branch=branch.flatten(),
                        single_ab=torch.full_like(branch.flatten(), edge == "ab", dtype=torch.bool),
                    )
        # Adjacent worlds in a native pair share the entire archive. Draw
        # independent scenes with the same request schedule, then cross the
        # two edit directions while keeping each scene's rows adjacent.
        batch = _sample(
            self.regime, batch_pairs=pairs, seq_len=host.tokens.size(1), cfg=cfg or model.cfg,
            seed=seed, split=split, variant=variant, device=pred.device, align_to=host,
        )
        index = torch.arange(2 * pairs, device=pred.device)
        partner = index ^ 1
        donor = _rows(batch.public, partner)
        pos = torch.arange(host.tokens.size(1), device=pred.device)
        distinct = ((host.tokens != donor.tokens) & (pos < host.archive_end[:, None])).any(1)
        aligned = (
            (host.cut == donor.cut)
            & (host.goal_id == donor.goal_id)
            & (host.valid == donor.valid)
            & (host.preference == donor.preference).all(-1)
        ).all(-1) & (host.archive_end == donor.archive_end) & distinct
        index = index[aligned.view(-1, 2).all(1).repeat_interleave(2)]
        self.unaligned_pairs += pairs - len(index) // 2
        if not len(index):
            return
        host, donor = _rows(host, index), _rows(donor, index)
        targets = batch.targets
        answers = targets.answers.masked_fill(~targets.slot_mask, -100)
        donor_labels = answers[partner[index]].masked_fill(~donor.valid[..., None], -100)
        # A factorial executor returns several conditions in the same call.
        # Reuse those logits and request only the remaining controls.
        predictions = {}
        for mode in _SWAPS:
            if mode in predictions:
                continue
            try:
                output = model.compute_interchange(host, donor, mode=mode)
            except ValueError as exc:
                if "unalignable" not in str(exc):
                    raise
                self.unaligned_pairs += len(index) // 2
                return
            for key in _SWAPS:
                if key not in predictions and (key in output or key == mode):
                    logits = output[key] if key in output else output["logits"]
                    predictions[key] = logits.argmax(-1).flatten(0, 1)
        self.swap_pairs += len(index) // 2
        self.record(
            original=pred[index].flatten(0, 1), host=labels[index].flatten(0, 1),
            donor=donor_labels.flatten(0, 1), **predictions,
        )

    def summary(self) -> dict:
        data = {key: torch.cat(values) for key, values in self.columns.items()}
        hit, public, slices = data["hit"], data["public"], data["slice_id"]
        slice_ids = slices.unique().tolist()

        def by_slice(values: Tensor) -> dict[str, float]:
            return {str(i): _accuracy(values[slices == i]) for i in slice_ids}

        tel = self.telemetry
        metrics = {
            **compute_summary_metrics(tel),
            "telemetry": {"totals": tel.totals, "peaks": tel.peaks, "extra": tel.extra},
            "pairs": self.pairs,
            "queries": hit.numel(),
            "accuracy": _accuracy(hit),
            "slot_accuracy": _accuracy(data["slot_hit"]),
            "public_accuracy": _accuracy(hit[public]),
            "private_accuracy": _accuracy(hit[~public]),
            "slice_accuracy": by_slice(hit),
            "joint_exact_rate": _accuracy(data["joint"]),
        }
        if "stopped" in data:
            stop = by_slice(data["stopped"])
            metrics.update(
                early_stop_by_slice=stop, early_stop_rate_mean=_accuracy(data["stopped"]),
                leaf_reads_by_slice=by_slice(data["leaf_reads"]), depth_by_slice=by_slice(data["query_depth"]),
            )
            if self.regime == "r1" and {"0", "1", "2", "3"} <= stop.keys():
                metrics["early_stop_selectivity"] = stop["0"] - max(stop["1"], stop["2"], stop["3"])
        if "pg_hit" in data and (~public).any():
            page = data["pg_hit"] & ~public
            record = data["record_hit"] & page
            metrics.update(
                pg_hit_rate=_accuracy(page[~public]),
                record_given_pg_hit=_accuracy(record[page]),
                type_acc=_accuracy(data["type_hit"]),
                priv_given_type_record=_accuracy(hit[record & data["type_hit"]]),
                priv_given_pg_hit=_accuracy(hit[page]),
            )
        if self.regime == "r3":
            metrics.update(r3_causal_contrast(data["live"], data["copy"], data["joint"]))
            metrics.update(live_count=data["live"].numel(), copy_count=data["copy"].numel())
            metrics["r3_causal_contrast"] = metrics["causal_contrast"]
            if "physical_hop" in data:
                hop, flip = data["physical_hop"], data["physical_flip"]
                before, after = _accuracy(data["physical_before"]), _accuracy(data["physical_after"])
                metrics["physical_edge_drop"] = {
                    "queries_with_hop": hop.sum().item(),
                    "paid_changed": data["physical_paid"].sum().item(),
                    "pred_flips": flip.sum().item(),
                    "no_hop_flips": (flip & ~hop).sum().item(),
                    "acc_before": before, "acc_after": after, "delta_acc": before - after,
                    "df_flips": (flip & data["physical_df"]).sum().item(),
                    "all_off_acc": _accuracy(data["physical_off"]),
                    "all_off_flips": data["physical_off_flip"].sum().item(),
                }
            metrics["ic_edge_single"] = None
            if "single_ab" in data:
                values = [data["single_" + key] for key in ("base", "pred", "host", "expected", "branch")]
                single = edge_single_summary(*values)
                for edge, mask in (("ab", data["single_ab"]), ("be", ~data["single_ab"])):
                    single[edge] = edge_single_summary(*(x[mask] for x in values))
                metrics["ic_edge_single"] = single
        if self.regime == "r5":
            metrics.update(_r5_metrics(hit, data["goal"], data["preference"]))
            if len(self.preferences) > 1:
                metrics["pair_evaluations"] = self.pair_evaluations
        if self.swap_pairs or self.unaligned_pairs:
            # Donor scenes and alignment are fixed across a preference sweep.
            metrics["interchange_pairs"] = self.swap_pairs // len(self.preferences)
            metrics["unaligned_pairs"] = self.unaligned_pairs // len(self.preferences)
        if self.swap_pairs:
            # Use the same donor-redirection opportunities for every control.
            metrics["interchange"] = {
                mode: interchange_summary(data["original"], data[mode], data["host"], data["donor"])
                for mode in _SWAPS
            }
        return metrics


def _write_json(path: Path, report: dict) -> None:
    with _atomic_output(path) as tmp:
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


@torch.inference_mode()
def _evaluate(model, cfg, args, regimes, device, amp, metadata) -> None:
    model.eval()
    start = _clock(device)
    cells = {(length, r): _Evaluation(r, r5_eval_all_prefs=args.r5_eval_all_prefs)
             for length in args.eval_lens for r in regimes}
    pending_swaps = defaultdict(list)
    prefix = min(args.diag_prefix_pairs, args.eval_pairs)
    diagnostic = args.output_json.with_suffix(".diag_64.json")
    topology = getattr(model, "topology", None)
    track_quotient = hasattr(topology, "reset_quotient_stats")
    prefix_counts = {}

    def publish(path, results, count, provisional):
        _write_json(path, {
            **metadata, "eval_results": results, "eval_pairs": count,
            "provisional": provisional, "eval_sec": _clock(device) - start,
            "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        })

    def run_batches(length, regime, cell, boundaries, *, off=False):
        for count in boundaries:
            while cell.pairs < count:
                # Keep the held-out sample stream fixed even if the prefix
                # boundary falls inside a batch.
                batch_id, skip = divmod(cell.pairs, args.batch_pairs)
                size = min(args.batch_pairs - skip, count - cell.pairs)
                seed = (args.seed << 32) + 1_000_000 + batch_id
                batch = _sample(
                    regime, batch_pairs=skip + size, seq_len=length, cfg=cfg,
                    seed=seed, split=args.eval_split, variant=args.variant, device=device,
                )
                scene = _rows(batch.public, slice(2 * skip, None)) if skip else batch.public
                remaining = args.interchange_pairs - cell.pairs
                donor_seed = (args.seed << 32) + 2_000_000 + cell.pairs + size
                for pref in cell.preferences:
                    public = scene
                    if pref is not None:
                        weights = scene.preference.new_tensor(pref).expand_as(scene.preference)
                        public = replace(scene, preference=weights)
                    with _autocast(device, amp):
                        result = model(public, return_trace=regime != "r3")
                    pred, labels = cell.update(public, batch.targets, result, 2 * skip)
                    if not off and remaining > 0:
                        pending_swaps[cell].append((public, pred, labels, min(size, remaining), donor_seed,
                                                    batch.targets if regime == "r3" else None, 2 * skip))

    # Finish the same prefix in every cell before spending time on the tail.
    # Each partial write is independently readable by the scheduler.
    for provisional, count in ((True, prefix), (False, args.eval_pairs)):
        if count == 0:
            continue
        results = {}
        for (length, regime), cell in cells.items():
            # Resume only this cell's prefix. Snapshot before interchange
            # forwards can add unrelated index and scoring calls.
            if track_quotient:
                topology.reset_quotient_stats(prefix_counts.get(cell))
            run_batches(length, regime, cell, (count,))
            stats = topology.quotient_override_stats() if track_quotient else {}
            if provisional and track_quotient:
                prefix_counts[cell] = replace(topology.rates)
            if not provisional:
                with _autocast(device, amp):
                    for *request, targets, first_row in pending_swaps.pop(cell, []):
                        cell.interchange(model, *request, cfg=cfg, targets=targets, first_row=first_row,
                                         variant=args.variant, split=args.eval_split)
            results.setdefault(str(length), {})[regime] = {**cell.summary(), **stats}
            if provisional:
                publish(diagnostic, results, count, True)
    if track_quotient and not args.ablation_flags.get("quotient_off"):
        try:
            topology.set_quotient_off(True)
            for length, regime in cells:
                replay = _Evaluation(regime, r5_eval_all_prefs=args.r5_eval_all_prefs)
                topology.reset_quotient_stats()
                # Reproduce even a split batch at the diagnostic boundary.
                run_batches(length, regime, replay, (prefix, args.eval_pairs), off=True)
                accuracy = _accuracy(torch.cat(replay.columns["hit"]))
                metrics = results[str(length)][regime]
                metrics.update(quotient_off_accuracy=accuracy,
                               quotient_drop=metrics["accuracy"] - accuracy)
        finally:
            topology.set_quotient_off(False)
    publish(args.output_json, results, args.eval_pairs, False)


def main(argv: list[str] | None = None) -> None:
    from .bench_suite import sample_batch

    args = _parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    amp = _resolve_amp(device, args.amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cfg = Config(width=args.width, state_dim=args.state_dim, page=args.page, top_pages=args.top_pages)
    model = build_arm(args.arm, cfg, args.ablation_flags, use_reopen=args.use_reopen,
                      use_address_sketch=args.public_address_sketch, stop_cost=args.stop_cost,
                      uniform_page_pool=args.uniform_page_pool).to(device)
    regimes = REGIMES if args.regime == "all" else (args.regime,)
    step, train_sec = _train(model, cfg, args, regimes, device, amp)
    params = inspect.signature(sample_batch).parameters
    metadata = {
        "arm": args.arm, "regime": args.regime, "seed": args.seed, "config": asdict(cfg),
        "ablation_flags": args.ablation_flags, "use_reopen": args.use_reopen,
        "public_address_sketch": args.public_address_sketch,
        "train_len": args.train_len, "steps": step, "batch_pairs": args.batch_pairs, "lr": args.lr,
        "phases": args.phases, "variant": args.variant, "eval_split": args.eval_split,
        "sampler_support": {name: name in params for name in ("variant", "curriculum_phase")},
        "grad_clip": args.grad_clip, "lambda_route": args.lambda_route, "stop_cost": args.stop_cost,
        "uniform_page_pool": args.uniform_page_pool,
        "lambda_event": args.lambda_event, "r5_goal_loss": args.r5_goal_loss,
        "r5_eval_all_prefs": args.r5_eval_all_prefs,
        "eval_lens": args.eval_lens, "diag_prefix_pairs": min(args.diag_prefix_pairs, args.eval_pairs),
        "interchange_pairs": min(args.interchange_pairs, args.eval_pairs),
        "train_sec": train_sec, "param_count": sum(p.numel() for p in model.parameters()),
        "device": str(device), "amp": amp, "commit_sha": _commit_sha(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
    }
    _evaluate(model, cfg, args, regimes, device, amp, metadata)


if __name__ == "__main__":
    main()
