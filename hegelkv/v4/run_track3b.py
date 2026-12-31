"""Train one Track 3B arm and evaluate paired scenes at each requested length."""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from dataclasses import asdict, replace
from itertools import combinations, permutations
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv import train_eval as te
from hegelkv.bench_suite import BenchmarkBatch
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import Config
from hegelkv.metrics import pareto_hypervolume_3d, worst_goal_floor
from hegelkv.quotient.m4_quotient import QuotientDirectory
from hegelkv.v4.track3b_moe_curvature import GEOMETRY_ARMS, MOE_ARMS, build_track3b_arm


Point = tuple[float, float, float]
_R5_EVAL_PREFERENCES_15 = (
    *te._R5_EVAL_PREFERENCES,
    *permutations((0.75, 0.25, 0.0)),
    (0.6, 0.3, 0.1), (0.1, 0.3, 0.6),
)


def compute_hv2_falsifier(points: Sequence[Point]) -> dict[str, float]:
    """Compare the full seven-point front to its best pair of settings."""
    if len(points) < 2:
        raise ValueError("the two-mode comparison needs at least two settings")
    full = pareto_hypervolume_3d(list(points))
    pair = max(combinations(points, 2), key=lambda p: pareto_hypervolume_3d(list(p)))
    best = pareto_hypervolume_3d(list(pair))
    # Redundant x slabs can otherwise introduce a spurious positive rounding error.
    if all(min(p) == 0 or any(all(x <= y for x, y in zip(p, q)) for q in pair) for p in points):
        full = best
    return {"HV_7": full, "HV_2": best, "delta_H": max(0.0, full - best)}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", required=True, choices=("r3_compact", "r4_native", "r5_packed"))
    parser.add_argument("--arm", required=True, choices=(*GEOMETRY_ARMS, *MOE_ARMS))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--phases", type=te._parse_phases, help="comma-separated steps:length[:phase]")
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--state-dim", type=int, default=32)
    parser.add_argument("--top-pages", type=int)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--eval-pairs", type=int, default=128)
    parser.add_argument("--eval-split", choices=("dev", "test", "ood"), default="test")
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--lambda-route", type=float, default=1.0)
    parser.add_argument("--lambda-event", type=float, default=0.2)
    parser.add_argument("--lambda-div", type=float, default=1e-3)
    parser.add_argument("--portal-warmup-steps", type=int, default=0)
    parser.add_argument("--r5-goal-loss", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"), default="auto")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    args.task, args.variant = args.regime.split("_")
    if (args.task == "r5") != (args.arm in MOE_ARMS):
        parser.error("use a mixed-curvature arm for R3/R4 and an MoE arm for R5")
    if args.top_pages is None:
        args.top_pages = {"r3": 4, "r4": 1, "r5": 2}[args.task]
    if args.phases:
        args.steps = sum(count for count, _, _ in args.phases)
        args.train_len = args.phases[-1][1]
    if min(args.steps, args.portal_warmup_steps) < 0:
        parser.error("step counts must be nonnegative")
    if min(args.batch_pairs, args.eval_pairs, args.top_pages) < 1:
        parser.error("pair counts and --top-pages must be positive")
    if min(*args.eval_lens, args.train_len, *(length for _, length, _ in args.phases or [])) < 256:
        parser.error("the benchmark requires sequence lengths of at least 256")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("--lr and --grad-clip must be finite and positive")
    weights = (args.lambda_route, args.lambda_event, args.lambda_div)
    if not all(math.isfinite(x) and x >= 0 for x in weights):
        parser.error("loss weights must be finite and nonnegative")
    return args


def _train(model: HegelKVExecutor, args: argparse.Namespace, device: torch.device) -> None:
    """Follow the v3 sampler and loss schedule without writing checkpoints."""
    if not args.steps:
        return
    model.train()
    cfg, topology = model.cfg, model.topology
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    step = 0
    for count, length, phase in args.phases or [(args.steps, args.train_len, None)]:
        for _ in range(count):
            if isinstance(topology, QuotientDirectory):
                topology.set_quotient_off(step < args.portal_warmup_steps)
            batch = te._sample(
                args.task, variant=args.variant, phase=phase, batch_pairs=args.batch_pairs,
                seq_len=length, cfg=cfg, seed=(args.seed << 32) + step, split="train", device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            with te._autocast(device, args.amp):
                result = model(batch.public, return_trace=True)
                spans = te._candidate_spans(result.route, cfg, batch.public, "balanced")
                loss = te.compute_total_loss(
                    result, batch.targets, cfg, public=batch.public, candidate_spans=spans,
                    lambda_route=args.lambda_route, lambda_event=args.lambda_event,
                    use_r5_goal_loss=args.r5_goal_loss and args.task == "r5",
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=not scaler.is_enabled(),
            )
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(f"SCHEDULEURM_PROGRESS step={step}/{args.steps} loss={loss.item():.7g}", flush=True)
    if isinstance(topology, QuotientDirectory):
        topology.set_quotient_off(False)


def _batches(
    cfg: Config, args: argparse.Namespace, length: int, device: torch.device,
) -> Iterator[BenchmarkBatch]:
    for i, start in enumerate(range(0, args.eval_pairs, args.batch_pairs)):
        yield te._sample(
            args.task, variant=args.variant, batch_pairs=min(args.batch_pairs, args.eval_pairs - start),
            seq_len=length, cfg=cfg, seed=(args.seed << 32) + 1_000_000 + i,
            split=args.eval_split, device=device,
        )


def _geometry_metrics(
    model: HegelKVExecutor, args: argparse.Namespace, length: int, device: torch.device,
) -> dict:
    topology = model.topology
    portal = isinstance(topology, QuotientDirectory)
    if portal:
        topology.reset_quotient_stats()
    model.geometry.reset_chart_stats()
    cell = te._Evaluation(args.task)
    for batch in _batches(model.cfg, args, length, device):
        result = model(batch.public, return_trace=args.task == "r4")
        cell.update(batch.public, batch.targets, result)
    metrics = cell.summary()
    metrics.update(
        learned_curvatures=model.geometry.curvatures_list(),
        chart_weights_mean=model.geometry.chart_weights_mean(),
        ovr=0.0, df_flips=0, q_drop=0.0,
    )
    if args.task == "r3":
        for i, branch in enumerate("BEDF"):
            metrics[f"branch_{branch}"] = metrics["slice_accuracy"][str(i)]
    if portal:
        # Snapshot natural routing before replaying the exact same held-out scenes.
        metrics.update(topology.quotient_override_stats())
        metrics["ovr"] = metrics["quotient_override_rate"]
        replay = te._Evaluation(args.task)
        for batch in _batches(model.cfg, args, length, device):
            if args.task == "r3":
                drop = model.compute_physical_edge_drop(batch.public)
                if drop is not None:
                    branch = batch.targets.slice_id
                    controls = ((branch == 2) | (branch == 3)) & batch.public.valid
                    metrics["df_flips"] += ((drop["before"] != drop["after"]) & controls).sum().item()
            topology.set_quotient_off(True)
            try:
                replay.update(batch.public, batch.targets, model(batch.public))
            finally:
                topology.set_quotient_off(False)
        metrics["quotient_off_accuracy"] = te._accuracy(torch.cat(replay.columns["hit"]))
        metrics["q_drop"] = metrics["accuracy"] - metrics["quotient_off_accuracy"]
    return metrics


def _moe_metrics(
    model: HegelKVExecutor, args: argparse.Namespace, length: int, device: torch.device,
) -> dict:
    model.views.reset_center_stats()
    bloom = getattr(model, "bloom", None)
    if bloom is not None:
        bloom.reset_bit_stats()
    standard = te._Evaluation("r5", r5_eval_all_prefs=True)
    extra = te._Evaluation("r5")
    extra.preferences = _R5_EVAL_PREFERENCES_15[len(standard.preferences):]
    for batch in _batches(model.cfg, args, length, device):
        scene = batch.public
        # Preferences enter at read time. Reuse the exact same archive and writer state.
        host = model._prefill(scene)
        for cell in (standard, extra):
            for pref in cell.preferences:
                weights = scene.preference.new_tensor(pref).expand_as(scene.preference)
                public = replace(scene, preference=weights)
                result = model._read(public, host, host.archive, host.state, return_trace=True)
                cell.update(public, batch.targets, result)

    # Retain v3's seven-setting accuracy and floor. All 15 use identical scenes.
    metrics = standard.summary()
    fine = metrics["by_preference"] + extra.summary()["by_preference"]
    points = [entry["accuracy"] for entry in fine]
    metrics.update(compute_hv2_falsifier(points[:len(standard.preferences)]))
    private, macro, exception = metrics["goal_accuracy"]
    metrics.update(
        HV_15=pareto_hypervolume_3d(points), by_preference_15=fine,
        worst_goal_floor_15=worst_goal_floor(points),
        private_acc=private, macro_acc=macro, exception_acc=exception,
        center_utilization=model.views.center_utilization(),
        pairwise_center_cos=model.views.pairwise_center_cos(),
        B_bits=bloom.B_bits if bloom is not None else 0,
        effective_bits=bloom.effective_bits() if bloom is not None else 0.0,
    )
    return metrics


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    args.amp = te._resolve_amp(device, args.amp)
    cfg = Config(width=args.width, state_dim=args.state_dim, top_pages=args.top_pages)
    model = build_track3b_arm(args.arm, cfg, lambda_div=args.lambda_div).to(device)
    _train(model, args, device)
    model.eval()
    evaluate = _moe_metrics if args.task == "r5" else _geometry_metrics
    results = {}
    with torch.inference_mode(), te._autocast(device, args.amp):
        for length in args.eval_lens:
            metrics = evaluate(model, args, length, device)
            metrics["j_rt"] = metrics["telemetry"]["peaks"]["joint_route"]
            results[str(length)] = {args.task: metrics}
    metadata = {k: v for k, v in vars(args).items() if k != "output_json"}
    te._write_json(args.output_json, {
        **metadata, "config": asdict(cfg), "commit_sha": te._commit_sha(),
        "param_count": sum(p.numel() for p in model.parameters()), "eval_results": results,
    })


if __name__ == "__main__":
    main()
