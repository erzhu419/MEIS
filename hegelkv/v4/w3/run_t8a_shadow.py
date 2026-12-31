"""Train one paired Wave 3 shadow-portal arm on native R4 or compact R3."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv import train_eval as te
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import Config
from hegelkv.metrics import TelemetryAccumulator
from hegelkv.v4.w3.contracts import assert_finite_json, hash_int_seq
from hegelkv.v4.w3.shadow_portal import ARMS, build_shadow_arm


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--regime", choices=("r4", "r3"), default="r4")
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--steps", type=int, help="800 on R4, full 1600-step curriculum on R3 by default")
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--eval-pairs", type=int, default=128)
    parser.add_argument("--train-seed", type=int, default=401)
    parser.add_argument("--eval-seed", type=int, default=401)
    parser.add_argument("--eval-split", choices=("dev", "test", "ood"), default="dev")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("fp16", "bf16", "none"), default="fp16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--shadow-lambda", type=float, default=1.0)
    parser.add_argument("--balance-coeff", type=float, default=0.01)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    compact = args.regime == "r3"
    args.variant = "compact" if compact else "native"
    if args.steps is None:
        args.steps = 1600 if compact else 800
    if compact and (args.steps, args.train_len) == (1600, 4096):
        args.phases = [(300, 512, "direct"), (500, 1024, "one_hop"), (800, 4096, "crossed")]
    else:
        args.phases = [(args.steps, args.train_len, "crossed" if compact else None)]
    if args.steps < 0 or min(args.batch_pairs, args.eval_pairs) < 1:
        parser.error("steps must be nonnegative and pair counts must be positive")
    if min(args.train_len, *args.eval_lens) < 256:
        parser.error("sequence lengths must be at least 256")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("learning rate and gradient clip must be finite and positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.shadow_lambda, args.balance_coeff)):
        parser.error("shadow and balance coefficients must be finite and nonnegative")
    return args


def _diagnostics(model: HegelKVExecutor, arm: str, stats: TelemetryAccumulator) -> dict:
    counts, extra = stats.totals, stats.extra
    hops = counts["hops"]
    if arm != "mixed_H" and hops:
        raise AssertionError(f"{arm} executed {hops} hard edge hops")
    proposals = counts.get("shadow_proposals", 0)
    active, rows = counts.get("shadow_active_rows", 0), counts.get("shadow_rows", 0)
    degenerate = counts.get("sham_degenerate", 0)
    mass = model.geometry.chart_weights_mean()
    return dict(
        hard_hops=hops, hard_shadow_hops=hops if arm != "mixed_H" else 0,
        physical_proposals=counts["edge_scores"], shadow_proposals=proposals,
        shadow_active_rows=active, shadow_rows=rows, active_shadow_row_frac=active / max(1, rows),
        sham_degenerate=degenerate, sham_degenerate_frac=degenerate / max(1, proposals),
        chart_weights_mean=mass, max_chart_mass=max(mass),
        chart_entropy=extra.get("chart_entropy", 0.), kl_balance_loss=extra.get("kl_balance_loss", 0.),
        learned_curvatures=model.geometry.curvatures_list(),
    )


def _train(model: HegelKVExecutor, args: argparse.Namespace, device: torch.device) -> dict:
    model.train()
    model.geometry.reset_chart_stats()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024., enabled=args.amp == "fp16")
    stats = TelemetryAccumulator()
    scenes = []
    step = skipped = 0
    last_loss = None
    for count, length, phase in args.phases:
        end = step + count
        while step < end:
            # Index both sampler and forward RNG by successful updates. A scaler
            # retry or an optional module must never advance the next minibatch.
            torch.manual_seed(args.train_seed + step + 1)
            batch = te._sample(
                args.regime, variant=args.variant, phase=phase, batch_pairs=args.batch_pairs,
                seq_len=length, cfg=model.cfg, seed=(args.train_seed << 32) + step,
                split="train", device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            with te._autocast(device, args.amp):
                result = model(batch.public, return_trace=True)
                spans = te._candidate_spans(result.route, model.cfg, batch.public, "balanced")
                loss = te.compute_total_loss(
                    result, batch.targets, model.cfg, public=batch.public, candidate_spans=spans,
                    lambda_route=1., lambda_event=.2,
                )
            # Count every actual route, including any repeated FP16 attempts.
            stats.update(result.telemetry)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at step {step + 1}")
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.grad_clip, error_if_nonfinite=not scaler.is_enabled(),
            )
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                skipped += 1
                if scaler.get_scale() == 0:
                    raise FloatingPointError("FP16 loss scale underflow")
                continue
            scenes.extend(batch.targets.meta["scene_ids"][::2].tolist())
            step += 1
            if step == 1 or step % 10 == 0 or step == end:
                last_loss = loss.item()
                counts = stats.totals
                print(
                    f"SCHEDULEURM_PROGRESS step={step}/{args.steps} loss={last_loss:.7g}"
                    f" hard_hops={counts['hops']} physical_proposals={counts['edge_scores']}"
                    f" shadow_proposals={counts['shadow_proposals']}", flush=True,
                )
    return dict(
        successful_steps=step, skipped_amp_steps=skipped, last_loss=last_loss,
        scene_ids_hash=hash_int_seq(scenes), **_diagnostics(model, args.arm, stats),
    )


@torch.inference_mode()
def _evaluate(model: HegelKVExecutor, args: argparse.Namespace, length: int, device: torch.device) -> dict:
    torch.manual_seed(args.eval_seed)
    model.eval()
    model.geometry.reset_chart_stats()
    cell = te._Evaluation(args.regime)
    scenes = []
    for i, offset in enumerate(range(0, args.eval_pairs, args.batch_pairs)):
        batch = te._sample(
            args.regime, variant=args.variant, batch_pairs=min(args.batch_pairs, args.eval_pairs - offset),
            seq_len=length, cfg=model.cfg, seed=(args.eval_seed << 32) + 1_000_000 + i,
            split=args.eval_split, device=device,
        )
        with te._autocast(device, args.amp):
            result = model(batch.public, return_trace=True)
        if not torch.isfinite(result.logits).all():
            raise FloatingPointError(f"non-finite evaluation logits at length {length}")
        cell.update(batch.public, batch.targets, result)
        scenes.extend(batch.targets.meta["scene_ids"][::2].tolist())
    metrics = cell.summary()
    metrics.update(scene_ids_hash=hash_int_seq(scenes), **_diagnostics(model, args.arm, cell.telemetry))
    if metrics["shadow_proposals"]:
        raise AssertionError("shadow proposals reached evaluation")
    if args.regime == "r3":
        metrics["pg_hit_rate"] = None  # No private queries in compact R3.
        metrics["private_accuracy"] = None
        for i, name in enumerate("BEDF"):
            metrics[f"branch_{name}"] = metrics["slice_accuracy"][str(i)]
    return metrics


def _run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.train_seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cfg = Config(width=64, state_dim=32, top_pages=4 if args.regime == "r3" else 1)
    model = build_shadow_arm(
        args.arm, cfg, shadow_lambda=args.shadow_lambda, balance_coeff=args.balance_coeff,
    ).to(device)
    start = te._clock(device)
    train = _train(model, args, device)
    trained = te._clock(device)
    results = {str(n): {args.regime: _evaluate(model, args, n, device)} for n in args.eval_lens}
    elapsed = te._clock(device) - trained
    report = {
        **{k: v for k, v in vars(args).items() if k != "output_json"},
        "config": asdict(cfg), "commit_sha": te._commit_sha(),
        "param_count": sum(p.numel() for p in model.parameters()),
        "successful_steps": train["successful_steps"], "train_metrics": train, "eval_results": results,
        "train_sec": trained - start, "eval_sec": elapsed,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    }
    assert_finite_json(report)
    return report


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    te._write_json(args.output_json, _run(args))


if __name__ == "__main__":
    main()
