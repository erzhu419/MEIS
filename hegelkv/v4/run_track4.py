"""Train one Track 4 arm and evaluate held-out compact R3 or native R4 pairs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv import bench_suite, train_eval as te
from hegelkv.executor import HegelKVExecutor
from hegelkv.interface import Config
from hegelkv.v4.track4_quotient_fiber import TRACK4_ARMS, build_track4_arm


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=TRACK4_ARMS, required=True,
        help="Compare t4_contract_only with t4_contract_off_matched to isolate contraction.",
    )
    parser.add_argument("--regime", choices=("r3_compact_ood", "r4"), required=True)
    parser.add_argument("--train-len", type=int, default=512)
    parser.add_argument("--eval-lens", type=int, nargs="+")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--eval-pairs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("none", "fp16", "bf16"), default="none")
    parser.add_argument("--lr", type=float, default=.002)
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--r-fiber", type=int, default=8)
    parser.add_argument("--output-json", type=Path, help="Write JSON to this path instead of stdout")
    args = parser.parse_args(argv)
    args.eval_lens = args.eval_lens or [args.train_len]
    if min(args.train_len, *args.eval_lens) < 256:
        parser.error("sequence lengths must be at least 256")
    if args.steps < 0 or min(args.batch_pairs, args.eval_pairs, args.r_fiber) < 1:
        parser.error("steps must be nonnegative and pair counts and fiber rank must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("learning rate and gradient clip must be finite and positive")
    if args.regime == "r3_compact_ood":
        args.task, args.variant, args.eval_split = "r3", "compact", "ood"
    else:
        args.task, args.variant, args.eval_split = "r4", "native", "test"
    return args


def _train(model: HegelKVExecutor, args: argparse.Namespace, device: torch.device) -> dict:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024., enabled=args.amp == "fp16")
    step = skipped = 0
    last_loss = None
    while step < args.steps:
        batch = bench_suite.sample_batch(
            args.task, variant=args.variant, batch_pairs=args.batch_pairs, seq_len=args.train_len,
            cfg=model.cfg, seed=(args.seed << 32) + step, split="train", device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with te._autocast(device, args.amp):
            result = model(batch.public, return_trace=True)
            spans = te._candidate_spans(result.route, model.cfg, batch.public, "balanced")
            loss = te.compute_total_loss(
                result, batch.targets, model.cfg, public=batch.public, candidate_spans=spans,
                lambda_route=1., lambda_event=.2,
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip, error_if_nonfinite=not scaler.is_enabled(),
        )
        scaler.step(optimizer)
        scaler.update()
        # A smaller scale means AdamW skipped the update. Retry this exact training scene.
        if scaler.get_scale() < scale:
            skipped += 1
            if scaler.get_scale() == 0:
                raise FloatingPointError("FP16 loss scale underflow")
            continue
        last_loss = loss.item()
        step += 1
    return dict(optimizer_steps=step, skipped_amp_steps=skipped, last_loss=last_loss)


@torch.inference_mode()
def _evaluate(model: HegelKVExecutor, args: argparse.Namespace, length: int, device: torch.device) -> dict:
    model.eval()
    model.topology.reset_quotient_stats()
    cell = te._Evaluation(args.task)
    for i, offset in enumerate(range(0, args.eval_pairs, args.batch_pairs)):
        batch = bench_suite.sample_batch(
            args.task, variant=args.variant, batch_pairs=min(args.batch_pairs, args.eval_pairs - offset),
            seq_len=length, cfg=model.cfg, seed=(args.seed << 32) + 1_000_000 + i,
            split=args.eval_split, device=device,
        )
        with te._autocast(device, args.amp):
            result = model(batch.public, return_trace=args.task == "r4")
        if not torch.isfinite(result.logits).all():
            raise FloatingPointError(f"non-finite evaluation logits at length {length}")
        cell.update(batch.public, batch.targets, result)

    metrics = cell.summary()
    metrics.update(model.topology.quotient_override_stats())
    if args.arm == "t4_glued_baseline":
        metrics.update(class_contraction_rate=0., duplicate_class_prevented_rate=0., argmax_switch_rate=0.)
    geometry = model.geometry
    metrics.update(
        learned_c=float(geometry.curvature),
        fiber_gate_mean=float(geometry.fiber_gate_mean()) if hasattr(geometry, "fiber_gate_mean") else 0.,
        j_rt=metrics["joint_route_peak"], ovr=metrics["quotient_override_rate"],
    )
    for i, name in enumerate(batch.targets.meta["slice_names"]):
        prefix = "branch" if args.task == "r3" else "slice"
        metrics[f"{prefix}_{name}"] = metrics["slice_accuracy"][str(i)]
    return metrics


def _run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cfg = Config(width=64, state_dim=32, top_pages=4 if args.task == "r3" else 1)
    model = build_track4_arm(args.arm, cfg, r_fiber=args.r_fiber).to(device)
    start = te._clock(device)
    training = _train(model, args, device)
    trained = te._clock(device)
    results = {str(n): {args.task: _evaluate(model, args, n, device)} for n in args.eval_lens}
    report = {
        **{k: v for k, v in vars(args).items() if k != "output_json"}, **training,
        "device": str(device), "config": asdict(cfg), "eval_results": results,
        "param_count": sum(p.numel() for p in model.parameters()),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "train_sec": trained - start, "eval_sec": te._clock(device) - trained,
    }
    if len(results) == 1:
        # Single-length CLI runs also expose the measurements directly.
        cell = results[str(args.eval_lens[0])][args.task]
        report.update({key: value for key, value in cell.items() if key != "telemetry"})
    return report


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    report = _run(args)
    if args.output_json is None:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        te._write_json(args.output_json, report)


if __name__ == "__main__":
    main()
