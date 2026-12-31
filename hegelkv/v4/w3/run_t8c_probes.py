"""Run one bounded Wave 3 probe for one seed, emitting a finite JSON report."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.bench_suite import sample_batch
from hegelkv.interface import Config
from hegelkv.v4 import run_track5 as t5, run_track6 as t6
from hegelkv.v4.track6_m3_revival import build_r2_model
from hegelkv.v4.w3.contracts import assert_finite_json
from hegelkv.v4.w3.probes_t5_t6 import (
    H4_ARMS, NativeSlowGainProbe, TwoStoredReflector, build_h4, correlated_support_ranking,
    native_diagnostics, native_measurements, rebind_activations, semantic_gradient_norms,
    three_match_vs_cusum,
)
from remapkv.benchmark import BenchmarkConfig, generate_pair_batch


PROBES = ("t5_two_reflector", *("t5_" + arm for arm in H4_ARMS),
          "t6_native_slow_gain", "t6_three_match_vs_cusum")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, choices=PROBES)
    parser.add_argument("--steps", type=int, help="H4 updates (200) or native updates (300)")
    parser.add_argument("--batch-size", type=int, help="Pairs per batch, T5 defaults to 8 and R2 to 2")
    parser.add_argument("--eval-pairs", type=int, default=128, help="T5 pairs per condition")
    parser.add_argument("--eval-episodes", type=int, default=128, help="T6 scenes per fixture or length")
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384],
                        help="Native R2 sequence lengths")
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 8 if args.probe.startswith("t5_") else 2
    if args.steps is None:
        args.steps = 300 if args.probe == "t6_native_slow_gain" else 200
    if min(args.steps, args.seed) < 0 or min(args.batch_size, args.eval_pairs, args.eval_episodes) < 1:
        parser.error("steps and seed must be nonnegative and counts positive")
    if args.probe in ("t5_two_reflector", "t6_three_match_vs_cusum"):
        args.steps = 0
    if args.probe == "t6_native_slow_gain" and (
        min(args.eval_lens) < 256 or len(set(args.eval_lens)) != len(args.eval_lens)
    ):
        parser.error("native lengths must be distinct and at least 256")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    return args


def _train_h4(model, config, args) -> dict:
    """Wave 2 schedule with per-head gradient measurements before clipping."""
    model.train()
    optimizer = torch.optim.SGD([
        {"params": model.admission.parameters()},
        {"params": [p for name, p in model.named_parameters()
                    if p.requires_grad and not name.startswith("admission.")], "lr": 0.0025},
    ], lr=0.25)
    activations = torch.zeros((), device=args.device, dtype=torch.long)
    norms = torch.zeros_like(model.gamma)
    for step in range(args.steps):
        condition = t5.TRAIN_CONDITIONS[step % len(t5.TRAIN_CONDITIONS)]
        pair = generate_pair_batch(config, args.batch_size, condition, device=args.device,
                                   seed=2 * (args.seed * 1_000_003 + step))
        optimizer.zero_grad(set_to_none=True)
        out = model(pair.inputs, pair.archive.addresses)
        loss = t5.training_loss(out, pair)
        loss.backward()
        activations += rebind_activations(out)
        norms += semantic_gradient_norms(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
    return dict(last_loss=loss.item() if args.steps else None, optimizer_steps=args.steps,
                train_rebind_activation_count=int(activations),
                mean_pre_clip_semantic_gradient_norms=(norms / max(args.steps, 1)).tolist())


def _track5(args) -> dict:
    config = BenchmarkConfig(seq_len=4096, num_pages=128)
    analytical = args.probe == "t5_two_reflector"
    if analytical:
        model = TwoStoredReflector(config).to(args.device)
        train = dict(optimizer_steps=0)
    else:
        model = build_h4(config, args.probe.removeprefix("t5_"), seed=args.seed).to(args.device)
        initial = dict(beta=model.beta.tolist(), gamma=model.gamma.tolist())
        train = _train_h4(model, config, args)
        train["initial_gains"] = initial

    # Observe the original evaluator's exact held-out batches without a
    # second forward or any changes to the frozen evaluator or its globals.
    def count_rebinds(module, inputs, out):
        activations.add_(rebind_activations(out))

    results = {}
    with model.register_forward_hook(count_rebinds):
        for condition in t5.CONDITIONS:
            activations = torch.zeros((), device=args.device, dtype=torch.long)
            cell = t5._evaluate(model, config, args, torch.device(args.device), condition)
            results[condition] = dict(cell, rebind_activation_count=int(activations),
                                      pre_clip_rank=cell["effective_metric_rank"])
    rotations = ["U_ent", "U_rel", "U_obj"] + (["_Q_CTX"] if analytical else [])
    masks = ["before_query", "page_vs_symbol", "same_subject_change" if analytical else "seen_symbol"]
    return dict(config=asdict(config), eval_pairs=args.eval_pairs, **train,
                retained_inverse_rotations=rotations, typed_masks=masks, eval_results=results)


def _native(args) -> dict:
    # Keep Wave 2's native training loss, optimizer, LR and seed schedule.
    options = t6._parse_args([
        "--suite", "r2_native", "--arm", "t6_m3_revived_full", "--steps", str(args.steps),
        "--batch-size", str(args.batch_size), "--eval-episodes", str(args.eval_episodes),
        "--seed", str(args.seed), "--device", args.device, "--eval-lens", *map(str, args.eval_lens),
    ])
    cfg = Config(width=64, state_dim=32)
    model = build_r2_model(options.arm, cfg).to(args.device)
    train = t6._train(model, options, torch.device(args.device))
    probe = NativeSlowGainProbe(model)
    results = {}
    for length in options.eval_lens:
        batches = []
        for count, seed in t6._batches(options):
            batch = sample_batch("r2", batch_pairs=count, seq_len=length, cfg=cfg,
                                 seed=seed, split="dev", device=args.device)
            passes = probe(batch.public)
            batches.append({arm: native_measurements(out, batch.targets) for arm, out in passes.items()})
        results[str(length)] = native_diagnostics(batches, args.seed)
    return dict(**train, train_len=options.train_len, lr=options.lr, split="dev", eval_results=results)


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    report = dict(probe=args.probe, seed=args.seed, device=args.device, steps=args.steps,
                  batch_size=args.batch_size)
    if args.probe.startswith("t5_"):
        report.update(_track5(args))
    else:
        if args.probe == "t6_native_slow_gain":
            report.update(_native(args))
        else:
            report.update(optimizer_steps=0, eval_results=three_match_vs_cusum(
                args.eval_episodes, args.seed, args.device))
        report.update(eval_episodes=args.eval_episodes, correlated_support_ranking=correlated_support_ranking(
            args.eval_episodes, args.seed, args.device))
    assert_finite_json(report)
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    threads = torch.get_num_threads()
    try:
        if torch.device(args.device).type == "cpu":
            torch.set_num_threads(1)
        data = json.dumps(run(args), allow_nan=False, indent=2) + "\n"
    finally:
        torch.set_num_threads(threads)
    if args.output_json is None:
        print(data, end="")
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main()
