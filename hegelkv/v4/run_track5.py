"""Train a Track 5 arm on fresh pairs and score held-out address retrieval."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv.v4.track5_multihead_metric import ARMS, MultiHeadMetricReMapKV
from remapkv.benchmark import BenchmarkConfig, CHURN, PairBatch, generate_pair_batch


COND10B = "global_rule_incompatible_perm"
OOD = "ood_aliases_templates"
CONDITIONS = (
    COND10B, "global_rule_compatible", "global_rule_plus_local_churn",
    "single_alias_flip", "two_hop_chain", "correlated_keys",
    "quoted_hypothetical_rejected", "unrelated_bindings", OOD,
)
TRAIN_CONDITIONS = (
    "single_alias_flip", "global_rule_compatible", "quoted_hypothetical_rejected",
    "two_hop_chain", "intra_chunk_double_flip", "lexical_distractor", "correlated_keys",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS,
                        help="space- or comma-separated evaluation conditions")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-pairs", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--num-pages", type=int)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--lr", type=float, default=0.25,
                        help="SGD admission learning rate (geometry uses 1%% of this)")
    parser.add_argument("--output-json", type=Path, help="defaults to standard output")
    args = parser.parse_args(argv)
    args.conditions = [c.strip() for group in args.conditions for c in group.split(",")]
    if any(c not in CONDITIONS for c in args.conditions):
        parser.error(f"choose conditions from {', '.join(CONDITIONS)}")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("conditions must be distinct")
    if min(args.steps, args.seed) < 0 or min(args.batch_size, args.eval_pairs) < 1:
        parser.error("steps and seed must be nonnegative, pair counts positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    return args


def evaluation_batch(
    config: BenchmarkConfig, batch_size: int, condition: str, *, seed: int, device: str | torch.device,
) -> PairBatch:
    """Use the opposite alias hemisphere for every condition, including chain values."""
    pair = generate_pair_batch(config, batch_size, condition, seed=seed, device=device)
    if condition == OOD:
        # The benchmark sets ood=True and uses its held-out templates internally.
        return pair
    x = pair.inputs
    objects = x.objects
    if condition == "two_hop_chain":
        p = config.num_pages
        objects = torch.cat((objects[:, :p], -objects[:, p:]), dim=1)
    inputs = replace(x, entity=-x.entity, relation=-x.relation, objects=objects)
    return replace(pair, inputs=inputs)


def _prefix(pair: PairBatch) -> torch.Tensor:
    read = pair.inputs.query_at
    return torch.arange(pair.inputs.key_id.size(-1), device=read.device) < read[:, None]


def training_loss(out, pair: PairBatch) -> torch.Tensor:
    """Balance true events and distractors, averaging the BCE across heads."""
    route = F.cross_entropy(out.scores.flatten(0, 2), pair.gold_pages.flatten())
    labels = pair.event_labels
    loss = F.binary_cross_entropy_with_logits(
        out.logits, labels[:, :, None].expand_as(out.logits).float(), reduction="none",
    ).mean(2)
    pre = _prefix(pair)
    masks = (pre & labels, pre & ~labels)
    return route + sum((loss * mask).sum() / mask.sum().clamp_min(1) for mask in masks)


def _train(model, config, args, device) -> float | None:
    model.train()
    admission = list(model.admission.parameters())
    geometry = [p for name, p in model.named_parameters() if not name.startswith("admission.")]
    optimizer = torch.optim.SGD([
        {"params": admission}, {"params": geometry, "lr": 0.01 * args.lr},
    ], lr=args.lr)
    for step in range(args.steps):
        condition = TRAIN_CONDITIONS[step % len(TRAIN_CONDITIONS)]
        seed = 2 * (args.seed * 1_000_003 + step)
        pair = generate_pair_batch(config, args.batch_size, condition, seed=seed, device=device)
        optimizer.zero_grad(set_to_none=True)
        out = model(pair.inputs, pair.archive.addresses)
        loss = training_loss(out, pair)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
        optimizer.step()
    return loss.item() if args.steps else None


@torch.inference_mode()
def _evaluate(model, config, args, device, condition) -> dict[str, float]:
    model.eval()
    counts = Counter()
    peak = torch.zeros((), device=device)
    for i, start in enumerate(range(0, args.eval_pairs, args.batch_size)):
        size = min(args.batch_size, args.eval_pairs - start)
        # Stable under reordering or subsetting the evaluation conditions.
        seed = 2 * (args.seed * 1_000_003 + i * len(CONDITIONS) + CONDITIONS.index(condition)) + 1
        pair = evaluation_batch(config, size, condition, seed=seed, device=device)
        out = model(pair.inputs, pair.archive.addresses)
        correct = out.indices == pair.gold_pages
        targets = correct[..., :pair.num_targets]
        unrelated = correct[1, :, pair.num_targets:]
        pre = _prefix(pair)
        negative = pre & ~pair.event_labels
        written = (out.alpha > 0).any(2)
        rows = torch.arange(size, device=device)
        revision = pair.event_labels[1, rows, pair.fork]
        counts.update(
            targets=targets[1].sum(), target_count=targets[1].numel(),
            paired=targets.all(0).all(-1).sum(), exact=targets[1].all(-1).sum(),
            unrelated=unrelated.sum(), probe_count=unrelated.numel(),
            revisions=revision.sum(), recalled=(revision & written[1, rows, pair.fork]).sum(),
            negatives=negative.sum(), errors=(written & negative).sum(),
            closed=((out.alpha == 0) & pre[:, None, :]).sum(),
            gates=pre.sum() * out.alpha.size(0) * out.alpha.size(2),
            rank=model.effective_metric_rank(out, pair.fork).double().sum(),
        )
        peak = torch.maximum(peak, out.max_state_frob_norm)
    c = {k: float(v) for k, v in counts.items()}
    metrics = {
        "target_acc": c["targets"] / c["target_count"],
        "paired_both_world_acc": c["paired"] / args.eval_pairs,
        "unrelated_acc": c["unrelated"] / c["probe_count"],
        "revision_recall": c["recalled"] / max(c["revisions"], 1),
        "false_write_rate": c["errors"] / max(c["negatives"], 1),
        "write_sparsity": c["closed"] / c["gates"],
        "effective_metric_rank": c["rank"] / args.eval_pairs,
        "max_state_frob_norm": float(peak),
    }
    if condition == COND10B:
        metrics["cond10b_both_probes_exact"] = c["exact"] / args.eval_pairs
    return metrics


def _start(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _finish(device: torch.device, start: float) -> tuple[float, int]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return time.perf_counter() - start, peak


def run(args: argparse.Namespace) -> dict:
    config = BenchmarkConfig(seq_len=args.seq_len, num_pages=args.num_pages, dim=args.dim)
    if (args.steps >= 2 or any(c.startswith("global_rule_") for c in args.conditions)) and (
        config.num_pages < 2 * config.num_aliases
    ):
        raise ValueError("Global rule training or evaluation requires at least 16 pages")
    if "global_rule_plus_local_churn" in args.conditions and config.stream_len < CHURN + config.num_aliases + 3:
        raise ValueError("Churn needs at least 211 stream positions after the archive")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = MultiHeadMetricReMapKV(config, args.arm).to(device)
    params = sum(p.numel() for p in model.parameters())
    start = _start(device)
    loss = _train(model, config, args, device)
    train_sec, train_peak = _finish(device, start)
    results = {}
    for condition in args.conditions:
        start = _start(device)
        metrics = _evaluate(model, config, args, device, condition)
        eval_sec, eval_peak = _finish(device, start)
        results[condition] = dict(
            metrics, param_count=params, train_sec=train_sec, eval_sec=eval_sec,
            eval_peak_vram_bytes=eval_peak, peak_vram_bytes=max(train_peak, eval_peak),
        )
    return {
        **{k: v for k, v in vars(args).items() if k != "output_json"},
        "config": asdict(config), "train_schedule": TRAIN_CONDITIONS,
        "split": "even training seeds, odd evaluation seeds and opposite alias hemispheres",
        "param_count": params, "last_train_loss": loss, "train_sec": train_sec,
        "train_peak_vram_bytes": train_peak, "eval_results": results,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    report = json.dumps(run(args), indent=2, allow_nan=False)
    if args.output_json is None:
        print(report)
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
