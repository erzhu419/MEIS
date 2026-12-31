"""Train a matched Track 3A arm and measure zero-shot Gate-3 length scaling.

The standard 4K to 32K gap includes increasing churn. The matched-write
diagnostic holds every write fixed and adds only filler before the probes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv.v4.track3a_pde_multishell import (
    ARMS,
    FILL,
    SLICES,
    Gate3Batch,
    Track3AConfig,
    build_track3a_model,
    sample_gate3_batch,
)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--d-state", type=int, default=32)
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384, 32768])
    parser.add_argument("--eval-episodes", type=int, default=256,
                        help="Total per length, with at least one episode per slice")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", nargs="?", const="auto", default="none",
                        choices=("auto", "none", "bf16", "fp16"))
    parser.add_argument("--output-json", type=Path, help="Atomic results file (default stdout)")
    args = parser.parse_args(argv)
    if args.steps < 0 or min(args.batch_size, args.chunk_size, args.d_model, args.d_state,
                             args.train_len, args.eval_episodes, *args.eval_lens) < 1:
        parser.error("Steps must be nonnegative and sizes must be positive")
    if min(args.train_len, *args.eval_lens) < 128:
        parser.error("Gate-3 episodes require at least 128 tokens")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("Learning rate and gradient clip must be finite and positive")
    return args


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _autocast(device: torch.device, amp: str) -> torch.autocast:
    dtype = torch.float16 if amp == "fp16" else torch.bfloat16
    return torch.autocast(device.type, dtype=dtype, enabled=amp != "none")


def _train(model: nn.Module, args: argparse.Namespace, device: torch.device) -> None:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    for step in range(args.steps):
        seed = args.seed * 1_000_003 + step * args.batch_size
        batch = sample_gate3_batch("train", args.train_len, args.batch_size, seed)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, args.amp):
            logits, _ = model(batch.tokens.to(device))
            loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.to(device).flatten())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                 error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()


def _summary(batches: list[dict[str, Tensor]]) -> dict[str, Any]:
    def collect(key: str) -> Tensor:
        return torch.cat([batch[key] for batch in batches])

    if not collect("finite").all():
        raise FloatingPointError("Non-finite evaluation logits")
    hits = collect("hits")
    return {
        "episodes": hits.size(0),
        "overall_acc": hits.float().mean().item(),
        "event_clock_mean_per_shell": collect("event_clock").float().mean(0).tolist(),
        "gate_active_rate_per_shell": collect("gate_active_rate").float().mean(0).tolist(),
        "aufhebung_archive_count": int(collect("aufhebung_archive_count").sum().item()),
        "aufhebung_recall_rate": collect("aufhebung_recall").float().mean().item(),
    }


def _slice_counts(episodes: int) -> dict[str, int]:
    base, extra = divmod(max(episodes, len(SLICES)), len(SLICES))
    counts = {name: base + int(i < extra) for i, name in enumerate(SLICES)}
    # Distribute any odd remainder outside the paired regime comparison.
    if counts["regime_return_aufhebung"] != counts["stay_in_b"]:
        counts["regime_return_aufhebung"] -= 1
        counts["no_salience_conflict"] += 1
    counts["collateral_control"] = counts["collateral_unrelated"]
    return counts


def _test_batches(args: argparse.Namespace, length: int, name: str, count: int) -> Iterator[Gate3Batch]:
    for offset in range(0, count, args.batch_size):
        size = min(args.batch_size, count - offset)
        # Reuse each test seed across lengths and paired slice interventions.
        yield sample_gate3_batch("test", length, size, args.seed * 1_000_003 + offset,
                                 slice_name=name)


def _score_batch(model: nn.Module, args: argparse.Namespace, device: torch.device,
                 batch: Gate3Batch) -> dict[str, Tensor]:
    with _autocast(device, args.amp):
        logits, stats = model(batch.tokens.to(device))
    return {
        "hits": logits.argmax(-1) == batch.targets.to(device),
        "finite": logits.isfinite().all(dim=(-2, -1)),
        **stats,
    }


def _pad_filler_32k(tokens: Tensor) -> Tensor:
    """Preserve write times (including periodic schedules) and the final cue and probes."""
    filler = tokens.new_full((tokens.size(0), 32768 - tokens.size(1)), FILL)
    return torch.cat((tokens[:, :-10], filler, tokens[:, -10:]), dim=1)


@torch.inference_mode()
def _matched_filler(model: nn.Module, args: argparse.Namespace, device: torch.device,
                    short: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compare the same 50 churn events after two different amounts of idle time."""
    model.eval()
    count = _slice_counts(args.eval_episodes)["global_plus_churn"]
    short_batches, long_batches = [], []
    for batch in _test_batches(args, 4096, "global_plus_churn", count):
        if short is None:
            short_batches.append(_score_batch(model, args, device, batch))
        padded = batch._replace(tokens=_pad_filler_32k(batch.tokens))
        long_batches.append(_score_batch(model, args, device, padded))
    if short is None:
        short = _summary(short_batches)
    long = _summary(long_batches)
    return {
        "filler_only_4k": short,
        "filler_only_32k": long,
        "filler_drift_matched_writes": short["overall_acc"] - long["overall_acc"],
    }


@torch.inference_mode()
def _evaluate(model: nn.Module, args: argparse.Namespace, device: torch.device,
              length: int) -> dict[str, Any]:
    model.eval()
    start = _clock(device)
    slices = {}
    all_batches = []
    for name, count in _slice_counts(args.eval_episodes).items():
        batches = [_score_batch(model, args, device, batch)
                   for batch in _test_batches(args, length, name, count)]
        slices[name] = _summary(batches)
        if name != "collateral_control":
            all_batches.extend(batches)

    result = _summary(all_batches)
    result.update({f"{name}_acc": row["overall_acc"] for name, row in slices.items()})
    result["d_collateral"] = result["collateral_control_acc"] - result["collateral_unrelated_acc"]
    result["collateral_control"] = slices.pop("collateral_control")
    result["slices"] = slices
    result["eval_sec"] = _clock(device) - start
    return result


def _write_json(path: Path | None, report: dict[str, Any]) -> None:
    data = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if path is None:
        print(data)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False)
    source = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data + "\n")
        source.replace(path)
    finally:
        source.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)  # Thread fanout dominates small batched solves.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.amp == "auto":
        args.amp = "fp16" if device.type == "cuda" and not torch.cuda.is_bf16_supported() else "bf16"

    cfg = Track3AConfig(d_model=args.d_model, d_state=args.d_state, chunk_size=args.chunk_size)
    model = build_track3a_model(args.arm, cfg).to(device)
    start = _clock(device)
    _train(model, args, device)
    trained = _clock(device)
    results = {str(n): _evaluate(model, args, device, n) for n in args.eval_lens}
    drift = None
    if "4096" in results and "32768" in results:
        drift = results["4096"]["global_plus_churn_acc"] - results["32768"]["global_plus_churn_acc"]
    short = results["4096"]["slices"]["global_plus_churn"] if "4096" in results else None
    matched = _matched_filler(model, args, device, short)
    _write_json(args.output_json, {
        **{k: v for k, v in vars(args).items() if k != "output_json"},
        "benchmark": "R2_Gate3_Stress",
        "eval_results": results,
        "filler_drift_4k_to_32k": drift,
        **matched,
        "param_count": sum(p.numel() for p in model.parameters()),
        "train_sec": trained - start,
        "eval_sec": _clock(device) - trained,
        "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    })


if __name__ == "__main__":
    main()
