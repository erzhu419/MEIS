"""Turn 11 T6 diagnostic. Train one native R2 checkpoint and vary only its slow read."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import NamedTuple
from uuid import uuid4

import torch
from torch import Tensor
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.bench_suite import OBSERVE, sample_batch
from hegelkv.interface import Config, PublicBatch
from hegelkv.v4 import run_track6 as t6
from hegelkv.v4.track6_m3_revival import _NativeR2, build_r2_model
from hegelkv.v4.w3.probes_t5_t6 import GateTape, _ReplayTrigger
from hegelkv.v4.w4.contracts import assert_finite_json


ARMS = ("native", "write_key_read", "shuffled_write_key", "slow_zero")
CHECKPOINT = "t6_m3_revived_full"


def deranged_write_keys(keys: Tensor) -> Tensor:
    """Rotate whole scenes. The two adjacent worlds of a scene share the shift symbol."""
    if len(keys) == 1:
        # A quarter turn in each coordinate plane preserves the native unit norm.
        x, y = keys.chunk(2, dim=-1)
        shuffled = torch.cat((-y, x), dim=-1)
    else:
        shuffled = keys.roll(1, dims=0)
    if (shuffled == keys).all(dim=-1).any():
        raise RuntimeError("Shuffled write address matches its own row")
    return shuffled


class _KeyRecorder(_ReplayTrigger):
    """Record the very same event_k passed to memory.update in the native scan."""

    def init_state(self, batch_size, device, dtype):
        self.keys = []
        return super().init_state(batch_size, device, dtype)

    def trigger(self, event_k, event_v, event_ctx, state, probes):
        self.keys.append(event_k)
        return super().trigger(event_k, event_v, event_ctx, state, probes)

    def tape(self) -> GateTape:
        return GateTape(*(torch.stack(col, 1) for col in zip(*self.frames)))

    def third_key(self, public: PublicBatch, event_pos: Tensor) -> Tensor:
        # The three OBSERVE triples start at the exclusive cut of prompt 5.
        endpoints = public.cut[:, 5:6] + event_pos.new_tensor([2, 5, 8])
        locations = event_pos[:, None, :] == endpoints[:, :, None]
        if not ((locations.sum(-1) == 1) & (public.tokens.gather(1, endpoints - 2) == OBSERVE)).all():
            raise RuntimeError("Unexpected native R2 OBSERVE schedule")
        rows = torch.arange(len(event_pos), device=event_pos.device)
        third = torch.stack(self.keys, 1)[rows, locations[:, -1].long().argmax(-1)]
        return F.normalize(third, dim=-1, eps=1e-6)


class ReadPass(NamedTuple):
    logits: Tensor     # scalar answer slot [rows, 10, classes]
    slow_read: Tensor  # actual input to the mixer at q6 through q9 [rows, 4, d]


class NativeReadProbe:
    """Share a single frozen prefill, including every write, across four native reads."""

    def __init__(self, checkpoint: _NativeR2):
        self.model = deepcopy(checkpoint)
        self.model.trigger = _KeyRecorder(self.model.trigger)
        self.model.eval().requires_grad_(False)

    def _read(self, public: PublicBatch, host, replacement: Tensor | None) -> ReadPass:
        reads = []

        def supply_slow(module, inputs):
            # Native remap has already computed both projections. Preserve the fast
            # half and all pre-OBSERVE prompts, including their original residuals.
            mixed = inputs[0].unflatten(0, public.cut.shape)
            if replacement is not None:
                mixed = mixed.clone()
                mixed[:, 6:, self.model.cfg.state_dim:] = replacement
            reads.append(mixed[:, 6:, self.model.cfg.state_dim:])
            if replacement is not None:
                return (mixed.flatten(0, 1),)

        with self.model.memory.mix.register_forward_pre_hook(supply_slow):
            result = self.model._read(public, host, host.archive, host.state)
        if len(reads) != 1:
            raise RuntimeError("Expected one native mixer call over all R2 prompts")
        if not result.logits.isfinite().all():
            raise FloatingPointError("Non-finite native R2 logits")
        return ReadPass(result.logits[:, :, 0], reads[0])

    @torch.inference_mode()
    def __call__(self, public: PublicBatch) -> dict[str, ReadPass]:
        model = self.model
        host = model._prefill(public)
        gates = model.trigger.tape()
        memory = host.state.memory
        writes = {name: value.clone() for name, value in memory.items()}
        key = model.trigger.third_key(public, host.event_pos)
        shuffled = deranged_write_keys(key.unflatten(0, (-1, 2))).flatten(0, 1)
        slow = memory["memory.slow"].unflatten(0, public.cut.shape)[:, 6:]

        def project(address: Tensor) -> Tensor:
            # Each prompt uses its own causal matrix and the same unit address.
            return (slow @ address[:, None, :, None]).squeeze(-1)

        passes = {}

        def read(arm: str, replacement: Tensor | None = None) -> None:
            passes[arm] = self._read(public, host, replacement)
            if not all(torch.equal(a, b) for a, b in zip(gates, model.trigger.tape())):
                raise RuntimeError(f"Gates diverged from native prefill during {arm}")
            if not all(torch.equal(value, memory[name]) for name, value in writes.items()):
                raise RuntimeError(f"Memory writes diverged from native prefill during {arm}")

        read("native")
        read("write_key_read", project(key))
        read("shuffled_write_key", project(shuffled))
        read("slow_zero", torch.zeros_like(passes["native"].slow_read))
        return passes


def _measurements(out: ReadPass, answers: Tensor) -> Tensor:
    """Score both worlds only after all public reads, keeping one row per world."""
    logits = out.logits[:, 6:10]
    gold = answers[:, 6:10, 0, None]
    correct = logits.argmax(-1, keepdim=True) == gold
    # Wave 3's paired alternative for the shift. The local and stable answers
    # are shared by both worlds, so use the strongest incorrect class there.
    partner = torch.arange(len(logits), device=logits.device) ^ 1
    alternate = logits[:, :2].gather(-1, gold[partner, :2])
    wrong = logits[:, 2:].scatter(-1, gold[:, 2:], -torch.inf).amax(-1, keepdim=True)
    margins = logits.gather(-1, gold) - torch.cat((alternate, wrong), dim=1)
    return torch.cat((correct, margins, out.slow_read.norm(dim=-1, keepdim=True)), dim=-1)


def _summarize(batches: list[Tensor]) -> dict:
    accuracy, margin, norm = torch.cat(batches).double().mean(0).unbind(-1)
    metrics = dict(target_acc_mean=accuracy[:2].mean().item(),
                   target_margin_mean=margin[:2].mean().item(),
                   collateral_acc_mean=accuracy[2:].mean().item(),
                   slow_read_norm_mean=norm.mean().item(),
                   identical_gates=True, identical_writes=True)
    for i, (acc, gap) in enumerate(zip(accuracy.tolist(), margin.tolist()), start=6):
        metrics[f"q{i}_acc"] = acc
        metrics[f"q{i}_margin"] = gap
    return metrics


def reopen_r2(arms: dict[str, dict]) -> bool:
    """Turn 11 gate for one length. Accuracies are fractions, collateral is vs native."""
    write = arms["write_key_read"]
    def delta_pp(control: dict, metric: str) -> float:
        # Remove binary roundoff at the inclusive percentage-point boundaries.
        return round(100 * (write[metric] - control[metric]), 12)

    return (
        delta_pp(arms["native"], "collateral_acc_mean") >= -1.0
        and all(
            delta_pp(control, "target_acc_mean") >= 5.0
            and write["q6_margin"] > control["q6_margin"]
            and write["q7_margin"] > control["q7_margin"]
            for control in (arms["native"], arms["shuffled_write_key"])
        )
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-episodes", type=int, default=128)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.seed, args.steps) < 0 or min(args.batch_size, args.eval_episodes) < 1:
        parser.error("steps and seed must be nonnegative and counts positive")
    if min(args.eval_lens) < 256 or len(set(args.eval_lens)) != len(args.eval_lens):
        parser.error("native lengths must be distinct and at least 256")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not args.dry_run and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    return args


def run(args: argparse.Namespace) -> dict:
    # Match run_t8c_probes._native, including the inherited train length, LR,
    # optimizer, scene seeds, and development split.
    options = t6._parse_args([
        "--suite", "r2_native", "--arm", CHECKPOINT, "--steps", str(args.steps),
        "--batch-size", str(args.batch_size), "--eval-episodes", str(args.eval_episodes),
        "--seed", str(args.seed), "--device", args.device, "--eval-lens", *map(str, args.eval_lens),
    ])
    report = dict(probe="t6_read_probe", run_id=uuid4().hex, checkpoint=CHECKPOINT,
                  seed=args.seed, device=args.device,
                  steps=args.steps, batch_size=args.batch_size, train_len=options.train_len,
                  lr=options.lr, eval_episodes=args.eval_episodes, eval_lens=args.eval_lens,
                  split="dev", status="dry_run" if args.dry_run else "ok", eval_results={})
    if args.dry_run:
        report["arms"] = list(ARMS)
    else:
        torch.manual_seed(args.seed)
        cfg = Config(width=64, state_dim=32)
        model = build_r2_model(options.arm, cfg).to(args.device)
        report.update(t6._train(model, options, torch.device(args.device)))
        probe = NativeReadProbe(model)
        for length in options.eval_lens:
            batches = {arm: [] for arm in ARMS}
            for count, seed in t6._batches(options):
                batch = sample_batch("r2", batch_pairs=count, seq_len=length, cfg=cfg,
                                     seed=seed, split="dev", device=args.device)
                passes = probe(batch.public)
                for arm, out in passes.items():
                    batches[arm].append(_measurements(out, batch.targets.answers))
            arms = {arm: _summarize(rows) for arm, rows in batches.items()}
            report["eval_results"][str(length)] = dict(arms=arms, reopen_r2=reopen_r2(arms))
        report["reopen_r2"] = all(cell["reopen_r2"] for cell in report["eval_results"].values())
    assert_finite_json(report)
    return report


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    threads = torch.get_num_threads()
    try:
        if args.device == "cpu":
            torch.set_num_threads(1)
        data = json.dumps(run(args), indent=2, allow_nan=False) + "\n"
    finally:
        torch.set_num_threads(threads)
    if args.output_json is None:
        print(data, end="")
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("x", encoding="utf-8") as stream:
            stream.write(data)


if __name__ == "__main__":
    main()
