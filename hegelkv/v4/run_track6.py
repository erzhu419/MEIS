"""Train one Track 6 arm and score held-out streams or paired native R2 scenes."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv import bench_suite as syntax, train_eval as te
from hegelkv.bench_suite import sample_batch
from hegelkv.interface import Config
from hegelkv.v4.track6_m3_revival import (
    ARMS, SLICES, Condition7Noise1000, NativeTrace, StreamInputs, build_r2_model, sample_stream,
)
from remapkv.benchmark import Context


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=("cond7_noise1000", "r2_native"))
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4, help="Matched scenes per batch")
    parser.add_argument("--eval-episodes", type=int, default=4, help="Scenes per slice or R2 length")
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384],
                        help="Native R2 lengths. Synthetic slices have fixed event counts.")
    parser.add_argument("--train-len", type=int, help="R2 training length, defaults to min(4096, eval lengths)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", choices=("none", "fp16", "bf16"), default="none")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path, help="Write to this file instead of stdout")
    args = parser.parse_args(argv)
    if args.train_len is None:
        args.train_len = min(4096, *args.eval_lens)
    if args.lr is None:
        args.lr = 0.003 if args.suite == "cond7_noise1000" else 0.0003
    if args.steps < 0 or min(args.batch_size, args.eval_episodes, *args.eval_lens) < 1:
        parser.error("steps must be nonnegative and sizes must be positive")
    if args.suite == "r2_native" and min(args.train_len, *args.eval_lens) < 256:
        parser.error("native R2 needs at least 256 tokens")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("lr and grad-clip must be finite and positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def _stream_loss(model: Condition7Noise1000, args: argparse.Namespace, seed: int) -> Tensor:
    losses = []
    for i, name in enumerate(SLICES):
        batch = sample_stream(name, args.batch_size, seed=seed + i, split="train",
                              dim=model.cfg.state_dim, device=args.device)
        inputs, labels, context = batch
        if name == "noise_1000_to_1":
            # Train on a short contiguous suffix, then stress the learned gate
            # with the full 1,000-event unbroken history at evaluation.
            k0, v0, k, v, cues = inputs
            inputs = StreamInputs(k0, v0, k[:, -9:], v[:, -9:], cues[:, -9:])
            labels, context = labels[:, -9:], context[:, -9:]
        out = model(inputs)
        # Observations are eligible candidates throughout the run. Only the
        # corroborated third observation supplies a positive commit target.
        eligible = context == Context.ASSERTION
        bce = F.binary_cross_entropy_with_logits(out.logits.float(), eligible.float(), reduction="none")
        commit = (out.alpha.float() - labels.float()).square()
        # Balance classes within a slice, then weight the four slices equally.
        event_loss = bce + commit

        def mean_loss(mask: Tensor) -> Tensor:
            return (event_loss * mask).sum() / mask.sum().clamp_min(1)

        losses.append((mean_loss(labels) + mean_loss(~labels)) * 0.5)
    return torch.stack(losses).mean()


def _native_counts(trigger, result, trace: NativeTrace, observe: Tensor) -> Counter:
    valid = result.event_pos >= 0
    # A majority write needs p >= .75 with the default rescaled deadzone.
    # Check the direct path on the same prefix before crediting persistence.
    threshold = 0.5 if trigger.disable_deadzone else (1 + trigger.tau_dz) / 2
    direct_only = result.event_logits.sigmoid() * trace.direct.sigmoid()
    persisted = valid & trace.three & (trace.persistence > 0)
    caused = persisted & (trace.alpha >= 0.5) & (direct_only < threshold)
    return Counter(
        native_event_count=int(valid.sum()),
        native_observe_count=int(observe.sum()),
        native_observe_pending_count=int((observe & trace.waiting).sum()),
        native_three_way_match_count=int((valid & trace.three).sum()),
        native_positive_persistence_count=int(persisted.sum()),
        native_persistence_commit_count=int(caused.sum()),
    )


def _r2_loss(model: nn.Module, args: argparse.Namespace, seed: int, counts: Counter | None = None) -> Tensor:
    batch = sample_batch("r2", batch_pairs=args.batch_size, seq_len=args.train_len, cfg=model.cfg,
                         seed=seed, split="train", device=args.device)
    result, trace = model.scored_forward(batch.public, return_trace=True)
    spans = te._candidate_spans(result.route, model.cfg, batch.public, "balanced")
    loss = te.compute_total_loss(result, batch.targets, model.cfg, candidate_spans=spans,
                                 public=batch.public, lambda_route=1.0, lambda_event=0.2 if trace is None else 0)
    if trace is None:  # Frozen legacy head.
        return loss

    # Training only, after the public forward. Native labels describe durable
    # commits. Public record completions supply separate candidate/authority targets.
    pos, tokens = result.event_pos, batch.public.tokens
    cue = tokens.gather(1, (pos - 2).clamp_min(0))
    end = tokens.gather(1, pos.clamp_min(0))
    post = pos >= batch.public.archive_end[:, None] + 2
    value = post & (end >= syntax.VALUE) & (end < syntax.NIBBLE)
    observe = value & (cue == syntax.OBSERVE)
    binding = (value & (cue == syntax.MOD_A)) | (
        post & (end == syntax.BIND_CLOSE) & ((cue == syntax.BIND_OPEN) | (cue == syntax.REINSTATE)))
    eligible = binding | observe
    commit = batch.targets.event_labels.gather(1, pos.clamp_min(0)).bool()
    if counts is not None:
        counts.update(_native_counts(model.trigger, result, trace, observe))

    def bce(logits: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")

    event_loss = bce(result.event_logits, eligible) + bce(trace.direct, binding) + bce(trace.commit, commit)
    # Churn and page samples otherwise swamp the six observations per pair.
    foil = value & ((cue == syntax.MOD_B) | (cue == syntax.HYPOTHETICAL) | (cue == syntax.REJECTED))
    groups = (binding, observe & ~commit, observe & commit, foil, (pos >= 0) & ~eligible & ~foil)
    balanced = torch.stack([(event_loss * group).sum() / group.sum().clamp_min(1) for group in groups])
    return loss + 0.2 * balanced.mean()


def _scene_seed(args: argparse.Namespace, index: int) -> int:
    # CPU torch.Generator needs variation in the low 32 bits. Keep the native
    # Python sampler on its usual high-bit experiment seed.
    base = args.seed * 1_000_003 if args.suite == "cond7_noise1000" else args.seed << 32
    return base + index * len(SLICES)


def _train(model: nn.Module, args: argparse.Namespace, device: torch.device) -> dict:
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, init_scale=1024, enabled=args.amp == "fp16")
    counts = Counter()
    updates = 0
    start = te._clock(device)
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        with te._autocast(device, args.amp):
            seed = _scene_seed(args, step)
            loss = (_stream_loss(model, args, seed) if args.suite == "cond7_noise1000"
                    else _r2_loss(model, args, seed, counts))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, args.grad_clip, error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        updates += int(scaler.get_scale() >= scale)
    return dict(train_sec=te._clock(device) - start, optimizer_steps=updates,
                last_loss=loss.item() if args.steps else None,
                **({"train_diagnostics": dict(counts)} if counts else {}))


def _batches(args: argparse.Namespace):
    for i, start in enumerate(range(0, args.eval_episodes, args.batch_size)):
        count = min(args.batch_size, args.eval_episodes - start)
        yield count, _scene_seed(args, i) + 1_000_000


def _fit_abs_coord(args: argparse.Namespace, dim: int) -> tuple[int, float, bool] | None:
    """Replay exactly the Condition 7 training draws and maximize balanced accuracy."""
    if not args.steps:
        return None
    draws = [sample_stream("cond7_quoted_hyp_rej", args.batch_size, split="train", dim=dim,
                           seed=_scene_seed(args, step)) for step in range(args.steps)]
    scores, order = torch.cat([d.public.cues[:, 0] for d in draws]).abs().sort(dim=0)
    labels = torch.cat([d.labels[:, 0] for d in draws])
    y = labels[order]
    # For <= threshold, maximize TPR - FPR. The opposite rule negates
    # this difference. Never split a tie (in particular an antipodal pair).
    gap = y.cumsum(0) * (~labels).sum() - (~y).cumsum(0) * labels.sum()
    gap[:-1].masked_fill_(scores[:-1] == scores[1:], 0)
    row, axis = divmod(gap.abs().argmax().item(), scores.size(1))
    return axis, scores[row, axis].item(), bool(gap[row, axis] > 0)


def _stream_metrics(model: Condition7Noise1000, args: argparse.Namespace, name: str,
                    rule: tuple[int, float, bool] | None = None) -> dict:
    writes, targets, supports, grams, memories = [], [], [], [], []
    baseline = []
    for count, seed in _batches(args):
        batch = sample_stream(name, count, seed=seed + SLICES.index(name), dim=model.cfg.state_dim,
                              device=args.device)
        out = model(batch.public)
        if not all(t.isfinite().all() for t in (*out[:-1], *out.state.values())):
            raise FloatingPointError(f"non-finite stream result on {name}")
        writes.append(out.alpha)
        targets.append(batch.labels)
        supports.append(out.support)
        grams.append(out.gram_drift)
        memories.append(out.memory_drift)
        if rule is not None:
            axis, threshold, below = rule
            baseline.append((batch.public.cues[..., axis].abs() <= threshold) == below)
    alpha, positive = torch.cat(writes), torch.cat(targets)
    active = alpha > 0
    tp = (active & positive).sum().item()
    fp = (active & ~positive).sum().item()
    recall, fpr = tp / positive.sum().item(), fp / (~positive).sum().item()
    noise = name == "noise_1000_to_1"
    metrics = dict(
        episodes=args.eval_episodes, candidates=alpha.numel(), false_write_rate=fpr,
        episode_false_commit_rate=(alpha[:, :1000] >= 0.5).any(-1).float().mean().item() if noise else None,
        abs_coord_baseline_acc=None, abs_coord_baseline_episode_false_commit_rate=None,
        revision_recall=recall, precision=tp / max(1, tp + fp), balanced_acc=(recall + 1 - fpr) / 2,
        write_sparsity=1 - (tp + fp) / alpha.numel(),
        gram_drift_under_1000_distractors=torch.cat(grams).max().item() if noise else None,
        memory_drift_under_1000_distractors=torch.cat(memories).max().item() if noise else None,
        spike_false_commit_rate=None, sustained_commit_rate=None, correlated_separation_acc=None,
    )
    if baseline:
        pred = torch.cat(baseline)
        metrics["abs_coord_baseline_acc"] = (te._accuracy(pred[positive]) + te._accuracy(~pred[~positive])) / 2
        if noise:
            metrics["abs_coord_baseline_episode_false_commit_rate"] = te._accuracy(pred[:, :1000].any(-1))
    if name == "sustained_vs_spike":
        sustained = positive[:, -1]
        commit = alpha >= 0.5  # M3 majority slow write
        metrics.update(
            spike_false_commit_rate=te._accuracy(commit[~sustained].any(-1)),
            sustained_commit_rate=te._accuracy(commit[sustained, -1] & ~commit[sustained, :-1].any(-1)),
        )
    if name == "correlated_keys_contradiction":
        # Paired pre-write support ranking, with half credit for ties.
        known, novel = torch.cat(supports).reshape(-1, 2, 4).unbind(1)
        gap = known - novel
        ranks = (gap > 1e-6).float() + 0.5 * (gap.abs() <= 1e-6)
        metrics["correlated_separation_acc"] = ranks.mean().item()
    return metrics


def _r2_metrics(model: nn.Module, args: argparse.Namespace, length: int) -> dict:
    hits, aba, binding, sustained = [], [], [], []
    counts = Counter()
    observed_commits, observed_matches, direct_probs, differences = [], [], [], []
    writes = eligible = peak = 0
    for count, seed in _batches(args):
        batch = sample_batch("r2", batch_pairs=count, seq_len=length, cfg=model.cfg,
                             seed=seed, split="test", device=args.device)
        result, trace = model.scored_forward(batch.public)
        target = batch.targets
        if not result.logits.isfinite().all() or not result.event_logits.isfinite().all():
            raise FloatingPointError("non-finite native R2 logits")
        correct = (result.logits.argmax(-1) == target.answers) | ~target.slot_mask
        hits.append(correct.all(-1))
        aba.append(target.meta["is_aba"])
        binding.append(target.meta["binding"])
        sustained.append(target.meta["sustained"])
        if trace is not None:
            # Score only after inference. In R2 the three observation records
            # immediately follow the quoted/binding prompt (query index 5).
            pos = result.event_pos
            endpoints = batch.public.cut[:, 5:6] + pos.new_tensor([2, 5, 8])
            observe = (pos[..., None] == endpoints[:, None]).any(-1)
            if not (observe.sum(1) == 3).all():
                raise ValueError("native R2 observation schedule changed")
            counts.update(_native_counts(model.trigger, result, trace, observe))
            observed_commits.append((trace.alpha[observe] >= 0.5).view(-1, 3))
            observed_matches.append(trace.three[observe].view(-1, 3))
            direct_probs.append(trace.direct[observe].sigmoid())
            if not model.trigger.disable_cusum:
                ablated, _ = model.scored_forward(batch.public, zero_persistence=True)
                differences.append((result.logits.float() - ablated.logits.float()).abs())
        totals = result.telemetry.totals
        writes += int(totals["writes"])
        eligible += int(totals["eligible"])
        peak = max(peak, int(result.telemetry.peaks["joint_route"]))
    hit, is_aba = torch.cat(hits), torch.cat(aba)
    operative, corroborated = torch.cat(binding), torch.cat(sustained)
    diagnostics = dict(counts)
    if observed_commits:
        commit, matched = torch.cat(observed_commits), torch.cat(observed_matches)
        diagnostics.update(
            native_observe_direct_prob_max=torch.cat(direct_probs).max().item(),
            native_bbb_three_way_match_count=int(matched[corroborated].sum()),
            native_bab_three_way_match_count=int(matched[~corroborated].sum()),
            native_bbb_commit_rate=te._accuracy((commit[:, -1] & ~commit[:, :-1].any(-1))[corroborated]),
            native_bab_reject_rate=te._accuracy(~commit[~corroborated].any(-1)),
        )
    if differences:
        diff = torch.cat(differences)
        diagnostics.update(
            native_persistence_ablation_logit_diff=diff.max().item(),
            native_persistence_ablation_logit_diff_mean=diff.mean().item(),
            native_bbb_shift_logit_diff=diff[corroborated, 6:8].max().item(),
            native_bab_shift_logit_diff=diff[~corroborated, 6:8].max().item(),
        )
    # _r2 emits ten valid requests. Slice 3 also contains the final two
    # controls, so restrict sustained accuracy to the two shift prompts.
    return dict(
        episodes=args.eval_episodes, queries=hit.numel(), accuracy=te._accuracy(hit),
        binding_acc=te._accuracy(hit[:, 5]), operative_acc=te._accuracy(hit[operative, 5]),
        foil_acc=te._accuracy(hit[~operative, 5]), sustained_acc=te._accuracy(hit[:, 6:8]),
        three_step_acc=te._accuracy(hit[corroborated, 6:8]), spike_acc=te._accuracy(hit[~corroborated, 6:8]),
        aba_acc=te._accuracy(hit[is_aba, 4]), abc_acc=te._accuracy(hit[~is_aba, 4]),
        local_acc=te._accuracy(hit[:, 8]), collateral_acc=te._accuracy(hit[:, 9]),
        trigger_write_rate=writes / max(1, eligible), j_rt=peak, **diagnostics,
    )


def run(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    cfg = Config(width=64, state_dim=32)
    synthetic = args.suite == "cond7_noise1000"
    build = Condition7Noise1000 if synthetic else build_r2_model
    model = build(args.arm, cfg).to(device)
    train = _train(model, args, device)
    rule = _fit_abs_coord(args, cfg.state_dim) if synthetic else None
    if rule is not None:
        axis, threshold, below = rule
        train["abs_coord_baseline"] = dict(axis=axis, threshold=threshold, comparison="<=" if below else ">")
    model.eval()
    shared = dict(param_count=sum(p.numel() for p in model.parameters()), train_sec=train["train_sec"])
    results = {}
    run_peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    start = te._clock(device)
    # The unchanged legacy trigger uses a scripted training/evaluation recurrence.
    with torch.no_grad(), te._autocast(device, args.amp):
        for key in SLICES if synthetic else args.eval_lens:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            begin = te._clock(device)
            cell = _stream_metrics(model, args, key, rule) if synthetic else _r2_metrics(model, args, key)
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            run_peak = max(run_peak, peak)
            cell.update(shared, peak_vram_bytes=peak, eval_sec=te._clock(device) - begin)
            results[str(key)] = cell
    metadata = {k: v for k, v in vars(args).items() if k != "output_json"}
    return {
        "track": "track6", **metadata, **train, **shared,
        "trigger_param_count": sum(p.numel() for p in model.trigger.parameters()),
        "trainable_param_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "eval_sec": te._clock(device) - start, "peak_vram_bytes": run_peak, "eval_results": results,
    }


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    # The chronological loop consists of tiny batched solves on CPU.
    threads = torch.get_num_threads()
    try:
        if torch.device(args.device).type == "cpu":
            torch.set_num_threads(1)
        data = json.dumps(run(args), indent=2, sort_keys=True, allow_nan=False)
    finally:
        torch.set_num_threads(threads)
    if args.output_json is None:
        print(data)
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
