"""Train one Wave 3 Track 8B arm and replay all 15 preferences on paired R5 scenes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import math
from pathlib import Path
import sys

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv import train_eval as te
from hegelkv.bench_suite import sample_batch
from hegelkv.executor import _nbytes
from hegelkv.interface import Config
from hegelkv.metrics import worst_goal_floor
from hegelkv.v4.run_track3b import _R5_EVAL_PREFERENCES_15
from hegelkv.v4.w3.contracts import assert_finite_json
from hegelkv.v4.w3.joint_bloom import (
    ACTIONS, ARMS, ROLES, ConditionalAllocator, audit_pages, bootstrap_dh15,
    build_t8b_arm, reduce_dh15, subtree_counts,
)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--train-len", type=int, default=4096)
    parser.add_argument("--eval-lens", type=int, nargs="+", default=[4096, 16384])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--eval-pairs", type=int, default=128)
    parser.add_argument("--train-seed", type=int, default=401)
    parser.add_argument("--eval-seed", type=int, default=401)
    parser.add_argument("--eval-split", choices=("dev", "test", "ood"), default="dev")
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--amp", choices=("fp16", "bf16", "none"), default="fp16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap-reps", type=int, default=200)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.steps, args.bootstrap_reps) < 0 or min(args.batch_pairs, args.eval_pairs) < 1:
        parser.error("steps and replicates must be nonnegative and pair counts positive")
    if min(args.train_len, *args.eval_lens) < 256:
        parser.error("R5 lengths must be at least 256")
    if not all(math.isfinite(x) and x > 0 for x in (args.lr, args.grad_clip)):
        parser.error("learning rate and clip norm must be finite and positive")
    return args


def _train(model, args, device):
    if not args.steps:
        return 0
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp == "fp16")
    step = skipped = 0
    while step < args.steps:
        batch = sample_batch("r5", variant="packed", batch_pairs=args.batch_pairs,
                             seq_len=args.train_len, cfg=model.cfg, seed=(args.train_seed << 32) + step,
                             split="train", device=device)
        optimizer.zero_grad(set_to_none=True)
        with te._autocast(device, args.amp):
            result = model(batch.public, return_trace=True)
            spans = te._candidate_spans(result.route, model.cfg, batch.public, "balanced")
            loss = te.compute_total_loss(
                result, batch.targets, model.cfg, public=batch.public, candidate_spans=spans,
                lambda_route=1.0, lambda_event=0.2, use_r5_goal_loss=True,
            )
            if isinstance(model.views, ConditionalAllocator):
                loss = loss + model.views.counterfactual_loss(batch.targets.meta["r5_page_roles"])
        if not loss.isfinite():
            raise FloatingPointError(f"nonfinite loss at update {step}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip,
                                      error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            skipped += 1
            if scaler.get_scale() < 1e-6:
                raise FloatingPointError("repeated gradient overflows")
            continue  # repeat exactly this minibatch until the update succeeds
        step += 1
        if step == 1 or step % 10 == 0 or step == args.steps:
            print(f"SCHEDULEURM_PROGRESS step={step}/{args.steps} loss={loss.item():.7g}", flush=True)
    return skipped


def _cut_metrics(data, cuts, prefs):
    """Reduce world x cut x preference observations after cache and cost auditing."""
    subset = {key: value[:, cuts, prefs] for key, value in data.items()}
    counts = subset["actions"].reshape(-1, len(ACTIONS)).sum(0)
    total = int(counts.sum())

    def rates(key):
        return subset[key].double().reshape(-1, 3).mean(0).tolist()

    return {
        "world_cuts": total,
        "goal_accuracy": rates("hits"),
        "page_hits_by_role": dict(zip(ROLES, rates("role_hits"))),
        "newly_paid_hits_by_role": dict(zip(ROLES, rates("paid_hits"))),
        "carried_hits_by_role": dict(zip(ROLES, rates("carried_hits"))),
        "action_counts": dict(zip(ACTIONS, counts.tolist())),
        "action_distribution": dict(zip(ACTIONS, (counts.double() / total).tolist())),
        "newly_paid_pages": int(subset["newly_paid_pages"].sum()),
        "carried_pages": int(subset["carried_pages"].sum()),
        "do_without_cached_base": int(subset["do_without_cached_base"].sum()),
    }


@torch.inference_mode()
def evaluate(model, args, length, device):
    model.eval()
    collected, counts = defaultdict(list), defaultdict(int)
    persistent = build = sketch_read = shortlist = shortlist_pages = 0
    scene_ids = []
    for number, start in enumerate(range(0, args.eval_pairs, args.batch_pairs)):
        batch = sample_batch(
            "r5", variant="packed", batch_pairs=min(args.batch_pairs, args.eval_pairs - start),
            seq_len=length, cfg=model.cfg, seed=(args.eval_seed << 32) + 1_000_000 + number,
            split=args.eval_split, device=device,
        )
        scene, targets = batch.public, batch.targets
        ids = targets.meta["scene_ids"]
        if not torch.equal(ids[::2], ids[1::2]):
            raise ValueError("lost a matched R5 world")
        scene_ids.extend(ids[::2].tolist())
        # Build once. Diagnostics examine the full tree offline, independently
        # of the scored vertical candidates and charged reads of each replay.
        host = model._prefill(scene)
        size = _nbytes(host.archive.address_sketch)
        persistent = max(persistent, size)
        build += size
        for depth, pair in subtree_counts(model.bloom, scene, host.archive).items():
            counts[depth] = counts[depth] + pair
        trials = defaultdict(list)
        for preference in _R5_EVAL_PREFERENCES_15:
            weights = scene.preference.new_tensor(preference).expand_as(scene.preference)
            public = replace(scene, preference=weights)
            result = model._read(public, host, host.archive, host.state, return_trace=True)
            if not result.logits.isfinite().all():
                raise FloatingPointError("nonfinite evaluation logits")
            hit = ((result.logits.argmax(-1) == targets.answers) | ~targets.slot_mask).all(-1)
            trials["hits"].append(hit.reshape(-1, 2, 3))
            for key, column in audit_pages(result, targets.meta["r5_page_roles"]).items():
                trials[key].append(column)
            extra = result.telemetry.extra
            sketch_read += int(extra["sketch_read_bytes"])
            shortlist += int(extra.get("shortlist_bytes", 0))
            shortlist_pages += int(extra.get("shortlist_pages", 0))
        for key, columns in trials.items():
            collected[key].append(torch.stack(columns, 2).cpu())

    if len(set(scene_ids)) != args.eval_pairs:
        raise ValueError("missing or duplicate evaluation scenes")
    data = {key: torch.cat(batches) for key, batches in collected.items()}
    scene_hits = data["hits"].view(args.eval_pairs, 2, 2, 15, 3)
    triples = scene_hits.double().mean((0, 1, 2)).tolist()
    cuts = ("cold", "post_edit")
    fine = [
        {"preference": list(preference), "accuracy": triples[i],
         **{name: _cut_metrics(data, j, i) for j, name in enumerate(cuts)}}
        for i, preference in enumerate(_R5_EVAL_PREFERENCES_15)
    ]
    bootstrap = bootstrap_dh15(scene_hits, args.bootstrap_reps, args.eval_seed)
    fpr_counts = {str(d): v.tolist() for d, v in counts.items()}
    return {
        "pairs": args.eval_pairs, "scene_ids": scene_ids,
        "by_preference_15": fine, "floor": worst_goal_floor(triples),
        **reduce_dh15(fine), "bootstrap": bootstrap, "bootstrap_ci": bootstrap["ci95"],
        "subtree_fpr_by_depth": {d: (fp / absent if absent else None)
                                 for d, (fp, absent) in fpr_counts.items()},
        "subtree_counts_by_depth": {d: {"false_positives": fp, "absent": absent}
                                    for d, (fp, absent) in fpr_counts.items()},
        "byte_counts": {"node_bytes": model.bloom.node_bytes, "persistent": persistent,
                        "build": build, "read": sketch_read + shortlist,
                        "sketch_read": sketch_read, "shortlist": shortlist},
        "shortlist_pages": shortlist_pages,
        "cut_metrics": {name: _cut_metrics(data, j, slice(None)) for j, name in enumerate(cuts)},
        **_cut_metrics(data, slice(None), slice(None)),
    }


def main(argv=None):
    args = _parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    requested_amp = args.amp
    if device.type == "cpu" and args.amp == "fp16":
        args.amp = "none"
    torch.manual_seed(args.train_seed)
    cfg = Config(width=64, state_dim=32, top_pages=2)
    model = build_t8b_arm(args.arm, cfg).to(device)
    skipped = _train(model, args, device)
    with te._autocast(device, args.amp):
        results = {str(length): {"r5": evaluate(model, args, length, device)}
                   for length in args.eval_lens}
    report = {
        **{k: v for k, v in vars(args).items() if k != "output_json"},
        "requested_amp": requested_amp, "successful_updates": args.steps,
        "skipped_updates": skipped, "config": asdict(cfg), "commit_sha": te._commit_sha(),
        "param_count": sum(p.numel() for p in model.parameters()), "eval_results": results,
    }
    assert_finite_json(report)
    te._write_json(args.output_json, report)


if __name__ == "__main__":
    main()
