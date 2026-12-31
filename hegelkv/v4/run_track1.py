"""Train and evaluate one MEIS v4 Track 1 arm."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path
import random
import sys
from typing import Callable
from unittest.mock import patch

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv import bench_suite, r6_qwen_adapter as r6, train_eval as te
from hegelkv.interface import Config, ForwardResult, PublicBatch
from hegelkv.v4.track1_asym_portal import (
    TRACK1_ARMS, SufficientEarlyStopExecutor, build_track1_model,
)


# The original W5, T8b and KVBind hierarchical schedules.
_DEFAULTS = {
    "r1_early_stop": dict(phases="300:512,900:4096", width=96, state_dim=96, page=16,
                          batch_pairs=4, eval_pairs=256, eval_split="test", lr=1.5e-3, stop_cost=.30),
    "r3_compact": dict(phases="300:512:direct,500:1024:one_hop,800:4096:crossed",
                       width=64, state_dim=32, page=16, batch_pairs=4, eval_pairs=128,
                       eval_split="ood", lr=2e-3, stop_cost=0.),
    "r6_v4": dict(phases="200:2048,600:4096", width=64, state_dim=64, page=64,
                  batch_pairs=1, eval_pairs=64, eval_split="dev", lr=1e-3, stop_cost=0.),
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", required=True, choices=_DEFAULTS)
    parser.add_argument("--arm", required=True, choices=TRACK1_ARMS)
    parser.add_argument("--geometry", choices=("default", "poincare"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--phases", type=te._parse_phases, help="comma-separated steps:length[:phase]")
    parser.add_argument("--train-len", type=int)
    parser.add_argument("--eval-lens", nargs="+", type=int)
    parser.add_argument("--eval-pairs", type=int)
    parser.add_argument("--eval-split", choices=("dev", "test", "ood"))
    parser.add_argument("--batch-pairs", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--state-dim", type=int)
    parser.add_argument("--page", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--grad-clip", type=float, default=1.)
    parser.add_argument("--lambda-route", type=float, default=1.)
    parser.add_argument("--lambda-event", type=float, default=.2)
    parser.add_argument("--lambda-suff", type=float, default=.25)
    parser.add_argument("--outer-dropout-p", type=float)
    parser.add_argument("--stop-cost", type=float)
    parser.add_argument("--portal-warmup-steps", type=int,
                        help="updates with portals off (warm arm defaults to half the run, minimum one)")
    parser.add_argument("--allow-eval-only-portal", action="store_true",
                        help="allow portal warmup to cover the entire training schedule")
    parser.add_argument("--route-warmup-steps", type=int, default=150)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--amp", choices=("auto", "none", "bf16", "fp16"),
                        nargs="?", const="auto", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--ckpt-dir", type=Path)
    parser.add_argument("--save-every", type=int, default=400)
    args = parser.parse_args(argv)

    defaults = _DEFAULTS[args.regime].copy()
    if args.synthetic and args.regime == "r6_v4":
        defaults.update(phases="2:512", eval_pairs=2, eval_lens=[512])
    phases = te._parse_phases(defaults.pop("phases"))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.eval_lens = args.eval_lens or [4096, 16384]
    args.geometry = args.geometry or ("poincare" if args.regime == "r3_compact" else "default")
    if args.phases is None:
        count = sum(p[0] for p in phases)
        if args.steps in (None, count) and args.train_len is None:
            args.phases = phases
        else:
            length = args.train_len if args.train_len is not None else phases[-1][1]
            args.phases = [(args.steps if args.steps is not None else count, length, None)]
    steps = sum(p[0] for p in args.phases)
    if args.steps is not None and args.steps != steps:
        parser.error("--phases must sum to --steps")
    if args.regime != "r3_compact" and any(phase for _, _, phase in args.phases):
        parser.error("named phases apply only to compact R3")
    args.steps, args.train_len = steps, args.phases[-1][1]
    if min(steps, args.route_warmup_steps, args.portal_warmup_steps or 0, args.save_every) < 0:
        parser.error("step counts must be nonnegative")
    if args.arm == "t1_full_asym_portal_warm":
        if args.portal_warmup_steps is None:
            args.portal_warmup_steps = max(1, args.steps // 2)
        if args.portal_warmup_steps >= args.steps and not args.allow_eval_only_portal:
            parser.error("--portal-warmup-steps must be less than --steps unless "
                         "--allow-eval-only-portal is set")
    if min(args.train_len, *args.eval_lens, args.batch_pairs, args.eval_pairs) < 1:
        parser.error("lengths and pair counts must be positive")
    if args.outer_dropout_p is not None and not 0 <= args.outer_dropout_p <= 1:
        parser.error("--outer-dropout-p must be in [0, 1]")
    weights = (args.lambda_route, args.lambda_event, args.lambda_suff, args.stop_cost)
    if any(not math.isfinite(x) or x < 0 for x in weights):
        parser.error("loss weights and stop cost must be finite and nonnegative")
    if any(not math.isfinite(x) or x <= 0 for x in (args.lr, args.grad_clip)):
        parser.error("learning rate and gradient clip must be finite and positive")
    if args.regime == "r6_v4" and args.eval_split == "ood":
        parser.error("r6_v4 does not support --eval-split ood (choose dev or test)")
    if args.regime == "r6_v4" and not args.synthetic:
        if args.model_path is None or not args.model_path.is_dir():
            parser.error("R6 requires an existing local --model-path or --synthetic")
        if steps and any(length >= 16384 for _, length, _ in args.phases):
            parser.error("R6 reserves 16K for evaluation")
    if args.output_json is None:
        folder = args.ckpt_dir or Path("runs") / f"{args.arm}_{args.regime}_seed{args.seed}"
        args.output_json = folder / "result.json"
    return args


def sufficiency_loss(
    model: SufficientEarlyStopExecutor, result: ForwardResult, targets: bench_suite.Targets,
    *, lambda_suff: float = .25,
) -> Tensor:
    """Distill public leaf reads and sample direct CE on fully supported summaries."""
    loss = result.logits.new_zeros((), dtype=torch.float32)
    if not model.training or not model.use_o_inner:
        return loss
    inner = model._last_inner_logits.float()
    public = model._last_inner_valid & targets.is_public & targets.slot_mask[..., 0]
    if lambda_suff:
        leaf = public & model._last_leaf_valid
        teacher = result.logits[..., 0, :].detach().float()[leaf].softmax(-1)
        kl = F.kl_div(inner[leaf].log_softmax(-1), teacher, reduction="sum")
        loss = loss + lambda_suff * kl / leaf.sum().clamp_min(1)
    if model.outer_dropout_p:
        start, end = model._last_inner_span.unbind(-1)
        lo, hi = targets.accept_spans.unbind(-1)
        # Match _candidate_spans. A union of adjacent spans cannot authorize a STOP.
        contained = ((lo >= 0) & (hi > lo) & (start[..., None] >= lo) & (end[..., None] <= hi))
        sample = torch.rand(public.shape, device=public.device) < model.outer_dropout_p
        keep = public & contained.any(-1) & sample
        ce = F.cross_entropy(inner[keep], targets.answers[..., 0][keep], reduction="sum")
        loss = loss + ce / keep.sum().clamp_min(1)
    return loss


def _task_loss(
    model: SufficientEarlyStopExecutor, result: ForwardResult, public: PublicBatch,
    targets: bench_suite.Targets, args: argparse.Namespace,
) -> Tensor:
    spans = te._candidate_spans(
        result.route, model.cfg, public, "m2_hegel", targets=targets,
        allow_public_stop=args.regime == "r1_early_stop" or args.stop_cost > 0,
    )
    loss = te.compute_total_loss(
        result, targets, model.cfg, candidate_spans=spans, public=public,
        lambda_route=args.lambda_route, lambda_event=args.lambda_event,
    )
    if args.regime != "r6_v4":
        loss = loss + sufficiency_loss(model, result, targets, lambda_suff=args.lambda_suff)
    return loss


def _train(
    model: SufficientEarlyStopExecutor,
    batch: Callable[[str, int, int, int], tuple[PublicBatch, dict]] | None,
    args: argparse.Namespace, device: torch.device, amp: str, frontend: nn.Module | None = None,
) -> dict:
    """Use optimizer steps for both warmups, including frontend-only R6 updates."""
    modules = model if frontend is None else nn.ModuleDict({"executor": model, "frontend": frontend})
    modules.train()
    optimizer = torch.optim.AdamW(modules.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # The default FP16 scale can overflow a compact R3 route gradient on step one.
    scaler = torch.amp.GradScaler(device.type, init_scale=1024., enabled=amp == "fp16")
    scale = scaler.get_scale()
    start = te._clock(device)
    stats = {}
    last_loss = grad_norm = None
    phases = iter(args.phases)
    step = phase_end = skipped_amp_steps = 0
    while step < args.steps:
        if step == phase_end:
            count, length, phase = next(phases)
            phase_end += count
        model.set_training_step(step)
        optimizer.zero_grad(set_to_none=True)
        if frontend is None:
            scene = bench_suite.sample_batch(
                args.native, variant=args.variant, curriculum_phase=phase, seq_len=length,
                batch_pairs=args.batch_pairs, cfg=model.cfg, seed=(args.seed << 32) + step,
                split="train", device=device,
            )
            with te._autocast(device, amp):
                result = model(scene.public, return_trace=True)
                loss = _task_loss(model, result, scene.public, scene.targets, args)
        else:
            assert batch is not None
            public, meta = batch("train", length, step * args.batch_pairs, args.batch_pairs)
            optimizer.param_groups[0]["lr"] = r6._step_lr(step + 1, args.steps, args.warmup_steps, args.lr)
            with te._autocast(device, amp):
                query, pages, features = frontend(public)
                if step >= args.route_warmup_steps:
                    result = model.forward_preencoded(public, query, pages, return_trace=True)
                    loss = _task_loss(model, result, public, meta["targets"], args)
                else:
                    loss = query.new_zeros(())
            aux, stats = frontend.compute_aux_loss(
                query, pages, features, public, meta["gold_pages"], page=model.cfg.page,
                step=step + 1, warmup_steps=args.warmup_steps,
                lambda_final_ce=args.lambda_final_ce, lambda_pair=args.lambda_pair,
                lambda_qdiv=args.lambda_qdiv, lambda_sparse=args.lambda_sparse,
            )
            loss = loss + aux
        if not torch.isfinite(loss):
            raise ValueError(f"non-finite loss at step {step + 1}")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = nn.utils.clip_grad_norm_(modules.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        # A scale decrease means GradScaler skipped AdamW. Retry this schedule
        # position and data seed so warmups and checkpoints count real updates.
        previous_scale, scale = scale, scaler.get_scale()
        if scale < previous_scale:
            skipped_amp_steps += 1
            print(f"AMP skipped update {step + 1} skipped_amp_steps={skipped_amp_steps}", flush=True)
            if scale == 0:
                raise FloatingPointError("AMP loss scale underflow")
            continue
        step += 1
        if step == 1 or step % 10 == 0 or step == args.steps:
            last_loss, grad_norm = loss.item(), norm.item()
            print(f"SCHEDULEURM_PROGRESS step={step}/{args.steps} loss={last_loss:.7g}", flush=True)
        if args.ckpt_dir and (step == args.steps or (args.save_every and step % args.save_every == 0)):
            te.save_checkpoint(args.ckpt_dir / "ckpt_latest.pt", modules, optimizer, step,
                               te._clock(device) - start, scaler=scaler)
    model.topology.set_quotient_off(False)
    if frontend is not None:
        stats["train_diagnostics"] = {"last_aux_ce": stats.pop("aux_ce", None)}
    return dict(train_sec=te._clock(device) - start, last_loss=last_loss, grad_norm=grad_norm,
                optimizer_steps=step, skipped_amp_steps=skipped_amp_steps, **stats)


@torch.inference_mode()
def _evaluate_native(
    model: SufficientEarlyStopExecutor, args: argparse.Namespace, length: int,
    device: torch.device, amp: str,
) -> dict:
    """Keep baseline telemetry independent of paired edge and interchange replays."""
    model.eval()
    tree = model.topology
    tree.reset_quotient_stats()
    cell = te._Evaluation(args.native)
    replay = te._Evaluation(args.native)
    for i, offset in enumerate(range(0, args.eval_pairs, args.batch_pairs)):
        count = min(args.batch_pairs, args.eval_pairs - offset)
        batch = bench_suite.sample_batch(
            args.native, variant=args.variant, cfg=model.cfg, seq_len=length, batch_pairs=count,
            seed=(args.seed << 32) + 1_000_000 + i, split=args.eval_split, device=device,
        )
        public, targets = batch.public, batch.targets
        with te._autocast(device, amp):
            result = model(public, return_trace=args.native == "r1")
            pred, labels = cell.update(public, targets, result)
            if args.native == "r3":
                counts = replace(tree.rates)
                cell.interchange(
                    model, public, pred, labels, count, (args.seed << 32) + 2_000_000 + offset + count,
                    cfg=model.cfg, targets=targets, variant=args.variant, split=args.eval_split,
                )
                try:
                    tree.set_quotient_off(True)
                    replay.update(public, targets, model(public))
                finally:
                    tree.set_quotient_off(False)
                    tree.reset_quotient_stats(counts)
    metrics = {**cell.summary(), **tree.quotient_override_stats()}
    slices = metrics["slice_accuracy"]
    if args.native == "r1":
        stops = metrics["early_stop_by_slice"]
        metrics.update(priv_acc=metrics["private_accuracy"], stop_rate_by_slice=stops)
        for index in "0123":
            metrics[f"sl{index}_acc"] = slices[index]
            metrics[f"stop{index}"] = stops[index]
    else:
        for index, branch in enumerate("BEDF"):
            metrics[f"branch_{branch}"] = slices[str(index)]
        off = te._accuracy(torch.cat(replay.columns["hit"]))
        flip_fields = ("pred_flips", "no_hop_flips", "df_flips", "all_off_flips")
        drop = metrics.setdefault("physical_edge_drop", dict.fromkeys(flip_fields))
        metrics.update(quotient_off_accuracy=off, quotient_drop=metrics["accuracy"] - off,
                       df_flips=drop["df_flips"])
    return metrics


def _run(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed % 2**32)
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    amp = te._resolve_amp(device, args.amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    args.native, args.variant = args.regime.split("_", 1)
    r1 = args.native == "r1"
    model: SufficientEarlyStopExecutor

    def build(arm: str, cfg: Config, _flags: dict) -> SufficientEarlyStopExecutor:
        nonlocal model
        model = build_track1_model(
            arm, cfg, geometry=args.geometry, stop_cost=args.stop_cost,
            outer_dropout_p=args.outer_dropout_p, portal_warmup_steps=args.portal_warmup_steps,
            use_address_sketch=r1, uniform_page_pool=r1,
        )
        return model

    if args.native == "r6":
        # The adapter binds build_arm at import. Limit both overrides to this run.
        options = argparse.Namespace(
            **vars(args), frozen_frontend="kvbind_hier", local_window=512, grad_checkpoint=False,
            curriculum=[(n, length) for n, length, _ in args.phases], ablation_flags={},
            warmup_steps=50, weight_decay=1e-4, lambda_final_ce=1., lambda_pair=.5,
            lambda_qdiv=.2, lambda_sparse=.05, load_ckpt=None, save_ckpt=None,
        )
        with patch.object(r6, "build_arm", build), patch.object(r6, "_train", _train):
            report = r6._run(options)
        # forward_preencoded bypasses the inner readout and sufficiency loss.
        report.update(effective_use_o_inner=False, effective_outer_dropout_p=0.0, mode_scope="route_only")
    else:
        cfg = Config(width=args.width, state_dim=args.state_dim, page=args.page, top_pages=1 if r1 else 4)
        model = build(args.arm, cfg, {}).to(device)
        args.weight_decay = .01
        report = _train(model, None, args, device, amp)
        start = te._clock(device)
        results = {str(n): {args.native: _evaluate_native(model, args, n, device, amp)}
                   for n in args.eval_lens}
        report.update(eval_results=results, eval_sec=te._clock(device) - start, variant=args.variant,
                      use_address_sketch=r1, uniform_page_pool=r1,
                      interchange_pairs=0 if r1 else args.eval_pairs,
                      param_count=sum(p.numel() for p in model.parameters()))
    for cell in report["eval_results"].values():
        if args.native != "r6":
            cell = cell[args.native]
        cell.update(j_rt=cell["joint_route_peak"], ovr=cell["quotient_override_rate"])
        if "quotient_drop" in cell:
            cell["q_drop"] = cell["quotient_drop"]
    report.update(
        track="track1", arm=args.arm, regime=args.regime, seed=args.seed, geometry=args.geometry,
        fix_rc5=model.topology.fix_rc5, portal_mode=model.topology.portal_mode,
        use_o_inner=model.use_o_inner, portal_warmup_steps=model.portal_warmup_steps,
        allow_eval_only_portal=args.allow_eval_only_portal,
        outer_dropout_p=model.outer_dropout_p, stop_cost=args.stop_cost, commit_sha=te._commit_sha(),
        steps=args.steps, phases=args.phases, train_len=args.train_len, eval_lens=args.eval_lens,
        eval_split=args.eval_split, eval_pairs=args.eval_pairs, batch_pairs=args.batch_pairs,
        lr=args.lr, grad_clip=args.grad_clip, lambda_route=args.lambda_route,
        lambda_event=args.lambda_event, lambda_suff=args.lambda_suff, config=asdict(model.cfg),
        amp=amp, device=str(device),
        peak_vram_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    te._write_json(args.output_json, _run(args))


if __name__ == "__main__":
    main()
