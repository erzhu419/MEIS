"""Single-device Week-1 training with one sequence per microbatch."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .config import ALL_ARMS, SLOTS_12, ModelConfig, TrainConfig, get_slot
from .contracts import BatchSample
from .eval_regime_s import counterfactual, evaluate_model, to_device

DIAGNOSTIC_STEPS = {1, 32, 64, 128, 256, 512}


def learning_rate(step: int, cfg: TrainConfig, lr_total_updates: int | None = None) -> float:
    if step <= cfg.warmup_updates:
        return cfg.lr * step / cfg.warmup_updates
    horizon = cfg.updates if lr_total_updates is None else lr_total_updates
    progress = (step - cfg.warmup_updates) / (horizon - cfg.warmup_updates)
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def _answer_mask(sample: BatchSample):
    if sample.answer_mask is not None:
        return sample.answer_mask & sample.target_ids.ne(-100)
    return None


def _has_twin(sample: BatchSample) -> bool:
    return sample.cf_preserves_answer and (
        sample.cf_input_ids is not None or sample.cf_memory is not None
    )


def _token_counts(samples):
    counts = Counter()
    for sample in samples:
        key = "text" if sample.kind == "text" else "synth_ntp"
        counts[key] += int(sample.target_ids.ne(-100).sum())
        mask = _answer_mask(sample)
        if mask is not None:
            n = int(mask.sum())
            counts["answer"] += n
            if _has_twin(sample):
                counts["counterfactual"] += n
    return counts


def _loss_sums(model, sample, force_expansion):
    """Return component numerators and the observed sizes of optional heads."""
    out = model.forward_sample(sample, force_expansion=force_expansion)
    key = "text" if sample.kind == "text" else "synth_ntp"
    logits = out.logits
    sums = {key: F.cross_entropy(logits.flatten(0, 1), sample.target_ids.flatten(),
                                 ignore_index=-100, reduction="sum")}
    sizes = {}
    mask = _answer_mask(sample)
    if mask is not None:
        answer = logits[mask]
        if answer.numel():
            sums["answer"] = F.cross_entropy(answer, sample.target_ids[mask], reduction="sum")
            if _has_twin(sample):
                twin = model.forward_sample(counterfactual(sample), force_expansion=force_expansion)
                delta = answer.float() - twin.logits[mask].float()
                sums["counterfactual"] = delta.square().mean(-1).sum()
    if out.route_loss is not None and out.route_loss.numel():
        sums["route"] = out.route_loss.float().sum()
        sizes["route"] = out.route_loss.numel()
    if out.valid_logits is not None and out.valid_targets is not None and out.valid_targets.numel():
        sums["valid"] = F.binary_cross_entropy_with_logits(
            out.valid_logits, out.valid_targets.float(), reduction="sum"
        )
        sizes["valid"] = out.valid_targets.numel()
    return sums, sizes


def _gradient_report(grads):
    """Inner products over shared parameters, with unused coordinates equal to zero."""
    norms = {
        name: float(torch.linalg.vector_norm(torch.stack([g.norm() for g in group.values()])))
        for name, group in grads.items() if group
    }
    cosines = {}
    for a, b in itertools.combinations(norms, 2):
        denom = norms[a] * norms[b]
        shared = grads[a].keys() & grads[b].keys()
        dot = sum((grads[a][p] * grads[b][p]).sum() for p in shared)
        cosines[f"{a}/{b}"] = float(dot) / denom if denom else None
    return {"norms": norms, "cosines": cosines}


def _update(model, optimizer, samples, step, cfg, device, bf16, diagnose, lr):
    # Token denominators are known before forwarding. Route and validity sizes
    # depend on model outputs, so accumulate their gradients separately until
    # the last sequence. Never retain graphs across microbatches.
    counts = _token_counts(samples)
    params = [p for p in model.parameters() if p.requires_grad]
    totals, grads = {}, {}
    optimizer.zero_grad(set_to_none=True)
    expand = cfg.forced_expansion_during_warmup and step <= cfg.routing_warmup_updates
    weights = {name: getattr(cfg, f"w_{name}") for name in (*counts, "route", "valid")}
    for i, sample in enumerate(samples):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            sums, sizes = _loss_sums(model, to_device(sample, device), expand)
        counts.update(sizes)
        if not torch.isfinite(torch.stack(list(sums.values()))).all():
            bad = {k: float(v.detach()) for k, v in sums.items() if not torch.isfinite(v)}
            raise FloatingPointError(
                f"NaN/Inf loss at step {step}, microbatch {i}, {sample.kind} "
                f"family={sample.family_id!r}: {bad}"
            )
        terms = {}
        joint = 0
        for name, value in sums.items():
            if not counts[name]:
                continue
            totals[name] = totals.get(name, 0) + value.detach()
            if not value.requires_grad:
                continue
            if diagnose or name in sizes:
                terms[name] = value
            if name not in sizes:
                joint = joint + value * (weights[name] / counts[name])
        # Keep the optimizer's reduction order identical on diagnostic steps.
        # In particular, a run extended on resume had an extra final diagnostic.
        if isinstance(joint, torch.Tensor):
            terms["joint"] = joint
        for j, (name, term) in enumerate(terms.items()):
            group = grads.setdefault(name, {})
            partial = torch.autograd.grad(term, params, allow_unused=True, retain_graph=j + 1 < len(terms))
            for p, g in zip(params, partial):
                if g is not None:
                    if p in group:
                        group[p].add_(g)
                    else:
                        group[p] = g
            del partial
        del terms, sums

    if not grads:
        raise ValueError(f"No supervised gradients at update {step}")
    for p, g in grads.pop("joint", {}).items():
        p.grad = g
    for name, group in grads.items():
        for g in group.values():
            g.div_(counts[name])
    report = _gradient_report(grads) if diagnose else None
    for name in ("route", "valid"):
        for p, g in grads.get(name, {}).items():
            if p.grad is None:
                p.grad = g.mul_(weights[name])
            else:
                p.grad.add_(g, alpha=weights[name])
    grads.clear()
    for group in optimizer.param_groups:
        group["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    losses = {name: float(value) / counts[name] for name, value in totals.items()}
    return {"lr": lr, "losses": losses, "grad_norm": float(norm),
            "loss": sum(weights[k] * v for k, v in losses.items())}, report


def _rng_state(device):
    engine, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (engine, keys.tolist(), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _atomic_save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    else:
        torch.save(data, tmp)
    os.replace(tmp, path)


def _format_gpu_uuid(raw) -> str | None:
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text if text.startswith(("GPU-", "MIG-")) else f"GPU-{text}"


def _sample_gpu(meta, step, device):
    if device.type != "cuda":
        return
    props = torch.cuda.get_device_properties(device)
    meta["gpu_model"] = props.name
    formatted_uuid = _format_gpu_uuid(getattr(props, "uuid", None))
    if formatted_uuid and not meta.get("gpu_uuid"):
        meta["gpu_uuid"] = formatted_uuid
    row = {
        "step": step,
        "allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
    }
    # nvidia-smi queries NVML. Use the physical device even when the job
    # sees a single logical GPU behind CUDA_VISIBLE_DEVICES.
    visible = [t.strip() for t in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if t.strip()]
    identifier = formatted_uuid or (visible[0] if visible else str(torch.cuda.current_device()))
    if shutil.which("nvidia-smi"):
        try:
            stdout = subprocess.check_output(
                ["nvidia-smi", "-i", identifier,
                 "--query-gpu=uuid,memory.used,temperature.gpu,power.draw,clocks.sm",
                 "--format=csv,noheader,nounits"], text=True, timeout=5,
            )
            uuid, *values = stdout.strip().split(", ")
            meta["gpu_uuid"] = _format_gpu_uuid(uuid) or uuid
            for key, raw in zip(("nvml_used_mib", "temp_c", "power_w", "sm_clock_mhz"), values):
                if "N/A" not in raw and "Not Supported" not in raw:
                    row[key] = float(raw)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            row["telemetry_error"] = str(exc)
    if "temp_c" in row:
        meta["peak_temp_c"] = max(meta["peak_temp_c"] or 0, row["temp_c"])
    meta["peak_vram_mib"] = max(meta["peak_vram_mib"], row["allocated_mib"],
                                row["reserved_mib"], row.get("nvml_used_mib", 0))
    meta["gpu_samples"].append(row)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot-id", choices=[s.slot_id for s in SLOTS_12])
    parser.add_argument("--arm", choices=ALL_ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--data-dir")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--updates", type=int, default=TrainConfig.updates)
    parser.add_argument("--lr-total-updates", type=int,
                        help="Cosine schedule horizon (defaults to --updates or 512 for a hot canary)")
    parser.add_argument("--seq-len-stage1", type=int)
    parser.add_argument("--seq-len-stage2", type=int)
    parser.add_argument("--stage1-end-update", type=int, default=TrainConfig.stage1_end_update)
    parser.add_argument("--global-tokens-per-update", type=int)
    parser.add_argument("--hot-canary", action="store_true")
    parser.add_argument("--grad-checkpoint-upper", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--eval-every", nargs="+", default=["0"],
                        help="0 for final only, an interval, or a list of updates (space or comma separated)")
    parser.add_argument("--keep-opt-ckpt", action="store_true")
    args = parser.parse_args(argv)

    if args.slot_id:
        slot = get_slot(args.slot_id)
        if args.arm not in (None, slot.arm) or args.seed not in (None, slot.seed):
            parser.error("--arm and --seed must match --slot-id")
        args.arm, args.seed = slot.arm, slot.seed
    elif args.arm:
        if args.seed is None:
            args.seed = 501
        args.slot_id = next((s.slot_id for s in SLOTS_12 if (s.arm, s.seed) == (args.arm, args.seed)),
                            f"{args.arm}_{args.seed}")
    else:
        parser.error("specify --slot-id or --arm")

    defaults = TrainConfig(stage1_seq_len=64, stage2_seq_len=128,
                           global_tokens_per_update=256) if args.tiny else TrainConfig()
    cfg = replace(
        defaults,
        updates=96 if args.hot_canary else args.updates,
        stage1_end_update=0 if args.hot_canary else args.stage1_end_update,
        **{k: v for k, v in (
            ("stage1_seq_len", args.seq_len_stage1), ("stage2_seq_len", args.seq_len_stage2),
            ("global_tokens_per_update", args.global_tokens_per_update),
        ) if v is not None},
    )
    if cfg.updates < 1 or cfg.global_tokens_per_update < 1 or cfg.stage1_end_update < 0:
        parser.error("updates and token budget must be positive, and stage 1 end must be non-negative")
    if args.lr_total_updates is None:
        args.lr_total_updates = TrainConfig.updates if args.hot_canary else cfg.updates
    if args.lr_total_updates < cfg.updates:
        parser.error("--lr-total-updates must cover all requested updates")
    for length in {_length(cfg, 1), _length(cfg, cfg.updates)}:
        if length < 1 or cfg.global_tokens_per_update % length:
            parser.error("each active sequence length must divide --global-tokens-per-update")
    try:
        steps = [int(x) for part in args.eval_every for x in part.split(",")]
    except ValueError:
        parser.error("expected integer update numbers for --eval-every")
    if min(steps) < 0:
        parser.error("negative evaluation update")
    args.eval_steps = {cfg.updates}
    if len(steps) == 1 and steps[0]:
        args.eval_steps.update(range(steps[0], cfg.updates, steps[0]))
    else:
        args.eval_steps.update(steps)
    return args, cfg


def _length(cfg, step):
    return cfg.stage1_seq_len if step <= cfg.stage1_end_update else cfg.stage2_seq_len


def main(argv=None):
    args, train_cfg = _parse_args(argv)
    from .arms import build_model
    from .data_mix import RegimeSDataMixer

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"canary_{args.arm}_s{args.seed}" if args.hot_canary else args.slot_id
    opt_path = args.ckpt_dir / f"{run_id}.opt.pt"
    final_path = args.ckpt_dir / f"{run_id}_final_model.pt"
    cfg = replace(ModelConfig.tiny() if args.tiny else ModelConfig(),
                  grad_checkpoint_upper=args.grad_checkpoint_upper)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.arm, cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg.lr, betas=(train_cfg.beta1, train_cfg.beta2),
        eps=train_cfg.eps, weight_decay=train_cfg.weight_decay,
    )
    mixer = RegimeSDataMixer(args.data_dir, cfg, train_cfg, args.seed,
                             allow_synthetic_text_for_unit_test=args.tiny and not args.data_dir)
    meta = {
        "step": 0, "samples_seen": 0, "train_wall_sec": 0.0, "updates_log": [],
        "gradient_diagnostics": {}, "gpu_samples": [], "peak_vram_mib": 0.0,
        "gpu_model": None, "gpu_uuid": None, "peak_temp_c": None,
        "global_tokens_per_update": train_cfg.global_tokens_per_update,
        "tiny": args.tiny, "hot_canary": args.hot_canary,
    }
    if args.resume_from:
        saved = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        if "optimizer" not in saved:
            raise ValueError("Resume requires a .opt.pt checkpoint with optimizer state")
        if (saved["arm"], saved["seed"], saved["cfg"]) != (args.arm, args.seed, cfg.to_dict()):
            raise ValueError("Resume arm, seed or model configuration differs from checkpoint")
        if dict(saved["train_cfg"], updates=train_cfg.updates) != train_cfg.to_dict():
            raise ValueError("Only the total update count may change on resume")
        if saved["step"] > train_cfg.updates:
            raise ValueError("Checkpoint already exceeds the requested update count")
        meta = saved["train_meta"]
        if meta["hot_canary"] != args.hot_canary:
            raise ValueError("Cannot switch between a diagnostic canary and a registered run on resume")
        saved_horizon = meta.get("planned_total_updates", meta["updates"])
        if saved["step"] > train_cfg.warmup_updates and saved_horizon != args.lr_total_updates:
            raise ValueError("Cannot change --lr-total-updates after cosine decay has started")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], device)
        del saved
    meta.update(updates=train_cfg.updates, planned_total_updates=args.lr_total_updates,
                is_diagnostic_canary=args.hot_canary, precision="bf16" if bf16 else "fp32")
    model.train()

    def checkpoint(step):
        meta["projected_full_gpu_h"] = (
            args.lr_total_updates * train_cfg.global_tokens_per_update
            / (meta["final_32_tokens_per_sec"] * 3600)
        )
        state = {
            "model": model.state_dict(), "step": step, "elapsed_sec": meta["train_wall_sec"],
            "train_meta": meta, "arm": args.arm, "seed": args.seed, "slot_id": args.slot_id,
            "cfg": cfg.to_dict(), "train_cfg": train_cfg.to_dict(),
        }
        rng = _rng_state(device)
        _atomic_save(opt_path, dict(state, optimizer=optimizer.state_dict(), rng=rng))
        if step not in args.eval_steps:
            return
        final = step == train_cfg.updates
        if final:
            _atomic_save(final_path, state)
        model.eval()
        result = evaluate_model(
            model, cfg, args.data_dir, args.seed, args.arm, args.slot_id, meta,
            allow_synthetic_text=args.tiny and not args.data_dir, quick_smoke=args.tiny,
        )
        name = run_id if final else f"{run_id}_step_{step}"
        filename = f"{name}.json" if args.hot_canary else f"{name}_result.json"
        _atomic_save(args.out_dir / filename, result)
        if final and not args.keep_opt_ckpt:
            opt_path.unlink()
        model.train()
        _restore_rng(rng, device)
        return result

    # A final checkpoint left by an interrupted evaluation can be scored again.
    if meta["step"] == train_cfg.updates:
        return checkpoint(meta["step"])
    for step in range(meta["step"] + 1, train_cfg.updates + 1):
        start = time.perf_counter()
        length = _length(train_cfg, step)
        n = train_cfg.global_tokens_per_update // length
        samples = [mixer.next_sample(seq_len=length, step=meta["samples_seen"] + i) for i in range(n)]
        diagnose = step in DIAGNOSTIC_STEPS or step == train_cfg.updates
        lr = learning_rate(step, train_cfg, args.lr_total_updates)
        row, report = _update(model, optimizer, samples, step, train_cfg, device, bf16, diagnose, lr)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - start
        rate = train_cfg.global_tokens_per_update / seconds
        row.update(step=step, seq_len=length, wall_sec=seconds, tokens_per_sec=rate)
        meta["step"] = step
        meta["samples_seen"] += n
        meta["train_wall_sec"] += seconds
        meta["updates_log"].append(row)
        window = meta["updates_log"][-32:]
        meta["final_32_tokens_per_sec"] = (
            len(window) * train_cfg.global_tokens_per_update / sum(r["wall_sec"] for r in window)
        )
        if diagnose:
            meta["gradient_diagnostics"][str(step)] = report
        print(f"SCHEDULEURM_PROGRESS: {step}/{train_cfg.updates} loss={row['loss']:.6f} "
              f"wall_sec={seconds:.4f} tokens/s={rate:.1f}", flush=True)
        if diagnose or step in args.eval_steps or step % (4 if args.hot_canary else 32) == 0:
            _sample_gpu(meta, step, device)
        if diagnose or step in args.eval_steps or step % 64 == 0:
            result = checkpoint(step)
            if step == train_cfg.updates:
                return result
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)


if __name__ == "__main__":
    main()
