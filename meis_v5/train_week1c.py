"""Paired Week-1c runs with separate canary timing and confirmation panels."""

from __future__ import annotations

import argparse
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .arms import build_model
from .config import (
    WEEK1C_CONFIGS, WEEK1C_CONFIRM_TEXT_OFFSETS, WEEK1C_EVAL_SEED, WEEK1C_LONG_PROBE_OFFSETS,
    WEEK1C_SEEDS, WEEK1C_TIMING_SEED, ModelConfig, build_week1c_cfg, get_week1c_config,
)
from .data_mix import RegimeSDataMixer
from .eval_regime_s import evaluate_model, to_device
from .train_regime_s import _atomic_save, _restore_rng, _rng_state, _sample_gpu, learning_rate
from .train_week1b import PILOT, _answer_count, build_update_samples
from .train_week1b_v3 import _reader_metrics


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _parameter_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, param in sorted(module.named_parameters()):
        digest.update(name.encode())
        digest.update(param.detach().contiguous().numpy())
    return digest.hexdigest()


def build_paired_week1c_model(
    config_id: str, seed: int, tiny: bool, device: torch.device,
) -> tuple[nn.Module, dict[str, str]]:
    """Use a shared CPU backbone and preserve the full-width directory RNG stream."""
    spec = get_week1c_config(config_id)
    cfg = build_week1c_cfg(config_id, tiny)
    with torch.device("cpu"):
        _seed(seed)
        base = ModelConfig.tiny() if tiny else ModelConfig()
        backbone_sd = build_model("full_causal", base).backbone.state_dict()
        _seed(seed)
        init_cfg = build_week1c_cfg("A8", tiny) if config_id == "A10" else cfg
        model = build_model(spec.arm, init_cfg)
        model.backbone.load_state_dict(backbone_sd, strict=True)
        del backbone_sd
        if config_id == "A10":
            post_init_rng = _rng_state(device)
            state = model.state_dict()
            for name in ("reader.page_key.weight", "reader.q_bucket.weight"):
                state[name] = state[name][:cfg.page_directory_dim]
            model = build_model(spec.arm, cfg)
            model.load_state_dict(state, strict=True)
            del state
            _restore_rng(post_init_rng, device)
    hashes = {
        "backbone_sha256": _parameter_sha256(model.backbone),
        "full_sha256": _parameter_sha256(model),
        "rng_sha256": hashlib.sha256(torch.get_rng_state().numpy()).hexdigest(),
    }
    return model.to(device), hashes


def _safe_reader_metrics(reader):
    # All Week-1c readers use relational headers. Only C4 has directory parameters.
    return {} if reader is None else _reader_metrics(reader)


def _update_week1c(model, optimizer, samples, lr, device, microbatch_size, config_id):
    """Accumulate the PILOT losses over one text window and 72 short worlds."""
    text, *worlds = samples
    text_count = int(text.target_ids.ne(-100).sum())
    answer_count = _answer_count(worlds)
    worlds.sort(key=lambda s: s.input_ids.size(1))
    optimizer.zero_grad(set_to_none=True)
    text = to_device(text, device)
    cuda = device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
        logits = model.forward_sample(text).logits
        ntp = F.cross_entropy(logits.flatten(0, 1), text.target_ids.flatten(),
                              reduction="sum") / text_count
    (PILOT.w_text * ntp).backward()
    ntp = ntp.detach()
    del logits

    native = config_id in ("A4", "A5")
    payload_counts, used_prior = [], 0
    weights = ntp.new_tensor([PILOT.w_answer, PILOT.w_route, PILOT.w_valid])
    totals = torch.zeros_like(weights)
    for start in range(0, len(worlds), microbatch_size):
        batch = worlds[start:start + microbatch_size]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            rows = model.forward_train_batch(batch, teacher_route=True, microbatch_size=microbatch_size,
                                             native_c1_f2=native)
            answer = F.cross_entropy(
                torch.cat([r["answer_logits"] for r in rows]),
                torch.cat([r["answer_targets"] for r in rows]), reduction="sum",
            ) / answer_count
            route = valid = answer.new_zeros(())
            if model.reader is not None:
                route = torch.stack([r["route_loss"] for r in rows]).sum() / len(worlds)
                valid = torch.stack([
                    F.binary_cross_entropy_with_logits(r["valid_logits"], r["valid_targets"])
                    for r in rows
                ]).sum() / len(worlds)
            losses = torch.stack((answer, route, valid))
        if native:
            for sample, row in zip(batch, rows):
                if sample.kind == "f2_interference":
                    payload_counts.append(row["extras"]["train_payload_count"])
                    used_prior += row["extras"]["train_used_log_prior"]
        (weights * losses).sum().backward()
        totals.add_(losses.detach())
        del rows, losses
    for group in optimizer.param_groups:
        group["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PILOT.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    loss = PILOT.w_text * ntp + (weights * totals).sum()
    answer, route, valid = totals.tolist()
    metrics = dict(lr=lr, grad_norm=float(norm), loss=float(loss),
                   losses=dict(text=float(ntp), answer=answer, route=route, valid=valid),
                   text_tok_count=text_count, answer_tok_count=answer_count,
                   reader_metrics=_safe_reader_metrics(model.reader))
    if native:
        metrics.update(c1_f2_payload_counts_mean=sum(payload_counts) / len(payload_counts),
                       c1_f2_used_log_prior_count=used_prior)
    if config_id == "A5":
        metrics["diff_lambda"] = model.reader.cross_attention.diff_lambda.item()
    return metrics


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-id", choices=[c.config_id for c in WEEK1C_CONFIGS], required=True)
    parser.add_argument("--seed", type=int, choices=WEEK1C_SEEDS, default=511)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results_week1c"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("ckpts_week1c"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--lr-total-updates", type=int, default=512)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--eval-families", type=int, default=512)
    parser.add_argument("--text-batches", type=int, default=16)
    parser.add_argument("--gpu-sec-cap", type=float, default=7200.0)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--keep-opt-ckpt", action="store_true")
    parser.add_argument("--eval-timing-fixture", action="store_true")
    parser.add_argument("--confirm-eval", action="store_true")
    args = parser.parse_args(argv)
    if args.confirm_eval and args.eval_timing_fixture:
        raise ValueError("--confirm-eval cannot be combined with --eval-timing-fixture")
    if args.confirm_eval:
        if args.updates != args.lr_total_updates:
            raise ValueError("--confirm-eval requires --updates to equal --lr-total-updates")
        if not args.tiny and args.updates != 512:
            raise ValueError("--confirm-eval requires the full 512-update schedule unless --tiny is set")
    if not args.tiny and args.data_dir is None:
        parser.error("--data-dir is required unless --tiny is set")
    if not 1 <= args.updates <= args.lr_total_updates:
        parser.error("--lr-total-updates must cover all requested updates")
    if min(args.microbatch_size, args.eval_families, args.text_batches, args.gpu_sec_cap) <= 0:
        parser.error("Batch sizes, family count and GPU time cap must be positive")
    return args


def _evaluate(args, model, slot_id, meta):
    if args.confirm_eval:
        panel = dict(benchmark_split="eval", eval_benchmark_seed=WEEK1C_EVAL_SEED,
                     n_eval_families=512, n_text_batches=16,
                     text_val_offsets=WEEK1C_CONFIRM_TEXT_OFFSETS,
                     long_probe_offsets=WEEK1C_LONG_PROBE_OFFSETS)
    else:
        end = args.text_batches * min(4096, model.cfg.max_seq_len) + 1
        if not args.tiny and end > min(WEEK1C_CONFIRM_TEXT_OFFSETS.values()):
            raise ValueError("--text-batches would overlap the confirmation text")
        panel = dict(benchmark_split="train", eval_benchmark_seed=WEEK1C_TIMING_SEED,
                     n_eval_families=args.eval_families, n_text_batches=args.text_batches,
                     text_val_offsets={"fineweb_val": 0, "wikitext103_val": 0},
                     long_probe_offsets={16384: 0, 32768: 0},
                     skip_f1_depth3_4=True,
                     quick_smoke=args.tiny and args.eval_families <= 4 and args.text_batches <= 2)
    if args.tiny and args.data_dir is None:
        # Size the synthetic corpus up front so the same no-wrap rule applies.
        start = max(panel["text_val_offsets"].values())
        panel["synthetic_val_tokens"] = start + panel["n_text_batches"] * model.cfg.max_seq_len + 1
    return evaluate_model(
        model, model.cfg, args.data_dir, args.seed, model.arm, slot_id, meta,
        config_id=args.config_id, strict_na_unsupported=True, run_long_probes=not args.tiny,
        directory_bf16=(args.config_id in ("A8", "A9", "A10")), forbid_text_wrap=True,
        allow_synthetic_text=args.tiny and args.data_dir is None, **panel,
    )


def main(argv=None):
    args = _parse_args(argv)
    start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = get_week1c_config(args.config_id)
    slot_id = f"{spec.config_id}_{spec.name}_s{args.seed}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    opt_path = args.ckpt_dir / f"{slot_id}.opt.pt"
    cfg = build_week1c_cfg(args.config_id, args.tiny)
    if args.resume_from:
        saved = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        meta = saved["train_meta"]
        if saved["slot_id"] != slot_id or saved["cfg"] != cfg.to_dict():
            raise ValueError("Resume requires the same Week-1c slot and model configuration")
        if meta["microbatch_size"] != args.microbatch_size or meta["step"] > args.updates:
            raise ValueError("Resume requires the same microbatch size and at least the saved updates")
        if meta["step"] > PILOT.warmup_updates and meta["planned_total_updates"] != args.lr_total_updates:
            raise ValueError("Cannot change the cosine horizon after warmup")
        model = build_model(spec.arm, cfg).to(device)
        model.load_state_dict(saved["model"])
        hashes = saved["init_hashes"]
    else:
        model, hashes = build_paired_week1c_model(spec.config_id, args.seed, args.tiny, device)
        meta = dict(step=0, updates_log=[], train_wall_sec=0.0, allocated_wall_sec=0.0,
                    gpu_samples=[], peak_vram_mib=0.0, gpu_model=None, gpu_uuid=None,
                    peak_temp_c=None, microbatch_size=args.microbatch_size, tiny=args.tiny)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PILOT.lr, betas=(PILOT.beta1, PILOT.beta2),
        eps=PILOT.eps, weight_decay=PILOT.weight_decay,
    )
    if args.resume_from:
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], device)
        del saved
    mixer = RegimeSDataMixer(args.data_dir, cfg, PILOT, args.seed,
                             allow_synthetic_text_for_unit_test=args.tiny and args.data_dir is None)
    meta.update(updates=args.updates, planned_total_updates=args.lr_total_updates,
                is_diagnostic_canary=args.updates < args.lr_total_updates,
                precision="bf16" if device.type == "cuda" else "fp32", gpu_sec_cap=args.gpu_sec_cap)
    elapsed = meta["allocated_wall_sec"]
    identity = dict(config_id=args.config_id, slot_id=slot_id, arm=spec.arm, seed=args.seed,
                    init_hashes=hashes)

    def snapshot():
        _sample_gpu(meta, meta["step"], device)
        meta["allocated_wall_sec"] = elapsed + (time.perf_counter() - start)
        state = dict(**identity, model=model.state_dict(), cfg=cfg.to_dict(), train_meta=meta,
                     step=meta["step"], elapsed_sec=meta["train_wall_sec"])
        resume = dict(**state, optimizer=optimizer.state_dict(), rng=_rng_state(device))
        _atomic_save(opt_path, resume)
        return state, resume

    model.train()
    budget_stop = False
    for step in range(meta["step"] + 1, args.updates + 1):
        clock = time.perf_counter()
        samples = build_update_samples(step, seed=args.seed, tiny=args.tiny, mixer=mixer)
        lr = learning_rate(step, PILOT, args.lr_total_updates)
        row = _update_week1c(model, optimizer, samples, lr, device, args.microbatch_size, args.config_id)
        seconds = time.perf_counter() - clock
        row.update(step=step, wall_sec=seconds)
        meta["step"] = step
        meta["train_wall_sec"] += seconds
        meta["updates_log"].append(row)
        meta["t_75"] = float(np.percentile([r["wall_sec"] for r in meta["updates_log"][-32:]], 75))
        print(f"SCHEDULEURM_PROGRESS: {step}/{args.updates} loss={row['loss']:.6f} "
              f"wall_sec={seconds:.4f} t_75={meta['t_75']:.4f}", flush=True)
        if device.type == "cuda" and elapsed + (time.perf_counter() - start) >= args.gpu_sec_cap:
            budget_stop = True
            meta["is_diagnostic_canary"] = step < args.lr_total_updates
            break
        if step < args.updates and (step % 64 == 0 or step == 96):
            snapshot()

    # Even an interrupted timing panel must leave a resumable training stream.
    state, resume = snapshot()
    eval_wall_sec = 0.0
    panel = None
    if not budget_stop and (args.confirm_eval or args.eval_timing_fixture):
        clock = time.perf_counter()
        panel = _evaluate(args, model, slot_id, meta)
        eval_wall_sec = time.perf_counter() - clock
        _restore_rng(resume["rng"], device)
        _sample_gpu(meta, meta["step"], device)
        systems = panel["systems"]
        systems["peak_vram_mib"] = meta["peak_vram_mib"]
    else:
        systems = {key: meta[key] for key in (
            "train_wall_sec", "gpu_model", "gpu_uuid", "peak_temp_c", "peak_vram_mib",
        )}
        systems["params_dict"] = model.count_params()
    meta["allocated_wall_sec"] = elapsed + (time.perf_counter() - start)
    summary = dict(**identity, train_meta=meta, systems=systems, step=meta["step"],
                   is_diagnostic_canary=meta["is_diagnostic_canary"], budget_stop=budget_stop,
                   eval_wall_sec=eval_wall_sec, t_75=meta["t_75"], allocated_wall_sec=meta["allocated_wall_sec"])
    _atomic_save(args.ckpt_dir / f"{slot_id}_final_model.pt", dict(state, **summary))
    if args.eval_timing_fixture and panel is not None:
        _atomic_save(args.out_dir / f"{slot_id}_timing_fixture.json", dict(panel, **summary))
    # Keep timing families out of the confirmation results.
    result = dict(panel, **summary) if args.confirm_eval and panel is not None else summary
    _atomic_save(args.out_dir / f"{slot_id}_result.json", result)
    if args.keep_opt_ckpt or meta["is_diagnostic_canary"] or budget_stop:
        if panel is not None:
            _atomic_save(opt_path, resume)
    else:
        opt_path.unlink()
    return result


if __name__ == "__main__":
    main()
