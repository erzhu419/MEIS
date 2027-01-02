"""Week-1b three-arm pilot with short synthetic worlds and teacher-routed copying."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .arms import build_model
from .benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from .benchmarks.f2_interference import make_f2_sample
from .benchmarks.f3_atms_revision import F3_STEPS, make_f3_sample
from .config import ModelConfig, TrainConfig
from .contracts import BatchSample
from .data_mix import RegimeSDataMixer
from .eval_regime_s import evaluate_model, to_device
from .train_regime_s import (
    _atomic_save, _restore_rng, _rng_state, _sample_gpu, learning_rate,
)

ARMS = ("full_causal", "direct_ptr", "c4_rtr")
F2_COUNTS = {"M1": 12, "M2": 8, "M3": 4, "M4": 4, "M5": 4}
PILOT = TrainConfig(w_text=0.25, w_synth_ntp=0.0, w_answer=0.45,
                    w_route=0.20, w_valid=0.10, w_counterfactual=0.0)


def _answer_count(worlds):
    return sum(int((s.answer_mask & s.target_ids.ne(-100)).sum()) for s in worlds)


def build_update_samples(
    step: int, *, seed: int = 501, data_dir=None, tiny: bool = False,
    mixer: RegimeSDataMixer | None = None,
) -> list[BatchSample]:
    """Index both the contiguous text stream and every family by one-based update."""
    if step < 1:
        raise ValueError("Updates start at 1")
    if mixer is None:
        mixer = RegimeSDataMixer(data_dir, ModelConfig.tiny() if tiny else ModelConfig(),
                                 PILOT, seed, allow_synthetic_text_for_unit_test=tiny and data_dir is None)
    index = step - 1
    length = 128 if tiny else 4096
    text = mixer._text("fineweb_train", index * length, length)
    common = dict(seed=seed, split="train", seq_len=None, chunk_size=mixer.cfg.chunk_size)
    worlds = [make_f1_sample(family_index=index * 16 + i, **common) for i in range(16)]
    worlds.extend(make_f1_isolated_access_sample(family_index=1_000_000 + index * 8 + i, **common)
                  for i in range(8))
    family = index * 32
    for condition, count in F2_COUNTS.items():
        for _ in range(count):
            worlds.append(make_f2_sample(condition=condition, family_index=family, **common))
            family += 1
    # Every case occurs once per tier per update. Stagger the two-step cases.
    for t, tier in enumerate(("typed", "learned")):
        for i, (case, n_steps) in enumerate(F3_STEPS.items()):
            worlds.append(make_f3_sample(case=case, step=1 + (index + i) % n_steps,
                                         tier=tier, family_index=index * 16 + t * 8 + i, **common))
    assert len(worlds) == 72 and _answer_count(worlds) == 216
    return [text, *worlds]


def _synthetic_losses(model, batch, microbatch_size, answer_count, row_count):
    rows = model.forward_train_batch(batch, teacher_route=True, microbatch_size=microbatch_size)
    answer = F.cross_entropy(
        torch.cat([r["answer_logits"] for r in rows]),
        torch.cat([r["answer_targets"] for r in rows]), reduction="sum",
    ) / answer_count
    if model.reader is None:
        return torch.stack((answer, answer.new_zeros(()), answer.new_zeros(())))
    # Each reader world has a route target (including NULL). Weight each world
    # equally for validity, irrespective of how many headers that world opened.
    route = torch.stack([r["route_loss"] for r in rows]).sum() / row_count
    valid = torch.stack([
        F.binary_cross_entropy_with_logits(r["valid_logits"], r["valid_targets"])
        for r in rows
    ]).sum() / row_count
    return torch.stack((answer, route, valid))


def _update(model, optimizer, samples, lr, device, microbatch_size):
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
    weights = ntp.new_tensor([PILOT.w_answer, PILOT.w_route, PILOT.w_valid])
    totals = torch.zeros_like(weights)
    for start in range(0, len(worlds), microbatch_size):
        batch = worlds[start:start + microbatch_size]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
            losses = _synthetic_losses(model, batch, microbatch_size, answer_count, len(worlds))
        (weights * losses).sum().backward()
        totals.add_(losses.detach())
        del losses
    for group in optimizer.param_groups:
        group["lr"] = lr
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PILOT.grad_clip, error_if_nonfinite=True)
    optimizer.step()
    loss = PILOT.w_text * ntp + (weights * totals).sum()
    answer, route, valid = totals.tolist()
    return dict(lr=lr, grad_norm=float(norm), loss=float(loss),
                losses=dict(text=float(ntp), answer=answer, route=route, valid=valid),
                text_tok_count=text_count, answer_tok_count=answer_count)


def _pilot_gates(result):
    """Per-arm checks. P7 uses the three-arm forecast pending actual allocation totals."""
    reader = result["arm"] != "full_causal"
    c4 = result["arm"] == "c4_rtr"
    f1, f3 = result["f1_binding"], result["f3_atms"]
    return {
        "P1": result["f2_interference"]["M1"]["acc"] >= 0.80,
        "P2": result["f2_interference_controlled"]["M4"]["acc"] >= 0.90 if reader else None,
        "P3": min(f1["std"]["acc"], f1["reord"]["acc"]) >= 0.50 if c4 else None,
        "P4": (f1["isolated_access"]["acc"] >= 0.70 and
               f1["isolated_access"]["acc"] - f1["no_binding_isolated"]["acc"] >= 0.20)
              if c4 else None,
        "P5": (f3["typed_closure_errors"] == f3["stale_exposure_count"] == 0 and
               f3["typed_events"]["balanced_acc"] >= 0.90) if reader else None,
        "P6": f3["learned_events"]["balanced_acc"] >= 0.75 if reader else None,
        "P7": (result["gate_g0_causality"]["pass"] and result["gate_g1_replay"]["pass"]
               and result["systems"]["peak_vram_mib"] < 10.8 * 1024 and result["H_forecast"] <= 3),
    }


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--lr-total-updates", type=int, default=512)
    parser.add_argument("--eval-every", nargs="+", default=["64,128,256,512"])
    parser.add_argument("--dev-families", type=int, default=128)
    parser.add_argument("--dev-seed", type=int, default=202702)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--keep-opt-ckpt", action="store_true")
    parser.add_argument("--overhead-gpu-h", type=float, default=0.75)
    args = parser.parse_args(argv)
    if not 1 <= args.updates <= args.lr_total_updates:
        parser.error("--lr-total-updates must cover all requested updates")
    if not 1 <= args.microbatch_size <= 8 or not 1 <= args.dev_families <= 128:
        parser.error("Use 1-8 rows per microbatch and 1-128 development families")
    try:
        args.eval_steps = {int(s) for part in args.eval_every for s in part.split(",")}
    except ValueError:
        parser.error("--eval-every expects a list of update numbers")
    if args.tiny or args.updates == args.lr_total_updates:
        args.eval_steps.add(args.updates)
    return args


def main(argv=None):
    args = _parse_args(argv)
    start = time.perf_counter()
    cfg = ModelConfig.tiny() if args.tiny else ModelConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    run = f"{args.arm}_s{args.seed}"
    opt_path = args.ckpt_dir / f"{run}.opt.pt"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = build_model(args.arm, cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PILOT.lr, betas=(PILOT.beta1, PILOT.beta2),
        eps=PILOT.eps, weight_decay=PILOT.weight_decay,
    )
    mixer = RegimeSDataMixer(args.data_dir, cfg, PILOT, args.seed,
                             allow_synthetic_text_for_unit_test=args.tiny and args.data_dir is None)
    meta = dict(step=0, updates_log=[], train_wall_sec=0.0, allocated_wall_sec=0.0,
                gpu_samples=[], peak_vram_mib=0.0, gpu_model=None, gpu_uuid=None, peak_temp_c=None,
                microbatch_size=args.microbatch_size, tiny=args.tiny)
    if args.resume_from:
        saved = torch.load(args.resume_from, map_location="cpu", weights_only=True)
        meta = saved["train_meta"]
        if (saved["arm"], saved["seed"], saved["cfg"]) != (args.arm, args.seed, cfg.to_dict()):
            raise ValueError("Resume requires the same arm, seed and model configuration")
        if meta["microbatch_size"] != args.microbatch_size or meta["step"] > args.updates:
            raise ValueError("Resume requires the same microbatch size and at least the saved updates")
        if meta["step"] > PILOT.warmup_updates and meta["planned_total_updates"] != args.lr_total_updates:
            raise ValueError("Cannot change the cosine horizon after warmup")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        _restore_rng(saved["rng"], device)
        del saved
    meta.update(updates=args.updates, planned_total_updates=args.lr_total_updates,
                is_diagnostic_canary=args.updates < args.lr_total_updates,
                precision="bf16" if device.type == "cuda" else "fp32",
                overhead_gpu_h=args.overhead_gpu_h, dev_families=args.dev_families)
    elapsed = meta["allocated_wall_sec"]
    model.train()

    def budget(step):
        meta["allocated_wall_sec"] = elapsed + time.perf_counter() - start
        rem_arm = (args.lr_total_updates - step) * meta["t_75"] / 3600
        meta["H_spent"] = meta["allocated_wall_sec"] / 3600
        meta["arm_H_forecast"] = meta["H_spent"] + rem_arm
        meta["H_forecast"] = len(ARMS) * meta["arm_H_forecast"] + args.overhead_gpu_h

    def checkpoint(step):
        _sample_gpu(meta, step, device)
        budget(step)
        state = dict(model=model.state_dict(), arm=args.arm, seed=args.seed, slot_id=run,
                     cfg=cfg.to_dict(), step=step, train_meta=meta, elapsed_sec=meta["train_wall_sec"])
        rng = _rng_state(device)
        resume = dict(state, optimizer=optimizer.state_dict(), rng=rng)
        forecast = meta["H_forecast"]
        stop = step == 96 and args.updates > 96 and device.type == "cuda" and not args.tiny and forecast > 3
        if stop:
            print(f"Canary stopped at {step} updates. Projected {forecast:.3f} GPU-h exceeds 3 GPU-h.",
                  flush=True)
        final = step == args.updates or stop
        if final:
            _atomic_save(args.ckpt_dir / f"{run}_final_model.pt", state)
        budget(step)
        _atomic_save(opt_path, resume)
        evaluate = step in args.eval_steps and not stop
        eval_wall_sec = 0.0
        if evaluate:
            eval_t0 = time.perf_counter()
            result = evaluate_model(
                model, cfg, args.data_dir, args.seed, args.arm, run, meta,
                n_eval_families=args.dev_families, n_text_batches=2 if args.tiny else 8,
                allow_synthetic_text=args.tiny and args.data_dir is None,
                quick_smoke=args.tiny and args.dev_families <= 4,
                eval_benchmark_seed=args.dev_seed, benchmark_split="dev", run_long_probes=False,
            )
            eval_wall_sec = time.perf_counter() - eval_t0
            _restore_rng(rng, device)
            _sample_gpu(meta, step, device)
            result["systems"]["peak_vram_mib"] = meta["peak_vram_mib"]
            meta["last_eval_wall_sec"] = eval_wall_sec
        elif final:
            result = dict(arm=args.arm, seed=args.seed, train_meta=meta)
        else:
            return
        budget(step)
        result.update(step=step, t_75=meta["t_75"], H_spent=meta["H_spent"],
                      arm_H_forecast=meta["arm_H_forecast"],
                      H_forecast=meta["H_forecast"], budget_stop=stop,
                      eval_wall_sec=eval_wall_sec if evaluate else meta.get("last_eval_wall_sec"),
                      pilot_gate_scope="per arm, H_spent measured for this job, three-arm budget projected")
        # The charged canary ends at 96. Its last scheduled development pass is at 64.
        if evaluate:
            meta["last_dev_step"] = step
            meta["last_dev_gates"] = _pilot_gates(result)
        result["pilot_gate_step"] = meta.get("last_dev_step")
        result["pilot_gates"] = meta.get("last_dev_gates")
        if evaluate:
            _atomic_save(args.out_dir / f"{run}_step_{step}.json", result)
            if not final or args.keep_opt_ckpt:
                # Refresh metadata after dev eval while preserving pre-eval RNG.
                _atomic_save(opt_path, resume)
        if final:
            _atomic_save(args.out_dir / f"{run}_result.json", result)
            if not args.keep_opt_ckpt and not stop:
                opt_path.unlink()
            return result

    if meta["step"] == args.updates:
        return checkpoint(meta["step"])
    for step in range(meta["step"] + 1, args.updates + 1):
        clock = time.perf_counter()
        samples = build_update_samples(step, seed=args.seed, tiny=args.tiny, mixer=mixer)
        lr = learning_rate(step, PILOT, args.lr_total_updates)
        row = _update(model, optimizer, samples, lr, device, args.microbatch_size)
        seconds = time.perf_counter() - clock
        row.update(step=step, wall_sec=seconds)
        meta["step"] = step
        meta["train_wall_sec"] += seconds
        meta["updates_log"].append(row)
        meta["t_75"] = float(np.percentile([r["wall_sec"] for r in meta["updates_log"][-32:]], 75))
        budget(step)
        losses = row["losses"]
        print(f"SCHEDULEURM_PROGRESS: {step}/{args.updates} loss={row['loss']:.6f} "
              f"text={losses['text']:.6f} ans={losses['answer']:.6f} route={losses['route']:.6f} "
              f"valid={losses['valid']:.6f} wall_sec={seconds:.4f} "
              f"t_75={meta['t_75']:.4f} H_forecast={meta['H_forecast']:.4f}", flush=True)
        if step % 64 == 0 or step in (96, args.updates) or step in args.eval_steps:
            result = checkpoint(step)
            if result is not None:
                return result


if __name__ == "__main__":
    main()
