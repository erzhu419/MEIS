"""Week-1b C4 iso-byte pilot with eight 64-dimensional singleton keys per page."""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .arms import build_model
from .config import ModelConfig
from .data_mix import RegimeSDataMixer
from .eval_regime_s import evaluate_model
from .train_regime_s import (
    _atomic_save, _restore_rng, _rng_state, _sample_gpu, learning_rate,
)
from .train_week1b import PILOT, _pilot_gates, _update, build_update_samples
from .train_week1b_v3 import _reader_metrics
from .train_week1b_v5 import build_v5_cfg

ARMS = ("c4_rtr",)
SINGLETON_CE_SCALE = 16.0
SINGLETON_CE_WEIGHT = math.sqrt(2.0) / 15.0


def build_isobyte_cfg(tiny: bool) -> ModelConfig:
    return replace(
        build_v5_cfg(tiny),
        page_directory_num_prototypes=4 if tiny else 8,
        page_directory_dim=16 if tiny else 64,
    )


def build_paired_isobyte_model(seed: int, tiny: bool, device: torch.device):
    """Keep the full-width initialization and RNG stream, truncating only directory rows."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    cfg = build_isobyte_cfg(tiny)
    cfg_ref = replace(cfg, page_directory_dim=None)
    with torch.device("cpu"):
        ref_model = build_model("c4_rtr", cfg_ref)
        post_init_rng = _rng_state(device)
        model = build_model("c4_rtr", cfg)
    state = ref_model.state_dict()
    for name in ("reader.page_key.weight", "reader.q_bucket.weight"):
        state[name] = state[name][:cfg.page_directory_dim]
    model.load_state_dict(state)
    del state, ref_model
    _restore_rng(post_init_rng, device)
    return model.to(device)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="c4_rtr")
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results_w1b_isobyte_k8d64"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("ckpts_w1b_isobyte_k8d64"))
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--updates", type=int, default=512)
    parser.add_argument("--lr-total-updates", type=int, default=512)
    parser.add_argument("--eval-every", nargs="+", default=["64,512"])
    parser.add_argument("--dev-families", type=int, default=128)
    parser.add_argument("--dev-seed", type=int, default=202702)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--gpu-sec-cap", type=float, default=1800.0)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--keep-opt-ckpt", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.updates <= args.lr_total_updates:
        parser.error("--lr-total-updates must cover all requested updates")
    if not 1 <= args.microbatch_size <= 8 or not 1 <= args.dev_families <= 128:
        parser.error("Use 1-8 rows per microbatch and 1-128 development families")
    try:
        args.eval_steps = {int(s) for part in args.eval_every for s in part.split(",")}
    except ValueError:
        parser.error("--eval-every expects a list of update numbers")
    # The planned final panel counts in the canary forecast, even on a partial run.
    args.eval_steps.add(args.lr_total_updates)
    if args.tiny:
        args.eval_steps.add(args.updates)
    return args


def main(argv=None):
    args = _parse_args(argv)
    start = time.perf_counter()
    cfg = build_isobyte_cfg(args.tiny)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    run = f"{args.arm}_s{args.seed}"
    opt_path = args.ckpt_dir / f"{run}.opt.pt"
    if args.resume_from:
        model = build_model(args.arm, cfg).to(device)
    else:
        model = build_paired_isobyte_model(args.seed, args.tiny, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=PILOT.lr, betas=(PILOT.beta1, PILOT.beta2),
        eps=PILOT.eps, weight_decay=PILOT.weight_decay,
    )
    mixer = RegimeSDataMixer(args.data_dir, cfg, PILOT, args.seed,
                             allow_synthetic_text_for_unit_test=args.tiny and args.data_dir is None)
    meta = dict(step=0, updates_log=[], train_wall_sec=0.0, allocated_wall_sec=0.0,
                last_eval_wall_sec=0.0, gpu_samples=[], peak_vram_mib=0.0,
                gpu_model=None, gpu_uuid=None, peak_temp_c=None,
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
                gpu_sec_cap=args.gpu_sec_cap, dev_families=args.dev_families)
    elapsed = meta["allocated_wall_sec"]
    model.train()

    def budget(step):
        spent = elapsed + (time.perf_counter() - start)
        panels = sum(step < s <= args.lr_total_updates for s in args.eval_steps)
        remaining = (args.lr_total_updates - step) * meta["t_75"] + panels * meta["last_eval_wall_sec"]
        # The external watchdog adds the 300 s reserve for the combined forensic probe.
        forecast = spent + 1.10 * remaining
        meta.update(allocated_wall_sec=spent, arm_gpu_s_forecast=forecast,
                    H_spent=spent / 3600, H_forecast=forecast / 3600, arm_H_forecast=forecast / 3600)

    def checkpoint(step):
        _sample_gpu(meta, step, device)
        budget(step)
        state = dict(model=model.state_dict(), arm=args.arm, seed=args.seed, slot_id=run,
                     cfg=cfg.to_dict(), step=step, train_meta=meta, elapsed_sec=meta["train_wall_sec"])
        rng = _rng_state(device)
        resume = dict(state, optimizer=optimizer.state_dict(), rng=rng)
        # Preserve the trained step and its RNG if the dev panel is interrupted.
        _atomic_save(opt_path, resume)
        final = step == args.updates
        evaluate = step in args.eval_steps
        if evaluate:
            eval_t0 = time.perf_counter()
            result = evaluate_model(
                model, cfg, args.data_dir, args.seed, args.arm, run, meta,
                n_eval_families=args.dev_families, n_text_batches=2 if args.tiny else 8,
                allow_synthetic_text=args.tiny and args.data_dir is None,
                quick_smoke=args.tiny and args.dev_families <= 4,
                eval_benchmark_seed=args.dev_seed, benchmark_split="dev", run_long_probes=False,
            )
            meta["last_eval_wall_sec"] = time.perf_counter() - eval_t0
            _restore_rng(rng, device)
            _sample_gpu(meta, step, device)
            result["systems"]["peak_vram_mib"] = meta["peak_vram_mib"]
        elif final:
            # A 96-update canary carries forward the scheduled 64-update dev panel.
            result = dict(arm=args.arm, seed=args.seed, train_meta=meta)
        else:
            return
        budget(step)
        result.update(step=step, budget_stop=False, eval_wall_sec=meta["last_eval_wall_sec"],
                      pilot_gate_scope=f"per arm, P1 at update {args.updates}, cumulative cap external")
        for key in ("allocated_wall_sec", "t_75", "last_eval_wall_sec", "arm_gpu_s_forecast",
                    "H_spent", "H_forecast", "arm_H_forecast"):
            result[key] = meta[key]
        if evaluate:
            meta["last_dev_step"] = step
            meta["last_dev_gates"] = _pilot_gates(result)
            meta["last_dev_g0_g1"] = result["gate_g0_causality"]["pass"] and result["gate_g1_replay"]["pass"]
        gates = None
        if "last_dev_gates" in meta:
            gates = dict(meta["last_dev_gates"])
            if meta["last_dev_step"] != args.updates:
                gates["P1"] = None
            gates["P7"] = (meta["last_dev_g0_g1"] and meta["peak_vram_mib"] < 10.8 * 1024
                           and meta["allocated_wall_sec"] <= args.gpu_sec_cap)
        result.update(pilot_gate_step=meta.get("last_dev_step"), pilot_gates=gates)
        if evaluate:
            _atomic_save(args.out_dir / f"{run}_step_{step}.json", result)
            if not final or args.keep_opt_ckpt:
                # Refresh the shared train_meta in the snapshot, retaining the pre-eval RNG.
                _atomic_save(opt_path, resume)
        if final:
            _atomic_save(args.ckpt_dir / f"{run}_final_model.pt", state)
            _atomic_save(args.out_dir / f"{run}_result.json", result)
            if not args.keep_opt_ckpt:
                opt_path.unlink()
            return result

    if meta["step"] == args.updates:
        return checkpoint(meta["step"])
    if meta["step"] > 0 and meta["step"] in args.eval_steps and meta.get("last_dev_step") != meta["step"]:
        checkpoint(meta["step"])
    for step in range(meta["step"] + 1, args.updates + 1):
        clock = time.perf_counter()
        samples = build_update_samples(step, seed=args.seed, tiny=args.tiny, mixer=mixer)
        lr = learning_rate(step, PILOT, args.lr_total_updates)
        row = _update(model, optimizer, samples, lr, device, args.microbatch_size)
        metrics = _reader_metrics(model.reader)
        seconds = time.perf_counter() - clock
        row.update(step=step, wall_sec=seconds, **metrics)
        meta["step"] = step
        meta["train_wall_sec"] += seconds
        meta["updates_log"].append(row)
        meta["t_75"] = float(np.percentile([r["wall_sec"] for r in meta["updates_log"][-32:]], 75))
        budget(step)
        losses = row["losses"]
        diagnostics = " ".join(f"{name}={value:.7g}" for name, value in metrics.items())
        print(f"SCHEDULEURM_PROGRESS: {step}/{args.updates} loss={row['loss']:.6f} "
              f"text={losses['text']:.6f} ans={losses['answer']:.6f} route={losses['route']:.6f} "
              f"valid={losses['valid']:.6f} wall_sec={seconds:.4f} "
              f"t_75={meta['t_75']:.4f} H_forecast={meta['H_forecast']:.4f} {diagnostics}", flush=True)
        if step % 64 == 0 or step in (96, args.updates) or step in args.eval_steps:
            result = checkpoint(step)
            if result is not None:
                return result


if __name__ == "__main__":
    main()
