#!/usr/bin/env python3
"""Build Stage 4B Path C jobs for scheduler.py submit-jsonl --trusted --file pilot.jsonl.

Write with --out pilot.jsonl, or pipe stdout to submit-jsonl --trusted --stdin.
Keep --nodes in the same order for both confirmation lengths. Each seed's
arms share one node, a verified reader file and matching decode hardware.
Merge one condition at a time using --merge-shards '.../<condition>/*/shard.json'.
Supply --prior-4k to the 16K merge.
"""

import argparse
import hashlib
import json
import math
import shlex
import sys
from pathlib import Path, PurePosixPath


PACKAGE = PurePosixPath("/home/erzhu419/mine_code/MEIS/remapkv")
RUNS = PACKAGE / "runs" / "phase2_gate2" / "cluster"
REGIMES = ("standard_revision", "residual_contention")
ARMS = ("A0", "A1", "A2", "A3", "A4", "A7")
DEV_CHECKPOINTS = (500, 1000, 1500, 2000, 2500, 2750, 3000)
READER_LR_SCALE = .15
DIAGNOSTICS = ("isolate_local_qkv", "centered_va_loss", "gdn_deadzone", "clean_context_va_loss")


def _csv(value):
    parts = [v.strip() for v in value.split(",")]
    if not all(parts) or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError("Provide distinct comma-separated values")
    return parts


def _directory(value):
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts:
        raise argparse.ArgumentTypeError("Use absolute POSIX paths without '..'")
    return path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Three seeds by default")
    mode.add_argument("--confirm", action="store_true", help="Five seeds by default")
    parser.add_argument("--out", "--output", type=Path, help="JSONL path (default stdout)")
    parser.add_argument("--regimes", "--regime", type=_csv, default=REGIMES)
    parser.add_argument("--arms", type=_csv, default=",".join(ARMS))
    parser.add_argument("--seeds", type=_csv)
    parser.add_argument("--nodes", type=_csv, default="jtl110gpu2,jtl110gpu,jtl311linux,local",
                        help="Candidate nodes (assigned per seed in per-seed mode, or shared pool in pool mode)")
    parser.add_argument("--placement", choices=("auto", "per-seed", "pool"), default="auto", help=(
        "Scheduler placement mode: per-seed pins each seed via require_node for matched decode hardware; "
        "pool emits allowed_nodes with no require_node for dynamic load balancing; "
        "auto uses pool for ablation/diagnostic runs and per-seed for standard pilot/confirm runs."))
    parser.add_argument("--seq-len", type=int, choices=(4096, 16384), default=4096)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--vram", type=int, default=6400, help=(
        "Per-job MiB reservation. The default exceeds half of a 12 GiB card "
        "to discourage concurrent latency measurements on the same GPU."))
    parser.add_argument("--batch-size", type=int,
                        help="4 for the 4K pilot, 1 for both lengths of paired confirmation")
    parser.add_argument("--eval-pairs", type=int, default=2048)
    parser.add_argument("--dev-checkpoints", help=(
        "Comma-separated steps (default 500,1000,1500,2000,2500,2750,3000 through --steps). "
        "Pass an empty string to disable development evaluation."))
    parser.add_argument("--dev-pairs", type=int, default=1024)
    parser.add_argument("--stress-pairs", type=int, default=256)
    parser.add_argument("--local-loss-weight", type=float, default=1.)
    parser.add_argument("--local-lr-scale", type=float)
    parser.add_argument("--calibrate-local", action=argparse.BooleanOptionalAction, default=None,
                        help="Use C1B (default only for residual_contention)")
    parser.add_argument("--isolate-local-qkv", action="store_true")
    parser.add_argument("--gdn-deadzone", action="store_true", help="Pilot A2 with a deadzone write gate")
    va = parser.add_mutually_exclusive_group()
    va.add_argument("--centered-va-loss", action="store_true")
    va.add_argument("--clean-context-va-loss", action="store_true",
                    help="Pilot residual arms with per-example clean-context lexical alignment")
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--ckpt-dir", type=_directory, default=RUNS / "checkpoints")
    parser.add_argument("--result-dir", type=_directory, default=RUNS / "shards")
    parser.add_argument("--local-result-dir", type=_directory, help="Defaults to --result-dir")
    parser.add_argument("--reader-cache-dir", type=_directory, default=RUNS / "readers")
    parser.add_argument("--signature", default="MEIS/remapkv", help="Scheduler signature prefix")
    args = parser.parse_args(argv)
    if not set(args.arms) <= set(ARMS) or not set(args.regimes) <= set(REGIMES):
        parser.error(f"Choose arms from {ARMS} and regimes from {REGIMES}")
    try:
        seeds = range(21, 26) if args.confirm else range(11, 14)
        args.seeds = list(map(int, args.seeds or seeds))
    except ValueError:
        parser.error("Seeds must be integers")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Choose distinct nonnegative seeds")
    if args.batch_size is None:
        args.batch_size = 1 if args.confirm or args.seq_len == 16384 else 4
    if min(args.batch_size, args.steps, args.ckpt_every, args.vram, args.dev_pairs, args.stress_pairs) < 1:
        parser.error("Batch size, steps, checkpoint interval, VRAM and pair counts must be positive")
    if args.dev_checkpoints is None:
        args.dev_checkpoints = ",".join(str(s) for s in DEV_CHECKPOINTS if s <= args.steps)
    elif args.dev_checkpoints:
        try:
            steps = list(map(int, args.dev_checkpoints.split(",")))
        except ValueError:
            parser.error("Development checkpoints must be comma-separated integers")
        if min(steps) < 1 or max(steps) > args.steps or len(steps) != len(set(steps)):
            parser.error("Choose distinct development checkpoints in [1, --steps]")
        args.dev_checkpoints = ",".join(map(str, sorted(steps)))
    if args.eval_pairs < (2048 if args.confirm else 512):
        parser.error("Use at least 512 pilot or 2048 confirmation evaluation pairs")
    if args.local_loss_weight < 0 or not math.isfinite(args.local_loss_weight):
        parser.error("Use a nonnegative finite local loss weight")
    if args.local_lr_scale is not None and (
            args.local_lr_scale <= 0 or not math.isfinite(args.local_lr_scale)):
        parser.error("Use a positive finite local LR scale")
    if args.calibrate_local and "standard_revision" in args.regimes:
        parser.error("--calibrate-local requires --regime residual_contention")
    if args.confirm and any(getattr(args, name) for name in DIAGNOSTICS):
        parser.error("Diagnostic controls cannot be used with --confirm")
    if args.confirm and args.placement == "pool":
        parser.error("--confirm requires per-seed placement (cannot use --placement pool)")
    if args.isolate_local_qkv and args.arms != ["A3"]:
        parser.error("--isolate-local-qkv requires --arms A3")
    if args.gdn_deadzone and args.arms != ["A2"]:
        parser.error("--gdn-deadzone requires --arms A2")
    if (args.centered_va_loss or args.clean_context_va_loss) and not set(args.arms) <= {"A2", "A3", "A7"}:
        flag = "--clean-context-va-loss" if args.clean_context_va_loss else "--centered-va-loss"
        parser.error(f"{flag} requires residual arms A2, A3 or A7")
    return args


def jobs(args):
    mode = "confirm" if args.confirm else "pilot"
    diagnostics = [name for name in DIAGNOSTICS if getattr(args, name)]
    run = f"{mode}_{args.seq_len}_b{args.batch_size}_s{args.steps}_e{args.eval_pairs}"
    schedule = hashlib.sha256(args.dev_checkpoints.encode()).hexdigest()[:12]
    run += f"_stress{args.stress_pairs}_dev{args.dev_pairs}_{schedule}"
    # Stage just the Python package. Keep rsync --delete away from live runs.
    excludes = ["runs"]
    if (args.reader_cache_dir.is_relative_to(PACKAGE)
            and not args.reader_cache_dir.is_relative_to(PACKAGE / "runs")):
        cache = args.reader_cache_dir.relative_to(PACKAGE)
        excludes.extend(str(cache / pattern) for pattern in ("reader_*_seed*", "*.tmp", "*.lock"))
    weight = repr(args.local_loss_weight).removesuffix(".0")
    for regime in args.regimes:
        contention = regime == "residual_contention"
        joint = contention if args.calibrate_local is None else args.calibrate_local
        condition = f"{regime}_eta{weight}" if contention else regime
        if args.calibrate_local is not None or args.local_lr_scale is not None:
            scale = args.local_lr_scale if args.local_lr_scale is not None else (
                READER_LR_SCALE if joint else 1.)
            condition += f"_{'c1b' if joint else 'c1'}_local_lr{scale!r}"
        condition += "".join(f"_{name}" for name in diagnostics)
        for seed in args.seeds:
            for arm in args.arms:
                key = PurePosixPath(run, condition, f"seed{seed}_{arm}")
                ckpt = args.ckpt_dir / key
                result = args.result_dir / key
                command = [
                    PACKAGE / "scripts" / "cluster_env.sh", "-m", "remapkv.phase2_experiment",
                    f"--{mode}", "--device", "cuda", "--regime", regime, "--seeds", seed,
                    "--arms", arm, "--seq-len", args.seq_len, "--steps", args.steps,
                    "--batch-size", args.batch_size, "--eval-pairs", args.eval_pairs,
                    "--dev-checkpoints", args.dev_checkpoints, "--dev-pairs", args.dev_pairs,
                    "--stress-pairs", args.stress_pairs,
                    "--aux-supervision", "path_c", "--soft-fraction", 0, "--no-read-norm",
                    "--lr", .003, "--reader-lr-scale", READER_LR_SCALE, "--lambda-e", 2,
                    "--reader-warmup", "--reader-cache-dir", args.reader_cache_dir,
                    "--ckpt-dir", ckpt, "--ckpt-every", args.ckpt_every,
                    "--shard-out", result / "shard.json",
                ]
                if contention:
                    command.extend(["--local-loss-weight", args.local_loss_weight])
                if joint:
                    command.append("--calibrate-local")
                if args.local_lr_scale is not None:
                    command.extend(["--local-lr-scale", args.local_lr_scale])
                command.extend("--" + name.replace("_", "-") for name in diagnostics)
                is_ablation = (
                    bool(diagnostics)
                    or args.local_lr_scale is not None
                    or args.calibrate_local is not None
                    or (contention and args.local_loss_weight != 1.)
                )
                use_pool = (
                    args.placement == "pool"
                    or (args.placement == "auto" and not args.confirm and is_ablation)
                )
                placement = (
                    {"allowed_nodes": list(args.nodes)}
                    if use_pool
                    else {"require_node": args.nodes[seed % len(args.nodes)]}
                )
                yield {
                    "project": "MEIS", "description": f"ReMapKV {key}",
                    "cwd": str(PACKAGE), "cmd": shlex.join(map(str, command)),
                    "stage_excludes": excludes,
                    "signature": f"{args.signature}/{key}",
                    **placement,
                    "ckpt_dir": str(ckpt), "ckpt_glob": "ckpt_*.pt",
                    "resume_flag": "--resume-from",
                    "result_dir": str(result),
                    "local_result_dir": str((args.local_result_dir or args.result_dir) / key),
                    "progress_total": args.steps, "vram": args.vram,
                }


def main(argv=None):
    args = parse_args(argv)
    data = "".join(json.dumps(job) + "\n" for job in jobs(args))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data, encoding="utf-8")
    else:
        sys.stdout.write(data)


if __name__ == "__main__":
    main()
