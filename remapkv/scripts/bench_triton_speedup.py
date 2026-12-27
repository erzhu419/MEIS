#!/usr/bin/env python3
"""Measure steady-state full-model CUDA steps with identical inputs and initialization.

Uses the Stage 4B matched_eta1 loss and optimizer. The benchmark measures
compute on prebuilt primary pairs, excluding reader calibration, compilation,
graph capture, batch generation and evaluation metrics. B counts pairs.
"""

import argparse
import gc
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from remapkv.phase2_benchmark import generate_batch
from remapkv.phase2_experiment import _BatchGraph, _train_backward, _train_optimizer
from remapkv.phase2_models import Phase2Model
from remapkv.stage4b_canary import TRAIN_SEED, _settings
from remapkv.triton_scans import launch_counts


FAMILY = {"A2": "gdn", "A3": "editable", "A4": "editable", "A7": "slots"}
WARMUPS = 3  # Two side-stream steps and one capture + replay at 4K.


@contextmanager
def _backend(enabled):
    name = "REMAPKV_DISABLE_TRITON"
    previous = os.environ.get(name)
    os.environ[name] = "0" if enabled else "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name)
        else:
            os.environ[name] = previous


def _measure(arm, length, train, steps, enabled):
    gc.collect()
    torch.cuda.empty_cache()
    # Captured temporaries remain in the private pool. Replaying a graph
    # does not tell the PyTorch allocator when those tensors are live.
    torch.cuda.reset_peak_memory_stats()
    args = _settings("matched_eta1")
    args.seq_len = length
    args.batch_size = 4 if length == 4096 else 1
    capture = length == 4096
    torch.manual_seed(args.seed)
    model = Phase2Model(arm, local_probe=args.local_probe, full_admission=args.full_admission,
                        use_read_norm=args.use_read_norm).cuda().train(train)
    batches = [generate_batch(args.batch_size, regime=args.regime, seq_len=length,
                              seed=TRAIN_SEED + i, device=args.device) for i in range(2)]
    if train:
        optimizer = _train_optimizer(model, args)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
    labels = ("gold_pages", "gold_payloads", "local_values", "event_labels") if train else ()
    graph = _BatchGraph(args.device, warmups=WARMUPS - 1, labels=labels) if capture else None

    def compute(batch):
        if train:
            return _train_backward(model, args, optimizer, batch, capture=capture, soft=False)[0]
        return model(batch.tokens, positions=batch.query_positions).payload_logits

    def step(batch):
        output = graph.run(compute, batch) if graph else compute(batch)
        if train:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
        return output

    def launches():
        return launch_counts().get(FAMILY[arm], 0)

    with _backend(enabled), torch.set_grad_enabled(train):
        start_count = launches()
        for _ in range(WARMUPS):
            step(batches[0])
        torch.cuda.synchronize()
        if launches() - start_count != (WARMUPS if enabled else 0):
            raise RuntimeError(f"{arm} failed to use the requested backend (Triton={enabled})")
        start = time.perf_counter()
        for _ in range(steps):
            output = step(batches[1])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000 / steps
        peak = torch.cuda.max_memory_allocated() / 2**20
        if not torch.isfinite(output).all():
            raise RuntimeError(f"{arm} produced nonfinite outputs")
        # CUDA Graph replays run the captured kernel without calling Python.
        if not capture and launches() - start_count != (WARMUPS + steps if enabled else 0):
            raise RuntimeError(f"{arm} changed backend during measurement")
    return ms, peak


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default=",".join(FAMILY), help="Comma-separated subset of %(default)s")
    parser.add_argument("--seq-len", type=int, choices=(4096, 16384))
    parser.add_argument("--steps", type=int, help="Measured steps (default 10 at 4K, 5 at 16K)")
    options = parser.parse_args(argv)
    arms = [s.strip() for s in options.arms.split(",")]
    if not set(arms) <= FAMILY.keys() or len(arms) != len(set(arms)):
        parser.error(f"Use distinct arms from {','.join(FAMILY)}")
    if options.steps is not None and options.steps < 1:
        parser.error("--steps must be positive")
    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    import triton

    torch.set_num_threads(1)
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__} | triton {triton.__version__}")
    print(f"FP32 matched_eta1, fresh weights, fixed primary pairs, {WARMUPS} warmups excluded.")
    print("Train includes Path C backward, grad clipping and fused AdamW. Eval times forward only.")
    print("Synchronized wall ms/step and peak allocated MiB (including warmup and capture), "
          "reference -> Triton.", flush=True)
    lengths = [options.seq_len] if options.seq_len else [4096, 16384]
    for length in lengths:
        steps = options.steps or (10 if length == 4096 else 5)
        mode = "B=4 graph" if length == 4096 else "B=1 eager"
        for arm in arms:
            for train in ((True, False) if length == 4096 else (True,)):
                prefix = f"{arm} L={length} {mode} {'train' if train else 'eval'} n={steps}"
                before, m0 = _measure(arm, length, train, steps, False)
                after, m1 = _measure(arm, length, train, steps, True)
                print(f"{prefix} | {before:.3f} -> {after:.3f} ms | {before/after:.3f}x | "
                      f"{m0:.1f} -> {m1:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
