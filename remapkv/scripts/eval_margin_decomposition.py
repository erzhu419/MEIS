#!/usr/bin/env python3
r"""Replay Phase-II primary pairs from saved checkpoints without training or updating a ledger.

python -m remapkv.scripts.eval_margin_decomposition --ckpt-root checkpoints \
    --confirm --seq-len 4096 --arms A3,A4 --seeds 21,22 --out-json margins.json

Each run has full, no_correction and state_interchange distributions and two
within-pair differences. m_stale and m_other use moved revision targets.
m_other_ctrl uses all control targets. The _donor suffix scores the opposite
host against those same labels. Control hosts use revision gold/stale and
revision hosts use control gold. Each swap delta holds both host and
reference labels fixed. Standard deviations are population values.

Optional NPZ entries are run_<index>/<condition>/<metric> in JSON run order.
Revision margins follow run_<index>/moved_pair_index, control margins follow
the original pair order. All indices are zero based.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from remapkv.phase2_benchmark import REGIMES, generate_batch
from remapkv.phase2_experiment import PRIMARY, SERIAL, _atomic_file, _data_seeds, _write_report
from remapkv.phase2_models import Phase2Model, _donor


def _summary(values):
    percentiles = (1, 5, 10, 25, 50, 75, 90)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite routing margins")
    values = values.astype(np.float64)
    n = len(values)
    quantiles = np.percentile(values, percentiles).tolist() if n else [None] * len(percentiles)
    return {
        "n": n, "mean": float(values.mean()) if n else None,
        "std": float(values.std()) if n else None,
        "neg_rate": float((values <= 0).mean()) if n else None,
        **{f"q{p:02d}": v for p, v in zip(percentiles, quantiles)},
    }


def _margins(scores, gold, stale, moved):
    """Keep labels in [control, revision] order and change the host supplying scores."""
    result = {}
    for suffix, logits in (("", scores), ("_donor", _donor(scores))):
        target = logits.gather(1, gold[:, None]).squeeze(1)
        old = logits[1::2].gather(1, stale[:, None]).squeeze(1)
        competitors = logits.scatter(1, gold[:, None], -torch.inf)
        competitors[1::2].scatter_(1, stale[:, None], -torch.inf)
        other = target - competitors.amax(1)
        result["m_stale" + suffix] = (target[1::2] - old)[moved].numpy()
        result["m_other" + suffix] = other[1::2][moved].numpy()
        result["m_other_ctrl" + suffix] = other[::2].numpy()
    return result


@torch.inference_mode()
def _evaluate(saved, path, args):
    protocol = saved["protocol"]
    arm, regime, seed = saved["arm"], saved["regime"], saved["seed"]
    length = protocol["seq_len"]
    primary = _data_seeds(seed, length, protocol["confirm"], protocol.get("dev_checkpoints", ()))["primary"]
    pairs = args.eval_pairs or protocol["eval_pairs"]
    panel_size = protocol["eval_batch_size"]
    batch_size = min(args.eval_batch_size or panel_size, panel_size)
    model = Phase2Model(
        arm, local_probe=regime == "residual_contention",
        full_admission=protocol.get("full_admission", True), use_read_norm=protocol.get("use_read_norm", True),
        num_local_prefix_blocks=protocol.get("num_local_prefix_blocks", 0),
        isolate_local_qkv=protocol.get("isolate_local_qkv", False),
        gdn_deadzone=protocol.get("gdn_deadzone", False),
        clean_context_va_loss=protocol.get("clean_context_va_loss", False),
    )
    model.load_state_dict(saved["model_state"])
    model.to(args.device).eval()

    rows = defaultdict(list)
    conditions = {"full": "base", "no_correction": "no_correction",
                  "state_interchange": "swap_recurrent_state"}
    for start in range(0, pairs, panel_size):
        # generate_batch draws from one RNG per batch, seeded by the original
        # start index. Split only AFTER generation to preserve the panel.
        size = min(pairs - start, panel_size)
        batch = generate_batch(size, seq_len=length, regime=regime, seed=primary + start,
                               slice_name=PRIMARY, num_pages=length // 32, device=args.device)
        rows["gold"].append(batch.gold_pages[:, 0].cpu())
        rows["stale"].append(batch.stale_page[1::2].cpu())
        for i in range(0, size, batch_size):
            chunk = slice(2 * i, 2 * (i + batch_size))
            outputs = model.interventions(batch.tokens[chunk], batch.fork[chunk], batch.query_positions,
                                          include_no_correction=True)
            for name, key in conditions.items():
                scores = outputs[key].route_logits[:, 0]
                if scores.size(-1) != batch.num_pages:
                    raise ValueError("Expected the full remote-page set")
                rows[name].append(scores.float().cpu())
            payloads = outputs["base"].payload_logits[:, 0].argmax(-1)
            correct = (payloads == batch.gold_payloads[chunk, 0]).all(-1)
            rows["correct"].append(correct.view(-1, 2).all(-1).cpu())
            del outputs

    gold, stale = torch.cat(rows["gold"]), torch.cat(rows["stale"])
    moved = gold[1::2] != stale
    margins = {name: _margins(torch.cat(rows[name]), gold, stale, moved) for name in conditions}
    for name, left, right in (("delta_full_minus_no_corr", "full", "no_correction"),
                              ("delta_swap_minus_full", "state_interchange", "full")):
        margins[name] = {key: values - margins[right][key] for key, values in margins[left].items()}
    run = {
        "checkpoint": str(path), "step": saved["step"], "protocol": protocol,
        "arm": arm, "regime": regime, "seed": seed, "seq_len": length,
        "primary_seed": primary, "num_pages": length // 32, "eval_pairs": pairs,
        "eval_batch_size": batch_size, "panel_batch_size": panel_size,
        "paired_both_correct": torch.cat(rows["correct"]).double().mean().item(),
        **{name: {key: _summary(v) for key, v in metrics.items()} for name, metrics in margins.items()},
    }
    arrays = {f"{name}/{key}": v for name, metrics in margins.items() for key, v in metrics.items()}
    arrays["moved_pair_index"] = moved.nonzero().flatten().numpy()
    return run, arrays


def _check_ledger(run, ledger):
    fields = ("regime", "arm", "seed", "seq_len", "eval_pairs")
    matches = [row for row in ledger["runs"] if all(row[k] == run[k] for k in fields)
               and row["data_seeds"]["primary"] == run["primary_seed"]]
    if len(matches) != 1 or ledger["arguments"]["eval_batch_size"] != run["panel_batch_size"]:
        raise ValueError(f"No unique matching primary panel for {run['checkpoint']}")
    expected = matches[0]["trained"]["primary"]["paired_both_correct"]
    if not np.isclose(expected, run["paired_both_correct"], rtol=0, atol=1e-9):
        raise ValueError(f"paired_both_correct mismatch for {run['checkpoint']}: "
                         f"expected {expected}, got {run['paired_both_correct']}")


def _csv(value):
    return [item.strip() for item in value.split(",")]


def _numbers(value):
    return list(map(int, _csv(value)))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", nargs="+", action="extend", help="Checkpoint paths or globs, repeatable")
    source.add_argument("--ckpt-root", type=Path, help="Recursively find ckpt_*.pt")
    mode = parser.add_mutually_exclusive_group()
    for name in ("confirm", "pilot", "smoke"):
        mode.add_argument("--" + name, dest="mode", action="store_const", const=name,
                          help=f"Only select {name} checkpoints")
    parser.add_argument("--arms", type=_csv, default=list(SERIAL), help="Comma-separated subset of A2,A3,A4,A7")
    parser.add_argument("--seeds", type=_numbers, help="Comma-separated training seeds")
    parser.add_argument("--regime", type=_csv, default=list(REGIMES), help="Comma-separated regimes")
    parser.add_argument("--seq-len", type=_numbers, help="Comma-separated sequence lengths")
    parser.add_argument("--eval-pairs", type=int, help="Primary pair count (default from checkpoint)")
    parser.add_argument("--eval-batch-size", type=int, help="Maximum pairs per forward (default from checkpoint)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ledger", type=Path, help="Check paired_both_correct against an archived ledger")
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--out-npz", type=Path, help="Also save per-example float32 margins and shifts")
    args = parser.parse_args(argv)
    if not set(args.arms) <= set(SERIAL) or not set(args.regime) <= set(REGIMES):
        parser.error(f"Choose arms from {SERIAL} and regimes from {REGIMES}")
    if any(n is not None and n < 1 for n in (args.eval_pairs, args.eval_batch_size)):
        parser.error("Evaluation counts must be positive")
    outputs = [p.resolve() for p in (args.out_json, args.out_npz) if p]
    archive = Path(__file__).resolve().parents[1] / "runs"
    if (len(set(outputs)) != len(outputs) or (args.ledger and args.ledger.resolve() in outputs)
            or any(p.suffix == ".pt" or (p.exists() and archive in p.parents) for p in outputs)):
        parser.error("Use distinct outputs that preserve checkpoints and archived ledgers")
    return args


def main(argv=None):
    args = parse_args(argv)
    paths = (args.ckpt_root.rglob("ckpt_*.pt") if args.ckpt_root else
             (Path(p) for pattern in args.ckpt for p in glob.iglob(pattern, recursive=True)))
    paths = sorted(set(paths))
    # An explicit --ckpt may point to a renamed checkpoint with any suffix.
    outputs = {p.resolve() for p in (args.out_json, args.out_npz) if p}
    if any(path.resolve() in outputs for path in paths):
        raise ValueError("Output would overwrite an input checkpoint")
    ledger = json.loads(args.ledger.read_text()) if args.ledger else None
    torch.set_num_threads(1)
    if args.device.startswith("cuda") and torch.device(args.device).index is not None:
        torch.cuda.set_device(args.device)
    runs, arrays = [], {}
    for path in paths:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        protocol = saved["protocol"]
        if (saved["arm"] not in args.arms or saved["regime"] not in args.regime
                or (args.seeds and saved["seed"] not in args.seeds)
                or (args.seq_len and protocol["seq_len"] not in args.seq_len)
                or (args.mode and not protocol[args.mode])):
            continue
        run, values = _evaluate(saved, path, args)
        if ledger is not None:
            _check_ledger(run, ledger)
        if args.out_npz:
            arrays.update({f"run_{len(runs)}/{key}": value for key, value in values.items()})
        runs.append(run)
    if not runs:
        raise ValueError("No Phase-II checkpoints matched the requested selection")
    if args.out_npz:
        with _atomic_file(args.out_npz) as temp, temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
    _write_report(args.out_json, {"schema_version": 1, "runs": runs})


if __name__ == "__main__":
    main()
