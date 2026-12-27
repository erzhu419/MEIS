"""Turn-4 one-seed diagnostic. The formal Gate 2 decision remains on hold."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .core import deadzone_gate, signed_norm
from .phase2_benchmark import BIND_OPEN, PAGE_SIZE, RULE_OPEN, SLICES
from .phase2_experiment import (
    COMPETITORS, TRAIN_MIX, _checked_reader, evaluate, profile_decode, train,
)
from .phase2_models import Phase2Model, load_shared_reader_state_dict, shared_reader_sha256


ARMS = ("A0", "A2", "A3", "A4", "A7")
CONDITIONS = {
    "matched_eta0": ("residual_contention", 0.0),
    "matched_eta1": ("residual_contention", 1.0),
    "original_standard": ("standard_revision", 1.0),
}
CHECKPOINTS = (500, 1000, 1500, 1750, 2000)
TRAIN_SEED, DEV_SEED, FINAL_SEED = 100_000_000, 115_000_000, 110_000_000
STRESS_SEEDS = {
    name: 120_000_000 + SLICES.index(name) * 1_000_000
    for name in ("modality_only_counterfactual", "quoted_hypothetical_rejected",
                 "global_rule_compatible", "global_rule_incompatible_perm",
                 "global_rule_plus_local_churn", "ood_aliases")
}
DIRECTORY = Path(__file__).parent / "runs" / "phase2_gate2" / "turn4_stage4b"


def _settings(condition, device="cuda"):
    regime, eta = CONDITIONS[condition]
    tagged = regime == "residual_contention"
    return argparse.Namespace(
        condition=condition, regime=regime, local_probe=tagged, local_loss_weight=eta,
        reader_warmup=True, calibrate_local=tagged, device=device, seed=0, arms=ARMS,
        seq_len=4096, steps=2000, batch_size=4, full_admission=True, use_read_norm=False,
        num_local_prefix_blocks=0, aux_supervision="path_c", lexical_align=True,
        stratified_event=True, soft_fraction=0., lr=.003, reader_lr_scale=.15,
        lambda_r=1., lambda_e=2., lambda_a=1., no_cuda_graph=False, pilot=False,
        smoke=False, eval_batch_size=8, dev_pairs=512, eval_pairs=1024, stress_pairs=64,
    )


def _plateau(panel):
    """Both changes must be below their thresholds in each final interval."""
    if tuple(row["step"] for row in panel[-3:]) != CHECKPOINTS[-3:]:
        raise ValueError("Plateau screening requires the last three dev checkpoints")
    intervals = []
    for left, right in zip(panel[-3:-1], panel[-2:]):
        dy = right["paired_both_correct"] - left["paired_both_correct"]
        dce = right["route_ce"] - left["route_ce"]
        intervals.append({"start": left["step"], "end": right["step"],
                          "delta_paired_accuracy_pp": 100 * dy, "delta_route_ce": dce,
                          "passed": abs(dy) < .02 and abs(dce) < .05})
    return {"passed": all(row["passed"] for row in intervals), "intervals": intervals}


def _interactions(matched):
    """Return the change in A4's paired exact-copy advantage, in probability units."""
    zero, one = matched["matched_eta0"], matched["matched_eta1"]
    return {arm: (one["A4"] - one[arm]) - (zero["A4"] - zero[arm]) for arm in COMPETITORS}


def _final_evaluation(model, args):
    """Measure write gates on the very same forward pass as the final predictions."""
    editable = model.memory is not None and model.memory.editable
    valid_k = valid_v = None

    def eligibility(module, inputs, output):
        nonlocal valid_k, valid_v
        _, key, value = output.unflatten(-1, (3, model.heads, -1)).unbind(-3)
        valid_k, valid_v = signed_norm(key)[1], signed_norm(value)[1]

    def writes(out, batch):
        if out.event_logits is None:
            return {}
        gate = (deadzone_gate(out.event_logits, tau=.4, valid_k=valid_k, valid_v=valid_v)
                if editable else out.event_logits.sigmoid())
        mass = gate.mean(-1)
        # Turn 3's archive_header group covers the entire masked archive.
        # In the stream, a candidate write occurs at the second ID component.
        pos = torch.arange(mass.size(1), device=mass.device)
        archive = pos < batch.num_pages * PAGE_SIZE
        opener = batch.tokens.roll(4, 1)
        candidate = (opener == BIND_OPEN) | (opener == RULE_OPEN)
        masks = {"archive_header": archive, "filler": ~(archive | candidate),
                 "rejected_clause": candidate & ~batch.event_labels,
                 "valid_event": batch.event_labels}
        return {name: (mass * mask).sum(-1) for name, mask in masks.items()}

    hook = model.memory.qkv.register_forward_hook(eligibility) if editable else nullcontext()
    with hook:
        primary, effects = evaluate(model, args, args.regime, FINAL_SEED, args.eval_pairs,
                                    swaps=True, retain_pairs=True, stage4b=True,
                                    extra_metrics=writes)
    mass = None
    if model.memory is not None:
        mass = {name: primary.pop(name) for name in
                ("archive_header", "filler", "rejected_clause", "valid_event")}
        mass["nuisance_total"] = mass["archive_header"] + mass["filler"] + mass["rejected_clause"]
    return primary, effects, mass


def _run_arm(args, arm, state, matched_initial):
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(args.device)
    model = Phase2Model(arm, local_probe=args.local_probe, full_admission=args.full_admission,
                        use_read_norm=args.use_read_norm,
                        num_local_prefix_blocks=args.num_local_prefix_blocks)
    digest = load_shared_reader_state_dict(model, state)
    initial_hash = shared_reader_sha256(model.state_dict())
    # Reuse every arm-specific parameter and verify that seed replay agrees.
    if args.local_probe:
        if arm in matched_initial:
            model.load_state_dict(matched_initial.pop(arm))
            if shared_reader_sha256(model.state_dict()) != initial_hash:
                raise RuntimeError(f"Matched initial states differ for {arm}")
        else:
            matched_initial[arm] = {k: t.clone() for k, t in model.state_dict().items()}
    model.to(args.device)
    panel = []

    def checkpoint(step, current):
        if step not in CHECKPOINTS:
            return
        stats, _ = evaluate(current, args, args.regime, DEV_SEED, args.dev_pairs, stage4b=True)
        panel.append({"step": step, **stats})
        print(f"{args.condition} {arm} dev step {step} "
              f"P(H)={stats['paired_pages_both_correct']:.4f} "
              f"P(Y|H)={stats['conditional_copy_given_paired_pages']} "
              f"P(Y)={stats['paired_both_correct']:.4f} route_ce={stats['route_ce']:.4f}",
              flush=True)

    history = train(model, args, args.regime, TRAIN_SEED, on_step=checkpoint)
    plateau = _plateau(panel)
    primary, effects, mass = _final_evaluation(model, args)
    stress = {
        name: evaluate(model, args, args.regime, seed, args.stress_pairs, name)[0]
        for name, seed in STRESS_SEEDS.items()
    }
    peak = torch.cuda.max_memory_allocated(args.device) / 2**20
    decode = profile_decode(model, args, args.regime)
    print(f"{args.condition} {arm} final P(Y)={primary['paired_both_correct']:.4f} "
          f"plateau={plateau['passed']} decode={decode['ms_per_token']:.3f} ms/token", flush=True)
    return {
        "arm": arm, "seed": args.seed, "regime": args.regime,
        "shared_reader_sha256": digest, "initial_state_sha256": initial_hash,
        "training": [row for row in history if row["step"] == 1 or row["step"] in CHECKPOINTS],
        "dev_panel": panel, "plateau": plateau, "primary": primary, "interventions": effects,
        "stress": stress, "nuisance_write_mass_per_seq": mass, "decode": decode,
        "train_eval_peak_vram_mb": peak, "seconds": time.perf_counter() - start,
    }


def _save(path, data):
    # Keep the last completed arm readable even if the next write is interrupted.
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", default=",".join(CONDITIONS),
                        help="Comma-separated subset of %(default)s. Include both matched "
                             "conditions in one invocation to compute interactions.")
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args(argv)
    conditions = [name.strip() for name in options.conditions.split(",")]
    if len(set(conditions)) != len(conditions) or not set(conditions).issubset(CONDITIONS):
        parser.error(f"Choose distinct conditions from {','.join(CONDITIONS)}")
    device = options.device
    if not device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("Stage 4B requires CUDA for calibration and decode profiling")
    torch.set_num_threads(1)
    if torch.device(device).index is not None:
        torch.cuda.set_device(device)

    # _checked_reader exits on a failed gate, before any canary optimizer is created.
    joint, calibration = _checked_reader(device, 0, calibrate_local=True)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    matched_initial, matched = {}, {}
    for condition in conditions:
        args = _settings(condition, device)
        state, report = (joint, calibration) if args.local_probe else _checked_reader(device, 0)
        ledger = {
            "stage": "turn4_stage4b", "gate2": {"status": "HOLD"}, "config": vars(args),
            "hardware": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
            "data_seeds": {"training": TRAIN_SEED, "dev": DEV_SEED, "primary": FINAL_SEED,
                           "stress": STRESS_SEEDS},
            "slice_schedule": TRAIN_MIX, "schedule": "fresh cosine", "checkpoints": CHECKPOINTS,
            "calibration": calibration, "reader_warmup": report, "runs": [], "complete": False,
        }
        path = DIRECTORY / f"{condition}.json"
        for arm in args.arms:
            ledger["runs"].append(_run_arm(args, arm, state, matched_initial))
            ledger["complete"] = len(ledger["runs"]) == len(args.arms)
            _save(path, ledger)
        if args.local_probe:
            matched[condition] = {row["arm"]: row["primary"]["paired_both_correct"]
                                  for row in ledger["runs"]}
            if len(matched) == 2:
                interactions = _interactions(matched)
                _save(DIRECTORY / "matched_interactions.json",
                      {"paired_both_correct": matched, "A4_minus_competitor_eta1_minus_eta0": interactions,
                       "shared_reader_sha256": calibration["shared_reader_sha256"]})
                for comparator, value in interactions.items():
                    print(f"I(A4 vs {comparator}) = {value} ({100 * value:+.4f} pp)", flush=True)


if __name__ == "__main__":
    main()
