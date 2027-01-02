"""Read-only forensic checkpoint probe for Week-1 Regime S (12-slot floor diagnosis).

Decomposes:
  1. Exact 512-update training data exposure, <pad> waste, F2 condition counts, and F3 tier mix.
  2. Per-arm checkpoint metrics across F1 / F2 / F3 (n_families=64, EVAL_BENCHMARK_SEED=202601):
     EM, per-digit token accuracy, gold-answer NLL, top-5 predicted tokens, abstain rate,
     pass-1 binding hit rate, bucket hit rate, terminal hit rate, and validity head calibration.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import build_model
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import ABSTAIN_ID, make_f3_sample
from meis_v5.config import PAD_ID, ModelConfig, TrainConfig
from meis_v5.data_mix import RegimeSDataMixer
from meis_v5.eval_regime_s import EVAL_BENCHMARK_SEED, to_device

DATA_DIR = "/home/erzhu419/datasets/meis_v5_lm"
CKPT_ROOT = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1/04_checkpoint_forensics.json")
SLOTS = [
    ("slot_01", "full_causal"),
    ("slot_04", "c3_loglinear"),
    ("slot_05", "c1_sparse"),
    ("slot_06", "c1_diff"),
    ("slot_07", "c2_fixed"),
    ("slot_08", "c4_rtr"),
    ("slot_09", "direct_ptr"),
]
READER_ARMS = {"c1_sparse", "c1_diff", "c2_fixed", "c4_rtr", "direct_ptr"}
N_FAMILIES = 64


def compute_training_exposure() -> dict:
    cfg = ModelConfig()
    train_cfg = TrainConfig()
    mixer = RegimeSDataMixer(DATA_DIR, cfg, train_cfg, seed=501)

    seq_counts: Counter[str] = Counter()
    pad_tokens: Counter[str] = Counter()
    total_tokens: Counter[str] = Counter()
    nonpad_tokens: Counter[str] = Counter()
    answer_tokens: Counter[str] = Counter()
    synth_ntp_tokens: Counter[str] = Counter()
    f2_conditions: Counter[str] = Counter()
    f2_m6_twins = 0
    f3_tiers: Counter[str] = Counter()
    f3_cases: Counter[str] = Counter()
    f1_depths: Counter[int] = Counter()

    samples_seen = 0
    for step in range(1, train_cfg.updates + 1):
        length = train_cfg.stage1_seq_len if step <= train_cfg.stage1_end_update else train_cfg.stage2_seq_len
        n = train_cfg.global_tokens_per_update // length
        for i in range(n):
            sample = mixer.next_sample(seq_len=length, step=samples_seen + i)
            kind = sample.kind
            seq_counts[kind] += 1
            n_tot = int(sample.input_ids.numel())
            n_pad = int((sample.input_ids == PAD_ID).sum().item())
            total_tokens[kind] += n_tot
            pad_tokens[kind] += n_pad
            nonpad_tokens[kind] += n_tot - n_pad
            if kind != "text":
                synth_ntp_tokens[kind] += int((sample.target_ids != -100).sum().item())
            if sample.answer_mask is not None:
                mask = sample.answer_mask & sample.target_ids.ne(-100)
                answer_tokens[kind] += int(mask.sum().item())
            if kind == "f1_binding":
                f1_depths[int(sample.meta["depth"])] += 1
            elif kind == "f2_interference":
                cond = sample.meta["condition"]
                f2_conditions[cond] += 1
                if sample.cf_preserves_answer and (sample.cf_input_ids is not None or sample.cf_memory is not None):
                    f2_m6_twins += 1
            elif kind == "f3_atms":
                f3_tiers[sample.meta["tier"]] += 1
                f3_cases[sample.meta["case"]] += 1
        samples_seen += n

    by_kind = {}
    for kind in sorted(seq_counts):
        tot = total_tokens[kind]
        pad = pad_tokens[kind]
        by_kind[kind] = {
            "sequences": seq_counts[kind],
            "total_tokens": tot,
            "nonpad_tokens": nonpad_tokens[kind],
            "pad_tokens": pad,
            "pad_fraction": round(pad / tot, 6) if tot else 0.0,
            "mean_nonpad_per_seq": round(nonpad_tokens[kind] / seq_counts[kind], 2),
            "answer_tokens": answer_tokens[kind],
            "synth_ntp_tokens": synth_ntp_tokens[kind],
        }
    total_answer_tokens = sum(answer_tokens.values())
    return {
        "updates": train_cfg.updates,
        "global_tokens_per_update": train_cfg.global_tokens_per_update,
        "total_sequences": samples_seen,
        "total_tokens": sum(total_tokens.values()),
        "total_answer_tokens": total_answer_tokens,
        "mean_occurrences_per_base240_symbol": round(total_answer_tokens / 240.0, 2),
        "uniform_base240_nll": round(math.log(240), 6),
        "by_kind": by_kind,
        "f1_depths": dict(sorted(f1_depths.items())),
        "f2_conditions": dict(sorted(f2_conditions.items())),
        "f2_m6_twins": f2_m6_twins,
        "f3_tiers": dict(sorted(f3_tiers.items())),
        "f3_cases": dict(sorted(f3_cases.items())),
    }


def build_panels(cfg: ModelConfig) -> dict[str, tuple[list, str | None]]:
    cs = cfg.chunk_size
    s = EVAL_BENCHMARK_SEED
    panels = {
        "f1_std": (
            [make_f1_sample(s, split="eval", family_index=i, chunk_size=cs) for i in range(N_FAMILIES)],
            None,
        ),
        "f1_isolated": (
            [make_f1_isolated_access_sample(s, split="eval", family_index=i, chunk_size=cs) for i in range(N_FAMILIES)],
            None,
        ),
        "f2_M1_e2e": (
            [make_f2_sample(s, split="eval", condition="M1", family_index=i, chunk_size=cs, retrieval_controlled=False)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f2_M4_e2e": (
            [make_f2_sample(s, split="eval", condition="M4", family_index=i, chunk_size=cs, retrieval_controlled=False)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f2_M1_oracle": (
            [make_f2_sample(s, split="eval", condition="M1", family_index=i, chunk_size=cs, retrieval_controlled=True)
             for i in range(N_FAMILIES)],
            "oracle_route",
        ),
        "f2_M4_oracle": (
            [make_f2_sample(s, split="eval", condition="M4", family_index=i, chunk_size=cs, retrieval_controlled=True)
             for i in range(N_FAMILIES)],
            "oracle_route",
        ),
        "f3_typed_circular": (
            [make_f3_sample(s, split="eval", family_index=i, case="circular", step=2, tier="typed", chunk_size=cs)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f3_typed_surviving": (
            [make_f3_sample(s, split="eval", family_index=i, case="alternative", step=2, tier="typed", chunk_size=cs)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f3_typed_restoration": (
            [make_f3_sample(s, split="eval", family_index=i, case="alternative", step=6, tier="typed", chunk_size=cs)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f3_learned_surviving": (
            [make_f3_sample(s, split="eval", family_index=i, case="alternative", step=2, tier="learned", chunk_size=cs)
             for i in range(N_FAMILIES)],
            None,
        ),
        "f3_learned_circular": (
            [make_f3_sample(s, split="eval", family_index=i, case="circular", step=2, tier="learned", chunk_size=cs)
             for i in range(N_FAMILIES)],
            None,
        ),
    }
    return panels


@torch.inference_mode()
def probe_panel(model, arm: str, samples: list, ablation: str | None, device: torch.device) -> dict:
    em_hits = 0
    tok_hits = 0
    tok_total = 0
    nll_sum = 0.0
    abstain_hits = 0
    pred_counter: Counter[int] = Counter()

    b_hits = b_total = 0
    t_hits = t_total = 0
    bkt_hits = bkt_total = 0
    v_pos_probs: list[float] = []
    v_neg_probs: list[float] = []

    is_reader = arm in READER_ARMS
    opts = {"ablation": ablation} if ablation is not None else {}

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for sample in samples:
            dev_s = to_device(sample, device)
            out = model.forward_sample(dev_s, **opts)
            mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
            ans_logits = out.logits[mask].float()
            gold_t = dev_s.target_ids[mask]
            pred_t = ans_logits.argmax(-1)
            pred_list = pred_t.tolist()
            gold_list = gold_t.tolist()

            if pred_list == gold_list:
                em_hits += 1
            tok_hits += sum(p == g for p, g in zip(pred_list, gold_list))
            tok_total += len(gold_list)
            nll_sum += float(F.cross_entropy(ans_logits, gold_t, reduction="sum").item())
            if all(p == ABSTAIN_ID for p in pred_list):
                abstain_hits += 1
            pred_counter.update(pred_list)

            if is_reader and dev_s.memory is not None and dev_s.memory.records:
                mem = dev_s.memory
                records = mem.records
                valid_b = set(mem.valid_binding_ids)
                valid_t = set(mem.valid_terminal_ids)
                if valid_b and out.selected_binding_idx is not None:
                    b_total += 1
                    if records[out.selected_binding_idx].record_id in valid_b:
                        b_hits += 1
                if valid_t:
                    t_total += 1
                    if any(records[i].record_id in valid_t for i in out.selected_terminal_indices):
                        t_hits += 1
                if valid_t and "bucket_index" in out.extras and "pass2_indices" in out.extras:
                    bkt_total += 1
                    if any(records[i].record_id in valid_t for i in out.extras["pass2_indices"]):
                        bkt_hits += 1
                if (
                    out.valid_logits is not None
                    and out.valid_targets is not None
                    and out.valid_logits.numel() > 0
                    and out.valid_targets.numel() == out.valid_logits.numel()
                ):
                    probs = out.valid_logits.float().sigmoid().cpu().tolist()
                    tgts = out.valid_targets.float().cpu().tolist()
                    for prob, tgt in zip(probs, tgts):
                        if tgt >= 0.5:
                            v_pos_probs.append(prob)
                        else:
                            v_neg_probs.append(prob)

    n = len(samples)
    row = {
        "n_families": n,
        "em_acc": round(em_hits / n, 6),
        "token_acc": round(tok_hits / tok_total, 6) if tok_total else None,
        "answer_nll": round(nll_sum / tok_total, 6) if tok_total else None,
        "abstain_rate": round(abstain_hits / n, 6),
        "top5_pred_tokens": [[int(k), int(v)] for k, v in pred_counter.most_common(5)],
    }
    if is_reader:
        row.update(
            pass1_binding_hit_rate=round(b_hits / b_total, 6) if b_total else None,
            pass1_binding_n=b_total,
            bucket_hit_rate=round(bkt_hits / bkt_total, 6) if bkt_total else None,
            bucket_n=bkt_total,
            terminal_hit_rate=round(t_hits / t_total, 6) if t_total else None,
            terminal_n=t_total,
            mean_valid_prob_pos=round(sum(v_pos_probs) / len(v_pos_probs), 6) if v_pos_probs else None,
            valid_pos_n=len(v_pos_probs),
            mean_valid_prob_neg=round(sum(v_neg_probs) / len(v_neg_probs), 6) if v_neg_probs else None,
            valid_neg_n=len(v_neg_probs),
        )
    return row


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Computing exact 512-update training exposure...", flush=True)
    exposure = compute_training_exposure()
    print("EXPOSURE:", json.dumps(exposure, indent=2), flush=True)

    cfg = ModelConfig()
    panels = build_panels(cfg)
    results = {}

    for sid, arm in SLOTS:
        ckpt_path = CKPT_ROOT / sid / f"{sid}_final_model.pt"
        print(f"Probing {sid} ({arm}) from {ckpt_path}...", flush=True)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert state["arm"] == arm, (sid, state["arm"], arm)
        model_cfg = ModelConfig(**state["cfg"])
        model = build_model(arm, model_cfg)
        model.load_state_dict(state.pop("model"))
        model.to(device).eval()

        slot_res = {"arm": arm, "seed": state["seed"], "step": state["step"], "panels": {}}
        for pname, (samples, abl) in panels.items():
            slot_res["panels"][pname] = probe_panel(model, arm, samples, abl, device)
        results[sid] = slot_res

        p = slot_res["panels"]
        print(
            f"  {sid} ({arm:12s}) | "
            f"f1_std: nll={p['f1_std']['answer_nll']:.3f} tok={p['f1_std']['token_acc']:.3f} "
            f"tHit={p['f1_std'].get('terminal_hit_rate')} bHit={p['f1_std'].get('pass1_binding_hit_rate')} | "
            f"f2_M4_e2e: nll={p['f2_M4_e2e']['answer_nll']:.3f} tHit={p['f2_M4_e2e'].get('terminal_hit_rate')} | "
            f"f2_M4_orc: nll={p['f2_M4_oracle']['answer_nll']:.3f} tok={p['f2_M4_oracle']['token_acc']:.3f} | "
            f"f3_t_circ: abs={p['f3_typed_circular']['abstain_rate']:.2f} "
            f"f3_t_surv: nll={p['f3_typed_surviving']['answer_nll']:.3f} abs={p['f3_typed_surviving']['abstain_rate']:.2f} "
            f"vPos={p['f3_typed_surviving'].get('mean_valid_prob_pos')} vNeg={p['f3_typed_surviving'].get('mean_valid_prob_neg')}",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    payload = {
        "eval_benchmark_seed": EVAL_BENCHMARK_SEED,
        "n_families_per_panel": N_FAMILIES,
        "abstain_token_id": ABSTAIN_ID,
        "uniform_base240_nll": math.log(240),
        "training_exposure": exposure,
        "slots": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"SAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
