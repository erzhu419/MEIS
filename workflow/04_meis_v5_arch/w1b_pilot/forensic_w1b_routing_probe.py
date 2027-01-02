"""Read-only forensic routing and aliasing probe for Week-1b 512-update checkpoints.

Loads c4_rtr, direct_ptr, and full_causal Week-1b final checkpoints (BF16, eval mode,
inference_mode) and evaluates 128 dev families (split="dev", seed=202702) to decompose:
  - F1 (depth 1, depth 2, isolated_access) and F2 (M1, M2, M4, plus M4 no_binding
    diagnostic): pass-1 binding hit rate, 2-page bucket hit rate, terminal hit rate,
    conditional terminal hit given bucket hit / binding hit, and NULL rate.
  - F3 aliasing (typed & learned, step 1 & step 2): EM accuracy, abstain rate, NULL
    rate, terminal hit rate, and validity head mean sigmoid probability for nodes A/B/C.
  - full_causal on f2_M1 (plus quick reference panels): EM, token accuracy, answer NLL.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import build_model
from meis_v5.benchmarks import family_indices
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import ABSTAIN_ID, make_f3_sample
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import to_device

DEV_SEED = 202702
N_FAMILIES = 128
CKPT_ROOT = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b/04_w1b_routing_forensics.json")
ARMS = ("c4_rtr", "direct_ptr", "full_causal")
READER_ARMS = {"c4_rtr", "direct_ptr"}


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 6) if total else None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 6) if vals else None


def build_panels(cfg: ModelConfig) -> dict[str, tuple[list, str | None, set[str]]]:
    cs = cfg.chunk_size
    fams = list(family_indices("dev", N_FAMILIES))
    return {
        "f1_std_d1": (
            [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams],
            None,
            READER_ARMS | {"full_causal"},
        ),
        "f1_std_d2": (
            [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f1_isolated": (
            [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f2_M1": (
            [make_f2_sample(DEV_SEED, split="dev", condition="M1", family_index=i, chunk_size=cs) for i in fams],
            None,
            READER_ARMS | {"full_causal"},
        ),
        "f2_M2": (
            [make_f2_sample(DEV_SEED, split="dev", condition="M2", family_index=i, chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f2_M4": (
            [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f2_M4_no_binding": (
            [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams],
            "no_binding",
            {"c4_rtr"},
        ),
        "f3_typed_alias_s1": (
            [make_f3_sample(DEV_SEED, split="dev", family_index=i, case="aliasing", step=1, tier="typed", chunk_size=cs) for i in fams],
            None,
            READER_ARMS | {"full_causal"},
        ),
        "f3_typed_alias_s2": (
            [make_f3_sample(DEV_SEED, split="dev", family_index=i, case="aliasing", step=2, tier="typed", chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f3_learned_alias_s1": (
            [make_f3_sample(DEV_SEED, split="dev", family_index=i, case="aliasing", step=1, tier="learned", chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
        "f3_learned_alias_s2": (
            [make_f3_sample(DEV_SEED, split="dev", family_index=i, case="aliasing", step=2, tier="learned", chunk_size=cs) for i in fams],
            None,
            READER_ARMS,
        ),
    }


def extract_aliasing_header_example(cfg: ModelConfig) -> dict:
    """Capture one concrete aliasing step-1 vs step-2 node C header payload."""
    fam0 = next(iter(family_indices("dev", 1)))
    out = {}
    for step in (1, 2):
        s = make_f3_sample(
            DEV_SEED, split="dev", family_index=fam0, case="aliasing",
            step=step, tier="learned", chunk_size=cfg.chunk_size,
        )
        rec_c = next(r for r in s.memory.records if r.record_id == "C")
        out[f"step_{step}"] = {
            "family_id": s.family_id,
            "query": list(s.input_ids[0, s.memory.query_start_idx:].tolist()),
            "node_C_header_token_ids": list(rec_c.header_token_ids),
            "node_C_header_len": len(rec_c.header_token_ids),
            "group_token_positions": [7, 10] if len(rec_c.header_token_ids) > 10 else None,
            "group_token_values": [rec_c.header_token_ids[7], rec_c.header_token_ids[10]] if len(rec_c.header_token_ids) > 10 else None,
            "node_C_is_valid_gt": rec_c.is_valid_gt,
            "valid_terminal_ids": list(s.memory.valid_terminal_ids),
            "answer_token": int(s.target_ids[s.answer_mask & s.target_ids.ne(-100)][0].item()),
        }
    return out


@torch.inference_mode()
def probe_panel(model, arm: str, samples: list, ablation: str | None, device: torch.device) -> dict:
    is_reader = arm in READER_ARMS
    opts = {"ablation": ablation} if ablation is not None else {}

    em_hits = 0
    tok_hits = 0
    tok_total = 0
    nll_sum = 0.0
    abstain_hits = 0
    null_hits = 0
    pred_counter: Counter[int] = Counter()

    b_hits = b_total = 0
    bkt_hits = bkt_total = 0
    t_hits = t_total = 0
    t_hits_given_bkt = 0
    t_hits_given_b = 0
    b_and_t_total = 0
    t_hits_given_b_miss = 0
    b_miss_and_t_total = 0
    b_hit_and_bkt_hits = 0
    b_hit_and_bkt_total = 0
    b_miss_and_bkt_hits = 0
    b_miss_and_bkt_total = 0
    f2_p1_matches_target = 0
    f2_p1_total = 0
    # Top-1 in pass2_probs / pass2_indices before null check
    t_top1_in_page_hits = 0
    t_top1_in_page_total = 0

    vprobs: dict[str, list[float]] = {"A": [], "B": [], "C": []}
    bucket_probs_gold: list[float] = []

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

            if not is_reader or dev_s.memory is None or not dev_s.memory.records:
                continue

            mem = dev_s.memory
            records = mem.records
            valid_b = set(mem.valid_binding_ids)
            valid_t = set(mem.valid_terminal_ids)
            is_null = bool(out.extras.get("selected_null", not out.selected_terminal_indices))
            if is_null:
                null_hits += 1

            b_ok = None
            if valid_b and out.selected_binding_idx is not None:
                b_total += 1
                b_ok = records[out.selected_binding_idx].record_id in valid_b
                if b_ok:
                    b_hits += 1
                if sample.kind == "f2_interference":
                    f2_p1_total += 1
                    if b_ok:
                        f2_p1_matches_target += 1
            elif valid_b and arm == "c4_rtr":
                # Count missed binding selection if pass1 ran but returned None
                b_total += 1
                b_ok = False

            bkt_ok = None
            if valid_t and "bucket_index" in out.extras and "pass2_indices" in out.extras:
                bkt_total += 1
                p2_idx = out.extras["pass2_indices"]
                bkt_ok = any(records[i].record_id in valid_t for i in p2_idx)
                if bkt_ok:
                    bkt_hits += 1
                if b_ok is True:
                    b_hit_and_bkt_total += 1
                    if bkt_ok:
                        b_hit_and_bkt_hits += 1
                elif b_ok is False:
                    b_miss_and_bkt_total += 1
                    if bkt_ok:
                        b_miss_and_bkt_hits += 1
                if "bucket_probs" in out.extras:
                    bprobs = out.extras["bucket_probs"].float().cpu().tolist()
                    chosen = int(out.extras["bucket_index"])
                    if bkt_ok and chosen < len(bprobs):
                        bucket_probs_gold.append(bprobs[chosen])
                    elif not bkt_ok and len(bprobs) == 2:
                        bucket_probs_gold.append(bprobs[1 - chosen])

            if valid_t:
                t_total += 1
                t_ok = any(records[i].record_id in valid_t for i in out.selected_terminal_indices)
                if t_ok:
                    t_hits += 1
                if bkt_ok is True and t_ok:
                    t_hits_given_bkt += 1
                if b_ok is True:
                    b_and_t_total += 1
                    if t_ok:
                        t_hits_given_b += 1
                elif b_ok is False:
                    b_miss_and_t_total += 1
                    if t_ok:
                        t_hits_given_b_miss += 1
                p2_key = "pass2_indices" if "pass2_indices" in out.extras else "pass1_indices"
                p2_probs = out.pass2_probs if out.pass2_probs is not None else out.pass1_probs
                if p2_key in out.extras and p2_probs is not None and p2_probs.numel() > 0:
                    p2_idx = out.extras[p2_key]
                    if len(p2_idx) > 0:
                        top_pos = int(p2_probs[:len(p2_idx)].argmax().item())
                        t_top1_in_page_total += 1
                        if records[p2_idx[top_pos]].record_id in valid_t:
                            t_top1_in_page_hits += 1

            inspected = out.extras.get("inspected_header_indices", ())
            if out.valid_logits is not None and out.valid_logits.numel() == len(inspected) and len(inspected) > 0:
                probs = out.valid_logits.float().sigmoid().cpu().tolist()
                for idx, prob in zip(inspected, probs):
                    rid = records[idx].record_id
                    if rid in vprobs:
                        vprobs[rid].append(prob)

    n = len(samples)
    row = {
        "n": n,
        "em_acc": _rate(em_hits, n),
        "tok_acc": _rate(tok_hits, tok_total),
        "answer_nll": round(nll_sum / tok_total, 6) if tok_total else None,
        "abstain_rate": _rate(abstain_hits, n),
        "top5_pred_tokens": [[int(k), int(v)] for k, v in pred_counter.most_common(5)],
    }
    if is_reader:
        row.update(
            null_rate=_rate(null_hits, n),
            pass1_binding_hit_rate=_rate(b_hits, b_total),
            pass1_binding_n=b_total,
            bucket_hit_rate=_rate(bkt_hits, bkt_total),
            bucket_n=bkt_total,
            mean_gold_bucket_prob=_mean(bucket_probs_gold),
            terminal_hit_rate=_rate(t_hits, t_total),
            terminal_n=t_total,
            terminal_top1_ignoring_null_rate=_rate(t_top1_in_page_hits, t_top1_in_page_total),
            terminal_hit_given_bucket_hit=_rate(t_hits_given_bkt, bkt_hits),
            terminal_hit_given_binding_hit=_rate(t_hits_given_b, b_and_t_total),
            terminal_hit_given_binding_miss=_rate(t_hits_given_b_miss, b_miss_and_t_total),
            bucket_hit_given_binding_hit=_rate(b_hit_and_bkt_hits, b_hit_and_bkt_total),
            bucket_hit_given_binding_miss=_rate(b_miss_and_bkt_hits, b_miss_and_bkt_total),
            mean_vprob_A=_mean(vprobs["A"]),
            mean_vprob_B=_mean(vprobs["B"]),
            mean_vprob_C=_mean(vprobs["C"]),
        )
        if f2_p1_total:
            row["f2_p1_matches_target_rate"] = _rate(f2_p1_matches_target, f2_p1_total)
    return row


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig()
    panels = build_panels(cfg)
    aliasing_example = extract_aliasing_header_example(cfg)
    print("ALIASING EXAMPLE:", json.dumps(aliasing_example), flush=True)

    results = {}
    for arm in ARMS:
        run = f"{arm}_s501"
        ckpt_path = CKPT_ROOT / run / f"{run}_final_model.pt"
        print(f"\nProbing {run} from {ckpt_path}...", flush=True)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        assert state["arm"] == arm and state["step"] == 512, (run, state["arm"], state["step"])
        model_cfg = ModelConfig(**state["cfg"])
        model = build_model(arm, model_cfg)
        model.load_state_dict(state.pop("model"))
        model.to(device).eval()

        arm_res = {"seed": state["seed"], "step": state["step"], "panels": {}}
        for pname, (samples, abl, target_arms) in panels.items():
            if arm not in target_arms:
                continue
            row = probe_panel(model, arm, samples, abl, device)
            arm_res["panels"][pname] = row
            if arm in READER_ARMS:
                print(
                    f"  {arm:10s} {pname:20s} | em={row['em_acc']:.3f} tok={row['tok_acc']:.3f} "
                    f"abs={row['abstain_rate']:.3f} null={row['null_rate']:.3f} "
                    f"bHit={str(row['pass1_binding_hit_rate']):>8s} bkt={str(row['bucket_hit_rate']):>8s} "
                    f"tHit={str(row['terminal_hit_rate']):>8s} t|bkt={str(row['terminal_hit_given_bucket_hit']):>8s} "
                    f"vC={str(row['mean_vprob_C']):>8s} vB={str(row['mean_vprob_B']):>8s} vA={str(row['mean_vprob_A']):>8s}",
                    flush=True,
                )
            else:
                print(
                    f"  {arm:10s} {pname:20s} | em={row['em_acc']:.3f} tok={row['tok_acc']:.3f} "
                    f"nll={row['answer_nll']:.4f} abs={row['abstain_rate']:.3f} top5={row['top5_pred_tokens']}",
                    flush=True,
                )
        results[arm] = arm_res
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "abstain_token_id": ABSTAIN_ID,
        "uniform_base240_nll": round(math.log(240), 6),
        "aliasing_header_example": aliasing_example,
        "arms": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
