"""Read-only forensic diagnostics probe for Week-1b-v2 checkpoints.

Covers all Turn-3 mandatory diagnostics on 128 dev families (split="dev", seed=202702):
  1. c4_rtr directory & routing stats on f1_std_d1, f1_std_d2, f1_isolated, f2_M1/M2/M4.
  2. Balanced random re-partition directory probe (detects integer-order shortcuts).
  3. force_gold_page_only & _binding_vectors variants on ALL 128 families of d1, d2, isolated:
     natural, gold-page-only (existing sum), gold-page-only (final-link only, asserting d1
     equality with sum), gold-page-only (normalized path mean), exact public destination lookup.
  4. Full F3 per-case/per-step decomposition (typed & learned, 2,688 events/tier), paired
     aliasing, aliasing vA/vB/vC probabilities, typed alias_s1 false-NULL vs top-1 non-NULL
     rank accuracy, and sole-host-authorized typed diagnostic (read-only).
  5. full_causal diagnostics on f2_M1, f1_std_d1, f3_typed_alias_s1.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import build_model
from meis_v5.benchmarks import family_indices
from meis_v5.benchmarks.f1_binding import make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import ABSTAIN_ID, F3_STEPS, make_f3_sample
from meis_v5.config import ModelConfig
from meis_v5.eval_regime_s import to_device

DEV_SEED = 202702
N_FAMILIES = 128
CKPT_ROOT = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v2")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_v2/04_w1b_v2_forensics.json")
READER_ARMS = ("c4_rtr", "direct_ptr")


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 6) if total else None


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 6) if vals else None


def _binding_vectors_final_link(records, bindings, keys, allowed):
    """Variant returning only the terminal link vector in the public chain."""
    links = {records[i].entity_id: i for i in bindings
             if allowed[i] and records[i].role == "binding"}
    vectors = {}
    for i in bindings:
        path = [i]
        while (link := links.get(records[path[-1]].binding_key)) is not None and link not in path:
            path.append(link)
        vectors[i] = keys[path[-1]]
    return vectors


def _binding_vectors_path_mean(records, bindings, keys, allowed):
    """Variant returning the mean vector along the public chain (scale-normalized)."""
    links = {records[i].entity_id: i for i in bindings
             if allowed[i] and records[i].role == "binding"}
    vectors = {}
    for i in bindings:
        path = [i]
        while (link := links.get(records[path[-1]].binding_key)) is not None and link not in path:
            path.append(link)
        vectors[i] = torch.stack([keys[p] for p in path]).mean(0)
    return vectors


def _follow_public_dest(records, bindings, allowed, selected_binding_idx: int | None) -> str | None:
    if selected_binding_idx is None:
        return None
    links = {records[i].entity_id: i for i in bindings
             if allowed[i] and records[i].role == "binding"}
    path = [selected_binding_idx]
    while (link := links.get(records[path[-1]].binding_key)) is not None and link not in path:
        path.append(link)
    return records[path[-1]].binding_key


@torch.inference_mode()
def probe_routing_panel(model, arm: str, pname: str, samples: list, device: torch.device,
                        *, ablation: str | None = None, check_random_partition: bool = False) -> dict:
    opts = {"ablation": ablation} if ablation is not None else {}
    em_hits = tok_hits = tok_total = abs_hits = null_hits = 0
    nll_sum = 0.0
    b_hits = b_total = bkt_hits = bkt_total = t_hits = t_total = t_given_bkt = 0
    gb_active = 0
    inspected_counts: list[int] = []
    gold_bprobs: list[float] = []
    margins: list[float] = []
    ties = 0
    taus: list[float] = []

    rand_bkt_hits = rand_bkt_total = rand_ties = 0
    rand_gold_probs: list[float] = []
    rand_margins: list[float] = []
    sym_dest_hits_gold_page = sym_dest_hits_nat_page = 0

    captured_q: list[torch.Tensor] = []
    hook = None
    if arm == "c4_rtr" and check_random_partition and hasattr(model.reader, "q_bucket"):
        def _cap(_, args):
            captured_q.append(args[0].detach())
        hook = model.reader.q_bucket.register_forward_pre_hook(_cap)

    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for idx, sample in enumerate(samples):
                captured_q.clear()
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
                    abs_hits += 1

                mem = dev_s.memory
                records = mem.records
                valid_b = set(mem.valid_binding_ids)
                valid_t = set(mem.valid_terminal_ids)
                if out.extras.get("selected_null", not out.selected_terminal_indices):
                    null_hits += 1
                if out.extras.get("genuine_binding_active"):
                    gb_active += 1
                inspected_counts.append(int(out.extras.get("inspected_headers_total", 0)))

                if valid_b:
                    b_total += 1
                    if out.selected_binding_idx is not None and records[out.selected_binding_idx].record_id in valid_b:
                        b_hits += 1

                bkt_ok = None
                if valid_t and "bucket_index" in out.extras and "bucket_probs" in out.extras:
                    bkt_total += 1
                    nat_chosen = int(out.extras["bucket_index"])
                    live = sorted(
                        (i for i, r in enumerate(records) if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor")),
                        key=lambda i: records[i].header_token_ids[-1],
                    )
                    pages = [tuple(live[j:j + 8]) for j in range(0, len(live), 8)]
                    nat_page = pages[nat_chosen]
                    gold_page_idx = next(j for j, pg in enumerate(pages)
                                         if any(records[i].record_id in valid_t for i in pg))
                    bkt_ok = (nat_chosen == gold_page_idx)
                    if bkt_ok:
                        bkt_hits += 1
                    bprobs = out.extras["bucket_probs"].float().cpu().tolist()
                    gold_bprobs.append(bprobs[gold_page_idx])
                    if "bucket_margin" in out.extras:
                        margins.append(float(out.extras["bucket_margin"]))
                    if out.extras.get("bucket_tie"):
                        ties += 1
                    if "bucket_tau" in out.extras:
                        taus.append(float(out.extras["bucket_tau"]))

                    if check_random_partition and captured_q and len(live) > 8:
                        perm = list(live)
                        random.Random(f"randpart:{DEV_SEED}:{pname}:{idx}").shuffle(perm)
                        r_pages = [tuple(perm[j:j + 8]) for j in range(0, len(perm), 8)]
                        r_gold_idx = next(j for j, pg in enumerate(r_pages)
                                          if any(records[i].record_id in valid_t for i in pg))
                        r_sum = model.reader._build_page_summaries(r_pages, records, model.backbone.embedding)
                        r_logits = model.reader._score_pages(r_sum, captured_q[0])
                        r_chosen = int(r_logits.argmax().item())
                        rand_bkt_total += 1
                        if r_chosen == r_gold_idx:
                            rand_bkt_hits += 1
                        rand_gold_probs.append(float(r_logits.softmax(-1)[r_gold_idx].item()))
                        top2 = r_logits.detach().topk(2).values
                        rm = float((top2[0] - top2[1]).item())
                        rand_margins.append(rm)
                        if rm <= 1e-6:
                            rand_ties += 1

                    # Symbolic upper bound from natural Pass-1 binding -> public destination key
                    bindings = mem.pass1_candidate_indices
                    if bindings is None:
                        bindings = tuple(i for i, r in enumerate(records) if r.is_binding_header or r.role == "binding")
                    dest_key = _follow_public_dest(records, bindings, mem.eligible_mask, out.selected_binding_idx)
                    if dest_key is not None:
                        g_matches = [i for i in pages[gold_page_idx] if records[i].binding_key == dest_key]
                        if g_matches and any(records[i].record_id in valid_t for i in g_matches):
                            sym_dest_hits_gold_page += 1
                        n_matches = [i for i in nat_page if records[i].binding_key == dest_key]
                        if n_matches and any(records[i].record_id in valid_t for i in n_matches):
                            sym_dest_hits_nat_page += 1

                if valid_t:
                    t_total += 1
                    t_ok = any(records[i].record_id in valid_t for i in out.selected_terminal_indices)
                    if t_ok:
                        t_hits += 1
                    if bkt_ok is True and t_ok:
                        t_given_bkt += 1
    finally:
        if hook is not None:
            hook.remove()

    n = len(samples)
    row = {
        "n": n,
        "em_acc": _rate(em_hits, n),
        "tok_acc": _rate(tok_hits, tok_total),
        "answer_nll": round(nll_sum / tok_total, 6) if tok_total else None,
        "abstain_rate": _rate(abs_hits, n),
        "null_rate": _rate(null_hits, n),
        "pass1_binding_hit_rate": _rate(b_hits, b_total),
        "bucket_hit_rate": _rate(bkt_hits, bkt_total),
        "bucket_n": bkt_total,
        "mean_gold_bucket_prob": _mean(gold_bprobs),
        "mean_bucket_margin": _mean(margins),
        "tie_rate": _rate(ties, bkt_total),
        "mean_bucket_tau": _mean(taus),
        "terminal_hit_rate": _rate(t_hits, t_total),
        "terminal_hit_given_bucket_hit": _rate(t_given_bkt, bkt_hits),
        "genuine_binding_active_rate": _rate(gb_active, n),
        "inspected_headers_total_mean": _mean(inspected_counts),
        "inspected_headers_total_min": min(inspected_counts) if inspected_counts else None,
        "inspected_headers_total_max": max(inspected_counts) if inspected_counts else None,
    }
    if rand_bkt_total:
        row["random_repartition_probe"] = {
            "n": rand_bkt_total,
            "bucket_hit_rate": _rate(rand_bkt_hits, rand_bkt_total),
            "mean_gold_bucket_prob": _mean(rand_gold_probs),
            "mean_bucket_margin": _mean(rand_margins),
            "tie_rate": _rate(rand_ties, rand_bkt_total),
        }
    if bkt_total and pname.startswith("f1_"):
        row["symbolic_dest_lookup_gold_page_acc"] = _rate(sym_dest_hits_gold_page, bkt_total)
        row["symbolic_dest_lookup_natural_page_acc"] = _rate(sym_dest_hits_nat_page, bkt_total)
    return row


@torch.inference_mode()
def probe_f3_full(model, arm: str, fams: list[int], cs: int, device: torch.device) -> dict:
    out_tiers = {}
    for tier in ("typed", "learned"):
        case_step_hits: dict[str, list[bool]] = {}
        case_errors: dict[str, int] = {c: 0 for c in F3_STEPS}
        alias_hits: dict[int, set[int]] = {1: set(), 2: set()}
        alias_vprobs: dict[int, dict[str, list[float]]] = {
            1: {"A": [], "B": [], "C": []}, 2: {"A": [], "B": [], "C": []},
        }
        s1_false_null = s1_top1_nonnull_hits = s1_n = 0
        s2_null = s2_n = 0
        sole_auth_hits = sole_auth_total = 0

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for fi in fams:
                for case, n_steps in F3_STEPS.items():
                    for step in range(1, n_steps + 1):
                        s = make_f3_sample(DEV_SEED, split="dev", family_index=fi, case=case,
                                           step=step, tier=tier, chunk_size=cs)
                        dev_s = to_device(s, device)
                        out = model.forward_sample(dev_s)
                        mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                        pred = out.logits[mask].argmax(-1).tolist()
                        gold = dev_s.target_ids[mask].tolist()
                        ok = pred == gold
                        case_step_hits.setdefault(f"{case}_s{step}", []).append(ok)
                        if not ok:
                            case_errors[case] += 1

                        if tier == "typed":
                            allowed = dev_s.memory.eligible_mask
                            q_scope = dev_s.memory.query_scope_id
                            q_ent = dev_s.memory.query_entity_id
                            auth = [i for i, r in enumerate(dev_s.memory.records)
                                    if allowed[i] and r.scope_id == q_scope and r.entity_id == q_ent]
                            if len(auth) == 1:
                                sole_auth_total += 1
                                assert dev_s.memory.records[auth[0]].record_id in dev_s.memory.valid_terminal_ids
                                # Under exact closure on typed tier, sole host-authorized == oracle_route.
                                o_out = model.forward_sample(dev_s, ablation="oracle_route")
                                if o_out.logits[mask].argmax(-1).tolist() == gold:
                                    sole_auth_hits += 1

                        if case == "aliasing":
                            if ok:
                                alias_hits[step].add(fi)
                            inspected = out.extras.get("inspected_header_indices", ())
                            if out.valid_logits is not None and out.valid_logits.numel() == len(inspected):
                                probs = out.valid_logits.float().sigmoid().cpu().tolist()
                                for idx_r, prob in zip(inspected, probs):
                                    rid = dev_s.memory.records[idx_r].record_id
                                    if rid in alias_vprobs[step]:
                                        alias_vprobs[step][rid].append(prob)
                            if step == 1:
                                s1_n += 1
                                if not out.selected_terminal_indices:
                                    s1_false_null += 1
                                p_key = "pass2_indices" if "pass2_indices" in out.extras else "pass1_indices"
                                p_probs = out.pass2_probs if out.pass2_probs is not None else out.pass1_probs
                                p_idx = out.extras.get(p_key, ())
                                if p_idx and p_probs is not None and p_probs.numel() >= len(p_idx):
                                    top_pos = int(p_probs[:len(p_idx)].argmax().item())
                                    if dev_s.memory.records[p_idx[top_pos]].record_id in dev_s.memory.valid_terminal_ids:
                                        s1_top1_nonnull_hits += 1
                            else:
                                s2_n += 1
                                if not out.selected_terminal_indices:
                                    s2_null += 1

        step_acc = {k: round(sum(v) / len(v), 6) for k, v in case_step_hits.items()}
        total_errors = sum(case_errors.values())
        total_events = sum(len(v) for v in case_step_hits.values())
        tier_row = {
            "total_events": total_events,
            "total_errors": total_errors,
            "event_acc": _rate(total_events - total_errors, total_events),
            "case_errors": case_errors,
            "case_step_acc": step_acc,
            "paired_aliasing_acc": _rate(len(alias_hits[1] & alias_hits[2]), len(fams)),
            "aliasing_s1_false_null_count": s1_false_null,
            "aliasing_s1_false_null_rate": _rate(s1_false_null, s1_n),
            "aliasing_s1_top1_nonnull_rank_acc": _rate(s1_top1_nonnull_hits, s1_n),
            "aliasing_s2_null_count": s2_null,
            "aliasing_s2_null_rate": _rate(s2_null, s2_n),
            "aliasing_vprobs": {
                f"s{st}": {k: _mean(v) for k, v in d.items()} for st, d in alias_vprobs.items()
            },
        }
        if tier == "typed":
            tier_row["sole_host_authorized_diagnostic"] = {
                "n": sole_auth_total, "em_hits": sole_auth_hits,
                "em_acc": _rate(sole_auth_hits, sole_auth_total),
            }
        out_tiers[tier] = tier_row
    return out_tiers


@torch.inference_mode()
def probe_full_causal(model, fams: list[int], cs: int, device: torch.device) -> dict:
    panels = {
        "f2_M1": [make_f2_sample(DEV_SEED, split="dev", condition="M1", family_index=i, chunk_size=cs) for i in fams],
        "f1_std_d1": [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams],
        "f3_typed_alias_s1": [make_f3_sample(DEV_SEED, split="dev", family_index=i, case="aliasing", step=1, tier="typed", chunk_size=cs) for i in fams],
    }
    res = {}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for pname, samples in panels.items():
            em = tok_h = tok_n = abs_h = 0
            nll_sum = 0.0
            ctr: Counter[int] = Counter()
            for s in samples:
                dev_s = to_device(s, device)
                out = model.forward_sample(dev_s)
                mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                logits = out.logits[mask].float()
                gold = dev_s.target_ids[mask]
                pred = logits.argmax(-1)
                if pred.tolist() == gold.tolist():
                    em += 1
                tok_h += sum(p == g for p, g in zip(pred.tolist(), gold.tolist()))
                tok_n += int(gold.numel())
                nll_sum += float(F.cross_entropy(logits, gold, reduction="sum").item())
                if all(p == ABSTAIN_ID for p in pred.tolist()):
                    abs_h += 1
                ctr.update(pred.tolist())
            res[pname] = {
                "n": len(samples), "em_acc": _rate(em, len(samples)), "tok_acc": _rate(tok_h, tok_n),
                "answer_nll": round(nll_sum / tok_n, 6), "abstain_rate": _rate(abs_h, len(samples)),
                "top5_pred_tokens": [[int(k), int(v)] for k, v in ctr.most_common(5)],
            }
    return res


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fams = list(family_indices("dev", N_FAMILIES))
    cfg = ModelConfig()
    cs = cfg.chunk_size

    f1_d1 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams]
    f1_d2 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams]
    f1_iso = [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams]
    f2_m1 = [make_f2_sample(DEV_SEED, split="dev", condition="M1", family_index=i, chunk_size=cs) for i in fams]
    f2_m2 = [make_f2_sample(DEV_SEED, split="dev", condition="M2", family_index=i, chunk_size=cs) for i in fams]
    f2_m4 = [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams]

    results = {}

    # 1. c4_rtr
    c4_ckpt = CKPT_ROOT / "c4_rtr_s501" / "c4_rtr_s501_final_model.pt"
    st = torch.load(c4_ckpt, map_location="cpu", weights_only=True)
    c4 = build_model("c4_rtr", ModelConfig(**st["cfg"]))
    c4.load_state_dict(st.pop("model"))
    c4.to(device).eval()
    c4_res = {"step": st["step"], "routing": {}, "gold_page_variants": {}, "f3": None}
    for pname, samples, rprob in (
        ("f1_std_d1", f1_d1, True), ("f1_std_d2", f1_d2, True), ("f1_isolated", f1_iso, True),
        ("f2_M1", f2_m1, False), ("f2_M2", f2_m2, False), ("f2_M4", f2_m4, True),
    ):
        row = probe_routing_panel(c4, "c4_rtr", pname, samples, device, check_random_partition=rprob)
        c4_res["routing"][pname] = row
        rp = row.get("random_repartition_probe", {})
        print(
            f"  c4_rtr {pname:12s} | em={row['em_acc']:.3f} bHit={str(row['pass1_binding_hit_rate']):>6s} "
            f"bkt={str(row['bucket_hit_rate']):>6s} pG={str(row['mean_gold_bucket_prob']):>6s} "
            f"mrg={str(row['mean_bucket_margin']):>6s} tie={str(row['tie_rate']):>5s} "
            f"tau={str(row['mean_bucket_tau']):>6s} t|bkt={str(row['terminal_hit_given_bucket_hit']):>6s} "
            f"gb={row['genuine_binding_active_rate']:.1f} insp={row['inspected_headers_total_mean']:.1f} "
            f"rand_bkt={rp.get('bucket_hit_rate')}",
            flush=True,
        )

    orig_bv = c4.reader._binding_vectors
    for pname, samples in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso)):
        v_sum = probe_routing_panel(c4, "c4_rtr", pname, samples, device, ablation="force_gold_page_only")
        try:
            c4.reader._binding_vectors = staticmethod(_binding_vectors_final_link)
            v_final = probe_routing_panel(c4, "c4_rtr", pname, samples, device, ablation="force_gold_page_only")
            c4.reader._binding_vectors = staticmethod(_binding_vectors_path_mean)
            v_mean = probe_routing_panel(c4, "c4_rtr", pname, samples, device, ablation="force_gold_page_only")
        finally:
            c4.reader._binding_vectors = orig_bv
        if pname == "f1_std_d1":
            assert v_sum["em_acc"] == v_final["em_acc"] and v_sum["terminal_hit_rate"] == v_final["terminal_hit_rate"], (
                "Depth-1 must match between existing sum and final-link vector!", v_sum, v_final
            )
        c4_res["gold_page_variants"][pname] = {
            "natural_em": c4_res["routing"][pname]["em_acc"],
            "natural_tHit": c4_res["routing"][pname]["terminal_hit_rate"],
            "gold_page_sum": v_sum,
            "gold_page_final_link": v_final,
            "gold_page_path_mean": v_mean,
            "symbolic_dest_gold_page_acc": c4_res["routing"][pname].get("symbolic_dest_lookup_gold_page_acc"),
            "symbolic_dest_natural_page_acc": c4_res["routing"][pname].get("symbolic_dest_lookup_natural_page_acc"),
        }
        print(
            f"  c4_rtr GOLD_PG {pname:11s} | nat={c4_res['routing'][pname]['em_acc']:.3f} "
            f"sum={v_sum['em_acc']:.3f}(t={v_sum['terminal_hit_rate']:.3f}) "
            f"fin={v_final['em_acc']:.3f}(t={v_final['terminal_hit_rate']:.3f}) "
            f"mean={v_mean['em_acc']:.3f}(t={v_mean['terminal_hit_rate']:.3f}) "
            f"sym_gp={c4_res['routing'][pname].get('symbolic_dest_lookup_gold_page_acc')}",
            flush=True,
        )

    c4_res["f3"] = probe_f3_full(c4, "c4_rtr", fams, cs, device)
    for tier in ("typed", "learned"):
        f3r = c4_res["f3"][tier]
        print(f"  c4_rtr F3_{tier:7s} | err={f3r['total_errors']}/{f3r['total_events']} pair_alias={f3r['paired_aliasing_acc']:.3f} s1_fnull={f3r['aliasing_s1_false_null_rate']:.3f} s1_rk1={f3r['aliasing_s1_top1_nonnull_rank_acc']:.3f} vC={f3r['aliasing_vprobs']['s1']['C']}/{f3r['aliasing_vprobs']['s2']['C']} cases={f3r['case_errors']}", flush=True)
    results["c4_rtr"] = c4_res
    del c4
    torch.cuda.empty_cache()

    # 2. direct_ptr
    dp_ckpt = CKPT_ROOT / "direct_ptr_s501" / "direct_ptr_s501_final_model.pt"
    st = torch.load(dp_ckpt, map_location="cpu", weights_only=True)
    dp = build_model("direct_ptr", ModelConfig(**st["cfg"]))
    dp.load_state_dict(st.pop("model"))
    dp.to(device).eval()
    dp_res = {"step": st["step"], "f3": probe_f3_full(dp, "direct_ptr", fams, cs, device)}
    for tier in ("typed", "learned"):
        f3r = dp_res["f3"][tier]
        print(f"  direct_ptr F3_{tier:7s} | err={f3r['total_errors']}/{f3r['total_events']} pair_alias={f3r['paired_aliasing_acc']:.3f} s1_fnull={f3r['aliasing_s1_false_null_rate']:.3f} s1_rk1={f3r['aliasing_s1_top1_nonnull_rank_acc']:.3f} vC={f3r['aliasing_vprobs']['s1']['C']}/{f3r['aliasing_vprobs']['s2']['C']} cases={f3r['case_errors']}", flush=True)
    results["direct_ptr"] = dp_res
    del dp
    torch.cuda.empty_cache()

    # 3. full_causal
    fc_ckpt = CKPT_ROOT / "full_causal_s501" / "full_causal_s501_final_model.pt"
    st = torch.load(fc_ckpt, map_location="cpu", weights_only=True)
    fc = build_model("full_causal", ModelConfig(**st["cfg"]))
    fc.load_state_dict(st.pop("model"))
    fc.to(device).eval()
    fc_res = {"step": st["step"], "panels": probe_full_causal(fc, fams, cs, device)}
    for pname, row in fc_res["panels"].items():
        print(f"  full_causal@{st['step']} {pname:17s} | em={row['em_acc']:.3f} tok={row['tok_acc']:.3f} nll={row['answer_nll']:.4f} abs={row['abstain_rate']:.3f}", flush=True)
    results["full_causal"] = fc_res
    del fc
    torch.cuda.empty_cache()

    wall = time.perf_counter() - t0
    payload = {
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "probe_wall_sec": round(wall, 3),
        "uniform_base240_nll": round(math.log(240), 6),
        "arms": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
