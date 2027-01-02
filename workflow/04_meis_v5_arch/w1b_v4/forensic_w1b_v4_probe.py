"""Read-only comprehensive Turn-5 forensic diagnostics probe for Week-1b-v4 (c4_rtr K=4).

Covers ALL Turn-5 required diagnostics on 128 dev families (split="dev", seed=202702):
  1. 3-layout end-to-end evaluation using the separated page_layout API:
     page_layout in ("sorted", "random_balanced", "rank_stratified") across
     f1_std_d1, f1_std_d2, f1_std, f1_reord, f1_isolated, f1_isolated_no_binding
     (ALL 3 layouts; asserts exact shared pages between natural and no_binding on
     random_balanced, and exact shared record_id memberships between f1_std and
     f1_reord on random_balanced & rank_stratified!), and f2_M4.
  2. Exhaustive 6,435-partition K=4 metrics on f1_std_d1, f1_std_d2, f1_isolated, f2_M4:
     accuracy, signed margin quantiles (mean/p05/p25/p50/p75/p95), singleton top-1,
     PLUS compression-frontier rescore of v4's committed q_nat at K=1,2,4,8_lme,8_max.
  3. Gold-page controls (ablation="force_gold_page_only") on BOTH sorted AND
     random_balanced layouts (f1_std_d1, f1_std_d2, f1_isolated).
  4. Physical-matched f2_M7 under page_layout="random_balanced" (asserts p0 == p1 AND
     identical K=4 prototype pairs across twins!), reporting overall, within_page,
     cross_page, within_proto, and cross_proto_same_page accuracies.
  5. F3 preservation & integrity: conflicting_scopes (standard, dup_id_swap,
     fixed_record_switch), FP32 row-level aliasing replay (single vs batched),
     sole_host_authorized_diagnostic (typed tier), REAL-checkpoint FP32 scoring
     equivalence (_exhaustive_margins vs explicit _build_page_summaries/_score_pages,
     max abs diff < 1e-5), AND the Turn-5 frozen zero-shot fixed-order 4-premise
     diagnostic (3 partitions x 6 two-revocations x contiguous/interleaved, 32 families).
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from meis_v5.arms import (
    _balanced_sign_matrix, _page_sort_key, _proto_sort_key, build_model,
)
from meis_v5.benchmarks import family_indices, make_sample
from meis_v5.benchmarks.f1_binding import (
    generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample,
)
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import (
    ABSTAIN_ID, EDGE, F3_STEPS, PROOF, REVOKE, ROOT, make_f3_sample,
)
from meis_v5.config import ModelConfig
from meis_v5.contracts import MemoryContext, StructuredRecord
from meis_v5.eval_regime_s import counterfactual, to_device

DEV_SEED = 202702
N_FAMILIES = 128
N_4PREM_FAMILIES = 32
CKPT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v4/c4_rtr_s501/c4_rtr_s501_final_model.pt")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_v4/04_w1b_v4_forensics.json")


def _rate(h: int, n: int) -> float | None:
    return round(h / n, 6) if n else None


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


def _quantiles(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return {
        "mean": round(float(t.mean().item()), 6),
        "p05": round(float(torch.quantile(t, 0.05).item()), 6),
        "p25": round(float(torch.quantile(t, 0.25).item()), 6),
        "p50": round(float(torch.quantile(t, 0.50).item()), 6),
        "p75": round(float(torch.quantile(t, 0.75).item()), 6),
        "p95": round(float(torch.quantile(t, 0.95).item()), 6),
    }


def _build_proto_indices(page_size: int, k: int, device: torch.device) -> torch.Tensor:
    assert page_size % k == 0
    g = page_size // k
    rows = []
    for rest in combinations(range(1, 2 * page_size), page_size - 1):
        pos = (0, *rest)
        pos_set = set(pos)
        neg = tuple(j for j in range(2 * page_size) if j not in pos_set)
        rows.append((
            [pos[m * g:(m + 1) * g] for m in range(k)],
            [neg[m * g:(m + 1) * g] for m in range(k)],
        ))
    return torch.tensor(rows, dtype=torch.long, device=device)


def _page_record_id_sets(pages, records) -> tuple[frozenset[str], ...]:
    return tuple(frozenset(records[i].record_id for i in page) for page in pages)


def _proto_record_id_groups(pages, records, family_id: str, k: int) -> tuple[tuple[frozenset[str], ...], ...]:
    out = []
    for page in pages:
        ordered = sorted(page, key=lambda i: _proto_sort_key(family_id, records[i]))
        q, r = divmod(len(ordered), k)
        groups = []
        off = 0
        for j in range(k):
            sz = q + (1 if j < r else 0)
            groups.append(frozenset(records[i].record_id for i in ordered[off:off + sz]))
            off += sz
        out.append(tuple(groups))
    return tuple(out)


@torch.inference_mode()
def verify_std_reord_membership_parity(model, f1_std, f1_reord, k: int) -> dict:
    checks = {}
    for layout in ("random_balanced", "rank_stratified"):
        mismatched_pages = 0
        mismatched_protos = 0
        for s_std, s_re in zip(f1_std, f1_reord):
            assert s_std.family_id == s_re.family_id
            r_std, r_re = s_std.memory.records, s_re.memory.records
            l_std = [i for i, r in enumerate(r_std) if r.is_terminal_record]
            l_re = [i for i, r in enumerate(r_re) if r.is_terminal_record]
            p_std = model.reader._partition_live_terminals(l_std, 8, s_std, None, False, True, r_std, page_layout=layout)
            p_re = model.reader._partition_live_terminals(l_re, 8, s_re, None, False, True, r_re, page_layout=layout)
            if _page_record_id_sets(p_std, r_std) != _page_record_id_sets(p_re, r_re):
                mismatched_pages += 1
            if _proto_record_id_groups(p_std, r_std, s_std.family_id, k) != _proto_record_id_groups(p_re, r_re, s_re.family_id, k):
                mismatched_protos += 1
        assert mismatched_pages == 0 and mismatched_protos == 0, (layout, mismatched_pages, mismatched_protos)
        checks[layout] = {
            "n_pairs": len(f1_std),
            "mismatched_pages": mismatched_pages,
            "mismatched_protos": mismatched_protos,
        }
    return checks


@torch.inference_mode()
def probe_layout(
    model, pname: str, samples: list, device: torch.device,
    *, page_layout: str, ablation: str | None = None,
    measure_exhaustive: bool = False, idx_map=None, S=None,
    expected_pages_map: dict[str, tuple[tuple[int, ...], ...]] | None = None,
) -> tuple[dict, dict[str, tuple[tuple[int, ...], ...]]]:
    em_hits = b_hits = b_tot = bkt_hits = bkt_tot = t_hits = t_tot = t_given_bkt = 0
    exh_accs: list[float] = []
    exh_mrgs: list[float] = []
    sing_hits = sing_tot = 0
    insp_totals: list[int] = []
    frontier: dict[str, list[float]] = {name: [] for name in ("K1_lme", "K2_lme", "K4_lme", "K8_lme", "K8_max")}
    frontier_mrgs: dict[str, list[float]] = {name: [] for name in frontier}
    recorded_pages: dict[str, tuple[tuple[int, ...], ...]] = {}
    captured_q: list[torch.Tensor] = []
    hook = None
    if measure_exhaustive and hasattr(model.reader, "q_bucket"):
        hook = model.reader.q_bucket.register_forward_pre_hook(lambda _, args: captured_q.append(args[0].detach()))

    tau = float(model.reader._page_tau().item())
    k_cfg = model.cfg.page_directory_num_prototypes
    fp32_equiv_max_diff = 0.0
    fp32_equiv_checks = 0
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for s in samples:
                captured_q.clear()
                records = s.memory.records
                live_phys = [i for i, r in enumerate(records)
                             if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor")]
                pages = tuple(model.reader._partition_live_terminals(
                    live_phys, 8, s, ablation, False, True, records, page_layout=page_layout,
                ))
                recorded_pages[s.family_id] = pages
                if expected_pages_map is not None:
                    assert pages == expected_pages_map[s.family_id], (
                        f"Page mismatch on {pname} {page_layout} {ablation} for {s.family_id}"
                    )

                dev_s = to_device(s, device)
                out = model.forward_sample(dev_s, ablation=ablation, page_layout=page_layout)
                mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                ok = out.logits[mask].argmax(-1).tolist() == dev_s.target_ids[mask].tolist()
                em_hits += ok
                mem = dev_s.memory
                insp_totals.append(int(out.extras.get("inspected_headers_total", 0)))
                valid_b, valid_t = set(mem.valid_binding_ids), set(mem.valid_terminal_ids)
                if valid_b and out.extras.get("genuine_binding_active", True):
                    b_tot += 1
                    if out.selected_binding_idx is not None and records[out.selected_binding_idx].record_id in valid_b:
                        b_hits += 1
                bkt_ok = None
                if valid_t and "bucket_index" in out.extras:
                    bkt_tot += 1
                    p2_idx = out.extras["pass2_indices"]
                    if "forced_bucket_index" in out.extras:
                        bkt_ok = (out.extras["bucket_index"] == out.extras["forced_bucket_index"])
                    else:
                        bkt_ok = any(records[i].record_id in valid_t for i in p2_idx)
                    if bkt_ok:
                        bkt_hits += 1
                    if measure_exhaustive and captured_q and len(live_phys) == 16:
                        gold_pos = [j for j, i in enumerate(live_phys) if records[i].record_id in valid_t]
                        if len(gold_pos) == 1:
                            t_pos = gold_pos[0]
                            q_nat = captured_q[0].float()
                            margins = model.reader._exhaustive_margins(
                                live_phys, t_pos, records, model.backbone.embedding, q_nat, 8,
                                family_id=s.family_id,
                            )
                            exh_accs.append(float((margins > 0).float().mean().item()))
                            exh_mrgs.append(float(margins.mean().item()))

                            # Real-checkpoint FP32 scoring equivalence check on first 8 samples of f1_std_d1/d2
                            if fp32_equiv_checks < 8:
                                with torch.autocast(device.type, enabled=False):
                                    live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(s.family_id, records[i]))
                                    t_canon = live_canon.index(live_phys[t_pos])
                                    for r_idx in (0, 17, 1000, 3217, 6434):
                                        row_signs = S[r_idx]
                                        epages = [
                                            tuple(live_canon[j] for j in range(16) if row_signs[j].item() > 0),
                                            tuple(live_canon[j] for j in range(16) if row_signs[j].item() < 0),
                                        ]
                                        esum = model.reader._build_page_summaries(
                                            epages, records, model.backbone.embedding, family_id=s.family_id,
                                        )
                                        elogits = model.reader._score_pages(esum, q_nat)
                                        emarg = float((row_signs[t_canon] * (elogits[0] - elogits[1])).item())
                                        diff = abs(emarg - float(margins[r_idx].item()))
                                        if diff > fp32_equiv_max_diff:
                                            fp32_equiv_max_diff = diff
                                fp32_equiv_checks += 1

                            # Compression frontier rescore of v4 q_nat across K=1,2,4,8_lme,8_max
                            live_canon = sorted(live_phys, key=lambda i: _proto_sort_key(s.family_id, records[i]))
                            t_canon = live_canon.index(live_phys[t_pos])
                            key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_canon], device=device)
                            with torch.autocast(device.type, enabled=False):
                                E = F.normalize(model.reader.page_key(model.backbone.embedding(key_ids)).float(), dim=-1)
                                u = F.normalize(model.reader.q_bucket(q_nat).float(), dim=-1)
                                z = E @ u
                                sing_tot += 1
                                if int(z.argmax().item()) == t_canon:
                                    sing_hits += 1
                                if idx_map is not None and S is not None:
                                    for fname, fk, fmode in (
                                        ("K1_lme", 1, "lme"),
                                        ("K2_lme", 2, "lme"),
                                        ("K4_lme", 4, "lme"),
                                        ("K8_lme", 8, "lme"),
                                        ("K8_max", 8, "max"),
                                    ):
                                        g = 8 // fk
                                        ps = (tau / math.sqrt(g)) * z[idx_map[fk]].sum(dim=-1)
                                        pl = ps.amax(dim=-1) if fmode == "max" else (torch.logsumexp(ps, dim=-1) - math.log(fk))
                                        fm = S[:, t_canon] * (pl[:, 0] - pl[:, 1])
                                        frontier[fname].append(float((fm > 0).float().mean().item()))
                                        frontier_mrgs[fname].append(float(fm.mean().item()))
                if valid_t:
                    t_tot += 1
                    t_ok = any(records[i].record_id in valid_t for i in out.selected_terminal_indices)
                    t_hits += t_ok
                    if bkt_ok is True and t_ok:
                        t_given_bkt += 1
    finally:
        if hook is not None:
            hook.remove()

    row = {
        "n": len(samples), "em_acc": _rate(em_hits, len(samples)),
        "bHit": _rate(b_hits, b_tot), "bkt_acc": _rate(bkt_hits, bkt_tot),
        "tHit": _rate(t_hits, t_tot), "t_given_bkt": _rate(t_given_bkt, bkt_hits),
        "insp_mean": _mean([float(x) for x in insp_totals]),
        "num_prototypes": k_cfg,
    }
    if exh_accs:
        row.update(
            exhaustive_6435_acc=_mean(exh_accs),
            exhaustive_signed_margin=_quantiles(exh_mrgs),
            singleton_top1_acc=_rate(sing_hits, sing_tot),
            exhaustive_n=len(exh_accs),
            fp32_equiv_checks=fp32_equiv_checks,
            fp32_equiv_max_abs_diff=fp32_equiv_max_diff,
            frontier={
                fname: {
                    "exhaustive_6435_acc": _mean(frontier[fname]),
                    "signed_margin_mean": _mean(frontier_mrgs[fname]),
                }
                for fname in frontier
            },
        )
    return row, recorded_pages


@torch.inference_mode()
def probe_m7_random_balanced(model, fams: list[int], cs: int, device: torch.device) -> dict:
    k = model.cfg.page_directory_num_prototypes
    within_ok = within_n = cross_ok = cross_n = overall_ok = 0
    within_proto_ok = within_proto_n = cross_proto_same_pg_ok = cross_proto_same_pg_n = 0
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for fi in fams:
            s0 = make_f2_sample(DEV_SEED, split="dev", condition="M7", family_index=fi, chunk_size=cs)
            s1 = counterfactual(s0)
            r0, r1 = s0.memory.records, s1.memory.records
            p0 = model.reader._partition_live_terminals(list(range(16)), 8, s0, None, False, True, r0, page_layout="random_balanced")
            p1 = model.reader._partition_live_terminals(list(range(16)), 8, s1, None, False, True, r1, page_layout="random_balanced")
            assert p0 == p1, ("M7 twins must share physical page assignment!", fi, p0, p1)
            g0 = _proto_record_id_groups(p0, r0, s0.family_id, k)
            g1 = _proto_record_id_groups(p1, r1, s1.family_id, k)
            assert g0 == g1, ("M7 twins must share K=4 prototype pairs!", fi, g0, g1)

            t0 = next(i for i, r in enumerate(r0) if r.record_id in s0.memory.valid_terminal_ids)
            t1 = next(i for i, r in enumerate(r1) if r.record_id in s1.memory.valid_terminal_ids)
            rid0, rid1 = r0[t0].record_id, r1[t1].record_id
            pg0 = 0 if t0 in p0[0] else 1
            pg1 = 0 if t1 in p1[0] else 1

            d0, d1 = to_device(s0, device), to_device(s1, device)
            o0 = model.forward_sample(d0, page_layout="random_balanced")
            o1 = model.forward_sample(d1, page_layout="random_balanced")
            m0, m1 = d0.answer_mask & d0.target_ids.ne(-100), d1.answer_mask & d1.target_ids.ne(-100)
            pred0, gold0 = o0.logits[m0].argmax(-1).tolist(), d0.target_ids[m0].tolist()
            pred1, gold1 = o1.logits[m1].argmax(-1).tolist(), d1.target_ids[m1].tolist()
            ok = (pred0 == gold0) and (pred0 != pred1) and (pred1 == list(s0.meta["cf_answer_ids"]))
            overall_ok += ok
            if pg0 == pg1:
                within_n += 1
                within_ok += ok
                pr0 = next(j for j, grp in enumerate(g0[pg0]) if rid0 in grp)
                pr1 = next(j for j, grp in enumerate(g0[pg0]) if rid1 in grp)
                if pr0 == pr1:
                    within_proto_n += 1
                    within_proto_ok += ok
                else:
                    cross_proto_same_pg_n += 1
                    cross_proto_same_pg_ok += ok
            else:
                cross_n += 1
                cross_ok += ok
    return {
        "n": len(fams), "overall_acc": _rate(overall_ok, len(fams)),
        "within_page_n": within_n, "within_page_acc": _rate(within_ok, within_n),
        "cross_page_n": cross_n, "cross_page_acc": _rate(cross_ok, cross_n),
        "within_proto_n": within_proto_n, "within_proto_acc": _rate(within_proto_ok, within_proto_n),
        "cross_proto_same_page_n": cross_proto_same_pg_n,
        "cross_proto_same_page_acc": _rate(cross_proto_same_pg_ok, cross_proto_same_pg_n),
        "matched_pages_and_protos_verified": True,
    }


def make_fixed_order_four_premise(
    seed: int, fi: int, clauses: tuple[tuple[str, str], tuple[str, str]],
    revoked: tuple[str, str], order_mode: str, cs: int,
):
    """Hold flattened premise order fixed; vary only group assignments & revocations."""
    rng = random.Random(f"4prem_fixed:{seed}:{fi}")
    base_names = ["A", "B", "D", "E"]
    all_names = [*base_names, "C"]
    node_id = dict(zip(all_names, rng.sample(range(32, 128), 5)))
    code = dict(zip(all_names, rng.sample(range(256, 496), 5)))
    scope = rng.randrange(16, 24)
    g1, g2 = rng.sample(range(128, 256), 2)
    # Fixed deterministic record order for fair comparison across partitions.
    rec_names = list(all_names)
    revoked_set = set(revoked)
    c_alive = any(all(p not in revoked_set for p in cl) for cl in clauses)
    live = ({n for n in base_names if n not in revoked_set} | ({"C"} if c_alive else set()))

    # Build group assignment lookup for each premise.
    grp_of = {p: g1 for p in clauses[0]}
    grp_of.update({p: g2 for p in clauses[1]})
    if order_mode == "contiguous":
        premise_order = ("A", "B", "D", "E")
    elif order_mode == "interleaved":
        premise_order = ("A", "D", "B", "E")
    else:
        raise ValueError(order_mode)

    records = []
    for name in rec_names:
        hdr = [scope, node_id[name], node_id[name], 25]
        if name != "C":
            hdr.append(ROOT)
            if name in revoked_set:
                hdr.append(REVOKE)
        else:
            hdr.append(PROOF)
            for p in premise_order:
                hdr.extend((EDGE, node_id[p], grp_of[p]))
        records.append(StructuredRecord(
            record_id=name, role="terminal", canonical_role="value",
            scope_id=str(scope), entity_id=name, relation="value", epoch=1,
            physical_pos=len(records), binding_key=name, header_token_ids=tuple(hdr),
            payload_token_ids=(code[name],), support_node=name, is_valid_gt=(name in live),
            is_binding_header=True, is_terminal_record=True,
        ))
    targets = ("C",) if c_alive else ()
    ans = (code["C"],) if targets else (ABSTAIN_ID,)
    mem = MemoryContext(
        records=tuple(records), graph=None, eligible_mask=(True,) * len(records),
        valid_binding_ids=targets, valid_terminal_ids=targets,
        valid_paths=(("C", "C"),) if targets else (),
    )
    return make_sample("f3_atms", f"4prem_fix_{fi:04d}", mem, (scope, node_id["C"]), ans, chunk_size=cs,
                       meta={"case": "four_premise_fixed", "alive": c_alive, "tier": "learned"})


@torch.inference_mode()
def probe_fixed_order_four_premise(model, fams: list[int], cs: int, device: torch.device) -> dict:
    """Turn-5 frozen zero-shot diagnostic: 3 partitions x 6 two-revocations x 2 orders."""
    partitions = (
        ("AB|DE", (("A", "B"), ("D", "E"))),
        ("AD|BE", (("A", "D"), ("B", "E"))),
        ("AE|BD", (("A", "E"), ("B", "D"))),
    )
    revocations = list(combinations(("A", "B", "D", "E"), 2))
    pos_hits = pos_n = neg_hits = neg_n = 0
    by_order = {"contiguous": {"pos_h": 0, "pos_n": 0, "neg_h": 0, "neg_n": 0},
                "interleaved": {"pos_h": 0, "pos_n": 0, "neg_h": 0, "neg_n": 0}}
    by_part = {pname: {"pos_h": 0, "pos_n": 0, "neg_h": 0, "neg_n": 0} for pname, _ in partitions}
    vC_pos: list[float] = []
    vC_neg: list[float] = []

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for fi in fams[:N_4PREM_FAMILIES]:
            for order_mode in ("contiguous", "interleaved"):
                for pname, clauses in partitions:
                    for rev in revocations:
                        s = make_fixed_order_four_premise(DEV_SEED, fi, clauses, rev, order_mode, cs)
                        alive = bool(s.meta["alive"])
                        dev_s = to_device(s, device)
                        out = model.forward_sample(dev_s)
                        mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                        ok = out.logits[mask].argmax(-1).tolist() == dev_s.target_ids[mask].tolist()
                        if alive:
                            pos_hits += ok
                            pos_n += 1
                            by_order[order_mode]["pos_h"] += ok
                            by_order[order_mode]["pos_n"] += 1
                            by_part[pname]["pos_h"] += ok
                            by_part[pname]["pos_n"] += 1
                        else:
                            neg_hits += ok
                            neg_n += 1
                            by_order[order_mode]["neg_h"] += ok
                            by_order[order_mode]["neg_n"] += 1
                            by_part[pname]["neg_h"] += ok
                            by_part[pname]["neg_n"] += 1
                        insp = out.extras.get("inspected_header_indices", ())
                        if out.valid_logits is not None and out.valid_logits.numel() == len(insp):
                            for idx_r, p in zip(insp, out.valid_logits.float().sigmoid().cpu().tolist()):
                                if dev_s.memory.records[idx_r].record_id == "C":
                                    (vC_pos if alive else vC_neg).append(p)

    return {
        "n_families": min(N_4PREM_FAMILIES, len(fams)),
        "pos_n": pos_n, "pos_acc": _rate(pos_hits, pos_n),
        "neg_n": neg_n, "neg_acc": _rate(neg_hits, neg_n),
        "balanced_acc": round(0.5 * ((pos_hits / pos_n) + (neg_hits / neg_n)), 6),
        "vC_pos_mean": _mean(vC_pos), "vC_neg_mean": _mean(vC_neg),
        "by_order": {
            k: {"pos_acc": _rate(v["pos_h"], v["pos_n"]), "neg_acc": _rate(v["neg_h"], v["neg_n"]),
                "pos_n": v["pos_n"], "neg_n": v["neg_n"]}
            for k, v in by_order.items()
        },
        "by_partition": {
            k: {"pos_acc": _rate(v["pos_h"], v["pos_n"]), "neg_acc": _rate(v["neg_h"], v["neg_n"]),
                "pos_n": v["pos_n"], "neg_n": v["neg_n"]}
            for k, v in by_part.items()
        },
    }


@torch.inference_mode()
def probe_conflicting_scopes(model, fams: list[int], cs: int, device: torch.device) -> dict:
    def eval_mode(mode: str) -> dict:
        hits = {1: 0, 2: 0}
        wrong_rec = {1: 0, 2: 0}
        abstain = {1: 0, 2: 0}
        paired = 0
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for fi in fams:
                s1_base = make_f3_sample(DEV_SEED, split="dev", family_index=fi, case="conflicting_scopes", step=1, tier="learned", chunk_size=cs)
                s2_base = make_f3_sample(DEV_SEED, split="dev", family_index=fi, case="conflicting_scopes", step=2, tier="learned", chunk_size=cs)
                pair_ok = True
                for st, s in ((1, s1_base), (2, s2_base)):
                    if mode == "dup_id_swap":
                        recs = list(s.memory.records)
                        ic = next(i for i, r in enumerate(recs) if r.record_id == "C")
                        ix = next(i for i, r in enumerate(recs) if r.record_id == "X")
                        hc, hx = list(recs[ic].header_token_ids), list(recs[ix].header_token_ids)
                        hc[2], hx[2] = hx[2], hc[2]
                        recs[ic] = replace(recs[ic], header_token_ids=tuple(hc))
                        recs[ix] = replace(recs[ix], header_token_ids=tuple(hx))
                        s = replace(s, memory=replace(s.memory, records=tuple(recs)))
                    elif mode == "fixed_record_switch" and st == 2:
                        q2 = tuple(s2_base.input_ids[0, s2_base.memory.query_start_idx:].tolist())
                        q2_tok = q2[1:3]
                        ans2 = tuple(s2_base.target_ids[s2_base.answer_mask & s2_base.target_ids.ne(-100)].tolist())
                        s = make_sample(
                            "f3_atms", s1_base.family_id,
                            replace(s1_base.memory, valid_binding_ids=("X",), valid_terminal_ids=("X",), valid_paths=(("X", "X"),)),
                            q2_tok, ans2, chunk_size=cs, meta=s2_base.meta,
                        )
                    dev_s = to_device(s, device)
                    out = model.forward_sample(dev_s)
                    mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                    pred = out.logits[mask].argmax(-1).tolist()
                    gold = dev_s.target_ids[mask].tolist()
                    ok = pred == gold
                    hits[st] += ok
                    pair_ok &= ok
                    if not ok:
                        if pred == [ABSTAIN_ID] or not out.selected_terminal_indices:
                            abstain[st] += 1
                        else:
                            wrong_rec[st] += 1
                paired += pair_ok
        n = len(fams)
        return {
            "n": n, "s1_acc": _rate(hits[1], n), "s2_acc": _rate(hits[2], n),
            "paired_acc": _rate(paired, n),
            "s1_wrong_rec_rate": _rate(wrong_rec[1], n), "s1_abstain_rate": _rate(abstain[1], n),
            "s2_wrong_rec_rate": _rate(wrong_rec[2], n), "s2_abstain_rate": _rate(abstain[2], n),
        }
    return {m: eval_mode(m) for m in ("standard", "dup_id_swap", "fixed_record_switch")}


@torch.inference_mode()
def probe_fp32_aliasing_and_sole_auth(model, fams: list[int], cs: int, device: torch.device) -> dict:
    samples = [
        make_f3_sample(DEV_SEED, split="dev", family_index=fi, case="aliasing", step=st, tier="learned", chunk_size=cs)
        for fi in fams for st in (1, 2)
    ]
    bat = model.forward_eval_batch(samples, [(None, None)])
    s_hits, b_hits = {1: set(), 2: set()}, {1: set(), 2: set()}
    mismatches = 0
    for idx, s in enumerate(samples):
        fi = int(s.family_id.split("_")[-1])
        st = s.meta["step"]
        dev_s = to_device(s, device)
        out = model.forward_sample(dev_s)
        mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
        sp = out.logits[mask].argmax(-1).tolist()
        gold = dev_s.target_ids[mask].tolist()
        bp = bat[idx, 0][0]
        if sp != bp:
            mismatches += 1
        if sp == gold:
            s_hits[st].add(fi)
        if bp == gold:
            b_hits[st].add(fi)

    sole_hits = sole_tot = 0
    for fi in fams:
        for case, ns in F3_STEPS.items():
            for st in range(1, ns + 1):
                s = make_f3_sample(DEV_SEED, split="dev", family_index=fi, case=case, step=st, tier="typed", chunk_size=cs)
                auth = [i for i, r in enumerate(s.memory.records)
                        if s.memory.eligible_mask[i] and r.scope_id == s.memory.query_scope_id and r.entity_id == s.memory.query_entity_id]
                if len(auth) == 1:
                    sole_tot += 1
                    dev_s = to_device(s, device)
                    o = model.forward_sample(dev_s, ablation="oracle_route")
                    m = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                    if o.logits[m].argmax(-1).tolist() == dev_s.target_ids[m].tolist():
                        sole_hits += 1
    return {
        "fp32_aliasing_replay": {
            "n_events": len(samples), "single_vs_batched_mismatches": mismatches,
            "single_paired_acc": _rate(len(s_hits[1] & s_hits[2]), len(fams)),
            "batched_paired_acc": _rate(len(b_hits[1] & b_hits[2]), len(fams)),
            "single_s1_acc": _rate(len(s_hits[1]), len(fams)),
            "single_s2_acc": _rate(len(s_hits[2]), len(fams)),
        },
        "sole_host_authorized_diagnostic": {"n": sole_tot, "em_hits": sole_hits, "em_acc": _rate(sole_hits, sole_tot)},
    }


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**st["cfg"])
    assert cfg.page_directory_num_prototypes == 4, cfg
    model = build_model("c4_rtr", cfg)
    model.load_state_dict(st.pop("model"))
    model.to(device).eval()

    fams = list(family_indices("dev", N_FAMILIES))
    cs = cfg.chunk_size
    f1_d1 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams]
    f1_d2 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams]
    f1_all = generate_f1_eval_set("dev", N_FAMILIES, cfg, DEV_SEED)
    f1_std = [s for s in f1_all if s.meta["layout"] == "std"]
    f1_reord = [s for s in f1_all if s.meta["layout"] == "reord"]
    f1_iso = [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams]
    f2_m4 = [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams]

    S = _balanced_sign_matrix(8, device)
    idx_map = {k: _build_proto_indices(8, k, device) for k in (1, 2, 4, 8)}

    parity = verify_std_reord_membership_parity(model, f1_std, f1_reord, cfg.page_directory_num_prototypes)
    print(f"  STD/REORD MEMBERSHIP PARITY: {parity}", flush=True)

    layouts = {}
    for lname in ("sorted", "random_balanced", "rank_stratified"):
        lres = {}
        iso_pages = None
        for pname, samps, meas in (
            ("f1_std_d1", f1_d1, lname == "sorted"),
            ("f1_std_d2", f1_d2, lname == "sorted"),
            ("f1_std", f1_std, False),
            ("f1_reord", f1_reord, False),
            ("f1_isolated", f1_iso, lname == "sorted"),
            ("f2_M4", f2_m4, lname == "sorted"),
        ):
            row, pmap = probe_layout(
                model, pname, samps, device, page_layout=lname,
                measure_exhaustive=meas, idx_map=idx_map, S=S,
            )
            lres[pname] = row
            if pname == "f1_isolated":
                iso_pages = pmap
            print(f"  c4_rtr [{lname:15s}] {pname:11s} | em={row['em_acc']:.3f} bkt={row['bkt_acc']} t|bkt={row['t_given_bkt']} exh={row.get('exhaustive_6435_acc')} sing={row.get('singleton_top1_acc')}", flush=True)
        nb_row, _ = probe_layout(
            model, "f1_isolated_no_binding", f1_iso, device, page_layout=lname,
            ablation="no_binding", expected_pages_map=iso_pages,
        )
        lres["f1_isolated_no_binding"] = nb_row
        print(f"  c4_rtr [{lname:15s}] iso_nb      | em={nb_row['em_acc']:.3f} bkt={nb_row['bkt_acc']} (exact shared pages verified!)", flush=True)
        layouts[lname] = lres

    gold_page_sorted = {
        k: probe_layout(model, k, s, device, page_layout="sorted", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    gold_page_random = {
        k: probe_layout(model, k, s, device, page_layout="random_balanced", ablation="force_gold_page_only")[0]
        for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))
    }
    m7_rand = probe_m7_random_balanced(model, fams, cs, device)
    conf = probe_conflicting_scopes(model, fams, cs, device)
    fp32_sole = probe_fp32_aliasing_and_sole_auth(model, fams, cs, device)
    four_prem_fixed = probe_fixed_order_four_premise(model, fams, cs, device)

    print(f"  GOLD_PG sorted: d1={gold_page_sorted['f1_std_d1']['em_acc']:.3f} d2={gold_page_sorted['f1_std_d2']['em_acc']:.3f} | rand: d1={gold_page_random['f1_std_d1']['em_acc']:.3f} d2={gold_page_random['f1_std_d2']['em_acc']:.3f}", flush=True)
    print(f"  M7_RAND_BAL: {m7_rand}", flush=True)
    print(f"  CONF_SCOPE: {conf}", flush=True)
    print(f"  FP32_ALIAS: {fp32_sole['fp32_aliasing_replay']} | SOLE_AUTH: {fp32_sole['sole_host_authorized_diagnostic']}", flush=True)
    print(f"  4-PREM FIXED-ORDER: {four_prem_fixed}", flush=True)

    wall = time.perf_counter() - t0
    payload = {
        "source_ckpt": str(CKPT_PATH),
        "step": st["step"],
        "tau": round(float(model.reader._page_tau().item()), 6),
        "num_prototypes": cfg.page_directory_num_prototypes,
        "dev_seed": DEV_SEED,
        "split": "dev",
        "n_families": N_FAMILIES,
        "probe_wall_sec": round(wall, 3),
        "std_reord_membership_parity": parity,
        "layouts": layouts,
        "gold_page_sorted": gold_page_sorted,
        "gold_page_random": gold_page_random,
        "m7_random_balanced": m7_rand,
        "conflicting_scopes": conf,
        **fp32_sole,
        "four_premise_fixed_order": four_prem_fixed,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
