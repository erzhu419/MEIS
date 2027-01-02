"""Read-only comprehensive Turn-4 forensic diagnostics probe for Week-1b-v3.

Covers ALL Turn-4 required probes on 128 dev families (split="dev", seed=202702):
  1. End-to-end 3-layout evaluation (c4_rtr): sorted, random_balanced_pages,
     rank_stratified_pages across f1_std_d1/d2, official f1_std/f1_reord, f1_isolated
     (+ no_binding), f2_M4, and physical-matched f2_M7 (within-page vs cross-page).
     Also logs exhaustive 6,435-partition mean accuracy, signed gold margin, singleton
     top-1 accuracy (all from committed natural conditional query!), and
     force_gold_page_only / force_gold_page_only_random.
  2. 4-premise aliasing anti-shortcut diagnostic (c4_rtr & direct_ptr):
     C1 = (A ^ D) v (B ^ E) = 1 vs C2 = (A ^ B) v (D ^ E) = 0 (A,D revoked; B,E live;
     every group ID appears twice in both).
  3. Conflicting-scope causal diagnostics (V3-B, c4_rtr & direct_ptr):
     standard paired, duplicate-ID swap (swap header[2] between C and X), and
     fixed-record scope switch, separating wrong-record vs abstention.
  4. Row-level FP32 replay check (batched vs single-sample on learned aliasing)
     plus sole-host-authorized typed diagnostic.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from meis_v5.arms import build_model
from meis_v5.benchmarks import family_indices, make_sample
from meis_v5.benchmarks.f1_binding import generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample
from meis_v5.benchmarks.f2_interference import make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import (
    ABSTAIN_ID, EDGE, F3_STEPS, PROOF, REVOKE, ROOT, make_f3_sample,
)
from meis_v5.config import ModelConfig
from meis_v5.contracts import ATMSGraphSpec, MemoryContext, StructuredRecord
from meis_v5.eval_regime_s import counterfactual, to_device

DEV_SEED = 202702
N_FAMILIES = 128
CKPT_ROOT = Path("/home/erzhu419/mine_code/MEIS_v5/ckpts_w1b_v3")
OUT_PATH = Path("/home/erzhu419/mine_code/MEIS_v5/results_w1b_v3/04_w1b_v3_forensics.json")
READER_ARMS = ("c4_rtr", "direct_ptr")


def _rate(h: int, n: int) -> float | None:
    return round(h / n, 6) if n else None


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 6) if xs else None


@torch.inference_mode()
def probe_layout(model, pname: str, samples: list, device: torch.device,
                 ablation: str | None = None, *, measure_exhaustive: bool = False) -> dict:
    opts = {"ablation": ablation} if ablation is not None else {}
    em_hits = b_hits = b_tot = bkt_hits = bkt_tot = t_hits = t_tot = t_given_bkt = 0
    exh_accs: list[float] = []
    exh_mrgs: list[float] = []
    sing_hits = sing_tot = 0
    insp_totals: list[int] = []
    captured_q: list[torch.Tensor] = []
    hook = None
    if measure_exhaustive and hasattr(model.reader, "q_bucket"):
        def _cap(_, args):
            captured_q.append(args[0].detach())
        hook = model.reader.q_bucket.register_forward_pre_hook(_cap)

    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for s in samples:
                captured_q.clear()
                dev_s = to_device(s, device)
                out = model.forward_sample(dev_s, **opts)
                mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                ok = out.logits[mask].argmax(-1).tolist() == dev_s.target_ids[mask].tolist()
                em_hits += ok
                mem = dev_s.memory
                records = mem.records
                insp_totals.append(int(out.extras.get("inspected_headers_total", 0)))
                valid_b, valid_t = set(mem.valid_binding_ids), set(mem.valid_terminal_ids)
                if valid_b:
                    b_tot += 1
                    if out.selected_binding_idx is not None and records[out.selected_binding_idx].record_id in valid_b:
                        b_hits += 1
                bkt_ok = None
                if valid_t and "bucket_index" in out.extras:
                    bkt_tot += 1
                    p2_idx = out.extras["pass2_indices"]
                    if "forced_bucket_index" in out.extras:
                        # Compare natural bucket_index against the forced gold page.
                        bkt_ok = (out.extras["bucket_index"] == out.extras["forced_bucket_index"])
                    else:
                        bkt_ok = any(records[i].record_id in valid_t for i in p2_idx)
                    if bkt_ok:
                        bkt_hits += 1
                    if measure_exhaustive and captured_q:
                        live_phys = [i for i, r in enumerate(records)
                                     if r.is_terminal_record or r.role in ("terminal", "neutral", "distractor")]
                        gold_pos = [j for j, i in enumerate(live_phys) if records[i].record_id in valid_t]
                        if len(live_phys) == 16 and len(gold_pos) == 1:
                            t_pos = gold_pos[0]
                            q_nat = captured_q[0].float()
                            margins = model.reader._exhaustive_margins(
                                live_phys, t_pos, records, model.backbone.embedding, q_nat, 8,
                            )
                            exh_accs.append(float((margins > 0).float().mean().item()))
                            exh_mrgs.append(float(margins.mean().item()))
                            key_ids = torch.tensor([records[i].header_token_ids[-1] for i in live_phys], device=device)
                            with torch.autocast(device.type, enabled=False):
                                E = torch.nn.functional.normalize(model.reader.page_key(model.backbone.embedding(key_ids)).float(), dim=-1)
                                u = torch.nn.functional.normalize(model.reader.q_bucket(q_nat).float(), dim=-1)
                                z = E @ u
                            sing_tot += 1
                            if int(z.argmax().item()) == t_pos:
                                sing_hits += 1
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
    }
    if exh_accs:
        row.update(
            exhaustive_6435_acc=_mean(exh_accs),
            exhaustive_signed_margin=_mean(exh_mrgs),
            singleton_top1_acc=_rate(sing_hits, sing_tot),
            exhaustive_n=len(exh_accs),
        )
    return row


@torch.inference_mode()
def probe_m7_random_balanced(model, fams: list[int], cs: int, device: torch.device) -> dict:
    within_ok = within_n = cross_ok = cross_n = overall_ok = 0
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for fi in fams:
            s0 = make_f2_sample(DEV_SEED, split="dev", condition="M7", family_index=fi, chunk_size=cs)
            s1 = counterfactual(s0)
            r0, r1 = s0.memory.records, s1.memory.records
            p0 = model.reader._partition_live_terminals(list(range(16)), 8, s0, "random_balanced_pages", False, True, r0)
            p1 = model.reader._partition_live_terminals(list(range(16)), 8, s1, "random_balanced_pages", False, True, r1)
            assert p0 == p1, ("M7 twins must share physical page assignment!", fi, p0, p1)
            t0 = next(i for i, r in enumerate(r0) if r.record_id in s0.memory.valid_terminal_ids)
            t1 = next(i for i, r in enumerate(r1) if r.record_id in s1.memory.valid_terminal_ids)
            pg0 = 0 if t0 in p0[0] else 1
            pg1 = 0 if t1 in p1[0] else 1
            d0, d1 = to_device(s0, device), to_device(s1, device)
            o0 = model.forward_sample(d0, ablation="random_balanced_pages")
            o1 = model.forward_sample(d1, ablation="random_balanced_pages")
            m0, m1 = d0.answer_mask & d0.target_ids.ne(-100), d1.answer_mask & d1.target_ids.ne(-100)
            pred0, gold0 = o0.logits[m0].argmax(-1).tolist(), d0.target_ids[m0].tolist()
            pred1, gold1 = o1.logits[m1].argmax(-1).tolist(), d1.target_ids[m1].tolist()
            ok = (pred0 == gold0) and (pred0 != pred1) and (pred1 == list(s0.meta["cf_answer_ids"]))
            overall_ok += ok
            if pg0 == pg1:
                within_n += 1
                within_ok += ok
            else:
                cross_n += 1
                cross_ok += ok
    return {
        "n": len(fams), "overall_acc": _rate(overall_ok, len(fams)),
        "within_page_n": within_n, "within_page_acc": _rate(within_ok, within_n),
        "cross_page_n": cross_n, "cross_page_acc": _rate(cross_ok, cross_n),
    }


def make_four_premise_sample(seed: int, fi: int, variant: str, cs: int):
    """C1=(A&D)v(B&E)=1 vs C2=(A&B)v(D&E)=0; A,D revoked, B,E live; every group appears twice."""
    rng = random.Random(f"4prem:{seed}:{fi}")
    names = ["A", "B", "D", "E", "C"]
    node_id = dict(zip(names, rng.sample(range(32, 128), 5)))
    code = dict(zip(names, rng.sample(range(256, 496), 5)))
    scope = rng.randrange(16, 24)
    g1, g2 = rng.sample(range(128, 256), 2)
    rng.shuffle(names)
    clauses = (("A", "D"), ("B", "E")) if variant == "C1" else (("A", "B"), ("D", "E"))
    revoked = ("A", "D")
    live = {"B", "E", "C"} if variant == "C1" else {"B", "E"}
    records = []
    for name in names:
        hdr = [scope, node_id[name], node_id[name], 25]
        if name != "C":
            hdr.append(ROOT)
            if name in revoked:
                hdr.append(REVOKE)
        else:
            hdr.append(PROOF)
            items = [(p, g1 if ci == 0 else g2) for ci, cl in enumerate(clauses) for p in cl]
            rng.shuffle(items)
            for p, g in items:
                hdr.extend((EDGE, node_id[p], g))
            # Verify balanced group multiplicity: each group appears exactly twice.
            assert Counter(g for _, g in items) == {g1: 2, g2: 2}
        records.append(StructuredRecord(
            record_id=name, role="terminal", canonical_role="value",
            scope_id=str(scope), entity_id=name, relation="value", epoch=1,
            physical_pos=len(records), binding_key=name, header_token_ids=tuple(hdr),
            payload_token_ids=(code[name],), support_node=name, is_valid_gt=(name in live),
            is_binding_header=True, is_terminal_record=True,
        ))
    targets = ("C",) if variant == "C1" else ()
    ans = (code["C"],) if targets else (ABSTAIN_ID,)
    mem = MemoryContext(
        records=tuple(records), graph=None, eligible_mask=(True,) * len(records),
        valid_binding_ids=targets, valid_terminal_ids=targets,
        valid_paths=(("C", "C"),) if targets else (),
    )
    return make_sample("f3_atms", f"4prem_{fi:04d}", mem, (scope, node_id["C"]), ans, chunk_size=cs,
                       meta={"case": "four_premise", "variant": variant, "tier": "learned"})


@torch.inference_mode()
def probe_four_premise(model, fams: list[int], cs: int, device: torch.device) -> dict:
    hits = {"C1": 0, "C2": 0}
    nulls = {"C1": 0, "C2": 0}
    vC = {"C1": [], "C2": []}
    paired = 0
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for fi in fams:
            pair_ok = True
            for var in ("C1", "C2"):
                s = make_four_premise_sample(DEV_SEED, fi, var, cs)
                dev_s = to_device(s, device)
                out = model.forward_sample(dev_s)
                mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
                ok = out.logits[mask].argmax(-1).tolist() == dev_s.target_ids[mask].tolist()
                hits[var] += ok
                pair_ok &= ok
                nulls[var] += (not out.selected_terminal_indices)
                insp = out.extras.get("inspected_header_indices", ())
                if out.valid_logits is not None and out.valid_logits.numel() == len(insp):
                    for idx_r, p in zip(insp, out.valid_logits.float().sigmoid().cpu().tolist()):
                        if dev_s.memory.records[idx_r].record_id == "C":
                            vC[var].append(p)
            paired += pair_ok
    n = len(fams)
    return {
        "n": n, "c1_acc": _rate(hits["C1"], n), "c2_acc": _rate(hits["C2"], n),
        "paired_acc": _rate(paired, n), "c1_null_rate": _rate(nulls["C1"], n),
        "c2_null_rate": _rate(nulls["C2"], n),
        "vC_c1": _mean(vC["C1"]), "vC_c2": _mean(vC["C2"]),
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
                        # Reuse s1's exact record objects; switch only the query scope token.
                        q2 = tuple(s2_base.input_ids[0, s2_base.memory.query_start_idx:].tolist())
                        q2_tok = q2[1:3]
                        ans2 = tuple(s2_base.target_ids[s2_base.answer_mask & s2_base.target_ids.ne(-100)].tolist())
                        s = make_sample("f3_atms", s1_base.family_id, replace(s1_base.memory, valid_binding_ids=("X",), valid_terminal_ids=("X",), valid_paths=(("X", "X"),)), q2_tok, ans2, chunk_size=cs, meta=s2_base.meta)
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
    # Pure FP32 row-level replay comparing single-sample vs batched on learned aliasing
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

    # Sole host-authorized diagnostic on typed tier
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


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fams = list(family_indices("dev", N_FAMILIES))
    cfg = ModelConfig()
    cs = cfg.chunk_size

    f1_d1 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=1, chunk_size=cs) for i in fams]
    f1_d2 = [make_f1_sample(DEV_SEED, split="dev", family_index=i, depth=2, chunk_size=cs) for i in fams]
    f1_all = generate_f1_eval_set("dev", N_FAMILIES, cfg, DEV_SEED)
    f1_std = [s for s in f1_all if s.meta["layout"] == "std"]
    f1_reord = [s for s in f1_all if s.meta["layout"] == "reord"]
    f1_iso = [make_f1_isolated_access_sample(DEV_SEED, split="dev", family_index=i, chunk_size=cs) for i in fams]
    f2_m4 = [make_f2_sample(DEV_SEED, split="dev", condition="M4", family_index=i, chunk_size=cs) for i in fams]

    results = {}
    for arm in READER_ARMS:
        run = f"{arm}_s501"
        st = torch.load(CKPT_ROOT / run / f"{run}_final_model.pt", map_location="cpu", weights_only=True)
        model = build_model(arm, ModelConfig(**st["cfg"]))
        model.load_state_dict(st.pop("model"))
        model.to(device).eval()
        arm_res = {"step": st["step"]}

        if arm == "c4_rtr":
            layouts = {}
            for lname, abl in (("sorted", None), ("random_balanced", "random_balanced_pages"), ("rank_stratified", "rank_stratified_pages")):
                lres = {}
                for pname, samps, meas in (
                    ("f1_std_d1", f1_d1, lname == "sorted"),
                    ("f1_std_d2", f1_d2, lname == "sorted"),
                    ("f1_std", f1_std, False),
                    ("f1_reord", f1_reord, False),
                    ("f1_isolated", f1_iso, lname == "sorted"),
                    ("f2_M4", f2_m4, lname == "sorted"),
                ):
                    row = probe_layout(model, pname, samps, device, ablation=abl, measure_exhaustive=meas)
                    lres[pname] = row
                    print(f"  c4_rtr [{lname:15s}] {pname:11s} | em={row['em_acc']:.3f} bkt={row['bkt_acc']} t|bkt={row['t_given_bkt']} exh={row.get('exhaustive_6435_acc')} sing={row.get('singleton_top1_acc')}", flush=True)
                lres["f1_isolated_no_binding"] = probe_layout(model, "f1_iso_nb", f1_iso, device, ablation="no_binding") if lname == "sorted" else None
                layouts[lname] = lres
            arm_res["layouts"] = layouts
            arm_res["gold_page_sorted"] = {k: probe_layout(model, k, s, device, ablation="force_gold_page_only") for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))}
            arm_res["gold_page_random"] = {k: probe_layout(model, k, s, device, ablation="force_gold_page_only_random") for k, s in (("f1_std_d1", f1_d1), ("f1_std_d2", f1_d2), ("f1_isolated", f1_iso))}
            arm_res["m7_random_balanced"] = probe_m7_random_balanced(model, fams, cs, device)
            print(f"  c4_rtr GOLD_PG sorted: d1={arm_res['gold_page_sorted']['f1_std_d1']['em_acc']:.3f} d2={arm_res['gold_page_sorted']['f1_std_d2']['em_acc']:.3f} | rand: d1={arm_res['gold_page_random']['f1_std_d1']['em_acc']:.3f} d2={arm_res['gold_page_random']['f1_std_d2']['em_acc']:.3f}", flush=True)
            print(f"  c4_rtr M7_RAND_BAL: {arm_res['m7_random_balanced']}", flush=True)

        arm_res["four_premise_aliasing"] = probe_four_premise(model, fams, cs, device)
        print(f"  {arm:10s} 4-PREMISE: {arm_res['four_premise_aliasing']}", flush=True)
        arm_res["conflicting_scopes"] = probe_conflicting_scopes(model, fams, cs, device)
        print(f"  {arm:10s} CONF_SCOPE: {arm_res['conflicting_scopes']}", flush=True)
        arm_res.update(probe_fp32_aliasing_and_sole_auth(model, fams, cs, device))
        print(f"  {arm:10s} FP32_ALIAS: {arm_res['fp32_aliasing_replay']} | SOLE_AUTH: {arm_res['sole_host_authorized_diagnostic']}", flush=True)
        results[arm] = arm_res
        del model
        torch.cuda.empty_cache()

    wall = time.perf_counter() - t0
    payload = {"dev_seed": DEV_SEED, "split": "dev", "n_families": N_FAMILIES, "probe_wall_sec": round(wall, 3), "arms": results}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSAVED {OUT_PATH} (wall={wall:.2f}s)", flush=True)


if __name__ == "__main__":
    main()
