"""Regime S evaluation on held-out text and paired structured worlds."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.nn.functional as F

from .benchmarks.f3_atms_revision import ABSTAIN_ID
from .config import REC_VAL_ID, ModelConfig, TrainConfig
from .contracts import BatchSample, ForwardOutput

EVAL_BENCHMARK_SEED = 202601


def to_device(sample: BatchSample, device: torch.device) -> BatchSample:
    """Move tensor fields, leaving host-side records and graph metadata intact."""
    return replace(sample, **{
        key: value.to(device) for key, value in vars(sample).items()
        if isinstance(value, torch.Tensor)
    })


def counterfactual(sample: BatchSample) -> BatchSample:
    return replace(
        sample,
        input_ids=sample.input_ids if sample.cf_input_ids is None else sample.cf_input_ids,
        memory=sample.cf_memory or sample.memory,
        meta={**sample.meta, **sample.cf_memory.meta} if sample.cf_memory else sample.meta,
        cf_input_ids=None, cf_memory=None, cf_preserves_answer=False,
    )


class _Families:
    """Count a trajectory or a matched set once, requiring every decision."""

    def __init__(self):
        self.passed: dict[str, bool] = {}

    def add(self, sample: BatchSample, passed: bool):
        key = sample.family_id
        self.passed[key] = self.passed.get(key, True) and bool(passed)

    def cell(self):
        values = list(self.passed.values())
        return {"acc": mean(values) if values else None,
                "family_ids": list(self.passed), "per_family": values}


_BUCKETS = ((0, 3), (4, 7), (8, 15), (16, 31), (32, 63))


def _boundary_means(sums, counts):
    return {f"{lo}-{hi}": total / count if count else None
            for (lo, hi), total, count in zip(_BUCKETS, sums, counts)}


def _text_eval(model, mixer, cfg, device, seq_len, n_batches, *,
               offsets: dict[str, int] | None = None, forbid_wrap: bool = False):
    result = {"text_span_manifest": {}}
    totals = torch.zeros(2, len(_BUCKETS), dtype=torch.float64)
    first = None
    for split in ("fineweb_val", "wikitext103_val"):
        rows = []
        stats = torch.zeros_like(totals)
        start = (offsets or {}).get(split, 0)
        options = dict(start_offset=start, forbid_wrap=forbid_wrap) if start or forbid_wrap else {}
        batches = mixer.get_val_text_batches(split, seq_len, n_batches, **options)
        if hasattr(mixer, "val_span_manifest"):
            result["text_span_manifest"][split] = mixer.val_span_manifest(
                split, seq_len, n_batches, start_offset=start,
            )
        for i, batch in enumerate(batches):
            sample = to_device(batch, device)
            if first is None:
                first = sample
            logits = model.forward_sample(sample).logits
            losses = F.cross_entropy(
                logits.flatten(0, 1), sample.target_ids.flatten(), reduction="none",
            ).view_as(sample.target_ids)
            valid = sample.target_ids != -100
            pos = sample.boundary_pos
            if pos is None:
                pos = torch.arange(seq_len, device=device) % cfg.chunk_size
            rows.append({"family_id": batch.family_id or f"{split}_{i}",
                         "nll_sum": losses.sum().item(), "tokens": valid.sum().item()})
            for j, (lo, hi) in enumerate(_BUCKETS):
                mask = valid & (pos >= lo) & (pos <= hi)
                stats[0, j] += losses[mask].sum().item()
                stats[1, j] += mask.sum().item()
            del logits
        loss = sum(r["nll_sum"] for r in rows) / sum(r["tokens"] for r in rows)
        result[f"{split}_loss"] = loss
        result[f"{split}_ppl"] = math.exp(loss)
        result[f"{split}_batches"] = rows
        result[f"{split}_boundary_nll"] = _boundary_means(*stats.tolist())
        totals += stats
    result["boundary_nll"] = _boundary_means(*totals.tolist())
    return result, first


def _causality(model, cfg, text):
    """Perturb the future within one document, then the preceding document."""
    ids = text.input_ids[:, :2 * cfg.chunk_size]
    # Place the document cut inside a chunk to exercise both encoder and upper masks.
    mid = ids.size(1) // 2 - 1
    changed = (ids + 1) % cfg.vocab_size
    docs = torch.zeros_like(ids)
    probe = BatchSample("text", ids, ids, doc_ids=docs)
    base = model.forward_sample(probe).logits
    future = torch.cat((ids[:, :mid], changed[:, mid:]), dim=1)
    other = model.forward_sample(replace(probe, input_ids=future)).logits
    future_diff = (base[:, :mid] - other[:, :mid]).abs().max().item()
    docs[:, :mid] = 1
    base = model.forward_sample(probe).logits
    past = torch.cat((changed[:, :mid], ids[:, mid:]), dim=1)
    other = model.forward_sample(replace(probe, input_ids=past)).logits
    doc_diff = (base[:, mid:] - other[:, mid:]).abs().max().item()
    return {"future_max_abs_diff": future_diff, "cross_doc_max_abs_diff": doc_diff,
            "pass": future_diff == doc_diff == 0}


def _replay(model, samples, bf16, **options):
    total = peak = count = 0
    for sample in samples:
        original = model.forward_sample(sample, **options).logits
        replay = model.forward_sample(sample, replay_raw_ids=True, **options).logits
        diff = (original.float() - replay.float()).abs()
        peak = max(diff.max().item(), peak)
        total += diff.sum().item()
        count += diff.numel()
        del original, replay, diff
    tolerance = 5e-3 if bf16 else 1e-5
    return {"max_abs_diff": peak, "mean_abs_diff": total / count,
            "tolerance": tolerance, "pass": peak < tolerance}


def _payload_probe(model, sample, g0, **options):
    """Intervene on every unselected value in the isolated reader's archive."""
    out = model.forward_sample(sample, **options)
    records = list(sample.memory.records)
    raw = sample.input_ids.clone()
    markers = (raw[0] == REC_VAL_ID).nonzero().flatten().tolist()
    changed = 0
    for i, record in enumerate(records):
        if i not in out.selected_terminal_indices and record.is_terminal_record:
            ids = tuple(256 + (x - 255) % 16 for x in record.payload_token_ids)
            records[i] = replace(record, payload_token_ids=ids)
            if len(markers) == len(records):
                start = markers[i] + 1
                raw[0, start:start + len(ids)] = raw.new_tensor(ids)
            changed += 1
    if not changed:
        g0["pass"] = None if g0["pass"] else False
        return
    twin = replace(sample, input_ids=raw, memory=replace(sample.memory, records=tuple(records)))
    other = model.forward_sample(twin, **options)
    start = sample.memory.query_start_idx
    diff = (out.logits[:, start:] - other.logits[:, start:]).abs().max().item()
    g0["rejected_payload_max_abs_diff"] = diff
    g0["pass"] &= diff == 0 and out.selected_terminal_indices == other.selected_terminal_indices


def _answers(model, sample, *, decode=False, **options) -> tuple[list[int], list[int], ForwardOutput]:
    """Greedy EM can use all gold prefixes in one causal pass.

    The first mismatch already disproves EM. For invariance even two wrong
    answers must be compared, so feed back each generated token in that case.
    """
    mask = sample.answer_mask & (sample.target_ids != -100)
    gold = sample.target_ids[mask].tolist()
    if not gold:
        raise ValueError(f"Missing answer in {sample.family_id}")
    output = model.forward_sample(sample, **options)
    first_pred = output.logits[mask].argmax(-1).tolist()
    if not decode or len(gold) <= 1:
        predicted = first_pred
    else:
        positions = mask[0].nonzero().flatten().tolist()
        mismatch = next(
            (
                j for j in range(len(gold) - 1)
                if first_pred[j] != gold[j]
                or sample.input_ids[0, positions[j] + 1].item() != gold[j]
            ),
            None,
        )
        if mismatch is None:
            predicted = first_pred
        else:
            ids = sample.input_ids.clone()
            predicted = first_pred[:mismatch + 1]
            for i in range(mismatch + 1, len(gold)):
                ids[0, positions[i - 1] + 1] = predicted[-1]
                output = model.forward_sample(replace(sample, input_ids=ids), **options)
                predicted.append(output.logits[0, positions[i]].argmax().item())
    return predicted, gold, output


def _directory_variants(variants, directory_bf16):
    return [(a, k, None, True) for a, k in variants] if directory_bf16 else variants


def _eval_variants_batch(
    model,
    samples: list[BatchSample],
    variants: list[tuple[str | None, int | None] | tuple[str | None, int | None, str | None]
                   | tuple[str | None, int | None, str | None, bool]],
    device: torch.device,
    *,
    decode: bool = False,
    force_sequential: bool = False,
) -> dict[tuple[int, int], tuple[list[int], list[int], tuple[int, ...], float | None, float | None]]:
    """Evaluate ablation, payload budget, page layout and directory precision."""
    if not samples or not variants:
        return {}
    if not force_sequential and hasattr(model, "forward_eval_batch"):
        res = model.forward_eval_batch(samples, variants)
        if not decode:
            return res
        pending: list[tuple[int, int, int, list[int], list[int], torch.Tensor, list[int]]] = []
        for idx, sample in enumerate(samples):
            mask = (sample.answer_mask & (sample.target_ids != -100))[0]
            positions = mask.nonzero().flatten().tolist()
            ids_cpu = sample.input_ids[0]
            for v_idx in range(len(variants)):
                pred, gold, sel, sens, lam = res[(idx, v_idx)]
                if len(gold) <= 1:
                    continue
                mismatch = next(
                    (
                        j for j in range(len(gold) - 1)
                        if pred[j] != gold[j] or ids_cpu[positions[j] + 1].item() != gold[j]
                    ),
                    None,
                )
                if mismatch is not None:
                    cur_ids = sample.input_ids.clone()
                    pending.append((idx, v_idx, mismatch + 1, pred[:mismatch + 1], gold, cur_ids, positions))
        # Autoregressive feedback rounds for only the mismatched prefixes.
        while pending:
            by_variant: dict[int, list[int]] = {}
            for p_i, item in enumerate(pending):
                by_variant.setdefault(item[1], []).append(p_i)
            next_pending = []
            for v_idx, p_indices in by_variant.items():
                mutated = []
                for p_i in p_indices:
                    idx, _, step_i, pred_prefix, _, cur_ids, positions = pending[p_i]
                    cur_ids[0, positions[step_i - 1] + 1] = pred_prefix[-1]
                    mutated.append(replace(samples[idx], input_ids=cur_ids))
                step_res = model.forward_eval_batch(mutated, [variants[v_idx]])
                for local_i, p_i in enumerate(p_indices):
                    idx, _, step_i, pred_prefix, gold, cur_ids, positions = pending[p_i]
                    pred_new, _, sel, sens, lam = step_res[(local_i, 0)]
                    pred_prefix.append(pred_new[step_i])
                    if step_i + 1 < len(gold):
                        next_pending.append((idx, v_idx, step_i + 1, pred_prefix, gold, cur_ids, positions))
                    else:
                        res[(idx, v_idx)] = (pred_prefix, gold, sel, sens, lam)
            pending = next_pending
        return res

    out = {}
    for idx, sample in enumerate(samples):
        dev_sample = to_device(sample, device)
        for v_idx, variant in enumerate(variants):
            ablation, payload_budget = variant[:2]
            page_layout = variant[2] if len(variant) >= 3 else None
            opts = {}
            if len(variant) == 4 and variant[3]:
                opts["directory_bf16"] = True
            if ablation is not None:
                opts["ablation"] = ablation
            if payload_budget is not None:
                opts["payload_budget"] = payload_budget
            if page_layout is not None:
                opts["page_layout"] = page_layout
            pred, gold, fwd = _answers(model, dev_sample, decode=decode, **opts)
            sens = (
                fwd.distractor_sensitivity.float().mean().item()
                if fwd.distractor_sensitivity is not None else None
            )
            lam = float(fwd.diff_lambda) if fwd.diff_lambda is not None else None
            out[(idx, v_idx)] = (pred, gold, fwd.selected_terminal_indices, sens, lam)
    return out


def _na_cell():
    return {"status": "N/A", "applicable": False, "acc": None, "family_ids": [], "per_family": []}


@torch.inference_mode()
def _isolated_shortlist_stats(model, isolated, device, directory_bf16, per_family):
    """Condition the reported EM on the gold record entering the fine shortlist."""
    hits = []
    for batch, correct in zip(isolated, per_family, strict=True):
        out = model.forward_sample(to_device(batch, device), directory_bf16=directory_bf16)
        shortlist = out.extras["terminal_shortlist_indices"]
        memory = batch.memory
        if any(memory.records[i].record_id in memory.valid_terminal_ids for i in shortlist):
            hits.append(correct)
    return {"shortlist_hit_rate": len(hits) / len(isolated),
            "em_given_shortlist_hit": mean(hits) if hits else None}


def _binding(model, device, args, ablations, *, force_sequential: bool = False,
             directory_bf16: bool = False, skip_f1_depth3_4: bool = False):
    from .benchmarks.f1_binding import (
        generate_f1_eval_set, make_f1_isolated_access_set, simultaneous_access_ceiling,
    )

    no_reader = hasattr(model, "reader") and model.reader is None
    cells = {k: _Families() for k in (
        "std", "reord", "depth3_4", "isolated_access", "no_binding_isolated"
    )}
    standard, other = [], []
    for batch in generate_f1_eval_set(**args):
        if batch.meta["depth"] >= 3:
            if not skip_f1_depth3_4:
                other.append(batch)
        elif batch.meta["layout"] == "std":
            standard.append(batch)
        else:
            other.append(batch)
    names = [name for name in ("no_binding", "oracle_route") if name in ablations]
    std_variants = [(None, None)]
    if not no_reader:
        std_variants.extend((name, None) for name in names)
    base = _directory_variants([(None, None)], directory_bf16)
    std_res = _eval_variants_batch(
        model, standard, _directory_variants(std_variants, directory_bf16), device,
        force_sequential=force_sequential,
    )
    other_res = _eval_variants_batch(
        model, other, base, device, force_sequential=force_sequential,
    )
    for pos, batch in enumerate(standard):
        pred, gold, *_ = std_res[(pos, 0)]
        cells["std"].add(batch, pred == gold)
        for v, name in enumerate(names, 1):
            pred, gold, *_ = std_res[(pos, 0 if no_reader else v)]
            ablations[name].add(batch, pred == gold)
    for pos, batch in enumerate(other):
        key = "depth3_4" if batch.meta["depth"] >= 3 else batch.meta["layout"]
        pred, gold, *_ = other_res[(pos, 0)]
        cells[key].add(batch, pred == gold)

    isolated = make_f1_isolated_access_set(**args)
    iso_variants = [(None, None)]
    if not no_reader and "no_binding" in ablations:
        iso_variants.append(("no_binding", None))
    iso_res = _eval_variants_batch(
        model, isolated, _directory_variants(iso_variants, directory_bf16), device,
        force_sequential=force_sequential,
    )
    for pos, batch in enumerate(isolated):
        pred, gold, *_ = iso_res[(pos, 0)]
        cells["isolated_access"].add(batch, pred == gold)
        if "no_binding" in ablations:
            nb_pred, nb_gold, *_ = iso_res[(pos, 0 if no_reader else 1)]
            cells["no_binding_isolated"].add(batch, nb_pred == nb_gold)

    result = {k: v.cell() for k, v in cells.items()}
    if "no_binding" in ablations:
        result["no_binding"] = ablations["no_binding"].cell()
    else:
        result["no_binding"] = _na_cell()
        result["no_binding_isolated"] = _na_cell()
    ceiling = simultaneous_access_ceiling()
    access = result["isolated_access"]
    access.update(ceiling=ceiling, excess_over_ceiling=access["acc"] - ceiling)
    if getattr(model, "reader", None) is not None:
        access.update(_isolated_shortlist_stats(model, isolated, device, directory_bf16, access["per_family"]))
    return result, to_device(isolated[0], device)


def _interference(model, device, args, ablations, *, controlled=False, force_sequential: bool = False,
                  directory_bf16: bool = False):
    from .benchmarks.f2_interference import generate_f2_eval_set

    no_reader = hasattr(model, "reader") and model.reader is None
    cells = {f"M{i}": _Families() for i in range(1, 8)}
    original = {k: _Families() for k in ("M6", "M7")}
    sensitivity, lambdas = [], []
    base_opt = ("oracle_route", None) if controlled else (None, None)
    eval_set = generate_f2_eval_set(**args, retrieval_controlled=controlled)

    m4_indices = [i for i, b in enumerate(eval_set) if b.meta["condition"] == "M4"]
    m6_indices = [i for i, b in enumerate(eval_set) if b.meta["condition"] == "M6"]
    other_indices = [i for i, b in enumerate(eval_set) if b.meta["condition"] not in ("M4", "M6")]
    m7_indices = [i for i, b in enumerate(eval_set) if b.meta["condition"] == "M7"]

    base = _directory_variants([base_opt], directory_bf16)
    m4_options = {"force_k16": ("force_k16", None), "payload_budget_2": (None, 2)}
    names = [key for key in m4_options if key in ablations and not controlled]
    m4_variants = [base_opt]
    if not no_reader:
        m4_variants.extend(m4_options[name] for name in names)
    m4_res = _eval_variants_batch(
        model, [eval_set[i] for i in m4_indices], _directory_variants(m4_variants, directory_bf16), device,
        force_sequential=force_sequential,
    )
    other_res = _eval_variants_batch(
        model, [eval_set[i] for i in other_indices], base, device,
        force_sequential=force_sequential,
    )
    m7_twin_res = _eval_variants_batch(
        model, [counterfactual(eval_set[i]) for i in m7_indices], base, device,
        force_sequential=force_sequential,
    )
    m6_res = _eval_variants_batch(
        model, [eval_set[i] for i in m6_indices], base, device,
        decode=True, force_sequential=force_sequential,
    )
    m6_twin_res = _eval_variants_batch(
        model, [counterfactual(eval_set[i]) for i in m6_indices], base, device,
        decode=True, force_sequential=force_sequential,
    )

    m4_pos = {orig: pos for pos, orig in enumerate(m4_indices)}
    m6_pos = {orig: pos for pos, orig in enumerate(m6_indices)}
    m7_pos = {orig: pos for pos, orig in enumerate(m7_indices)}
    other_pos = {orig: pos for pos, orig in enumerate(other_indices)}

    for orig, batch in enumerate(eval_set):
        key = batch.meta["condition"]
        if key == "M4":
            pos = m4_pos[orig]
            predicted, gold, _, sens, lam = m4_res[(pos, 0)]
        elif key == "M6":
            pos = m6_pos[orig]
            predicted, gold, _, sens, lam = m6_res[(pos, 0)]
        else:
            pos = other_pos[orig]
            predicted, gold, _, sens, lam = other_res[(pos, 0)]
        correct = predicted == gold
        if sens is not None:
            sensitivity.append(sens)
        if lam is not None:
            lambdas.append(lam)
        if key == "M4":
            for v, name in enumerate(names, 1):
                pred, target, *_ = m4_res[(pos, 0 if no_reader else v)]
                ablations[name].add(batch, pred == target)
        if key in original:
            original[key].add(batch, correct)
            if key == "M6":
                twin, *_ = m6_twin_res[(m6_pos[orig], 0)]
                correct = predicted == twin
            else:
                twin, *_ = m7_twin_res[(m7_pos[orig], 0)]
                correct = correct and predicted != twin and twin == list(batch.meta["cf_answer_ids"])
        cells[key].add(batch, correct)
    result = {k: v.cell() for k, v in cells.items()}
    for key, values in original.items():
        result[key]["original_exact"] = values.cell()
    result.update(
        invariance_rate=result["M6"]["acc"], responsiveness_rate=result["M7"]["acc"],
        D_m=result["M5"]["acc"] - result["M4"]["acc"],
        distractor_sensitivity=mean(sensitivity) if sensitivity else None,
        diff_lambda=mean(lambdas) if lambdas else None,
    )
    return result


def _revision(model, device, args, ablations, *, force_sequential: bool = False,
              directory_bf16: bool = False):
    from .atms import compute_record_eligibility
    from .benchmarks.f3_atms_revision import generate_f3_eval_set

    no_reader = hasattr(model, "reader") and model.reader is None
    result = {}
    closure, safe, preserved = _Families(), _Families(), _Families()
    names = [name for name in ("lww", "no_quarantine", "shuffle_proofs") if name in ablations]
    probes = {k: _Families() for k in ("circular_trap", "surviving_proof", "restoration", "aliasing")}
    for tier in ("typed", "learned"):
        decisions = _Families()
        events = {k: [] for k in ("event", "supported", "unsupported", "survival", "restoration", "aliasing")}
        abstentions = {"supported": [], "unsupported": []}
        case_step_hits, case_errors = {}, {}
        paired_hits = {case: {1: set(), 2: set()} for case in ("aliasing", "conflicting_scopes")}
        s1_selected_null = s1_abstain_pred = s2_null = 0
        eval_set = generate_f3_eval_set(tier=tier, **args)
        variants = [(None, None)]
        if tier == "typed" and not no_reader:
            variants.extend((name, None) for name in names)
        res = _eval_variants_batch(
            model, eval_set, _directory_variants(variants, directory_bf16), device,
            force_sequential=force_sequential,
        )
        for pos, batch in enumerate(eval_set):
            predicted, gold, selected_indices, *_ = res[(pos, 0)]
            base_ok = predicted == gold
            decisions.add(batch, base_ok)
            case, step = batch.meta["case"], batch.meta["step"]
            case_step_hits.setdefault(f"{case}_s{step}", []).append(base_ok)
            case_errors[case] = case_errors.get(case, 0) + (not base_ok)
            if base_ok and case in paired_hits:
                paired_hits[case][step].add(batch.family_id)
            supported = batch.meta.get("supported", gold != [ABSTAIN_ID])
            group = "supported" if supported else "unsupported"
            events["event"].append(base_ok)
            events[group].append(base_ok)
            abstentions[group].append(predicted == [ABSTAIN_ID])
            if case == "alternative" and step in (2, 3):
                events["survival"].append(base_ok)
            elif case == "alternative" and step in (6, 7):
                events["restoration"].append(base_ok)
            elif case == "aliasing":
                events["aliasing"].append(base_ok)
                if step == 1:
                    s1_selected_null += not selected_indices
                    s1_abstain_pred += predicted == [ABSTAIN_ID]
                else:
                    s2_null += predicted == [ABSTAIN_ID] if no_reader else not selected_indices
            if tier != "typed":
                continue
            memory = batch.memory
            expected = tuple(r.is_valid_gt for r in memory.records)
            actual = compute_record_eligibility(memory.records, memory.graph)
            closure.add(batch, actual == expected == memory.eligible_mask)
            safe.add(batch, all(expected[i] for i in selected_indices))
            if case == "circular" and step == 2:
                probes["circular_trap"].add(batch, base_ok)
            elif case == "alternative" and step in (2, 3):
                probes["surviving_proof"].add(batch, base_ok)
                preserved.add(batch, all(
                    actual[i] and memory.eligible_mask[i] for i, r in enumerate(memory.records)
                    if r.record_id in memory.valid_terminal_ids
                ))
            elif case == "alternative" and step in (6, 7):
                probes["restoration"].add(batch, base_ok)
            elif case == "aliasing":
                probes["aliasing"].add(batch, base_ok)
            for v, name in enumerate(names, 1):
                ap, ag, *_ = res[(pos, 0 if no_reader else v)]
                ablations[name].add(batch, ap == ag)
        result[f"{tier}_tier"] = decisions.cell()
        metrics = {f"{key}_acc": mean(hits) if hits else None for key, hits in events.items()}
        for group, abstained in abstentions.items():
            metrics[f"{group}_n"] = len(abstained)
            metrics[f"abstain_on_{group}_rate"] = mean(abstained) if abstained else None
        rates = (metrics["supported_acc"], metrics["unsupported_acc"])
        result[f"{tier}_events"] = {
            **metrics, "n_events": len(eval_set), "revocation_acc": metrics["unsupported_acc"],
            "balanced_acc": mean(rates) if None not in rates else None,
        }
        step_acc = {key: sum(hits) / len(hits) for key, hits in case_step_hits.items()}
        result[f"{tier}_case_step_acc"] = step_acc
        result[f"{tier}_case_errors"] = case_errors
        for case, hits in paired_hits.items():
            both_steps = all(f"{case}_s{i}" in case_step_hits for i in (1, 2))
            result[f"{tier}_paired_{case}_acc"] = (
                len(hits[1] & hits[2]) / len(decisions.passed) if both_steps else None
            )
        result[f"{tier}_other_17_events_errors"] = sum(
            errors for case, errors in case_errors.items() if case not in paired_hits
        )
        # Aliasing s1 is supported. Dense arms have no selector, so use decoded abstention.
        s1_n, s2_n = (len(case_step_hits.get(f"aliasing_s{i}", ())) for i in (1, 2))
        s1_false_null = s1_abstain_pred if no_reader else s1_selected_null
        result[f"{tier}_aliasing_diagnostics"] = {
            "s1_acc": step_acc.get("aliasing_s1"), "s2_acc": step_acc.get("aliasing_s2"),
            "s1_selected_null_count": None if no_reader else s1_selected_null,
            "s1_abstain_pred_count": s1_abstain_pred,
            "s1_false_null_count": s1_false_null, "s1_false_null_rate": s1_false_null / s1_n if s1_n else None,
            "s2_null_count": s2_null, "s2_null_rate": s2_null / s2_n if s2_n else None,
            "s1_n": s1_n, "s2_n": s2_n,
        }
    for name, families in probes.items():
        suffix = "detection_rate" if name == "aliasing" else "pass_rate"
        result[f"{name}_{suffix}"] = families.cell()["acc"]
        result[f"{name}_n"] = len(families.passed)
    for name, families in (("typed_closure", closure), ("stale_exposure", safe),
                           ("collateral_invalidation", preserved)):
        suffix = "errors" if name == "typed_closure" else "count"
        result[f"{name}_{suffix}"] = sum(not ok for ok in families.passed.values())
        result[f"{name}_n"] = len(families.passed)
    return result


def _capacity(model, device, seed, quick, **options):
    from .benchmarks.f3_atms_revision import make_c3_capacity_sweep

    groups = {}
    # With the registered 16,384-bit C3 state, the full sweep crosses chi=1.
    sizes, alphabet = ([4, 16], 16) if quick else ([16, 64, 256, 512, 1024], 2**32)
    for i in range(2 if quick else 32):
        for batch in make_c3_capacity_sweep(sizes, alphabet, seed + i):
            predicted, gold, out = _answers(model, to_device(batch, device), **options)
            key = batch.meta["N"], batch.meta["info_bits"], int(out.state_bits)
            groups.setdefault(key, []).append(predicted == gold)
    return [
        {"N": n, "alphabet_size": alphabet, "info_bits": info,
         "state_bits": bits, "chi": info / bits if bits else None,
         "acc": mean(matches), "n_queries": len(matches)}
        for (n, info, bits), matches in groups.items()
    ]


def _long_probe(model, mixer, length, device, *, start_offset: int = 0, forbid_wrap: bool = False,
                manifests=None):
    """Measure a full-length forward without document splits shortening the context."""
    try:
        options = dict(start_offset=start_offset, forbid_wrap=forbid_wrap) if start_offset or forbid_wrap else {}
        batch, = mixer.get_val_text_batches("fineweb_val", length, 1, **options)
        if manifests is not None and hasattr(mixer, "val_span_manifest"):
            # Use the raw span, including the last target before document masking.
            span = mixer.val_span_manifest("fineweb_val", length, 1, start_offset=start_offset)
            manifests[f"{length // 1024}k"] = {
                "corpus": "fineweb_val", "start_offset": start_offset, "length": length,
                "end_exclusive": span["end_offset"], "forbid_wrap": forbid_wrap, "sha256": span["sha256"],
            }
        probe = to_device(replace(batch, doc_ids=None), device)
        out = model.forward_sample(probe)
        return bool(torch.isfinite(out.logits[:, -1]).all())
    except RuntimeError as exc:
        if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
            raise
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return "oom"


def _kv_mib(cfg, arm):
    if arm == "full_causal":
        positions = cfg.n_layers * 4096
    elif arm == "swa_256":
        positions = cfg.n_layers * cfg.upper_sliding_window
    else:
        positions = cfg.encoder_layers * cfg.chunk_size + cfg.upper_layers * cfg.upper_sliding_window
    # K and V at two bytes per element for the registered BF16 comparison.
    return positions * 2 * cfg.n_kv_heads * cfg.head_dim * 2 / 2**20


def _family_manifest(args, f1, f2, f3):
    """Record the ordered parent families, counting paired conditions only once."""
    manifest = {"split": args["split"], "eval_benchmark_seed": args["seed"],
                "n_families": args["n_families"]}
    panels = {
        "f1_std": f1["std"], "f1_reord": f1["reord"], "f1_depth3_4": f1["depth3_4"],
        "f1_isolated": f1["isolated_access"], "f2": f2["M4"],
        "f3_typed": f3["typed_tier"], "f3_learned": f3["learned_tier"],
    }
    for name, cell in panels.items():
        ids = cell["family_ids"]
        manifest[name] = {"count": len(ids), "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    return manifest


@torch.inference_mode()
def evaluate_model(
    model, cfg: ModelConfig, data_dir, seed, arm, slot_id, train_meta,
    n_eval_families=512, n_text_batches=16, allow_synthetic_text=False, quick_smoke=False,
    _force_sequential=False, eval_benchmark_seed: int = EVAL_BENCHMARK_SEED,
    run_long_probes: bool = True, benchmark_split: str = "eval",
    strict_na_unsupported: bool = False, text_val_offsets: dict[str, int] | None = None,
    long_probe_offsets: dict[int, int] | None = None, forbid_text_wrap: bool = False,
    directory_bf16: bool = False, skip_f1_depth3_4: bool = False, config_id: str | None = None,
    synthetic_val_tokens: int = 0,
) -> dict[str, Any]:
    """Evaluate a slot in place and restore its previous training mode."""
    from .data_mix import RegimeSDataMixer

    if quick_smoke:
        n_eval_families = min(4, n_eval_families)
        n_text_batches = min(2, n_text_batches)
    if min(n_eval_families, n_text_batches) < 1:
        raise ValueError("Evaluation needs at least one family and one text batch")
    args = dict(split=benchmark_split, n_families=n_eval_families, cfg=cfg, seed=eval_benchmark_seed)
    mixer = RegimeSDataMixer(
        data_dir, cfg, TrainConfig(), eval_benchmark_seed,
        allow_synthetic_text_for_unit_test=allow_synthetic_text,
        **({"synthetic_val_tokens": synthetic_val_tokens} if synthetic_val_tokens else {}),
    )
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported()
    panels = {
        "no_binding": "f1_std", "oracle_route": "f1_std", "force_k16": "M4",
        "payload_budget_2": "M4", "lww": "typed_tier", "no_quarantine": "typed_tier",
        "shuffle_proofs": "typed_tier",
    }
    no_reader = hasattr(model, "reader") and model.reader is None
    c1_competing = getattr(model, "arm", arm) in ("c1_sparse", "c1_diff")
    unsupported = set()
    if strict_na_unsupported:
        if no_reader:
            unsupported = set(panels)
        elif c1_competing:
            unsupported = {"no_binding", "force_k16", "payload_budget_2"}
        elif arm == "direct_ptr":
            unsupported = {"no_binding", "force_k16"}
        elif arm == "c2_fixed":
            unsupported = {"force_k16"}
    ablations = {name: _Families() for name in panels if name not in unsupported}
    directory_options = {"directory_bf16": True} if directory_bf16 else {}
    batch_options = dict(force_sequential=_force_sequential, **directory_options)
    was_training = model.training
    model.eval()
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            length = min(128 if quick_smoke else 4096, cfg.max_seq_len)
            lm, text = _text_eval(model, mixer, cfg, device, length, n_text_batches,
                                  offsets=text_val_offsets, forbid_wrap=forbid_text_wrap)
            g0 = _causality(model, cfg, text)
            f1, isolated = _binding(model, device, args, ablations, skip_f1_depth3_4=skip_f1_depth3_4,
                                    **batch_options)
            if arm == "c4_rtr":
                _payload_probe(model, isolated, g0, **directory_options)
            g1 = _replay(model, (text, isolated), bf16, **directory_options)
            g1["applicable"] = arm not in ("full_causal", "swa_256")
            f2 = _interference(model, device, args, ablations, **batch_options)
            if strict_na_unsupported and (no_reader or c1_competing):
                f2_controlled = {"status": "N/A", "applicable": False,
                                 "reason": "no_single_record_oracle_route_intervention"}
            elif (no_reader or c1_competing) and not _force_sequential:
                f2_controlled = copy.deepcopy(f2)
            else:
                f2_controlled = _interference(model, device, args, ablations, controlled=True, **batch_options)
            f3 = _revision(model, device, args, ablations, **batch_options)
            f3["c3_chi_sweep"] = _capacity(
                model, device, eval_benchmark_seed, quick_smoke or cfg.max_seq_len < 4096,
                **directory_options,
            )
            if run_long_probes:
                lm["long_probe_manifests"] = {}
            long_context = {
                f"eval_{k}k_ok": _long_probe(
                    model, mixer, k * 1024, device, start_offset=(long_probe_offsets or {}).get(k * 1024, 0),
                    forbid_wrap=forbid_text_wrap, manifests=lm["long_probe_manifests"],
                ) if run_long_probes else None
                for k in (16, 32)
            }
    finally:
        model.train(was_training)

    systems = {key: train_meta.get(key) for key in (
        "train_wall_sec", "final_32_tokens_per_sec", "gpu_model", "gpu_uuid", "peak_temp_c",
    )}
    if cuda:
        if not systems["gpu_model"]:
            systems["gpu_model"] = torch.cuda.get_device_name(device)
        if not systems["gpu_uuid"]:
            raw_uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
            if raw_uuid:
                text = str(raw_uuid).strip()
                systems["gpu_uuid"] = text if text.startswith(("GPU-", "MIG-")) else f"GPU-{text}"
    systems.update(
        params_dict=model.count_params(),
        state_bits=max(row["state_bits"] for row in f3["c3_chi_sweep"]),
        local_kv_mib_4k=_kv_mib(cfg, arm),
        peak_vram_mib=train_meta.get("peak_vram_mib",
                                    torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0),
        **long_context,
    )
    return {
        "slot_id": slot_id, "arm": arm, "seed": seed, "train_meta": train_meta,
        "eval_benchmark_seed": eval_benchmark_seed,
        "family_manifest": _family_manifest(args, f1, f2, f3),
        "directory_bf16": directory_bf16,
        **({"config_id": config_id} if config_id is not None else {}),
        "is_diagnostic_canary": train_meta.get("is_diagnostic_canary", train_meta.get("hot_canary", False)),
        **{key: train_meta[key] for key in ("planned_total_updates", "projected_full_gpu_h")
           if key in train_meta},
        "lm_eval": lm, "gate_g0_causality": g0, "gate_g1_replay": g1,
        "f1_binding": f1, "f2_interference": f2, "f2_interference_controlled": f2_controlled,
        "f3_atms": f3,
        "ablations": {name: _na_cell() if name in unsupported else dict(ablations[name].cell(), panel=panel)
                      for name, panel in panels.items()},
        "systems": systems,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", "--ckpt", type=Path, required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument("--out-json", type=Path)
    parser.add_argument("--n-eval-families", type=int, default=512)
    parser.add_argument("--n-text-batches", type=int, default=16)
    parser.add_argument("--quick-smoke", action="store_true")
    parser.add_argument("--allow-synthetic-text", action="store_true")
    args = parser.parse_args(argv)
    from .arms import build_model

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ModelConfig(**state["cfg"])
    model = build_model(state["arm"], cfg)
    model.load_state_dict(state.pop("model"))
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    result = evaluate_model(
        model, cfg, args.data_dir, state["seed"], state["arm"], state["slot_id"], state["train_meta"],
        args.n_eval_families, args.n_text_batches, args.allow_synthetic_text, args.quick_smoke,
    )
    filename = (f"canary_{state['arm']}_s{state['seed']}.json" if result["is_diagnostic_canary"]
                else f"{state['slot_id']}_result.json")
    path = args.out_json or args.out_dir / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
