"""Standalone Week-1c directory diagnostics and isolated-access shortlist audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.nn import functional as F

from .arms import (
    _balanced_binary_matrix, _balanced_partition_indices, _balanced_sign_matrix,
    _proto_sort_key, build_model,
)
from .benchmarks import family_indices, make_sample
from .benchmarks.f1_binding import generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample
from .benchmarks.f2_interference import make_f2_sample
from .benchmarks.f3_atms_revision import ABSTAIN_ID, EDGE, F3_STEPS, REVOKE, make_f3_sample
from .config import (
    WEEK1C_EVAL_SEED, WEEK1C_TIMING_SEED, ModelConfig, build_week1c_cfg, get_week1c_config,
)
from .eval_regime_s import counterfactual, to_device


LAYOUTS = ("sorted", "random_balanced", "rank_stratified")
EXHAUSTIVE_PANELS = ("f1_std_d1", "f1_std_d2", "f1_isolated", "f2_M4")


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config-id", required=True, choices=("A6", "A7", "A8", "A9", "A10"))
    parser.add_argument("--split", choices=("train", "dev", "eval"), default="train")
    parser.add_argument("--benchmark-seed", type=int)
    parser.add_argument("--n-families", type=int, default=512)
    parser.add_argument("--out-json", required=True, type=Path)
    parser.add_argument("--timing-fixture", action="store_true")
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args(argv)
    if args.n_families < 1:
        raise ValueError("--n-families must be positive")
    if args.timing_fixture:
        if args.benchmark_seed == WEEK1C_EVAL_SEED:
            raise ValueError("The confirmation seed is forbidden for --timing-fixture")
        args.split, args.benchmark_seed = "train", WEEK1C_TIMING_SEED
    elif args.benchmark_seed is None:
        args.benchmark_seed = WEEK1C_EVAL_SEED if args.split == "eval" else WEEK1C_TIMING_SEED
    if args.split == "eval" and not args.tiny and args.n_families != 512:
        raise ValueError("--split eval requires --n-families 512")
    return args


def _parents(args, cfg):
    for index in family_indices(args.split, args.n_families):
        yield dict(split=args.split, seed=args.benchmark_seed, family_index=index, chunk_size=cfg.chunk_size)


def _tiny_world(sample, limit):
    """Use two tiny pages. Benchmark kinds otherwise force the full 8+8 budgets."""
    memory = sample.memory
    required = set(memory.valid_terminal_ids)
    if sample.cf_memory:
        required.update(sample.cf_memory.valid_terminal_ids)
    # Keep the same record IDs across physical reorderings and M7 key swaps.
    others = sorted(r.record_id for r in memory.records if r.is_terminal_record and r.record_id not in required)
    keep = required.union(others[:2 * limit - len(required)])
    eligible = tuple(not r.is_terminal_record or r.record_id in keep for r in memory.records)
    return replace(sample, kind="tiny", memory=replace(memory, eligible_mask=eligible),
                   cf_memory=replace(sample.cf_memory, eligible_mask=eligible) if sample.cf_memory else None)


def _build_panels(args, cfg):
    parents = list(_parents(args, cfg))
    isolated = [make_f1_isolated_access_sample(**p) for p in parents]
    if args.config_id in ("A6", "A7"):
        return {"f1_isolated": isolated}

    f1_all = generate_f1_eval_set(args.split, args.n_families, cfg, args.benchmark_seed)
    panels = {
        "f1_std_d1": [make_f1_sample(**p, depth=1, layout="std") for p in parents],
        "f1_std_d2": [make_f1_sample(**p, depth=2, layout="std") for p in parents],
        "f1_std": [s for s in f1_all if s.meta["depth"] < 3 and s.meta["layout"] == "std"],
        "f1_reord": [s for s in f1_all if s.meta["depth"] < 3 and s.meta["layout"] == "reord"],
        "f1_depth3_4": [s for s in f1_all if s.meta["depth"] >= 3],
        "f1_isolated": isolated,
        "f2_M4": [make_f2_sample(**p, condition="M4") for p in parents],
    }
    assert len(panels["f1_std"]) == len(panels["f1_reord"]) == args.n_families
    deep = args.split == "eval" and not args.timing_fixture
    assert len(panels["f1_depth3_4"]) == (args.n_families if deep else 0)
    if args.tiny:
        panels = {name: [_tiny_world(s, cfg.terminal_header_budget) for s in samples]
                  for name, samples in panels.items()}
    panels["f1_isolated_no_binding"] = panels["f1_isolated"]
    return panels


def _manifest_entry(ids):
    return {"count": len(ids), "sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}


def _live(sample):
    return [i for i, r in enumerate(sample.memory.records)
            if r.is_terminal_record and sample.memory.eligible_mask[i]]


def _pages(model, sample, layout, ablation=None):
    return model.reader._partition_live_terminals(
        _live(sample), model.cfg.terminal_header_budget, sample, ablation, False, True,
        sample.memory.records, page_layout=layout,
    )


def _membership(model, sample, layout):
    """Map each public record ID to its page and prototype slot."""
    records = sample.memory.records
    group_size = model.cfg.terminal_header_budget // model.cfg.page_directory_num_prototypes
    slots = {}
    for page_no, page in enumerate(_pages(model, sample, layout)):
        ordered = sorted(page, key=lambda i: _proto_sort_key(sample.family_id, records[i]))
        for j, i in enumerate(ordered):
            slots[records[i].record_id] = (page_no, j // group_size)
    return slots


def _verify_layouts(model, panels):
    parity = {}
    for layout in LAYOUTS:
        for std, reord in zip(panels["f1_std"], panels["f1_reord"], strict=True):
            assert std.family_id == reord.family_id
            assert _membership(model, std, layout) == _membership(model, reord, layout), (layout, std.family_id)
        for sample in panels["f1_isolated"]:
            assert _pages(model, sample, layout) == _pages(model, sample, layout, "no_binding")
        parity[layout] = dict(n_pairs=len(panels["f1_std"]), mismatched_pages=0, mismatched_protos=0,
                              isolated_shared_pages_verified=True)
    return parity


class _Partitions:
    """Reusable native balanced splits, with one lookup table for the pair directory."""

    def __init__(self, limit, k, device):
        self.limit, self.k = limit, k
        self.signs = _balanced_sign_matrix(limit, device)
        if k in (1, limit):
            self.left = _balanced_binary_matrix(limit, device)
            self.right = 1 - self.left
        else:
            assert limit == 2 * k
            n = 2 * limit
            self.i, self.j = torch.triu_indices(n, n, offset=1, device=device)
            pair_id = torch.empty(n, n, dtype=torch.long, device=device)
            pair_id[self.i, self.j] = torch.arange(len(self.i), device=device)
            groups = _balanced_partition_indices(limit, k, device)
            self.pair_ids = pair_id[groups[..., 0], groups[..., 1]]

    def margins(self, keys, u, target, tau):
        """Return FP32 and BF16-stored gold-minus-other logit margins in native row order."""
        sign = self.signs[:, target]
        if self.k == 1:
            # Round each page independently. A rounded signed difference loses storage effects.
            fp, bf = [], []
            for left, right in zip(self.left.split(512), self.right.split(512)):
                a = (left @ keys) / math.sqrt(self.limit)
                b = (right @ keys) / math.sqrt(self.limit)
                pages = torch.stack((a, b), dim=1)
                left_fp, right_fp = (pages @ u).unbind(1)
                left_bf, right_bf = (pages.bfloat16().float() @ u).unbind(1)
                fp.append(left_fp - right_fp)
                bf.append(left_bf - right_bf)
            return sign * tau * torch.cat(fp), sign * tau * torch.cat(bf)

        if self.k == self.limit:
            def singleton(e):
                x = tau * (e.float() @ u)
                weights = (x - 0.5 * (x.max() + x.min())).exp()
                return sign * ((self.left @ weights).log() - (self.right @ weights).log())

            return singleton(keys), singleton(keys.bfloat16())

        pairs = (keys[self.i] + keys[self.j]) / math.sqrt(2)

        def paired(vectors):
            scores = tau * (vectors.float() @ u)
            logits = torch.logsumexp(scores[self.pair_ids], dim=-1) - math.log(self.k)
            return sign * (logits[:, 0] - logits[:, 1])

        return paired(pairs), paired(pairs.bfloat16())


def _quantiles(values):
    levels = (5, 25, 50, 75, 95)
    qs = np.percentile(values, levels)
    return {"mean": float(np.mean(values, dtype=np.float64)),
            **{f"p{level:02}": float(q) for level, q in zip(levels, qs)}}


def _directory_costs(keys, u, k, tau):
    n, d_dir = keys.shape
    limit, g = n // 2, n // (2 * k)
    build_us = lookup_us = None
    if keys.is_cuda:
        indices = torch.arange(n, device=keys.device).view(2, k, g)

        def build():
            return (keys[indices].sum(-2) / math.sqrt(g)).bfloat16()

        def lookup():
            return torch.logsumexp(tau * (stored.float() @ u), dim=-1) - math.log(k)

        def measure(op):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(200):
                op()
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) * 1000 / 200

        for _ in range(20):
            stored = build()
            lookup()
        build_us, lookup_us = measure(build), measure(lookup)
    return dict(k=k, d_dir=d_dir, tau=tau, bf16_vec_bytes_per_page=2 * k * d_dir,
                est_meta_bytes_per_page=4 * limit + 2 * k, dot_macs_per_page=k * d_dir,
                build_microsec_per_2page=build_us, lookup_microsec_per_2page=lookup_us)


def _exhaustive(model, samples, queries, partitions, costs):
    reader, embedding = model.reader, model.backbone.embedding
    limit, k = partitions.limit, partitions.k
    tau = float(reader._page_tau().item())
    margins, bf_counts, flips, top1, recall, worst = [], [], [], [], [], []
    with torch.autocast(embedding.weight.device.type, enabled=False):
        for sample, q_nat in zip(samples, queries, strict=True):
            records = sample.memory.records
            order = sorted(_live(sample), key=lambda i: _proto_sort_key(sample.family_id, records[i]))
            assert len(order) == 2 * limit
            target, = [j for j, i in enumerate(order) if records[i].record_id in sample.memory.valid_terminal_ids]
            ids = torch.tensor([records[i].header_token_ids[-1] for i in order], device=q_nat.device)
            keys = F.normalize(reader.page_key(embedding(ids)).float(), dim=-1)
            u = F.normalize(reader.q_bucket(q_nat.float()).float(), dim=-1)
            if not costs:
                costs.update(_directory_costs(keys, u, k, tau))
            fp, bf = partitions.margins(keys, u, target, tau)
            margins.append(fp)
            bf_counts.append((bf > 0).sum())
            flips.append(((bf > 0) != (fp > 0)).sum())
            z = keys @ u
            top1.append(z.argmax() == target)
            recall.append((z.topk(limit).indices == target).any())
            if k == limit:
                p = (tau * z).softmax(0)
                negatives = torch.cat((p[:target], p[target + 1:]))
                worst.append(p[target] + negatives.topk(limit - 1, largest=False).values.sum() - 0.5)
            else:
                worst.append(fp.min())

    signed = torch.stack(margins).cpu().numpy()
    fp_acc = (signed > 0).mean(1).tolist()
    bf_acc = [count / signed.shape[1] for count in torch.stack(bf_counts).tolist()]
    singles = torch.stack(top1).tolist()
    values = torch.stack(worst).tolist()
    diagnostic = dict(frac_gt_0=mean(v > 0 for v in values), quantiles=_quantiles(values))
    diagnostic["per_family_cert" if k == limit else "per_family_min_margin"] = values
    result = dict(
        n=len(samples), family_ids=[s.family_id for s in samples],
        fp32_per_family_acc=fp_acc, bf16_per_family_acc=bf_acc,
        fp32_exh_acc=mean(fp_acc), bf16_exh_acc=mean(bf_acc),
        bf16_exh_partition_flips=int(torch.stack(flips).sum().item()),
        bf16_exh_partition_total=signed.size, fp32_signed_margin_quantiles=_quantiles(signed),
        singleton_top1_acc=mean(singles), singleton_per_family=singles,
        flat_top8_hit_rate=mean(torch.stack(recall).tolist()),
    )
    result["worst_layout_cert" if k == limit else "worst_layout_min_margin"] = diagnostic
    return result


def _answer(model, sample, **options):
    dev_s = to_device(sample, model.backbone.embedding.weight.device)
    out = model.forward_sample(dev_s, **options)
    mask = dev_s.answer_mask & dev_s.target_ids.ne(-100)
    pred = out.logits[mask].argmax(-1).tolist()
    return pred, sample.target_ids[sample.answer_mask & sample.target_ids.ne(-100)].tolist(), out


def _rate(hits, n):
    return hits / n if n else None


def _panel(model, samples, layout="sorted", ablation=None, bf16=False, *,
           queries=None, bindings=None, donors=None):
    """Score the actual read. The first binding/query call precedes all gold loss branches."""
    em, routes, shortlist, changes = [], [], [], []
    b_hits = b_n = bucket_hits = bucket_n = terminal_hits = joint = inspected = 0

    def capture_query(module, inputs):
        if len(queries) == idx:
            queries.append(inputs[0].detach())

    def binding_hook(module, inputs, output):
        if bindings is not None and len(bindings) == idx:
            bindings.append(output.detach())
        if donors is not None and len(changes) == idx:
            donor = donors[(idx + 1) % len(samples)]
            changes.append((output - donor).abs().max())
            return donor

    with ExitStack() as hooks:
        if queries is not None:
            hooks.enter_context(model.reader.q_bucket.register_forward_pre_hook(capture_query))
        if bindings is not None or donors is not None:
            hooks.enter_context(model.reader.binding.register_forward_hook(binding_hook))
        for idx, sample in enumerate(samples):
            pred, gold, out = _answer(model, sample, ablation=ablation, page_layout=layout,
                                      directory_bf16=bf16)
            em.append(pred == gold)
            memory, extra = sample.memory, out.extras
            records = memory.records
            if memory.valid_binding_ids and extra.get("genuine_binding_active", False):
                b_n += 1
                b = out.selected_binding_idx
                b_hits += b is not None and records[b].record_id in memory.valid_binding_ids
            t_hit = any(records[i].record_id in memory.valid_terminal_ids for i in out.selected_terminal_indices)
            terminal_hits += t_hit
            opened = extra["terminal_shortlist_indices"]
            shortlist.append(any(records[i].record_id in memory.valid_terminal_ids for i in opened))
            inspected += extra["inspected_headers_total"]
            routes.append((extra.get("bucket_index"), extra.get("pass2_indices")))
            if model.arm == "c4_rtr":
                assert extra["directory_bf16"] is bf16
                if ablation == "flat_top8":
                    assert extra["flat_top8_active"]
                    continue
                chosen = extra["bucket_index"]
                if ablation == "force_gold_page_only":
                    assert extra["forced_gold_page"]
                actual = extra.get("forced_bucket_index", chosen)
                if sample.meta.get("layout") == "isolated_access":
                    assert opened == _pages(model, sample, layout)[actual]
                bucket_hit = chosen == actual if "forced_bucket_index" in extra else shortlist[-1]
                bucket_n += 1
                bucket_hits += bucket_hit
                joint += bucket_hit and t_hit

    n = len(samples)
    cell = dict(n=n, family_ids=[s.family_id for s in samples], per_family=em, em_acc=mean(em),
                bHit=_rate(b_hits, b_n), bkt_acc=_rate(bucket_hits, bucket_n), tHit=terminal_hits / n,
                t_given_bkt=_rate(joint, bucket_hits), insp_mean=inspected / n,
                shortlist_hit_rate=mean(shortlist),
                em_given_shortlist_hit=_rate(sum(a and b for a, b in zip(em, shortlist)), sum(shortlist)))
    if donors is not None:
        assert len(changes) == len(donors) == n
        diffs = torch.stack(changes).tolist()
        assert max(diffs) > 0, "Cyclic binding intervention left every vector unchanged"
        ids = cell["family_ids"]
        cell.update(applicable=True, donor_family_ids=ids[1:] + ids[:1], swaps_count=len(diffs),
                    changed_count=sum(d > 0 for d in diffs), max_abs_diff=max(diffs))
    return cell, routes


def _paired(model, samples, layout="sorted", ablation=None, **capture):
    fp, route_fp = _panel(model, samples, layout, ablation, False, **capture)
    bf, route_bf = _panel(model, samples, layout, ablation, True)
    counts = dict(fp32_only=0, bf16_only=0, both_ok=0, both_fail=0)
    for a, b in zip(fp["per_family"], bf["per_family"], strict=True):
        counts[("both_fail", "bf16_only", "fp32_only", "both_ok")[2 * a + b]] += 1
    counts["routing_flips"] = sum(a != b for a, b in zip(route_fp, route_bf, strict=True))
    return dict(fp32=fp, bf16=bf, bf16_vs_fp32=counts)


def _shuffled_binding(model, samples, donors):
    if len(samples) < 2:
        return dict(applicable=False, reason="N/A", em_acc=None, bkt_acc=None, tHit=None,
                    family_ids=[], per_family=[], swaps_count=0, changed_count=0)
    assert len({s.family_id for s in samples}) == len(samples)
    return _panel(model, samples, donors=donors)[0]


def _physical_m7(model, args):
    strata = {key: [] for key in ("within_page", "cross_page", "within_proto", "cross_proto_same_page")}
    ids, passed = [], []
    for parent in _parents(args, model.cfg):
        sample = make_f2_sample(**parent, condition="M7")
        if args.tiny:
            sample = _tiny_world(sample, model.cfg.terminal_header_budget)
        twin = counterfactual(sample)
        layout = "random_balanced"
        slots = _membership(model, sample, layout)
        assert slots == _membership(model, twin, layout), sample.family_id
        page_a, group_a = slots[sample.memory.valid_terminal_ids[0]]
        page_b, group_b = slots[twin.memory.valid_terminal_ids[0]]
        pred, gold, _ = _answer(model, sample, page_layout=layout)
        other, _, _ = _answer(model, twin, page_layout=layout)
        # The twin keeps the original target tensor and supplies its new answer separately.
        ok = pred == gold and pred != other and other == list(sample.meta["cf_answer_ids"])
        ids.append(sample.family_id)
        passed.append(ok)
        if page_a == page_b:
            strata["within_page"].append(ok)
            strata["within_proto" if group_a == group_b else "cross_proto_same_page"].append(ok)
        else:
            strata["cross_page"].append(ok)
    result = dict(n=len(ids), overall_acc=mean(passed), family_ids=ids, per_family=passed,
                  matched_pages_and_protos_verified=True)
    for name, hits in strata.items():
        result[name + "_n"] = len(hits)
        result[name + "_acc"] = _rate(sum(hits), len(hits))
    return result


def _f3_variant(sample, records, chunk_size):
    start = sample.memory.query_start_idx + 1
    query = tuple(sample.input_ids[0, start:start + 2].tolist())
    answer = tuple(sample.target_ids[sample.answer_mask].tolist())
    memory = replace(sample.memory, records=tuple(records))
    return make_sample(sample.kind, sample.family_id, memory, query, answer,
                       chunk_size=chunk_size, meta=sample.meta)


def _swap_duplicate_ids(sample, chunk_size):
    records = sample.memory.records
    ids = {r.record_id: r.header_token_ids[2] for r in records}
    swapped = []
    for r in records:
        header = list(r.header_token_ids)
        header[2] = ids["X" if r.record_id == "C" else "C"]
        swapped.append(replace(r, header_token_ids=tuple(header)))
    return _f3_variant(sample, swapped, chunk_size)


def _conflicting_scopes(model, args):
    cs = model.cfg.chunk_size
    pairs = [tuple(make_f3_sample(**p, case="conflicting_scopes", step=st, tier="learned")
                   for st in (1, 2)) for p in _parents(args, model.cfg)]
    results = {}
    for mode in ("standard", "dup_id_swap", "fixed_record_switch"):
        per_family = []
        hits, abstain = [0, 0], [0, 0]
        for a, b in pairs:
            if mode == "dup_id_swap":
                a, b = _swap_duplicate_ids(a, cs), _swap_duplicate_ids(b, cs)
            elif mode == "fixed_record_switch":
                b = _f3_variant(b, a.memory.records, cs)
            both = True
            for j, sample in enumerate((a, b)):
                pred, gold, out = _answer(model, sample)
                ok = pred == gold
                hits[j] += ok
                both &= ok
                abstain[j] += not ok and (pred == [ABSTAIN_ID] or not out.selected_terminal_indices)
            per_family.append(both)
        n = len(pairs)
        row = dict(n=n, paired_acc=mean(per_family), family_ids=[a.family_id for a, _ in pairs],
                   per_family=per_family)
        for j in range(2):
            row[f"s{j + 1}_acc"] = hits[j] / n
            row[f"s{j + 1}_abstain_rate"] = abstain[j] / n
            row[f"s{j + 1}_wrong_rec_rate"] = (n - hits[j] - abstain[j]) / n
        results[mode] = row
    return results


def _aliasing_replay(model, args):
    samples = [make_f3_sample(**p, case="aliasing", step=st, tier="learned")
               for p in _parents(args, model.cfg) for st in (1, 2)]
    batched = model.forward_eval_batch(samples, [(None, None)])
    single, batch = [], []
    mismatches = 0
    for i, sample in enumerate(samples):
        pred, gold, _ = _answer(model, sample)
        other = batched[i, 0][0]
        mismatches += pred != other
        single.append(pred == gold)
        batch.append(other == gold)
    paired = [a and b for a, b in zip(single[::2], single[1::2])]
    return dict(n_events=len(samples), single_vs_batched_mismatches=mismatches,
                single_paired_acc=mean(paired), single_s1_acc=mean(single[::2]), single_s2_acc=mean(single[1::2]),
                batched_paired_acc=mean(a and b for a, b in zip(batch[::2], batch[1::2])),
                family_ids=[s.family_id for s in samples[::2]], per_family=paired)


def _sole_authorized(model, args):
    hits = total = 0
    ids, passed = [], []
    for parent in _parents(args, model.cfg):
        outcomes = []
        for case, steps in F3_STEPS.items():
            for step in range(1, steps + 1):
                sample = make_f3_sample(**parent, case=case, step=step, tier="typed")
                m = sample.memory
                authorized = sum(ok and r.scope_id == m.query_scope_id and r.entity_id == m.query_entity_id
                                 for ok, r in zip(m.eligible_mask, m.records))
                if authorized == 1:
                    pred, gold, _ = _answer(model, sample, ablation="oracle_route")
                    outcomes.append(pred == gold)
        ids.append(sample.family_id)
        passed.append(all(outcomes))
        hits += sum(outcomes)
        total += len(outcomes)
    return dict(n=total, em_hits=hits, em_acc=_rate(hits, total), family_ids=ids, per_family=passed)


def _four_premise_sample(base, order, partition, revoked, chunk_size):
    """Reuse the parent's learned alternative world, varying only groups and revocations."""
    by_name = {r.record_id: r for r in base.memory.records}
    proof = by_name["C"]
    hdr = proof.header_token_ids
    # The original alternative is AB|DE, with group tokens at the ends of edges 1 and 3.
    groups = {p: token for clause, token in zip(partition.split("|"), (hdr[7], hdr[13])) for p in clause}
    alive = any(set(clause).isdisjoint(revoked) for clause in partition.split("|"))
    records = []
    for name in "ABDE":
        r = by_name[name]
        suffix = (REVOKE,) if name in revoked else ()
        records.append(replace(r, physical_pos=len(records), header_token_ids=r.header_token_ids + suffix,
                               is_valid_gt=name not in revoked))
    edges = tuple(t for p in order for t in (EDGE, by_name[p].header_token_ids[1], groups[p]))
    records.append(replace(proof, physical_pos=len(records), header_token_ids=hdr[:5] + edges, is_valid_gt=alive))
    targets = ("C",) if alive else ()
    memory = replace(base.memory, records=tuple(records), valid_binding_ids=targets,
                     valid_terminal_ids=targets, valid_paths=(("C", "C"),) if alive else ())
    return make_sample(base.kind, base.family_id, memory, hdr[:2],
                       proof.payload_token_ids if alive else (ABSTAIN_ID,), chunk_size=chunk_size,
                       meta=dict(case="four_premise_fixed", tier="learned", alive=alive))


def _four_premise(model, args):
    orders = {"contiguous": "ABDE", "interleaved": "ADBE"}
    partitions = ("AB|DE", "AD|BE", "AE|BD")
    rows, ids, per_family = [], [], []
    for parent in list(_parents(args, model.cfg))[:32]:
        base = make_f3_sample(**parent, case="alternative", tier="learned", step=1)
        ids.append(base.family_id)
        correct = []
        for label, order in orders.items():
            for part in partitions:
                for revoked in combinations("ABDE", 2):
                    s = _four_premise_sample(base, order, part, revoked, model.cfg.chunk_size)
                    pred, gold, out = _answer(model, s)
                    idx = out.extras["inspected_header_indices"].index(4)
                    confidence = out.valid_logits[idx].float().sigmoid().item()
                    rows.append((label, part, s.meta["alive"], pred == gold, confidence))
                    correct.append(pred == gold)
        per_family.append(mean(correct))

    def summarize(subset):
        result = {}
        for name, alive in (("pos", True), ("neg", False)):
            hits = [r[3] for r in subset if r[2] == alive]
            result[name + "_n"] = len(hits)
            result[name + "_acc"] = mean(hits)
        return result

    result = summarize(rows)
    return dict(**result, n_families=len(ids), family_ids=ids, per_family=per_family,
                balanced_acc=(result["pos_acc"] + result["neg_acc"]) / 2,
                vC_pos_mean=mean(r[4] for r in rows if r[2]), vC_neg_mean=mean(r[4] for r in rows if not r[2]),
                by_order={key: summarize([r for r in rows if r[0] == key]) for key in orders},
                by_partition={key: summarize([r for r in rows if r[1] == key]) for key in partitions})


def _directory_suite(model, args, panels, manifest):
    parity = _verify_layouts(model, panels)
    device = model.backbone.embedding.weight.device
    partitions = _Partitions(model.cfg.terminal_header_budget, model.cfg.page_directory_num_prototypes, device)
    layouts, exhaustive, costs, shuffled, flat = {}, {}, {}, {}, {}
    for layout in LAYOUTS:
        layouts[layout] = {}
        for name, samples in panels.items():
            if not samples:
                continue
            ablation = "no_binding" if name == "f1_isolated_no_binding" else None
            # Reuse the first FP32 directory run for natural addresses and binding donors.
            queries = [] if layout == "sorted" and name in EXHAUSTIVE_PANELS else None
            swap = args.config_id == "A10" and name in ("f1_std", "f1_isolated")
            bindings = [] if layout == "sorted" and swap else None
            layouts[layout][name] = _paired(model, samples, layout, ablation, queries=queries, bindings=bindings)
            if queries is not None:
                exhaustive[name] = _exhaustive(model, samples, queries, partitions, costs)
            if bindings is not None:
                shuffled[name] = _shuffled_binding(model, samples, bindings)

    def gold(layout):
        return {name: _panel(model, panels[name], layout, "force_gold_page_only")[0]
                for name in EXHAUSTIVE_PANELS if name != "f2_M4"}

    four = None
    if args.config_id == "A10":
        flat = {name: _paired(model, panels[name], ablation="flat_top8") for name in EXHAUSTIVE_PANELS}
        four = _four_premise(model, args)
        manifest["four_premise_fixed_order"] = _manifest_entry(four["family_ids"])
    with torch.autocast(device.type, enabled=False):
        replay = _aliasing_replay(model, args)
        sole = _sole_authorized(model, args)
    m7 = _physical_m7(model, args)
    scopes = _conflicting_scopes(model, args)
    for name, cell in (("physical_m7", m7), ("conflicting_scopes", scopes["standard"]),
                       ("fp32_aliasing_replay", replay), ("sole_host_authorized_diagnostic", sole)):
        manifest[name] = _manifest_entry(cell["family_ids"])
    return dict(layouts=layouts, std_reord_membership_parity=parity, exhaustive=exhaustive,
                flat_top8=flat, shuffled_binding=shuffled, four_premise_fixed_order=four,
                gold_page_sorted=gold("sorted"), gold_page_random=gold("random_balanced"),
                physical_m7=m7, conflicting_scopes=scopes, fp32_aliasing_replay=replay,
                sole_host_authorized_diagnostic=sole, directory_costs=costs)


@torch.inference_mode()
def main(argv=None):
    args = _parse_args(argv)
    start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    arm = get_week1c_config(args.config_id).arm
    cfg = build_week1c_cfg(args.config_id, args.tiny)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("config_id", args.config_id) != args.config_id or saved.get("arm", arm) != arm:
        raise ValueError("Checkpoint and --config-id disagree")
    if "cfg" in saved and saved["cfg"] != cfg.to_dict():
        raise ValueError("Checkpoint configuration disagrees with --config-id or --tiny")
    step = saved.get("step", saved.get("train_meta", {}).get("step"))
    if not args.tiny and (args.split == "eval" or args.benchmark_seed == WEEK1C_EVAL_SEED):
        if saved.get("is_diagnostic_canary", False):
            raise ValueError("Confirmation diagnostics cannot use a canary checkpoint")
        if saved.get("budget_stop", False):
            raise ValueError("Confirmation diagnostics cannot use a budget-stopped checkpoint")
        planned = saved.get("train_meta", {}).get("planned_total_updates")
        if step != 512 or planned != 512:
            raise ValueError("Confirmation diagnostics require step=512 and planned_total_updates=512, "
                             f"got step={step} and planned_total_updates={planned}")
    slot_id = saved.get("slot_id")
    seed = saved["seed"]
    if arm == "c4_rtr":
        # forward_sample computes losses even in eval. Skip its post-route exhaustive
        # training loss, since we score all splits once from the actual natural query.
        cfg = replace(cfg, page_directory_supervision="single", page_directory_singleton_ce_weight=0.0,
                      binding_header_budget=ModelConfig.binding_header_budget)
    model = build_model(arm, cfg)
    model.load_state_dict(saved["model"])
    del saved
    model.to(device).eval()
    panels = _build_panels(args, cfg)
    identity = dict(split=args.split, benchmark_seed=args.benchmark_seed, n_families=args.n_families)
    manifest = {**identity, **{name: _manifest_entry([s.family_id for s in samples])
                              for name, samples in panels.items()}}
    result = dict(**identity, config_id=args.config_id, arm=arm, seed=seed, slot_id=slot_id, step=step,
                  timing_fixture=args.timing_fixture, tiny=args.tiny, family_manifest=manifest)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if arm == "c4_rtr":
            result.update(_directory_suite(model, args, panels, manifest))
        else:
            cell, _ = _panel(model, panels["f1_isolated"])
            result.update(cell)
    result["wall_sec"] = time.perf_counter() - start
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    main()
