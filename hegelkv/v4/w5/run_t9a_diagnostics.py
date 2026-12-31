"""Wave 5 NoLiMa halo falsifier and matched, post-selection reader interventions."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import torch

from hegelkv.v4.w3 import run_t7, runtime
from hegelkv.v4.w4 import run_path_a as w4
from hegelkv.v4.w4.semantic import derangement_indices
from . import contracts as c, panels
from .run_t9a_sparse import POOL_K, TOP_K, dense_tokenizer, load_panel, write_report


LENGTHS = (16384, 65536)
CONDITIONS = ("natural", "replaced_miss", "forced_needle_only", "forced_evidence_plus_neutral")
POOR_CONTAINMENT = 0.10  # Use the Wave 5 NoLiMa answer target as a descriptive reference.


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("halo", "reader_bottleneck"), required=True)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--model-path", type=Path, help="local reader tokenizer/model or tiny")
    p.add_argument("--bge-path", type=Path, help="local BGE model or tiny")
    p.add_argument("--route-manifest-json", type=Path)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--n-cases", "--n-items", type=int, default=100)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"))
    p.add_argument("--output-json", type=Path)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    a.needs_qwen = a.mode == "reader_bottleneck"
    a.skip_reader = not a.needs_qwen
    a.reader_layout = "Gsafe" if a.needs_qwen else None
    a.top_k, a.pool_k = TOP_K, POOL_K
    a.halo = 16  # W4 encoder default. Each index build overrides it explicitly.
    if a.n_cases < 1 or (a.mode == "halo" and a.n_cases < 2):
        p.error("use a positive case count and at least two cases for the halo shuffle")
    if not a.dry_run:
        if a.mode == "halo" and not a.bge_path:
            p.error("halo requires --bge-path")
        if a.needs_qwen and not a.route_manifest_json:
            p.error("reader_bottleneck requires --route-manifest-json")
        if not a.model_path:
            p.error("--model-path is required for the reader tokenizer")
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    a.dtype = a.dtype or ("bf16" if a.device == "cuda" else "fp32")
    if a.mode == "halo":
        a.data_dir = a.data_dir or Path("data")
        a.seed = c.CONFIRM_SEED if a.seed is None else a.seed
    return a


def _plan(args):
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    plan.update(track="T9A", suite="nolima", page_size=c.PAGE_SIZE, sink_tokens=c.SINK_TOKENS,
                local_window=c.LOCAL_WINDOW)
    if args.mode == "halo":
        plan.update(lengths=LENGTHS, alignments=["centered", "split"], halos=[0, 16],
                    query_controls=["real", "shuffled"])
    else:
        plan.update(eval_lens=16384, conditions=CONDITIONS, max_new_tokens=w4.GENERATION,
                    neutral_filler="repeated_newline_tokens",
                    poor_contains_ci_threshold=POOR_CONTAINMENT)
    return plan


def _halo_scores(ranked, gold_pages):
    """Join labels only after the full eligible ranking has frozen."""
    ranks = {page: i for i, (page, _) in enumerate(ranked, 1)}
    scores = dict(ranked)
    gold = set(gold_pages)
    if not gold or not gold <= ranks.keys():
        raise ValueError("halo probe requires eligible gold pages")
    neighbors = {p + d for p in gold for d in (-1, 1)}.difference(gold).intersection(ranks)
    pool = list(ranks)[:POOL_K]
    hits = set(pool[:TOP_K])
    best = min(ranks[p] for p in gold)
    return {
        "ranked_proposal_ids": pool, "gold_pages": sorted(gold), "n_gold_pages": len(gold),
        "gold_rank": best, "retained_pool_rank": best if best <= POOL_K else None,
        "gold_ranks": [ranks[p] for p in sorted(gold)],
        "best_neighbor_rank": min((ranks[p] for p in neighbors), default=None),
        "neighbor_only_capture": best > TOP_K and bool(hits & neighbors),
        "duplicate_adjacent_hits": sum(p + 1 in hits for p in hits),
        "gold_neighbor_pairs": sum(abs(p - q) == 1 for p in gold & hits for q in neighbors & hits),
        "full_coverage@16": gold <= hits, "hit@16": best <= TOP_K, "hit@64": best <= POOL_K,
        "center_score": max(scores[p] for p in gold),
        "gold_scores": [scores[p] for p in sorted(gold)],
    }


def _halo_summary(rows):
    cells, pairs, extensions = defaultdict(list), defaultdict(dict), defaultdict(dict)
    for r in rows:
        key = r["seq_len"], r["alignment"], r["shuffled"]
        cells[key + (r["halo"],)].append(r)
        pairs[key][r["base_index"], r["halo"]] = r
        extensions[r["base_index"], r["alignment"], r["shuffled"], r["halo"]][r["seq_len"]] = r
    for pair in extensions.values():
        before, after = (pair[n] for n in LENGTHS)
        c.validate_group_identity([before, after], ["local_context_hash", "query_hash", "book_idx"])
        for row in (before, after):
            row.update(center_score_16k=before["center_score"], center_score_64k=after["center_score"],
                       center_score_delta=after["center_score"] - before["center_score"])
    stats, attribution = [], []
    for (length, alignment, shuffled, halo), group in cells.items():
        means = {k: fmean(r[k] for r in group) for k in (
            "hit@16", "hit@64", "full_coverage@16", "neighbor_only_capture",
            "duplicate_adjacent_hits", "gold_rank", "center_score", "center_score_delta",
        )}
        stats.append(dict(seq_len=length, alignment=alignment, halo=halo, shuffled=shuffled,
                          n=len(group), **means))
    for (length, alignment, shuffled), group in pairs.items():
        matched = [(r, group[i, 16]) for (i, halo), r in group.items() if halo == 0]
        n = len(matched)
        new = sum(b["neighbor_only_capture"] and not a["neighbor_only_capture"] for a, b in matched)
        lost = sum(a["neighbor_only_capture"] and not b["neighbor_only_capture"] for a, b in matched)
        displaced = sum(a["hit@16"] and b["neighbor_only_capture"] for a, b in matched)
        attribution.append(dict(
            seq_len=length, alignment=alignment, shuffled=shuffled, n=n,
            center_hit_to_neighbor_only=displaced, center_miss_to_new_neighbor_only=new - displaced,
            center_miss_transfer_pp=100 * (new - displaced) / n,
            new_neighbor_only=new, lost_neighbor_only=lost, neighbor_only_delta_pp=100 * (new - lost) / n,
            hit_delta_pp=100 * fmean(b["hit@16"] - a["hit@16"] for a, b in matched),
            full_coverage_delta_pp=100 * fmean(
                b["full_coverage@16"] - a["full_coverage@16"] for a, b in matched),
        ))
    interpretation = []
    for length in LENGTHS:
        real = {a["alignment"]: a for a in attribution if a["seq_len"] == length and not a["shuffled"]}
        # A newly displaced gold hit was never a center miss under halo zero.
        wrong = any(a["center_miss_transfer_pp"] >= 5 for a in real.values())
        split_only = (real["split"]["full_coverage_delta_pp"] > 0
                      >= real["centered"]["full_coverage_delta_pp"])
        interpretation.append(dict(seq_len=length, wrong_page_attribution=wrong,
                                   cross_boundary_context=split_only, open=not (wrong or split_only)))
    return dict(cells=stats, attribution=attribution, interpretation=interpretation)


def _run_halo(args, job):
    tokenizer = job.engine.tokenizer
    root = args.data_dir
    probes, audit = panels.load_halo_falsifier_panel(
        root / "nolima" if (root / "nolima").is_dir() else root, tokenizer,
        n_cases=args.n_cases, seed=args.seed, lengths=LENGTHS,
    )
    encoder = w4._encoder(args)
    decoder = dense_tokenizer(tokenizer, "nolima")
    # Permute base questions once across both lengths, alignments and halo widths.
    questions = {p.base_index: p.item.question_ids for p in probes}
    texts = [c.strip_prompt_wrappers(tokenizer.decode(questions[i]), "nolima")
             for i in range(args.n_cases)]
    vectors = encoder.encode_queries_batch(texts)
    shuffle = derangement_indices(args.n_cases, args.seed)
    rows = []
    for p in probes:
        i = p.base_index
        case = run_t7.Case("nolima", p.seq_len, i, p.item)
        if case.question != questions[i]:
            raise ValueError("halo variants must have the same reader question")
        for halo in (0, 16):
            encoder.build(case.ids, decoder, visible_spans=case.spans, halo_tokens=halo)
            for shuffled, source in ((False, i), (True, shuffle[i])):
                ranked = encoder.score_embedding(vectors[source], eligible_pages=case.eligible)
                rows.append(dict(
                    status="ok", case_id=p.case_id, base_index=i, seq_len=p.seq_len, length=p.seq_len,
                    alignment=p.alignment,
                    halo=halo, shuffled=shuffled, query_index=source, query_hash=c.prompt_hash(texts[source]),
                    same_query=texts[source] == texts[i], question_hash=case.question_hash,
                    prefix_hash=case.prefix_hash, local_context_hash=p.local_context_hash,
                    exp_id=p.exp_id, book_idx=p.book_idx, depth=p.normalized_depth,
                    **_halo_scores(ranked, p.needle_pages),
                ))
    return dict(audit=audit, encoder_digest=encoder.encoder_digest, rows=rows,
                summary=_halo_summary(rows))


def _validate_route(case, row, archive, limit):
    pool, reads = row["ranked_proposal_ids"], row["physical_read_ids"]
    selected, padding = row["selected_before_padding"], row["neutral_padding_pages"]
    c.validate_no_duplicate_reads(pool)
    c.validate_no_duplicate_reads(selected + padding)
    c.validate_eligible_reads(pool, case.eligible)
    c.validate_chronological_reads(reads)
    c.validate_eligible_reads(reads, case.eligible)
    if (len(pool) > POOL_K or selected != pool[:len(selected)] or len(reads) != TOP_K
            or sorted(selected + padding) != reads or selected + padding != row["ranked_page_ids"]):
        raise ValueError("manifest must provide the original ranked and padded K=16 selection")
    layout = archive.build_layout(reads, max_pos=limit, n_online=len(case.question) + w4.GENERATION)
    expected = dict(prefix_hash=case.prefix_hash, question_hash=case.question_hash,
                    prompt_hash=c.prompt_hash(case.ids + case.question),
                    paired_hash=c.paired_route_hash_rope_independent(
                        pool, reads, layout.physical_token_indices))
    c.validate_group_identity([expected, row], list(expected))


def _reader_panel(args, manifest, job):
    if manifest["suite"] != "nolima" or manifest["eval_lens"] != 16384:
        raise ValueError("reader intervention requires a 16K NoLiMa manifest")
    panel = argparse.Namespace(**manifest)
    panel.data_dir = args.data_dir
    items, audit = load_panel(panel, job.engine.tokenizer)
    available = manifest["arms"]
    arms = args.arms or [a for a in ("S6", "S3", "D0_halo16") if a in available] or available
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(available):
        raise ValueError("choose distinct available manifest arms")
    routes = defaultdict(dict)
    for row in manifest["rows"]:
        arm, i = row["arm"], row["item_index"]
        if arm not in arms:
            continue
        if row["status"] != "ok" or arm in routes[i] or not 0 <= i < len(items):
            raise ValueError("expected one successful manifest per arm and item")
        routes[i][arm] = row
    indices = list(range(len(items)))
    if manifest.get("crossover_n"):
        indices = panels.select_balanced_crossover_subset(items, manifest["crossover_n"])
    if not indices or set(indices) != routes.keys() or any(set(routes[i]) != set(arms) for i in indices):
        raise ValueError("incomplete matched panel")
    if len(indices) > args.n_cases:
        subset = panels.select_balanced_crossover_subset([items[i] for i in indices], args.n_cases)
        indices = [indices[j] for j in subset]
    cases = [run_t7.Case("nolima", 16384, i, items[i]) for i in indices]
    # Fail before decoding any answer if prompts, tokenization or route hashes changed.
    for case in cases:
        archive = case.archive()
        for row in routes[case.number].values():
            _validate_route(case, row, archive, job.limit)
    return cases, routes, arms, audit


def _replace_miss(row, required):
    """Padding has the lowest priority. Preserve every retrieved evidence page."""
    ranked = row["selected_before_padding"] + row["neutral_padding_pages"]
    if len(required) > TOP_K:
        raise ValueError("needle exceeds the intervention budget")
    keep = [p for p in ranked if p not in required][:TOP_K - len(required)]
    return sorted(required.union(keep))


def _read_condition(args, job, case, archive, selection, neutral, filler):
    ids = case.ids
    if neutral:
        ids = list(case.ids)
        for page in neutral:
            ids[page * c.PAGE_SIZE:(page + 1) * c.PAGE_SIZE] = filler
        archive = runtime.RawArchiveStore(ids, visible_spans=case.spans, prefix_version=c.prompt_hash(ids))
    # The W4 reader receives only original question IDs and these fixed coordinates.
    fields, result = w4._read(args, job, case, archive, selection)
    metrics = {k: fields["metrics"][k] for k in ("contains_ci", "em_ci", "full_needle_coverage@16")}
    return dict(
        physical_read_ids=fields["physical_read_ids"], effective_k=fields["effective_k"],
        survivor_hash=fields["survivor_hash"], write_layout_hash=fields["write_layout_hash"],
        read_layout_hash=fields["read_layout_hash"], packed_tokens=result["packed_tokens"],
        reader_prefix_hash=c.prompt_hash(ids), reader_prompt_hash=c.prompt_hash(ids + case.question),
        text=result["text"], token_ids=result["token_ids"], stop_reason=result["stop_reason"],
        metrics=metrics,
    )


def _reader_rows(args, job, case, routes, arms):
    # Only the evaluator can introduce missing evidence, after validating every route.
    required = case.item.gold_needle_pages.intersection(case.eligible)
    replaced = {a: _replace_miss(routes[a], required) for a in arms}
    complete = {a: replaced[a] == routes[a]["physical_read_ids"] for a in arms}
    archive = case.archive()
    newline = job.engine.tokenizer.encode("\n", add_special_tokens=False)
    filler = (newline * c.PAGE_SIZE)[:c.PAGE_SIZE]
    if len(filler) != c.PAGE_SIZE:
        raise ValueError("tokenizer cannot represent neutral whitespace")
    cache = {}
    rows = []
    for arm in arms:
        route = routes[arm]
        variants = (route["physical_read_ids"], replaced[arm], sorted(required), replaced[arm])
        for condition, pages in zip(CONDITIONS, variants, strict=True):
            neutral = sorted(set(pages) - required) if condition == "forced_evidence_plus_neutral" else []
            # Greedy decoding is identical for identical inputs within this item.
            key = tuple(pages), tuple(neutral)
            reused = key in cache
            if not reused:
                selection = (w4.Selection(route["ranked_proposal_ids"], route["ranked_page_ids"])
                             if condition == "natural" else w4.Selection(pages, pages))
                cache[key] = _read_condition(args, job, case, archive, selection, neutral, filler)
            answer = cache[key]
            expected = complete[arm] if condition == "natural" else True
            if answer["metrics"]["full_needle_coverage@16"] != expected:
                raise ValueError("physical needle coverage disagrees with intervention")
            rows.append(dict(
                status="ok", item_index=case.number, arm=arm, condition=condition, reader_layout="Gsafe",
                prefix_hash=case.prefix_hash, question_hash=case.question_hash,
                prompt_hash=route["prompt_hash"], source_paired_hash=route["paired_hash"],
                exp_id=case.item.exp_id, book_idx=case.item.book_idx, natural_complete=complete[arm],
                common_complete=all(complete.values()), required_pages=sorted(required),
                neutral_pages=neutral, decode_reused=reused, **answer,
            ))
    return rows


def _reader_summary(rows, arms):
    def rates(group):
        return {k: fmean(r["metrics"][k] for r in group) if group else None
                for k in ("contains_ci", "em_ci")} | {"n": len(group)}

    def summarize(group):
        return {name: rates([r for r in group if r["condition"] == name]) for name in CONDITIONS}

    summary = {}
    for arm in arms:
        group = [r for r in rows if r["arm"] == arm]
        conditions = summarize(group)
        strata = dict(
            complete=summarize([r for r in group if r["natural_complete"]]),
            incomplete=summarize([r for r in group if not r["natural_complete"]]),
            common_complete=summarize([r for r in group if r["common_complete"]]),
        )
        pairs = defaultdict(dict)
        for r in group:
            pairs[r["item_index"]][r["condition"]] = r["metrics"]
        deltas = {}
        for left, right in (("forced_needle_only", "natural"), ("forced_evidence_plus_neutral", "replaced_miss")):
            deltas[f"{left}_minus_{right}"] = {
                k: 100 * sum(item[left][k] - item[right][k] for item in pairs.values()) / len(pairs)
                for k in ("contains_ci", "em_ci")
            }
        # Only the neutral comparison holds both evidence and physical coordinates fixed.
        interference = deltas["forced_evidence_plus_neutral_minus_replaced_miss"]["contains_ci"] >= 5
        poor = conditions["forced_needle_only"]["contains_ci"] < POOR_CONTAINMENT
        summary[arm] = dict(
            n=len(pairs), conditions=conditions, strata=strata, paired_deltas_pp=deltas,
            presentation_interference=interference, reader_limitation=poor,
            interpretation="presentation_interference" if interference else "reader_limitation" if poor else "open",
        )
    return summary


@torch.inference_mode()
def run(args):
    if args.device == "cpu" and str(args.bge_path) == "tiny":
        torch.set_num_threads(1)
    if args.mode == "reader_bottleneck":
        manifest = json.loads(args.route_manifest_json.read_text(encoding="utf-8"))
        c.assert_finite_json(manifest)
        args.data_dir = args.data_dir or Path(manifest["data_dir"])
        if args.seed is None:
            args.seed = manifest["seed"]
    job = w4._reader(args)
    report = dict(_plan(args), software_ref=c.software_ref(), **c.gpu_identity(args.device))
    if args.mode == "halo":
        report.update(_run_halo(args, job))
    else:
        cases, routes, arms, audit = _reader_panel(args, manifest, job)
        rows = [r for case in cases for r in _reader_rows(args, job, case, routes[case.number], arms)]
        report.update(arms=arms, audit=audit, rows=rows, loaded_items=len(cases), split=manifest["split"],
                      source_run_id=manifest["run_id"], source_cohort_hash=manifest["cohort_hash"],
                      cohort_hash=c.prompt_hash("".join(routes[case.number][arms[0]]["prompt_hash"]
                                                       for case in cases)),
                      summary=_reader_summary(rows, arms))
    report["tokenizer_digest"] = w4._tokenizer_digest(job.engine.tokenizer)
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.output_json and args.output_json.exists() and not args.overwrite:
        raise FileExistsError(args.output_json)
    write_report(args, _plan(args) if args.dry_run else run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
