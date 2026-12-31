"""Locked Wave 5 T9A selectors, detached scoring and paired Gsafe/D replay.

Use --split dev_w3 fresh_confirm_w4 for the combined screen. The W4 panel
draws have their own historical seeds, independent of the routing seed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import re
from statistics import fmean, median
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import torch

from hegelkv.v4.w3.run_t7 import Case
from hegelkv.v4.w4 import run_path_a as w4
from hegelkv.v4.w4.contracts import load_nolima_w4_panel
from hegelkv.v4.w4.expansion import QueryAssociativeExpander, is_informative_content_term
from hegelkv.v4.w4.semantic import derangement_indices
from . import contracts as c
from .expand import (
    _PROMPT_WORDS, Wave5AssociativeExpander, build_pre_filter_derangement, sample_df_matched_random_cues,
    score_combined_sparse,
)
from .gate import colocation_gate, extract_word_page_contributions, max_idf_gate
from .panels import (
    KU_W5_POLICIES, load_ku_w5_panel, load_nolima_w5_placement_panel,
    select_balanced_crossover_subset,
)
from .postings import Wave5PostingStore, _rrf_scores, pad_eligible_neutral

TOP_K, POOL_K = 16, 64
SPARSE = tuple(f"S{i}" for i in range(10))
GATED = frozenset((*SPARSE[5:], "D1"))
DENSE = ("D0_halo16", "D0_nohalo", "D0_halo16_shuf", "D0_nohalo_shuf")
ARMS = (*SPARSE, *DENSE, "D1", *w4.LEGACY)
DEV_SPLITS = ("dev_w3", "fresh_confirm_w4")
PLACEMENT = "placement_replication_w5"
PANEL_SEEDS = {"dev_w3": 1, "fresh_confirm_w4": 42, "stress_64k": 42, PLACEMENT: 611}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="screen_dev")
    parser.add_argument("--suite", choices=("nolima", "longmemeval_ku"), default="nolima")
    parser.add_argument("--split", nargs="+", choices=(*PANEL_SEEDS, "combined_dev"))
    parser.add_argument("--ku-policy", choices=KU_W5_POLICIES, default="fixed_pack")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, help="Local Qwen directory or tiny")
    parser.add_argument("--bge-path", type=Path, help="Local BGE directory or tiny")
    parser.add_argument("--eval-lens", type=int)
    parser.add_argument("--n-items", type=int, help="Per panel. Zero means all KU questions")
    parser.add_argument("--crossover-n", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(SPARSE))
    parser.add_argument("--reader-layout", choices=c.W5_SUPPORTED_LAYOUTS, default="Gsafe")
    parser.add_argument("--replay-d-arms", nargs="+", choices=ARMS, default=[])
    parser.add_argument("--skip-reader", action="store_true")
    parser.add_argument("--skip-d1-gate-check", action="store_true", help="Explicit ungated smoke only")
    parser.add_argument("--d1-screen-json", type=Path, help="Frozen development eligibility for D1")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.suite == "longmemeval_ku":
        if args.split or args.crossover_n is not None:
            parser.error("use --ku-policy for KU, --split and --crossover-n for NoLiMa")
        args.split = args.ku_policy
    elif not args.split:
        confirm = args.stage.startswith(("confirm", "transfer", "crossover", "placement"))
        args.split = PLACEMENT if confirm else ("stress_64k" if args.eval_lens == 65536 else "dev_w3")
    elif len(args.split) == 1:
        args.split = args.split[0]
    elif tuple(args.split) == DEV_SPLITS:
        args.split = "combined_dev"
    else:
        parser.error("only dev_w3 fresh_confirm_w4 may be combined")
    if args.split == "stress_64k":
        if args.eval_lens not in (None, 65536):
            parser.error("stress_64k requires 65536 tokens")
        args.eval_lens = 65536
    if args.eval_lens is None:
        args.eval_lens = 16384
    if args.n_items is None:
        args.n_items = 0 if args.suite != "nolima" else (200 if args.split == PLACEMENT else 100)
    if args.eval_lens <= 0 or args.n_items < int(args.suite == "nolima"):
        parser.error("invalid length or item count")
    if args.crossover_n is not None and args.crossover_n < 1:
        parser.error("--crossover-n must be positive")
    if args.seed is None:
        ku_confirm = args.suite == "longmemeval_ku" and args.stage.startswith("confirm")
        args.seed = c.CONFIRM_SEED if args.split == PLACEMENT or ku_confirm else c.DEV_SEED
    args.panel_seed = PANEL_SEEDS.get(args.split)
    args.arms = list(dict.fromkeys(args.arms))
    args.replay_d_arms = list(dict.fromkeys(args.replay_d_arms))
    if args.replay_d_arms and (args.reader_layout != "Gsafe" or not set(args.replay_d_arms) <= set(args.arms)):
        parser.error("D replay requires selected Gsafe arms")
    args.needs_qwen = not args.skip_reader or bool(set(args.arms) & {*SPARSE[3:], "D1", *w4.LEGACY})
    args.needs_bge = bool(set(args.arms) & {*DENSE, "D1"})
    args.top_k, args.pool_k, args.halo = TOP_K, POOL_K, 16
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dtype = args.dtype or ("bf16" if args.device == "cuda" else "fp32")
    if not args.dry_run:
        if not args.model_path:
            parser.error("--model-path is required for the reader tokenizer")
        if args.needs_bge and not args.bge_path:
            parser.error("dense arms require --bge-path")
    return args


def execution_plan(args):
    plan = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    return dict(plan, track="T9A", path="A", page_size=c.PAGE_SIZE, sink_tokens=c.SINK_TOKENS,
                local_window=c.LOCAL_WINDOW, max_new_tokens=w4.GENERATION, prompt_mode="chat",
                rrf_k=60, gate_trials=31, weak_lex_weight=0.15, local_files_only=True)


def write_report(args, report):
    c.assert_finite_json(report)
    payload = json.dumps(report, allow_nan=False, ensure_ascii=False, sort_keys=True)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    if args.dry_run or not args.output_json:
        print(payload)


def load_panel(args, tokenizer):
    """Reconstruct the entire original draw before any crossover subsetting."""
    root = Path(args.data_dir)
    if args.suite == "longmemeval_ku":
        path = root / "longmemeval_s_cleaned.json" if root.is_dir() else root
        items, audit = load_ku_w5_panel(path, tokenizer, seq_len=args.eval_lens,
                                        policy=args.ku_policy, max_items=args.n_items or None)
        if args.ku_policy == "fixed_pack":
            # The W4 fixed items omit missing source session counts.
            audit["missing_session_ids_for_questions"] = [
                str(row["question_id"]) for row in json.loads(path.read_text(encoding="utf-8"))
                if row["question_type"] == "knowledge-update"
                and set(row.get("answer_session_ids") or ()).difference(row["haystack_session_ids"])
            ]
        return items, dict(audit, split_kind=args.ku_policy)

    if (root / "nolima").is_dir():
        root = root / "nolima"
    options = dict(seq_len=args.eval_lens, n_items=args.n_items, prompt_mode="chat")
    if args.split == PLACEMENT:
        return load_nolima_w5_placement_panel(root, tokenizer, seed=PANEL_SEEDS[PLACEMENT], **options)
    panels = DEV_SPLITS if args.split == "combined_dev" else (args.split,)
    items, audits = [], {}
    for split in panels:
        part, audit = load_nolima_w4_panel(
            root, tokenizer, split="fresh_confirm" if split == "fresh_confirm_w4" else split,
            seed=PANEL_SEEDS[split], **options,
        )
        items.extend(part)
        audits[split] = dict(audit, panel_seed=PANEL_SEEDS[split])
    if len(panels) == 1:
        return items, audits[args.split]
    return items, dict(split_kind=args.split, panels=audits)


def dense_tokenizer(tokenizer, suite):
    """Apply W4 formatting to each visible halo window outside the encoder."""
    def decode(ids):
        return c.strip_prompt_wrappers(tokenizer.decode(ids), suite)
    return SimpleNamespace(decode=decode)


def _content_store(case, tokenizer):
    # W4 requires the format at ingest. Drop it before routing. The evaluator
    # has already unwrapped the query on a separate copy (w4._prepare_queries).
    store = Wave5PostingStore.build(case.ids, visible_spans=case.spans, tokenizer=tokenizer,
                                    strip_wrappers=True, suite=case.suite)
    return replace(store, _wrapper_suite=None)


def _ms(start):
    return (perf_counter() - start) * 1000


def _ties(scores):
    return sum(s == scores[TOP_K - 1] for s in scores) if len(scores) >= TOP_K else 0


def _control(store, ranked, extra_ms=0., *, exact=False, **diag):
    """Preserve historical controls' zero tails but never credit them."""
    ids, stats = ranked
    positive = [p for p, s in zip(ids, stats["scores"], strict=True) if s > 0]
    pool = (ids if exact else positive)[:POOL_K]
    return w4.Selection(
        pool, positive[:TOP_K], store.ingest_ms, stats["route_ms"] + extra_ms, store.posting_bytes,
        diag=dict(diag, real_support_size=len(positive), n_ties_at_16=_ties(stats["scores"][:len(positive)])),
    )


def _dense_routes(encoder, decoder, ids, spans, eligible, query, shuffled, arms, device):
    routes = {}
    for halo, name in ((16, "D0_halo16"), (0, "D0_nohalo")):
        if not {name, name + "_shuf"} & arms:
            continue
        encoder.build(ids, decoder, visible_spans=spans, halo_tokens=halo)
        for arm, source in ((name, query), (name + "_shuf", shuffled)):
            if arm not in arms:
                continue
            start = w4._now(device)
            ranked = encoder.score_embedding(source.vector, eligible_pages=eligible)
            pool = [p for p, _ in ranked[:POOL_K]]
            elapsed = source.tokenize_ms + source.encode_ms + w4._now(device) - start
            routes[arm] = w4.Selection(
                pool, pool[:TOP_K], encoder.ingest_ms, elapsed,
                dense_index_bytes=encoder.dense_index_bytes, encoder_digest=encoder.encoder_digest,
                diag=dict(halo_tokens=halo, shuffled=arm.endswith("_shuf"),
                          real_support_size=len(ranked), n_ties_at_16=_ties([s for _, s in ranked])),
            )
    return routes


def _query_words(query, tokenizer):
    words = set(re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", query.text.casefold()))
    words.update(tokenizer.decode([t]).strip().casefold() for t in set(query.ids))
    return words


def _expansion_diag(out):
    if out is None:
        return {}
    return dict(e1_terms=out.e1_terms, e2_terms=out.e2_terms, e1_raw_u=out.e1_raw_u,
                mediators=out.mediators, e2_phrases=out.e2_phrases, null_cache_bytes=out.null_cache_bytes,
                expand_e1_ms=out.expand_e1_ms, expand_e2_ms=out.expand_e2_ms, expand_ms=out.total_expand_ms)


def _score_cues(store, eligible, terms):
    start = perf_counter()
    scores = dict(store.score_weighted_terms_bm25(dict(terms), eligible_pages=eligible))
    return scores, _ms(start)


def _random_control(store, eligible, tokenizer, words, source_terms, lex, decision, seed):
    excluded = set(getattr(tokenizer, "all_special_ids", ()))
    if source_terms:
        source_words = {tokenizer.decode([t]).strip().casefold() for t, _ in source_terms}
        forbidden = words | source_words | _PROMPT_WORDS
        for token in store.df:
            text = tokenizer.decode([token])
            if text.strip().casefold() in forbidden or not is_informative_content_term(text):
                excluded.add(token)
    terms, stats = sample_df_matched_random_cues(
        source_terms, store.df, store.num_pages, excluded_tokens=excluded, seed=seed,
    )
    scores, _ = _score_cues(store, eligible, terms)
    pool, selected, _ = score_combined_sparse(lex, scores, eligible_pages=eligible, strong=decision.strong)
    return dict(stats, terms=terms, ranked_proposal_ids=pool, selected_before_padding=selected)


def _gated_routes(arms, store, eligible, query, donor_text, tokenizer, probe, seed,
                  lex, lex_ms, dense, check_visible, measure_union):
    start = perf_counter()
    contribs, dfs = extract_word_page_contributions(store, query.ids, eligible, tokenizer=tokenizer)
    word_ms = _ms(start)
    decisions = {}
    if arms - {"S7"}:
        decisions = dict.fromkeys(arms - {"S7"}, colocation_gate(contribs, eligible, seed=seed, n_trials=31))
    if "S7" in arms:
        decisions["S7"] = max_idf_gate(dfs, store.num_pages, word_contribs=contribs)
    weak = {a for a, d in decisions.items() if not d.strong}
    archive = store.offsets.keys()
    e1 = e2 = null = None
    words, words_ms = set(), 0.
    e1_scores, e2_scores, null_scores = ({}, 0.), ({}, 0.), ({}, 0.)
    # A separate E2-only dev measurement includes strong items. Never give
    # its scores or compute time to a strong lexical route.
    if weak or measure_union:
        start = perf_counter()
        words = _query_words(query, tokenizer)
        words_ms = _ms(start)
        e1 = probe.expand_item_e1(query.text, archive, query_words=words)
        if "S5" in weak:
            e1_scores = _score_cues(store, eligible, e1.e1_terms)
        if weak - {"S5"} or measure_union:
            e2 = probe.expand_item_e2(query.text, archive, query_words=words, e1_out=e1,
                                      check_phrase_visible=check_visible)
            e2_scores = _score_cues(store, eligible, e2.e2_terms)
    if "S8" in weak:
        # Run the donor prompts directly against the recipient's exclusions
        # and archive. This deranges both stages before vocabulary filtering
        # and never caches a donor logit tensor, even across two recipients.
        null = probe.expand_item_e2(donor_text, archive, query_words=words, keep_logits=False,
                                    check_phrase_visible=check_visible)
        null_scores = _score_cues(store, eligible, null.e2_terms)

    routes = {}
    for arm, decision in decisions.items():
        start = perf_counter()
        out, (exp, score_ms) = (e1, e1_scores) if arm == "S5" else (e2, e2_scores)
        if arm == "S8":
            out, (exp, score_ms) = null, null_scores
        if decision.strong:
            out, exp, score_ms = None, {}, 0.
        diag = dict(_expansion_diag(out), gate_strong=decision.strong, gate_empty=decision.empty,
                    gate_c1=decision.c1, gate_p_value=decision.p_value, gate_mode=decision.mode,
                    gate_ms=word_ms + decision.gate_ms, lexical_ties_at_16=_ties(list(lex.values())))
        if arm == "D1" and not decision.strong:
            # All positive E2 ranks can vote. Only the best 64 dense pages vote.
            ranked = _rrf_scores([list(exp.items()), [(p, 1.) for p in dense.pool]], None, 60, None)
            pool = [p for p, _ in ranked[:POOL_K]]
            selected = pool[:TOP_K]
            diag.update(branch="weak_e2_bge", real_support_size=len(ranked),
                        n_ties_at_16=_ties([s for _, s in ranked]))
        else:
            lexical = {} if arm == "S9" and not decision.strong else lex
            pool, selected, info = score_combined_sparse(
                lexical, exp, eligible_pages=eligible, strong=decision.strong,
                weak_lex_weight=0.0 if arm == "S9" else 0.15,
            )
            diag.update(info, real_support_size=len(lexical.keys() | exp.keys()))
            if arm == "S5":
                diag["branch"] = diag["branch"].replace("e2", "e1")
        route_ms = lex_ms + diag["gate_ms"] + score_ms + _ms(start)
        if out is not None:
            route_ms += words_ms + out.total_expand_ms
        route = w4.Selection(pool, selected, store.ingest_ms, route_ms, store.posting_bytes, diag=diag)
        if arm == "D1":
            route.dense_index_bytes = dense.dense_index_bytes
            route.encoder_digest = dense.encoder_digest
            route.ingest_ms += dense.ingest_ms
            diag.update(halo_tokens=0, dense_pool=dense.pool)
            if not decision.strong:
                route.route_ms += dense.route_ms - query.tokenize_ms
        if arm == "S8":
            diag["df_matched_random"] = _random_control(
                store, eligible, tokenizer, words, [] if decision.strong else e2.e2_terms,
                lex, decision, seed,
            )
        routes[arm] = route
    if measure_union:
        routes["S6"].diag.update(e2_pool_ids=list(e2_scores[0])[:POOL_K],
                                 e2_audit_only_ms=(words_ms + e2.total_expand_ms + e2_scores[1]
                                                   if decisions["S6"].strong else 0.))
    return routes


def _phrase_checker(ids, spans):
    def visible(first, second):
        for lo, hi in spans:
            while lo < hi - 1:
                try:
                    pos = ids.index(first, lo, hi - 1)
                except ValueError:
                    break
                if ids[pos + 1] == second:
                    return True
                lo = pos + 1
        return False
    return visible


def _freeze(route, eligible, spans, seed, key, *, exact=False):
    if isinstance(route, str):
        return
    start = perf_counter()
    c.validate_no_duplicate_reads(route.pool)
    c.validate_eligible_reads(route.pool, eligible)
    c.validate_no_hidden_page_access(route.pool, spans)
    before = route.selected
    if len(route.pool) > POOL_K or len(before) > TOP_K or before != route.pool[:len(before)]:
        raise ValueError("selection must be the supported prefix of the proposal")
    # S0, S2 and S3 retain their W4 zero-score physical tie order for parity.
    if exact:
        ranked = route.pool[:TOP_K]
        padding = ranked[len(before):]
    else:
        ranked, padding = pad_eligible_neutral(before, eligible, TOP_K, seed=seed, item_key=key)
    route.selected = ranked
    route.diag.update(selected_before_padding=before, neutral_padding_pages=padding)
    route.route_ms += _ms(start)
    c.validate_chronological_reads(sorted(ranked))
    c.validate_eligible_reads(ranked, eligible)
    c.validate_no_hidden_page_access(ranked, spans)
    c.validate_detached_scoring(route.diag)


def _propose(arms, public, query, shuffled, donor_text, *, job, encoder, decoder,
             legacy_probe, probe, seed, measure_union):
    """Only public token sequences, preprocessed queries and channel settings enter here."""
    tokenizer = job.engine.tokenizer
    ids, eligible, spans = public.ids, public.eligible, public.spans
    options = dict(eligible_pages=eligible, top_k=len(eligible))
    routes = {}
    if "S0" in arms:
        raw = Wave5PostingStore.build(ids, visible_spans=spans, strip_wrappers=False)
        routes["S0"] = _control(raw, raw.route_idf(public.question, **options), exact=True)
    store = query.store
    if "S1" in arms:
        ranked = store.route_content_idf(query.ids, tokenizer=tokenizer, **options)
        routes["S1"] = _control(store, ranked, query.tokenize_ms)
    if "S2" in arms or GATED & arms:
        ranked = store.route_bm25(query.ids, content_only=True, tokenizer=tokenizer, **options)
        if "S2" in arms:
            routes["S2"] = _control(store, ranked, query.tokenize_ms, exact=True)
        pages, stats = ranked
        lex = {p: s for p, s in zip(pages, stats["scores"], strict=True) if s > 0}
        lex_ms = query.tokenize_ms + stats["route_ms"]
    for arm, mode in (("S3", "rrf"), ("S4", "expansion_only")):
        if arm in arms:
            expansion = query.expansion
            ranked = legacy_probe.route_with_expansion(store, query.ids, expansion.terms,
                                                        mode=mode, **options)
            routes[arm] = _control(store, ranked, query.tokenize_ms + expansion.expand_ms,
                                   exact=arm == "S3", expanded_terms=expansion.terms,
                                   expand_ms=expansion.expand_ms, mode=mode)
    if encoder is not None:
        routes.update(_dense_routes(encoder, decoder, ids, spans, eligible, query, shuffled,
                                    arms, encoder.device.type))
    if GATED & arms:
        gated = _gated_routes(
            GATED & arms, store, eligible, query, donor_text, tokenizer, probe, seed,
            lex, lex_ms, routes.get("D0_nohalo"), _phrase_checker(ids, spans), measure_union,
        )
        routes.update(gated)
    legacy = [arm for arm in w4.LEGACY if arm in arms]
    if legacy:
        limits = SimpleNamespace(top_k=TOP_K, pool_k=len(eligible))
        for arm, route in w4._legacy_routes(limits, job, public, legacy).items():
            if not isinstance(route, str):
                route.diag["real_support_size"] = len(route.pool)
                route.pool = route.pool[:POOL_K]
            routes[arm] = route
    key = c.prompt_hash(query.text)
    for arm, route in routes.items():
        _freeze(route, eligible, spans, seed, key, exact=arm in ("S0", "S2", "S3"))
        if arm == "S8":
            control = route.diag["df_matched_random"]
            selected, pad = pad_eligible_neutral(control["selected_before_padding"], eligible,
                                                 TOP_K, seed=seed, item_key=key)
            control.update(physical_read_ids=sorted(selected), neutral_padding_pages=pad)
    return routes


def _dev_panel(args):
    return (args.suite == "nolima" and args.eval_lens == 16384
            and args.split in (*DEV_SPLITS, "combined_dev"))


def _freeze_panel(args, job, cases, report):
    tokenizer = job.engine.tokenizer
    arms = set(args.arms)
    if "D1" in arms:
        arms.add("D0_nohalo")
        if _dev_panel(args):
            arms.add("S6")
    measure_union = (_dev_panel(args) and (args.skip_reader or "D1" in arms)
                     and {"S6", "D0_nohalo"} <= arms)
    n = len(cases)
    if n < 2:
        arms.difference_update(("S8", *DENSE[2:]))
    partners = derangement_indices(n, args.seed) if arms.intersection(DENSE[2:]) else range(n)
    donors = range(n)
    if "S8" in arms:
        # The evaluator chooses donors. The selector sees only the other query text.
        families = [case.item.exp_id.removesuffix("Inv") if args.suite == "nolima" else
                    c.strip_prompt_wrappers(tokenizer.decode(case.question), args.suite).casefold()
                    for case in cases]
        donors, report["s8_derangement"] = build_pre_filter_derangement(families, seed=args.seed)

    start = w4._now(args.device)
    encoder = w4._encoder(args) if arms.intersection(DENSE) else None
    if encoder is not None:
        report.update(encoder_digest=encoder.encoder_digest,
                      encoder_weight_bytes=w4.runtime.tensor_bytes(list(encoder.model.parameters())))
    decoder = dense_tokenizer(tokenizer, args.suite)
    legacy_probe = probe = None
    if arms.intersection(("S3", "S4")):
        legacy_probe = QueryAssociativeExpander(job.engine.model, tokenizer, device=args.device)
    if arms & GATED:
        probe = Wave5AssociativeExpander(
            job.engine.model, tokenizer, device=args.device, model_id=str(args.model_path),
            tokenizer_digest=report["tokenizer_digest"], dtype_str=args.dtype,
        )
    report["selector_init_ms"] = w4._now(args.device) - start
    queries = w4._prepare_queries(args, cases, tokenizer, encoder)
    # The W3 Job also owns the CLI namespace. Its suite and panel fields
    # must never reach a selector, including a legacy selector.
    selector_job = SimpleNamespace(engine=job.engine, limit=job.limit)
    frozen = []
    # Reproduce the W4 A7 batches, releasing posting stores as each item freezes.
    batch_size = 4 if legacy_probe else 1
    for start in range(0, n, batch_size):
        batch = queries[start:start + batch_size]
        if arms.intersection(SPARSE[1:]) or "D1" in arms:
            for i, query in enumerate(batch, start):
                query.store = _content_store(cases[i], tokenizer)
        if legacy_probe:
            outputs = legacy_probe.expand_batch([q.text for q in batch], [q.store.offsets.keys() for q in batch])
            for query, out in zip(batch, outputs, strict=True):
                query.expansion = out
        for i, query in enumerate(batch, start):
            case = cases[i]
            public = SimpleNamespace(ids=case.ids, question=case.question, excluded=case.excluded,
                                     eligible=case.eligible, spans=case.spans)
            c.validate_public_selector_inputs(vars(public))
            routes = _propose(
                arms, public, query, queries[partners[i]], queries[donors[i]].text,
                job=selector_job, encoder=encoder, decoder=decoder, legacy_probe=legacy_probe,
                probe=probe, seed=args.seed, measure_union=measure_union,
            )
            query.store = None
            for arm in set(args.arms) - arms:
                routes[arm] = "shuffled control requires at least two questions"
            if "S8" in arms:
                routes["S8"].diag.update(donor_index=cases[donors[i]].number,
                                         donor_same_family=families[i] == families[donors[i]],
                                         pre_filter_derangement=True)
            for arm in arms.intersection(DENSE):
                source = partners[i] if arm.endswith("_shuf") else i
                routes[arm].diag["dense_query_index"] = cases[source].number
            frozen.append(routes)
    if probe:
        report.update(null_cache_bytes=probe.null_cache.cache_bytes, null_cache_build_ms=probe.null_cache.build_ms)
    return frozen


def _dev_screen(cases, frozen):
    """Panel-level upper bound only. Never choose an item's channel from its hit."""
    if not cases or "S6" not in frozen[0]:
        return {}
    pool_hits = final_hits = union_hits = gain = 0
    measured = "e2_pool_ids" in frozen[0]["S6"].diag
    for case, routes in zip(cases, frozen, strict=True):
        gold = case.item.gold_needle_pages
        s6 = routes["S6"]
        pool_hits += bool(gold.intersection(s6.pool))
        final_hits += bool(gold.intersection(s6.selected))
        if measured:
            e2_hit = bool(gold.intersection(s6.diag["e2_pool_ids"]))
            dense_hit = bool(gold.intersection(routes["D0_nohalo"].pool))
            union_hits += e2_hit or dense_hit
            gain += dense_hit and not e2_hit
            s6.diag.update(e2_hit_at_64=e2_hit, nohalo_bge_hit_at_64=dense_hit,
                           e2_plus_nohalo_bge_pool_union=e2_hit or dense_hit,
                           new_support_over_e2=dense_hit and not e2_hit)
    n = len(cases)
    pool, hit = pool_hits / n, final_hits / n
    return dict(n=n, s6_pool_at_64=pool, s6_hit_at_16=hit, stop_large_generation=pool < .60,
                ranking_failure=pool >= .60 and hit < .45,
                e2_plus_nohalo_bge_pool_union_rate=union_hits / n if measured else None,
                new_support_over_e2_pp=100 * gain / n if measured else None,
                d1_eligibility=union_hits / n >= .75 and gain / n >= .10 if measured else None)


def _d1_allowed(args, report):
    if args.skip_d1_gate_check:
        return True
    screen = report
    if args.d1_screen_json:
        screen = json.loads(args.d1_screen_json.read_text(encoding="utf-8"))
        c.assert_finite_json(screen)
        identity = ("model_path", "tokenizer_digest", "encoder_digest", "dtype")
        if (screen["suite"] != "nolima" or screen["split"] not in (*DEV_SPLITS, "combined_dev")
                or not screen["skip_reader"]
                or screen["eval_lens"] != 16384 or screen["reader_layout"] != "Gsafe"
                or any(screen[k] != report[k] for k in identity)):
            raise ValueError("incompatible D1 development screen")
        if args.split == PLACEMENT and (screen["split"] != "combined_dev" or screen["loaded_items"] != 200):
            raise ValueError("placement D1 needs both complete 100-item development panels")
    gate = screen.get("dev_screen", {})
    return (gate.get("d1_eligibility") is True and gate["e2_plus_nohalo_bge_pool_union_rate"] >= .75
            and gate["new_support_over_e2_pp"] >= 10.)


def _cue_metrics(evidence, diag, words, tokenizer):
    stages = {stage: {t for t, _ in diag.get(key, ())}
              for stage, key in (("a7", "expanded_terms"), ("e1", "e1_terms"), ("e2", "e2_terms"))}
    stages["e2_new"] = stages["e2"] - stages["e1"]
    stages["mediators"] = {m["first_token_id"] for m in diag.get("mediators", ())}
    cues = stages["a7"] | stages["e1"] | stages["e2"]
    novelty = fmean(tokenizer.decode([t]).strip().casefold() not in words for t in cues) if cues else None
    return dict(cue_novelty=novelty, cue_evidence_by_stage={
        stage: dict(count=len(tokens), matched_ids=sorted(tokens & evidence), hit=bool(tokens & evidence))
        for stage, tokens in stages.items()
    })


def _trace(args, job, case, archive, arm, route, common, audit, annotations):
    reason = route if isinstance(route, str) else None
    # Pass only the frozen physical manifest and timing to the W4 reader.
    reader_route = None if reason else replace(route, diag={"expand_ms": route.diag.get("expand_ms", 0.)})
    row = w4._trace(args, job, case, archive, arm, reader_route, common, audit["split_kind"], reason=reason)
    split = args.split
    if split == "combined_dev":
        split = "dev_w3" if case.number < args.n_items else "fresh_confirm_w4"
    row.update(cost_tier=("dense_hybrid" if arm == "D1" else "dense" if arm in DENSE
                          else "legacy" if arm in w4.LEGACY else "sparse"), split=split)
    if row["status"] != "ok":
        return row
    row.pop("route_diag")
    diag = route.diag
    row.update(paired_hash=row["route_hash_rope_indep"], gate_mode=None, gate_strong=None,
               gate_empty=None, gate_c1=None, gate_p_value=None, gate_ms=0., n_ties_at_16=None,
               real_support_size=len(route.pool), e1_terms=[], e2_terms=[], mediators=[],
               null_cache_bytes=0, expand_e1_ms=0., expand_e2_ms=0.,
               route_ms=route.route_ms, ingest_ms=route.ingest_ms)
    row.update(diag)
    row.update(annotations)
    metrics = row["metrics"]
    item = case.item
    if case.suite == "nolima":
        gold = item.gold_needle_pages
        row.update(base_family=item.exp_id.removesuffix("Inv"), needle_span=list(item.needle_span))
    else:
        gold = item.latest_evidence_pages | item.earlier_evidence_pages
        if gold and item.question_id in audit.get("missing_session_ids_for_questions", ()):
            metrics["evidence_cohort"] = "partial"
    before = row["selected_before_padding"]
    supported = route.pool[:row["real_support_size"]]
    metrics["hit@16_before_pad"] = bool(gold.intersection(before))
    metrics["hit@64_positive"] = bool(gold.intersection(supported))
    metrics["mrr"] = w4._reciprocal_rank(before, gold)
    metrics["proposal_mrr"] = w4._reciprocal_rank(supported, gold)
    if arm == "S8":
        control = row["df_matched_random"]
        row["df_matched_random"] = dict(control, **{
            key: bool(gold.intersection(control[field])) for key, field in (
                ("hit@64", "ranked_proposal_ids"), ("hit@16_before_pad", "selected_before_padding"),
                ("hit@16", "physical_read_ids"),
            )
        })
    return row


def _annotations(case, routes, tokenizer):
    spans = [case.item.needle_span] if case.suite == "nolima" else case.item.evidence_spans
    evidence = {t for lo, hi in spans for t in case.ids[lo:hi]}
    text = c.strip_prompt_wrappers(tokenizer.decode(case.question), case.suite)
    words = _query_words(w4.RetrievalQuery(text, tokenizer.encode(text, add_special_tokens=False), 0.),
                         tokenizer)
    # Bind each draw to its exact text, even for readers with different token IDs.
    source = {}
    if case.suite == "nolima":
        prefix = tokenizer.decode(case.ids)
        source = dict(source_span=dict(start=0, end=len(prefix), unit="characters",
                                       text_hash=c.prompt_hash(prefix),
                                       question_text_hash=c.prompt_hash(tokenizer.decode(case.question))))
    return {a: dict(source, **_cue_metrics(evidence, r.diag, words, tokenizer))
            for a, r in routes.items() if not isinstance(r, str)}


def _summarize(rows):
    summary = w4._summarize([dict(row, branch=row["arm"]) for row in rows])
    for arm, stats in summary.items():
        valid = [r for r in rows if r["arm"] == arm and r["status"] == "ok"]
        if not valid:
            continue
        stats["branch_fractions"] = {b: n / len(valid) for b, n in Counter(r["branch"] for r in valid).items()}
        stats["mean_real_support_size"] = fmean(r["real_support_size"] for r in valid)
        stats["cutoff_tie_rate"] = fmean((r["n_ties_at_16"] or 0) > 1 for r in valid)
        if arm in GATED:
            stats["latency_by_gate"] = {}
            for strong in (True, False):
                group = [r for r in valid if r["gate_strong"] == strong]
                times = dict(n=len(group))
                if group:
                    for key in ("ingest_ms", "route_ms"):
                        values = sorted(r[key] for r in group)
                        times[key] = dict(p50=median(values), p95=values[(95 * len(values) - 1) // 100])
                stats["latency_by_gate"]["strong" if strong else "weak"] = times
        if arm == "S8":
            random = [r["df_matched_random"] for r in valid]
            stats["df_matched_random"] = dict(
                shortage_count=sum(r["shortage_count"] for r in random),
                items_with_shortage=sum(r["shortage_count"] > 0 for r in random),
                **{key: fmean(r[key] for r in random) for key in ("hit@16", "hit@16_before_pad", "hit@64")},
            )
    return summary


@torch.inference_mode()
def run(args):
    if args.device == "cpu" and str(args.bge_path) == "tiny":
        torch.set_num_threads(1)
    start = w4._now(args.device)
    job = w4._reader(args)
    init_ms = w4._now(args.device) - start
    tokenizer = job.engine.tokenizer
    items, audit = load_panel(args, tokenizer)
    if not items and not audit.get("skipped_ids"):
        raise ValueError("no evaluable items in panel")
    indices = (select_balanced_crossover_subset(items, args.crossover_n)
               if args.crossover_n else list(range(len(items))))
    cases = [Case(args.suite, args.eval_lens, i, items[i]) for i in indices]
    common = dict(run_id=uuid4().hex, software_ref=c.software_ref(), seed=args.seed,
                  tokenizer_digest=w4._tokenizer_digest(tokenizer), dtype=args.dtype,
                  max_pos=job.limit, **c.gpu_identity(args.device))
    prompts = [c.prompt_hash(case.ids + case.question) for case in cases]
    report = dict(execution_plan(args), **common, split_kind=audit["split_kind"], audit=audit,
                  loaded_items=len(cases), cohort_hash=c.prompt_hash("".join(prompts)), model_init_ms=init_ms)
    frozen = _freeze_panel(args, job, cases, report)
    # No access to evidence, targets or reader answers in the proposal phase.
    if _dev_panel(args) and (args.skip_reader or "D1" in args.arms):
        report["dev_screen"] = _dev_screen(cases, frozen)
    if "D1" in args.arms:
        report["d1_allowed"] = _d1_allowed(args, report)
        if not report["d1_allowed"]:
            for routes in frozen:
                routes["D1"] = "D1 requires a passing development E2/no-halo BGE union screen"
    rows, replay = [], []
    d_args = argparse.Namespace(**dict(vars(args), reader_layout="D"))
    for case, prompt, routes in zip(cases, prompts, frozen, strict=True):
        archive = case.archive()
        meta = dict(common, prompt_hash=prompt)
        annotations = _annotations(case, routes, tokenizer)
        for arm in args.arms:
            inputs = (job, case, archive, arm, routes[arm], meta, audit, annotations.get(arm, {}))
            row = _trace(args, *inputs)
            rows.append(row)
            if arm in args.replay_d_arms:
                other = _trace(d_args, *inputs)
                if row["status"] != other["status"]:
                    raise ValueError("D replay status mismatch")
                if row["status"] == "ok":
                    c.assert_paired_geometry_inputs(row, other)
                    c.validate_group_identity([row, other], ["paired_hash", "prompt_hash",
                                                             "ranked_proposal_ids", "physical_read_ids"])
                replay.append(other)
    for qid in audit.get("skipped_ids", ()):
        for arm in args.arms:
            rows.append(dict(arm=arm, branch=arm, suite=args.suite, question_id=qid, status="unsupported",
                             reason="fixed-pack evidence exceeds the budget", reader_layout=args.reader_layout))
    report.update(rows=rows, summary=_summarize(rows), replay_d_rows=replay,
                  replay_d_summary=_summarize(replay))
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.output_json and args.output_json.exists() and not args.overwrite:
        raise FileExistsError(args.output_json)
    write_report(args, execution_plan(args) if args.dry_run else run(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
