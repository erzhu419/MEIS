"""Wave 4 retrieval and frozen-reader evaluation, run with python -m hegelkv.v4.w4.run_path_a.

The W3 controls see the exact reader question. Only the new channels use a
separate, unwrapped retrieval query. A proposal pool never enters the reader.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field, replace
import json
import math
from pathlib import Path
import random
from statistics import fmean, median
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import uuid4

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.sota_bench import metrics
from hegelkv.v4.track2_recompress import _QuestionSelector
from hegelkv.v4.w3 import run_t7, runtime
from hegelkv.v4.w4.contracts import (
    W4ByteAccounting, W4TimingStats, W4TraceRecord, assert_finite_json,
    gpu_identity, load_ku_fixed_pack_items, load_ku_w4_items, load_nolima_w4_panel,
    paired_route_hash_rope_independent, prompt_hash, software_ref, strip_prompt_wrappers,
    survivor_hash,
)
from hegelkv.v4.w4.semantic import (
    BGE_QUERY_INSTRUCTION, CompactSemanticIndex, ShortlistMaxSimReranker,
    build_rrf_and_split_proposals, derangement_indices,
)

if TYPE_CHECKING:
    from hegelkv.v4.w4.expansion import ExpansionResult
    from hegelkv.v4.w4.postings import SparsePostingStore


STAGES = ("screen_dev", "confirm_fresh", "ku_policies", "transfer_3b")
KU_POLICIES = ("fixed_pack", "oldest_first", "newest_complete_chronological",
               "full_authorized_history")
BASELINES = ("A0_random", "A1_lexical", "A2_idf", "A3_bm25")
DENSE = ("A4_bge", "A4_bge_nohalo", "A4_bge_shuf")
FUSION = ("A5_bm25_bge_rrf", "A5_bge_shuf", "A6_8lex_8bge")
EXPANSION = ("A7_assoc_expand", "A8_assoc_shuf")
MAXSIM = ("A9_shortlist_maxsim", "A9_order_shuf", "A9_query_shuf")
LEGACY = ("legacy_snapkv", "legacy_quest_hiertree")
ARMS = BASELINES + DENSE + FUSION + EXPANSION + MAXSIM + LEGACY
USES_BGE = frozenset(DENSE + FUSION + MAXSIM)
USES_BM25 = frozenset(("A3_bm25",) + FUSION + MAXSIM)
SHUFFLED = {"A4_bge_shuf", "A5_bge_shuf", "A8_assoc_shuf", "A9_query_shuf"}
GENERATION = 32


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--suite", choices=("nolima", "longmemeval_ku"), default="nolima")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path, help="local Qwen directory or tiny")
    parser.add_argument("--bge-path", type=Path, help="local BGE directory or tiny for smoke tests")
    parser.add_argument("--eval-lens", type=int, default=16384)
    parser.add_argument("--n-items", type=int)
    parser.add_argument("--ku-policy", choices=KU_POLICIES, default="fixed_pack")
    parser.add_argument("--reader-layout", choices=("Gsafe", "C"), default="Gsafe")
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--top-k", default=16, type=int)
    parser.add_argument("--pool-k", default=64, type=int)
    parser.add_argument("--halo", default=16, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-reader", action="store_true")
    args = parser.parse_args(argv)
    if args.n_items is None:
        args.n_items = 100 if args.suite == "nolima" else 0
    if args.n_items < 0 or (args.n_items == 0 and args.suite == "nolima"):
        parser.error("use a positive item count or 0 for all KU items")
    if not 1 <= args.top_k <= args.pool_k <= 64 or args.halo < 0 or args.eval_lens <= 0:
        parser.error("need 1 <= top-k <= pool-k <= 64, a nonnegative halo and a positive length")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dtype = args.dtype or ("fp16" if args.device == "cuda" else "fp32")
    if args.arms is None:
        args.arms = list(BASELINES + (DENSE + FUSION if args.bge_path else ()))
    args.arms = list(dict.fromkeys(args.arms))
    args.needs_qwen = not args.skip_reader or bool(set(args.arms).intersection(EXPANSION + MAXSIM + LEGACY))
    args.needs_bge = bool(USES_BGE.intersection(args.arms))
    if not args.dry_run:
        if not args.model_path:
            parser.error("--model-path is required for the reader tokenizer")
        if args.needs_bge and not args.bge_path:
            parser.error("dense arms require --bge-path")
    if args.suite == "longmemeval_ku":
        args.split = args.ku_policy
    elif args.stage == "confirm_fresh":
        args.split = "fresh_confirm"
    else:
        args.split = "stress_64k" if args.eval_lens == 65536 else "dev_w3"
    # The archived W3 cohort was sampled with seed 1. Never redraw it for a control.
    args.panel_seed = 1 if args.split == "dev_w3" else args.seed
    return args


def execution_plan(args):
    plan = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    return dict(plan, path="A", page_size=64, sink_tokens=64, local_window=512,
                max_new_tokens=GENERATION, prompt_mode="chat", local_files_only=True,
                bm25={"k1": 1.2, "b": 0.75}, rrf_k=60, maxsim_layers=2, idf_cap=5.0,
                bge_instruction=BGE_QUERY_INSTRUCTION,
                external_prior=("tiny_test_encoder" if str(args.bge_path) == "tiny"
                                else "BAAI/bge-small-en-v1.5") if args.needs_bge else None)


def _load_panel(args, tokenizer):
    root = args.data_dir
    if args.suite == "nolima":
        return load_nolima_w4_panel(
            root / "nolima" if (root / "nolima").is_dir() else root, tokenizer,
            split=args.split, seq_len=args.eval_lens, n_items=args.n_items,
            seed=args.panel_seed, prompt_mode="chat",
        )
    path = root / "longmemeval_s_cleaned.json" if root.is_dir() else root
    options = dict(seq_len=args.eval_lens, max_items=args.n_items or None, prompt_mode="chat")
    skipped = []
    if args.ku_policy == "fixed_pack":
        items = load_ku_fixed_pack_items(path, tokenizer, skipped=skipped, **options)
    else:
        items = load_ku_w4_items(path, tokenizer, policy=args.ku_policy, **options)
    return items, dict(split_kind=args.ku_policy, skipped_question_ids=skipped)


def _reader(args):
    """Skip the entire LM load on a sparse or BGE retrieval-only screen."""
    if args.needs_qwen:
        return run_t7.Job(argparse.Namespace(**vars(args), model_tag=None))
    if str(args.model_path) == "tiny":
        from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer
        tokenizer = _TinyTokenizer()
    else:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    return SimpleNamespace(engine=SimpleNamespace(tokenizer=tokenizer), limit=32768)


def _encoder(args):
    options = dict(device=args.device, dtype=args.dtype, halo_tokens=args.halo)
    if str(args.bge_path) != "tiny":
        return CompactSemanticIndex(args.bge_path, **options)

    # A small, seeded CLS encoder for offline end-to-end checks only.
    from transformers import BertConfig, BertModel

    class TinyBatchTokenizer:
        def __call__(self, texts, **kwargs):
            rows = [torch.tensor([1, *(b + 3 for b in text.encode()[:510]), 2]) for text in texts]
            ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            return {"input_ids": ids, "attention_mask": ids.ne(0).long()}

    config = BertConfig(vocab_size=259, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2)
    # The same tiny BGE must be used whether or not Qwen consumed RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = BertModel(config)
    return CompactSemanticIndex(model=model, tokenizer=TinyBatchTokenizer(), **options)


def _now(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter() * 1000


@dataclass
class RetrievalQuery:
    """Derived public inputs kept separate from the reader's token sequence."""
    text: str
    ids: list[int]
    tokenize_ms: float
    vector: torch.Tensor | None = None
    encode_ms: float = 0.
    store: SparsePostingStore | None = None
    expansion: ExpansionResult | None = None
    idf: dict[int, float] = field(default_factory=dict)
    idf_ms: float = 0.


@dataclass
class Selection:
    """Ranked proposal centers and the final remote read manifest, before layout."""
    pool: list[int]
    selected: list[int]
    ingest_ms: float = 0.
    route_ms: float = 0.
    posting_bytes: int = 0
    dense_index_bytes: int = 0
    encoder_digest: str = ""
    diag: dict = field(default_factory=dict)


def _store(case, tokenizer, *, strip):
    from hegelkv.v4.w4.postings import SparsePostingStore

    return SparsePostingStore.build(case.ids, visible_spans=case.spans, tokenizer=tokenizer,
                                    strip_wrappers=strip, suite=case.suite)


def _prepare_queries(args, cases, tokenizer, encoder):
    queries = []
    for case in cases:
        start = perf_counter()
        text = strip_prompt_wrappers(tokenizer.decode(case.question), args.suite)
        ids = tokenizer.encode(text, add_special_tokens=False)
        queries.append(RetrievalQuery(text, ids, (perf_counter() - start) * 1000))
    if encoder is not None:
        start = _now(args.device)
        vectors = encoder.encode_queries_batch([q.text for q in queries])
        elapsed = (_now(args.device) - start) / len(queries)
        for query, vector in zip(queries, vectors, strict=True):
            query.vector = vector
            query.encode_ms = elapsed
    return queries


def _prepare_expansions(args, job, cases, queries):
    from hegelkv.v4.w4.expansion import QueryAssociativeExpander

    probe = QueryAssociativeExpander(job.engine.model, job.engine.tokenizer, device=args.device)
    # Bound the batch of vocabulary logits. The four probe prompts for each
    # question stay together. Derange the retained terms only after probing.
    for i in range(0, len(cases), 4):
        batch = queries[i:i + 4]
        for case, query in zip(cases[i:i + 4], batch, strict=True):
            query.store = _store(case, job.engine.tokenizer, strip=True)
        results = probe.expand_batch([q.text for q in batch], [q.store.offsets.keys() for q in batch])
        for query, result in zip(batch, results, strict=True):
            query.expansion = result
    return probe


def _dense_routes(args, case, encoder, tokenizer, queries, partner, active, bm25):
    """Share a page index and query encodings. Charge each dependent arm in full."""
    routes = {}
    variants = {}
    dense_arms = active & USES_BGE
    for arm in args.arms:
        if arm in dense_arms:
            halo = 0 if arm == "A4_bge_nohalo" else args.halo
            source = partner if arm in ("A4_bge_shuf", "A5_bge_shuf") else case.number
            variants.setdefault(halo, {}).setdefault(source, []).append(arm)
    for halo, groups in variants.items():
        encoder.build(case.ids, tokenizer, visible_spans=case.spans,
                      halo_tokens=halo, strip_wrappers_suite=args.suite)
        for source, arms in groups.items():
            query = queries[source]
            start = _now(args.device)
            dense = encoder.score_embedding(query.vector, eligible_pages=case.eligible)
            pool = [p for p, _ in dense[:args.pool_k]]
            dense_ms = query.encode_ms + (_now(args.device) - start)
            diag = dict(halo_tokens=halo, retokenization_count=encoder.retokenization_count,
                        num_pages=encoder.num_pages, dense_query_index=source,
                        query_encode_ms=query.encode_ms, dense_64=pool)
            direct = Selection(pool, pool[:args.top_k], encoder.ingest_ms,
                               dense_ms + query.tokenize_ms, dense_index_bytes=encoder.dense_index_bytes,
                               encoder_digest=encoder.encoder_digest, diag=diag)
            for arm in set(arms).intersection(DENSE):
                routes[arm] = direct
            if not set(arms).intersection(FUSION + MAXSIM):
                continue
            start = perf_counter()
            ranks = build_rrf_and_split_proposals(bm25.pool, pool, pool_k=args.pool_k, top_k=args.top_k)
            fusion_ms = (perf_counter() - start) * 1000
            fused = replace(
                direct, pool=ranks["proposals_64"], selected=ranks["A5"],
                ingest_ms=direct.ingest_ms + bm25.ingest_ms, posting_bytes=bm25.posting_bytes,
                route_ms=bm25.route_ms + dense_ms + fusion_ms,
                diag=dict(diag, bm25_64=bm25.pool, fusion_ms=fusion_ms),
            )
            for arm in set(arms).intersection(FUSION + MAXSIM):
                routes[arm] = replace(fused, selected=ranks["A6"]) if arm == "A6_8lex_8bge" else fused
    return routes


def _legacy_routes(args, job, case, arms):
    """Keep the W3 final-query vote order before its 32-slot Route truncation."""
    if len(case.ids) + len(case.question) > job.limit:
        return {arm: "legacy selector requires a native physical question" for arm in arms}
    engine = job.engine
    state = engine.prefill_prefix(case.ids, case.excluded)
    state_bytes = runtime.tensor_bytes(state)
    routes = {}
    for arm in arms:
        start = engine._time()
        selector = _QuestionSelector(state, engine.heads, arm.removeprefix("legacy_"),
                                     args.top_k, None, None, None, 32)
        ids, pos = engine._inputs(case.question, None, state.next_position)
        engine._forward(selector, ids, pos, last_only=True)
        votes = torch.cat([r.flatten() for r in selector.last.values()]).tolist()
        counts = Counter(p for p in votes if p >= 0)
        pool = sorted(counts, key=lambda p: (-counts[p], p))[:args.pool_k]
        routes[arm] = Selection(
            pool, pool[:args.top_k], state.prefill_ms, (engine._time() - start) * 1000,
            diag=dict(selector_prefill_ms=state.prefill_ms, selector_state_bytes=state_bytes),
        )
    return routes


def _propose(args, job, case, queries, partner, encoder, probe, active):
    """Compute the public routes once, retaining only small manifests for replay."""
    tokenizer = job.engine.tokenizer
    query = queries[case.number]
    routes = {}
    k, width = args.top_k, args.pool_k
    options = dict(eligible_pages=case.eligible, top_k=width)
    if "A0_random" in active:
        start = perf_counter()
        pool = random.Random(args.seed + case.number).sample(case.eligible, min(width, len(case.eligible)))
        routes["A0_random"] = Selection(pool, pool[:k], route_ms=(perf_counter() - start) * 1000)
    if active.intersection(("A1_lexical", "A2_idf")):
        raw = _store(case, tokenizer, strip=False)
        if "A1_lexical" in active:
            start = perf_counter()
            ranks = raw.score_lexical(case.question, eligible_pages=case.eligible)
            pool = [p for p, _ in ranks[:width]]
            routes["A1_lexical"] = Selection(pool, pool[:k], raw.ingest_ms,
                                              (perf_counter() - start) * 1000, raw.posting_bytes)
        if "A2_idf" in active:
            pool, diag = raw.route_idf(case.question, **options)
            routes["A2_idf"] = Selection(pool, pool[:k], raw.ingest_ms, diag["route_ms"], raw.posting_bytes)

    bm25 = None
    if active & USES_BM25 or probe is not None:
        store = query.store if probe is not None else _store(case, tokenizer, strip=True)
        if active & USES_BM25:
            pool, diag = store.route_bm25(query.ids, content_only=True, tokenizer=tokenizer, **options)
            bm25 = Selection(pool, pool[:k], store.ingest_ms, diag["route_ms"] + query.tokenize_ms,
                             store.posting_bytes)
            if "A3_bm25" in active:
                routes["A3_bm25"] = bm25
        if active.intersection(MAXSIM):
            start = perf_counter()
            terms = set(query.ids)
            if "A9_query_shuf" in active:
                terms.update(queries[partner].ids)
            query.idf = {t: 1 + math.log((1 + store.num_pages) / (1 + store.df.get(t, 0)))
                         for t in terms}
            query.idf_ms = (perf_counter() - start) * 1000
        for arm in active.intersection(EXPANSION):
            source = partner if arm == "A8_assoc_shuf" else case.number
            expansion = queries[source].expansion
            pool, diag = probe.route_with_expansion(store, query.ids, expansion.terms, **options)
            routes[arm] = Selection(
                pool, pool[:k], store.ingest_ms, query.tokenize_ms + expansion.expand_ms + diag["route_ms"],
                store.posting_bytes, diag=dict(expansion_index=source, expanded_terms=expansion.terms,
                                               expand_ms=expansion.expand_ms),
            )
        query.store = None
    if encoder is not None:
        routes.update(_dense_routes(args, case, encoder, tokenizer, queries, partner, active, bm25))
    if active.intersection(LEGACY):
        routes.update(_legacy_routes(args, job, case, [arm for arm in LEGACY if arm in active]))
    return routes


def _rerank(args, case, arm, route, queries, partner, reranker, tokenizer):
    from hegelkv.v4.w4.expansion import is_informative_content_term

    query = queries[case.number]
    source = partner if arm == "A9_query_shuf" else case.number
    active_ids = queries[source].ids
    start = perf_counter()
    content = {t for t in set(active_ids) if is_informative_content_term(tokenizer.decode([t]))}
    filter_ms = (perf_counter() - start) * 1000
    selected, diag = reranker.rerank(
        case.ids, query.ids, route.pool, idf=query.idf, content_token_ids=content,
        top_k=args.top_k, candidate_order_shuffle_control=arm == "A9_order_shuf",
        shuffled_query_ids=active_ids if arm == "A9_query_shuf" else None, seed=args.seed,
    )
    return replace(route, selected=selected,
                   route_ms=route.route_ms + query.idf_ms + filter_ms + diag["rerank_ms"],
                   diag=dict(route.diag, **diag, maxsim_query_index=source))


def _reciprocal_rank(ranked, gold):
    return next((1 / r for r, p in enumerate(ranked, 1) if p in gold), 0.)


def _score(case, route, indices, text):
    """Join evaluator annotations only after the physical read has been fixed.

    W3 any-page hit and MRR measure the ranked remote selections. The pool
    endpoint measures candidate generation. Complete coverage and KU evidence
    use the actual physical union, including the permanent sink and local tail.
    """
    item = case.item
    physical = set(indices)
    delivered = {i // 64 for i in physical}
    if case.suite == "nolima":
        gold = item.gold_needle_pages
    else:
        gold = item.latest_evidence_pages | item.earlier_evidence_pages
    n, g = len(case.eligible), len(gold.intersection(case.eligible))
    top16 = route.selected[:16]
    k = len(top16)
    hit = bool(gold.intersection(top16))
    scores = {
        "any_page_hit@16": hit, "hit@16": hit,
        "hit@64": bool(gold.intersection(route.pool)),
        "mrr": _reciprocal_rank(route.selected, gold),
        "proposal_mrr": _reciprocal_rank(route.pool, gold),
        "random_null_by_item": 1 - math.comb(n - g, k) / math.comb(n, k),
    }
    if case.suite == "nolima":
        lo, hi = item.needle_span
        complete = lo < hi and all(i in physical for i in range(lo, hi))
        beyond = set(route.selected[16:])
        scores["full_needle_coverage@16"] = complete and all(i // 64 not in beyond for i in range(lo, hi))
        if text is not None:
            answer = metrics.score_nolima_item(text, item.gold_answers, delivered, gold)
            scores.update(contains_ci=answer["contains_ci"], em_ci=answer["em_ci"],
                          acc_given_full=answer["contains_ci"] if complete else None,
                          acc_given_incomplete=answer["contains_ci"] if not complete else None)
    else:
        scores.update(
            latest_rec=bool(delivered & item.latest_evidence_pages),
            all_evid_rec=len(delivered & gold) / max(1, len(gold)),
            evidence_cohort=getattr(item, "evidence_cohort", "complete" if gold else "absent"),
        )
        if text is not None:
            answer = metrics.score_longmemeval_item(
                text, item.gold_answer, delivered, item.latest_evidence_pages, item.earlier_evidence_pages,
            )
            scores.update({key: answer[key] for key in ("ans_substr", "ans_substr_num", "token_f1")})
    return scores


def _read(args, job, case, archive, route):
    """Replay a chronological, deduplicated manifest under the chosen W3 geometry."""
    ranked = route.selected
    if len(ranked) != len(set(ranked)) or len(ranked) > args.top_k or not set(ranked) <= set(case.eligible):
        raise ValueError("invalid final remote pages")
    ordered = sorted(ranked)
    options = dict(name=args.reader_layout, n_online=len(case.question) + GENERATION)
    result, packed_kv, replay_ms = {}, 0, 0.
    if args.skip_reader:
        layout = archive.build_layout(ordered, max_pos=job.limit, **options)
    else:
        start = job.engine._time()
        reader = archive.refill(job.engine, ordered, **options)
        layout = reader.layout
        replay_ms = (job.engine._time() - start) * 1000
        decoded = reader.decode(case.question, max_new_tokens=GENERATION, stop_token_ids=job.stops)
        result = dict(decoded, reader_ms=(job.engine._time() - start) * 1000,
                      text=job.engine.tokenizer.decode(decoded["token_ids"], skip_special_tokens=True))
        packed_kv = runtime.tensor_bytes(reader.kv)
    indices = layout.physical_token_indices
    reads = sorted({i // 64 for i in indices}.intersection(case.eligible))
    if reads != ordered:
        raise ValueError("final read differs from the route manifest")
    timings = W4TimingStats(ingest_ms=route.ingest_ms, route_ms=route.route_ms,
                            expand_ms=route.diag.get("expand_ms", 0.),
                            rerank_ms=route.diag.get("rerank_ms", 0.), replay_ms=replay_ms)
    counts = W4ByteAccounting(
        token_id_bytes=archive.token_id_bytes, posting_bytes=route.posting_bytes,
        dense_index_bytes=route.dense_index_bytes, packed_kv_bytes=packed_kv,
        workspace_bytes=archive.workspace_bytes, h2d_bytes=route.diag.get("h2d_bytes", 0),
        host_ram_bytes=int(runtime.process_peak_cpu_mb() * 2**20),
        peak_device_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
    )
    fields = dict(
        effective_k=len(reads), ranked_proposal_ids=route.pool, physical_read_ids=reads,
        survivor_hash=survivor_hash(indices), write_layout_hash=layout.write_layout_hash,
        read_layout_hash=layout.read_layout_hash, bytes=counts, timings=timings,
        route_hash_rope_indep=paired_route_hash_rope_independent(route.pool, reads, indices),
        metrics=_score(case, route, indices, result.get("text")),
    )
    result.update(ranked_page_ids=ranked, packed_tokens=len(indices), route_diag=route.diag,
                  tail_tokens=len(case.ids) - max(0, len(case.ids) - 512) // 64 * 64)
    return fields, result


def _trace(args, job, case, archive, arm, route, common, split_kind, *, reason=None):
    fields = dict(
        status="unsupported", effective_k=0, ranked_proposal_ids=(), physical_read_ids=(),
        survivor_hash="", write_layout_hash="", read_layout_hash="", route_hash_rope_indep="",
    )
    extras = dict(arm=arm, length=case.length, prefix_len=len(case.ids), reader_layout=args.reader_layout,
                  item_index=case.number, split_kind=split_kind)
    if case.suite == "nolima":
        extras.update(exp_id=case.item.exp_id, book_idx=case.item.book_idx, depth=case.item.depth,
                      test_id=case.item.test_id, question_type=case.item.question_type)
    else:
        extras.update(question_id=case.item.question_id, ku_policy=args.ku_policy)
        for key in ("full_history_tokens", "total_sessions", "kept_sessions",
                    "total_evidence_sessions", "kept_evidence_sessions"):
            if hasattr(case.item, key):
                extras[key] = getattr(case.item, key)
    if reason is None:
        try:
            record, details = _read(args, job, case, archive, route)
            fields.update(record, status="ok")
            extras.update(details)
        except runtime.UnsupportedPosition as exc:
            reason = str(exc)
            fields["status"] = runtime.failure_status(exc)
    row = W4TraceRecord(
        **common, **fields, encoder_digest=route.encoder_digest if route else "",
        suite=case.suite, cohort_id=case.cohort_id,
        pair_id=None, world=None, branch=arm, prefix_hash=case.prefix_hash,
        question_hash=case.question_hash, state_lineage=None,
    ).to_dict()
    row.update(extras)
    if reason:
        row.update(reason=reason, timings=None)
    return row


def _summarize(rows):
    summary = {}
    for arm in dict.fromkeys(r["branch"] for r in rows):
        group = [r for r in rows if r["branch"] == arm]
        valid = [r for r in group if r["status"] == "ok"]
        result = dict(statuses=dict(Counter(r["status"] for r in group)), n=len(valid))
        for key in sorted({k for r in valid for k in r["metrics"]}):
            values = [r["metrics"].get(key) for r in valid]
            if key == "evidence_cohort":
                result[key] = dict(Counter(values))
            else:
                present = [v for v in values if v is not None]
                result[key] = fmean(present) if present else None
        if valid:
            for key in ("ingest_ms", "route_ms"):
                result["median_" + key] = median(r["timings"][key] for r in valid)
        summary[arm] = result
    return summary


def _dev_gate(args, cases, routes):
    """One panel decision, never an item-specific oracle or a confirmation filter."""
    if (args.stage != "screen_dev" or args.split != "dev_w3" or not cases
            or (args.top_k, args.pool_k) != (16, 64)):
        return {}
    arm = next((a for a in ("A5_bm25_bge_rrf", *MAXSIM) if a in routes[0]), None)
    if arm is None:
        return {}
    pool, final = [], []
    for case, proposals in zip(cases, routes, strict=True):
        gold = case.item.gold_needle_pages
        pool.append(bool(gold.intersection(proposals[arm].pool)))
        final.append(bool(gold.intersection(proposals[arm].selected)))
    pool_hit, final_hit = fmean(pool), fmean(final)
    return {"hit@64": pool_hit, "hit@16": final_hit, "skip": pool_hit < .60,
            "trigger": pool_hit >= .75 and final_hit < .60}


def _dev_finalist(summary, n):
    """Break ties on answer containment and then median ingest plus median route time."""
    candidates = ("A3_bm25", "A4_bge", "A4_bge_nohalo", "A5_bm25_bge_rrf",
                  "A6_8lex_8bge", "A7_assoc_expand", "A9_shortlist_maxsim")
    scores = {}
    for arm in candidates:
        row = summary.get(arm, {})
        if row.get("n") == n and row.get("contains_ci") is not None:
            scores[arm] = (row["full_needle_coverage@16"], row["contains_ci"],
                           -(row["median_ingest_ms"] + row["median_route_ms"]))
    return max(scores, key=scores.get) if scores else None


def _tokenizer_digest(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        return prompt_hash(backend.to_str())
    if hasattr(tokenizer, "_pieces"):
        return prompt_hash(repr(tokenizer._pieces))
    return prompt_hash(json.dumps(tokenizer.get_vocab(), sort_keys=True))


@torch.inference_mode()
def run(args):
    if args.device == "cpu" and str(args.bge_path) == "tiny":
        torch.set_num_threads(1)
    job = _reader(args)
    tokenizer = job.engine.tokenizer
    items, audit = _load_panel(args, tokenizer)
    if not items and not audit.get("skipped_question_ids"):
        raise ValueError("no evaluable items in panel")
    common = dict(run_id=uuid4().hex, software_ref=software_ref(), seed=args.seed,
                  tokenizer_digest=_tokenizer_digest(tokenizer), dtype=args.dtype,
                  max_pos=job.limit, **gpu_identity(args.device))
    report = dict(execution_plan(args), **common, split_kind=audit["split_kind"], audit=audit)
    cases, rows, prompts = [], [], []
    for i, item in enumerate(items):
        case = run_t7.Case(args.suite, args.eval_lens, i, item)
        prompts.append(prompt_hash(case.ids + case.question))
        if len(case.ids) > 262144:
            for arm in args.arms:
                meta = dict(common, prompt_hash=prompts[i])
                rows.append(_trace(args, job, case, None, arm, None, meta, audit["split_kind"],
                                   reason="prefix exceeds the 262144-token archive budget"))
            continue
        cases.append(case)
    report["cohort_hash"] = prompt_hash("".join(prompts))
    for qid in audit.get("skipped_question_ids", ()):
        for arm in args.arms:
            row = W4TraceRecord(
                **common, branch=arm, suite=args.suite, cohort_id=f"{args.suite}/{args.eval_lens}/{qid}",
                status="unsupported", encoder_digest="", prompt_hash="", prefix_hash="", question_hash="",
                pair_id=None, world=None, effective_k=0, ranked_proposal_ids=(), physical_read_ids=(),
                survivor_hash="", route_hash_rope_indep="", write_layout_hash="", read_layout_hash="",
                state_lineage=None,
            ).to_dict()
            row.update(arm=arm, question_id=qid, length=args.eval_lens, timings=None,
                       reason="fixed-pack evidence exceeds the budget", split_kind=audit["split_kind"])
            rows.append(row)

    n = len(cases)
    active = set(args.arms)
    if n < 2:
        active.difference_update(SHUFFLED)
    order = derangement_indices(n, args.seed) if SHUFFLED & active else range(n)
    partners = {case.number: cases[src].number for case, src in zip(cases, order, strict=True)}
    encoder = _encoder(args) if n and active & USES_BGE else None
    if encoder is not None:
        report.update(encoder_digest=encoder.encoder_digest,
                      encoder_weight_bytes=runtime.tensor_bytes(list(encoder.model.parameters())))
    batch = _prepare_queries(args, cases, tokenizer, encoder)
    probe = None
    if active.intersection(EXPANSION):
        probe = _prepare_expansions(args, job, cases, batch)
    queries = {case.number: q for case, q in zip(cases, batch, strict=True)}
    routes = [_propose(args, job, case, queries, partners[case.number], encoder, probe, active)
              for case in cases]
    gate = _dev_gate(args, cases, routes)
    report["rerank_gate"] = gate
    if active.intersection(MAXSIM) and not gate.get("skip"):
        reranker = ShortlistMaxSimReranker(job.engine.model)
        for case, proposals in zip(cases, routes, strict=True):
            for arm in args.arms:
                if arm in MAXSIM and arm in active:
                    proposals[arm] = _rerank(args, case, arm, proposals[arm], queries,
                                             partners[case.number], reranker, tokenizer)

    for case, proposals in zip(cases, routes, strict=True):
        archive = case.archive()
        meta = dict(common, prompt_hash=prompts[case.number])
        for arm in args.arms:
            route = proposals.get(arm)
            reason = None
            if arm not in active:
                reason = "shuffled control requires at least two items"
            elif arm in MAXSIM and gate.get("skip"):
                reason = "development proposal hit@64 below 60%"
            elif isinstance(route, str):
                reason, route = route, None
            rows.append(_trace(args, job, case, archive, arm, route, meta, audit["split_kind"],
                               reason=reason))
    report.update(rows=rows, summary=_summarize(rows), loaded_items=len(items))
    if (args.stage == "screen_dev" and args.split == "dev_w3" and not args.skip_reader
            and (args.top_k, args.pool_k) == (16, 64)):
        report["dev_finalist"] = _dev_finalist(report["summary"], len(items))
    return report


def main(argv=None):
    args = parse_args(argv)
    report = execution_plan(args) if args.dry_run else run(args)
    assert_finite_json(report)
    payload = json.dumps(report, sort_keys=True, allow_nan=False, ensure_ascii=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    if args.dry_run or not args.output_json:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
