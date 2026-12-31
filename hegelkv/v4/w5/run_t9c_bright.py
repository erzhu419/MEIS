"""Retrieval-only BRIGHT transfer. All document rankings freeze before label access."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import re
from statistics import fmean
from time import perf_counter

import numpy as np
import torch

from hegelkv.v4.w4.expansion import ASSOC_PROMPTS, NULL_PROMPTS, select_expanded_terms
from .contracts import (
    BOOTSTRAP_RESAMPLES, CONFIRM_SEED, PAGE_SIZE, assert_finite_json, gpu_identity,
    software_ref, validate_detached_scoring, validate_public_selector_inputs,
)
from .expand import (
    NullLogitCache, Wave5AssociativeExpander, _Vocabulary, _best, _first_tokens,
    _normalize, _probe_lifts, build_pre_filter_derangement, compute_full_vocab_lift,
)
from .gate import colocation_gate
from .panels import BRIGHT_DOMAINS, BRIGHT_PINNED_REV, load_bright_domain, tokenize_bright_corpus
from .postings import CorpusPageBM25Store, _is_content_term, _word_units, content_token_weights


ARMS = ("doc_bm25", "S2", "S3", "S6", "S8")
REFERENCES = ("S2", "S3", "doc_bm25", "S8")
METRICS = ("nDCG@10", "Hit@16")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bright-dir", type=Path, default=Path("/home/erzhu419/datasets/bright_se"))
    parser.add_argument("--domains", nargs="+", choices=BRIGHT_DOMAINS, default=list(BRIGHT_DOMAINS))
    parser.add_argument("--model-path", help="Local Qwen directory or tiny for offline tests")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--page-size", type=int, default=PAGE_SIZE)
    parser.add_argument("--seed", type=int, default=CONFIRM_SEED)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--max-docs", type=int, help="Smoke tests only")
    parser.add_argument("--max-queries", type=int, help="Smoke tests only")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.model_path:
        parser.error("--model-path is required for the pinned tokenizer")
    for field in ("domains", "arms"):
        values = getattr(args, field)
        if len(set(values)) != len(values):
            parser.error(f"Duplicate --{field} entries")
    if any(x is not None and x < 1 for x in
           (args.page_size, args.top_k, args.max_docs, args.max_queries)):
        parser.error("Page size, top-k and smoke limits must be positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def _words(text):
    return {w for w in re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text.casefold())
            if _is_content_term(w)}


def _excluded_pages(store, queries):
    # Only materialize offsets for documents mentioned in the public exclusions.
    excluded = {doc for _, ids in queries for doc in ids}
    ranges = {}
    start = 0
    if excluded:
        for doc, size in zip(store.doc_ids, store.doc_lengths):
            end = start + (size + store.page_size - 1) // store.page_size
            if doc in excluded:
                ranges[doc] = range(start, end)
            start = end
    return [frozenset(p for doc in ids for p in ranges.get(doc, ())) for _, ids in queries]


def _gate(store, ids, tokenizer, blocked, seed, *, weights=None, lexical=None):
    # Reuse A3 word ownership. Compact just the touched coordinates so the
    # Wave 5A gate can shift on range(M) even with gaps in physical page IDs.
    start = perf_counter()
    if weights is None:
        weights = content_token_weights(ids, tokenizer)
    units = defaultdict(dict)
    for token, word in _word_units(ids, tokenizer, True, weights=weights).items():
        units[word][token] = weights[token]
    holes = sorted(blocked)

    def compact(scores):
        if not holes:
            return scores
        return {p - bisect_left(holes, p): s for p, s in scores.items() if p not in blocked}

    hits = {}
    for word, terms in units.items():
        scores = compact(store.score_pages_sparse(terms))
        if scores:
            hits[word] = scores
    eligible = range(len(store.page_to_doc) - len(holes))
    decision = colocation_gate(hits, eligible, seed=seed, n_trials=31)
    if lexical is not None:
        lexical = compact(lexical)
        totals = defaultdict(float)
        for pages in hits.values():
            for page, score in pages.items():
                totals[page] += score
        if totals.keys() != lexical.keys() or any(abs(totals[p] - v) > 1e-9 for p, v in lexical.items()):
            raise AssertionError("BRIGHT gate contributions disagree with lexical BM25")
        peak = max(lexical.values(), default=0.0)
        if abs(decision.real_max - peak) > 1e-9 or abs(lexical.get(decision.top_page, 0.0) - peak) > 1e-9:
            raise AssertionError("BRIGHT gate peak disagrees with lexical BM25")
    return dict(strong=decision.strong, empty=decision.empty, c1=decision.c1,
                p_value=decision.p_value, eligible_pages=len(eligible),
                gate_ms=(perf_counter() - start) * 1000)


def _rrf(lexical, expansion):
    """Exact A7 ranks on positive, eligible, touched pages only."""
    fused = {}
    for scores in (lexical, expansion):
        if not scores:
            continue
        pages = np.fromiter(scores, dtype=np.int64)
        values = np.fromiter(scores.values(), dtype=np.float64)
        for rank, page in enumerate(pages[np.lexsort((pages, -values))].tolist(), 1):
            fused[page] = fused.get(page, 0.0) + 1.0 / (60 + rank)
    return fused


def _combine(lexical, expansion):
    if not expansion:
        return lexical
    peak = max(expansion.values())
    scores = {p: v / peak for p, v in expansion.items()}
    if lexical:
        peak = max(lexical.values())
        for p, v in lexical.items():
            scores[p] = scores.get(p, 0.0) + 0.15 * v / peak
    return scores


class _CorpusExpansion:
    """Wave 5A lift with one tensor of posting IDs per domain.

    The generic archive helper enumerates its input token set on each call.
    BRIGHT has a fixed archive, so gather from the same sorted index tensor
    after taking a maximum over *all* normalized variants, including non-postings.
    """

    def __init__(self, expander, postings):
        self.tokenizer = expander.tokenizer
        self.runner = expander._runner  # W4 QueryAssociativeExpander, including left padding
        self.null = expander.get_null_logits(
            expander.model_id, expander.tokenizer_digest, expander.dtype_str
        ).to(self.runner.device)
        self.vocab = expander._vocabulary
        if self.vocab is None:  # Offline tiny tokenizer grows as the corpus is encoded.
            self.vocab = _Vocabulary(self.tokenizer, range(self.tokenizer.vocab_size),
                                     self.runner.device)
        self.postings = postings.keys()
        self.archive = torch.tensor(sorted(self.postings), dtype=torch.long, device=self.runner.device)
        if len(self.archive) and int(self.archive[-1]) >= self.null.size(-1):
            raise ValueError("Tokenizer and language-model vocabulary disagree")

    def _top_terms(self, lifts, query_words):
        groups = self.vocab.masked(lifts, query_words, ())
        peaks = lifts.new_zeros((len(lifts), lifts.size(-1) + 1))
        peaks.scatter_reduce_(1, groups.expand_as(lifts), lifts, reduce="amax")
        peaks[:, 0] = 0
        scores = peaks.index_select(1, groups[self.archive])
        rows = []
        for i, row in enumerate(scores):
            chosen = _best(row, 24 if i == 0 else 4)
            token_ids = self.archive[[j for j, _ in chosen]].tolist()
            rows.append([(t, w) for t, (_, w) in zip(token_ids, _normalize(chosen))])
        return rows

    def probe(self, question, source_words, recipients, w4_target):
        """One source, at most two destinations. No logits escape this call."""
        prompts = [p.format(question=question) for p in ASSOC_PROMPTS]
        actual = self.runner._next_logits(prompts)
        if w4_target is not None:
            terms = select_expanded_terms(actual, self.null, tokenizer=self.tokenizer,
                                          archive_token_ids=self.postings,
                                          top_candidates=256, max_terms=12)
            # W4 uses lift only for cue selection. BM25 itself is unweighted.
            w4_target["S3"] = [(t, 1.0) for t, _ in terms]
        if not recipients:
            return

        # Mediators are chosen on the source prompts before any archive filter.
        per_probe = torch.stack([compute_full_vocab_lift(row, neutral)
                                 for row, neutral in zip(actual, self.null)])
        groups = self.vocab.masked(per_probe, source_words, ())
        prefixes = [(i, token, u) for i, terms in enumerate(_first_tokens(per_probe, groups, 2))
                    for token, u in terms]
        lifts = per_probe.amax(0, keepdim=True)
        if prefixes:
            suffixes = [self.tokenizer.decode([t]) for _, t, _ in prefixes]
            batch = [base[i] + suffix for base in (prompts, NULL_PROMPTS)
                     for (i, _, _), suffix in zip(prefixes, suffixes)]
            logits = self.runner._next_logits(batch)
            lifts = torch.cat((lifts, _probe_lifts(*logits.chunk(2))))
        maximum = max((u for _, _, u in prefixes), default=1.0)
        for target, arm, words in recipients:
            # Reapply the recipient's query exclusions to the untruncated lifts.
            first, *seconds = self._top_terms(lifts, words)
            merged = dict(first)
            for (_, _, u1), row in zip(prefixes, seconds, strict=True):
                for token, u2 in row:
                    merged[token] = max(merged.get(token, 0.0), math.sqrt(u1 / maximum * u2))
            target[arm] = sorted(merged.items(), key=lambda t: (-t[1], t[0]))[:32]
            target[arm + "_E1"] = first
            target[arm + "_mediators"] = prefixes


def _expansions(args, store, queries, encoded, gates, expander):
    terms = [{} for _ in queries]
    if expander is None:
        return terms, None
    donors = None
    recipients = [[] for _ in queries]
    if "S8" in args.arms:
        donors, _ = build_pre_filter_derangement([q for q, _ in queries], seed=args.seed)
    exclusions = []
    for i, (question, _) in enumerate(queries):
        # Exclude lexical words and their individual posting pieces, as in 9A.
        words = _words(question)
        words.update(expander.tokenizer.decode([t]).strip().casefold() for t in set(encoded[i]))
        exclusions.append(words)
        if gates[i] and not gates[i]["strong"]:
            if "S6" in args.arms:
                recipients[i].append((terms[i], "S6", words))
            if donors is not None:
                recipients[donors[i]].append((terms[i], "S8", words))
    probes = _CorpusExpansion(expander, store.page_postings)
    for i, (question, _) in enumerate(queries):
        if "S3" in args.arms or recipients[i]:
            probes.probe(question, exclusions[i], recipients[i], terms[i] if "S3" in args.arms else None)
    return terms, donors


def _rank(args, store, ids, tokenizer, excluded, blocked, terms, *, weights=None):
    if weights is None:
        weights = content_token_weights(ids, tokenizer)
    options = dict(excluded_ids=excluded, top_k=args.top_k)

    def pages(weights):
        scores = store.score_pages_sparse(weights)
        for p in blocked:
            scores.pop(p, None)
        return scores

    def rank(scores):
        return [doc for doc, _ in store.rank_docs_from_pages(scores, **options)]

    ranked = {}
    if "doc_bm25" in args.arms:
        ranked["doc_bm25"] = [doc for doc, _ in store.rank_docs_bm25(weights, **options)]
    if set(args.arms) - {"doc_bm25"}:
        lexical = pages(weights)
        lex_rank = rank(lexical) if "S2" in args.arms else None
        if lex_rank is not None:
            ranked["S2"] = lex_rank
        if "S3" in args.arms:
            ranked["S3"] = rank(_rrf(lexical, pages(dict(terms["S3"]))))
        for arm in ("S6", "S8"):
            if arm in args.arms:
                expansion = pages(dict(terms[arm])) if terms.get(arm) else {}
                if expansion:
                    ranked[arm] = rank(_combine(lexical, expansion))
                else:
                    if lex_rank is None:
                        lex_rank = rank(lexical)
                    ranked[arm] = lex_rank
    return ranked


def _retrieve(args, store, queries, tokenizer, expander):
    """Public input is a list of (original query, exclusions), without query IDs."""
    blocked = _excluded_pages(store, queries)
    encoded, gates, query_weights = [], [], []
    for (question, excluded), holes in zip(queries, blocked):
        validate_public_selector_inputs(dict(query=question, excluded_ids=excluded))
        ids = tokenizer.encode(question, add_special_tokens=False)
        encoded.append(ids)
        weights = content_token_weights(ids, tokenizer)
        query_weights.append(weights)
        gates.append(_gate(store, ids, tokenizer, holes, args.seed, weights=weights,
                           lexical=store.score_pages_sparse(weights))
                     if {"S6", "S8"}.intersection(args.arms) else None)
    terms, donors = _expansions(args, store, queries, encoded, gates, expander)
    rows = []
    for i, (_, excluded) in enumerate(queries):
        ranking = _rank(args, store, encoded[i], tokenizer, excluded, blocked[i], terms[i],
                        weights=query_weights[i])
        row = dict(ranked_doc_ids=ranking, gate=gates[i], terms=terms[i],
                   s8_donor_index=donors[i] if donors is not None else None)
        validate_detached_scoring(row)
        rows.append(row)
    return rows


def _metrics(ranking, gold):
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(discounts[:len(gold)])
    gain = sum(w for w, doc in zip(discounts, ranking) if doc in gold)
    return {"nDCG@10": gain / ideal if ideal else 0.0,
            "Hit@16": int(any(doc in gold for doc in ranking[:16]))}


def _evaluate(rows, queries, documents, eval_labels):
    contents = {d.doc_id: d.content for d in documents}
    for row, q in zip(rows, queries, strict=True):
        gold = eval_labels.gold_ids[q.query_id]
        words = _words(q.query)
        covered = set()
        for doc in gold:
            covered.update(words.intersection(_words(contents.get(doc, ""))))
        row.update(query_id=q.query_id, literal_overlap=len(covered) / max(1, len(words)),
                   metrics={a: _metrics(r, gold) for a, r in row["ranked_doc_ids"].items()})


def _averages(rows, arms):
    return {a: {key: fmean(r["metrics"][a][key] for r in rows) for key in METRICS}
            for a in arms}


def _interval(mean, draws, n):
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(mean=float(mean), lo=float(lo), hi=float(hi), n=n,
                n_resamples=BOOTSTRAP_RESAMPLES, seed=CONFIRM_SEED)


def summarize_bright(domains, arms, *, smoke=False):
    """Recompute from paired outcomes, including when reducing disjoint domain files."""
    refs = [a for a in REFERENCES if a in arms and "S6" in arms]
    rng = np.random.default_rng(CONFIRM_SEED)
    draws = np.zeros((BOOTSTRAP_RESAMPLES, len(refs)))
    reports = {}
    for domain in BRIGHT_DOMAINS:
        if domain not in domains:
            continue
        data = domains[domain]
        rows = data["rows"]
        n = len(rows)
        if not n or n != data.get("n_queries", n) or len({r["query_id"] for r in rows}) != n:
            raise ValueError(f"Empty, duplicate or incomplete BRIGHT queries in {domain}")
        if not smoke and data.get("meta", {}).get("n_queries", n) != n:
            raise ValueError(f"BRIGHT query count differs from the uncapped panel in {domain}")
        for row in rows:
            if not 0 <= row["literal_overlap"] <= 1:
                raise ValueError("Invalid BRIGHT literal overlap")
            for a in arms:
                m = row["metrics"][a]
                if not (0 <= m["nDCG@10"] <= 1 and m["Hit@16"] in (0, 1)):
                    raise ValueError(f"Invalid BRIGHT outcome in {domain} for {a}")
        low = sorted(rows, key=lambda r: (r["literal_overlap"], r["query_id"]))[:math.ceil(n / 4)]
        out = dict(n_queries=n, summary=_averages(rows, arms), contrasts={},
                   low_literal_overlap_quartile=dict(n=len(low), summary=_averages(low, arms)))
        reports[domain] = out
        if not refs:
            continue
        diffs = np.array([[r["metrics"]["S6"]["nDCG@10"] - r["metrics"][a]["nDCG@10"]
                           for a in refs] for r in rows])
        # Independent question draws in each fixed domain. Share each draw
        # across arms, then give *domains* equal weight regardless of size.
        panel = np.empty_like(draws)
        for start in range(0, len(panel), 256):
            batch = panel[start:start + 256]
            indices = rng.integers(n, size=(len(batch), n))
            batch[:] = diffs[indices].mean(axis=1)
        draws += panel
        for i, a in enumerate(refs):
            out["contrasts"]["S6 - " + a] = _interval(diffs[:, i].mean(), panel[:, i], n)
    if not reports or set(domains) != reports.keys():
        raise ValueError("Unknown or missing BRIGHT domain")
    macro = {a: {k: fmean(r["summary"][a][k] for r in reports.values()) for k in METRICS}
             for a in arms}
    contrasts = {}
    for i, a in enumerate(refs):
        key = "S6 - " + a
        means = [r["contrasts"][key]["mean"] for r in reports.values()]
        ci = _interval(fmean(means), draws[:, i] / len(means), len(means))
        contrasts[key] = dict(ci, positive_domains=sum(v > 0 for v in means))

    primary = contrasts.get("S6 - S2")

    def meets(arm, bound):
        pair = contrasts.get("S6 - " + arm)
        return None if not pair else round(pair["mean"], 14) >= bound

    gates = dict(s6_vs_s2_macro_ge_002=meets("S2", .02),
                 s6_vs_s2_ci_lo_gt_0=primary and primary["lo"] > 0,
                 positive_domains_ge_5=primary and primary["positive_domains"] >= 5,
                 s6_vs_s3_loss_le_001=meets("S3", -.01),
                 s6_vs_doc_bm25_loss_le_001=meets("doc_bm25", -.01))
    complete = (not smoke and len(reports) == len(BRIGHT_DOMAINS) and set(arms) == set(ARMS))
    decision = ("PASS" if all(gates.values()) else "FAIL") if complete else "PENDING"
    return dict(status=decision, smoke=smoke, domains=reports, n_domains=len(reports),
                macro=macro, contrasts=contrasts, gates=gates,
                missing_domains=[d for d in BRIGHT_DOMAINS if d not in reports])


def _run_domain(args, domain, tokenizer, expander):
    documents, queries, eval_labels, meta = load_bright_domain(args.bright_dir, domain)
    documents = documents[:args.max_docs]
    queries = queries[:args.max_queries]
    if not queries or not documents:
        raise ValueError(f"Empty BRIGHT panel in {domain}")
    if "S8" in args.arms and len(queries) < 2:
        raise ValueError("S8 requires at least two different queries within the domain")
    start = perf_counter()
    doc_ids, tokens, stats = tokenize_bright_corpus(documents, tokenizer, page_size=args.page_size)
    tokenize_ms = (perf_counter() - start) * 1000
    store = CorpusPageBM25Store.from_documents(doc_ids, tokens, page_size=args.page_size)
    del tokens, doc_ids
    try:
        info = dict(meta=meta, n_docs=len(documents), n_queries=len(queries),
                    n_pages=len(store.page_to_doc), n_tokens=stats["n_tokens"],
                    tokenize_ms=tokenize_ms, index_build_ms=store.build_ms,
                    page_posting_bytes=store.page_posting_bytes,
                    doc_posting_bytes=store.doc_posting_bytes)
        public = [(q.query, frozenset(q.excluded_ids)) for q in queries]
        rows = _retrieve(args, store, public, tokenizer, expander)
    finally:
        del store
        gc.collect()
    _evaluate(rows, queries, documents, eval_labels)
    return dict(info, rows=rows)


def _load(args):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer, _load_model

    tiny = args.model_path == "tiny"
    if tiny and args.device == "cpu":
        torch.set_num_threads(1)
    if not {"S3", "S6", "S8"}.intersection(args.arms):
        if tiny:
            return _TinyTokenizer(), None
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(args.model_path, local_files_only=True), None
    torch.manual_seed(args.seed)
    tokenizer, model = _load_model(args.model_path, torch.device(args.device),
                                   "none" if args.dtype == "fp32" else args.dtype)
    expander = Wave5AssociativeExpander(
        model, tokenizer, device=args.device, model_id=args.model_path, dtype_str=args.dtype,
        tokenizer_digest="tiny" if tiny else None, null_cache=NullLogitCache(),
    )
    return tokenizer, expander


@torch.inference_mode()
def run(args):
    plan = dict(track="9C", suite="bright", revision=BRIGHT_PINNED_REV, arms=args.arms,
                model_path=args.model_path, dtype=args.dtype, device=args.device, seed=args.seed,
                page_size=args.page_size, top_k=args.top_k, max_docs=args.max_docs,
                max_queries=args.max_queries, requested_domains=args.domains,
                bright_dir=str(args.bright_dir), dry_run=args.dry_run,
                ranking_unit={a: "document" if a == "doc_bm25" else "max_page" for a in args.arms},
                literal_overlap_definition="Fraction of distinct content words in the query "
                "present in the union of gold texts. Lowest ceil(n/4) per domain, ties by query ID.")
    if args.dry_run:
        return plan
    start = perf_counter()
    tokenizer, expander = _load(args)
    plan.update(model_init_ms=(perf_counter() - start) * 1000, software_ref=software_ref(),
                **gpu_identity(args.device))
    domains = {}
    for name in args.domains:
        domains[name] = _run_domain(args, name, tokenizer, expander)
    if expander:
        plan.update(tokenizer_digest=expander.tokenizer_digest,
                    null_cache_bytes=expander.null_cache.cache_bytes,
                    null_cache_build_ms=expander.null_cache.build_ms)
    smoke = (args.max_docs is not None or args.max_queries is not None or args.model_path == "tiny"
             or args.top_k < 16 or args.page_size != PAGE_SIZE or args.seed != CONFIRM_SEED
             or args.dtype != "bf16")
    report = summarize_bright(domains, args.arms, smoke=smoke)
    for name, data in domains.items():
        report["domains"][name].update(data)
    return dict(plan, **report)


def main(argv=None):
    args = parse_args(argv)
    if args.output_json and args.output_json.exists() and not args.overwrite:
        raise FileExistsError(args.output_json)
    report = run(args)
    assert_finite_json(report)
    payload = json.dumps(report, allow_nan=False, ensure_ascii=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    if args.dry_run or not args.output_json:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
