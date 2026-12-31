"""Positive-only lexical channels, neutral budget padding and sparse corpus BM25."""
from __future__ import annotations

from array import array
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import heapq
import math
import re
from time import perf_counter
from typing import AbstractSet, Any

from hegelkv.v4.w4.postings import (
    SparsePostingStore,
    _is_content_term,
    _public_runs,
    _rank,
    _rrf_scores,
    _without_wrappers,
    rank_rrf,
    zero_safe_bm25_rrf,
)
from .contracts import PAGE_SIZE, _eligible_page_ids, strip_prompt_wrappers

__all__ = [
    "SparsePostingStore", "_is_content_term", "_public_runs", "_rrf_scores",
    "_without_wrappers", "rank_rrf", "zero_safe_bm25_rrf", "Wave5PostingStore",
    "CorpusPageBM25Store", "pad_eligible_neutral", "count_cutoff_ties",
    "has_consecutive_phrase", "content_token_weights",
]


def pad_eligible_neutral(
    selected_pages: Sequence[int], eligible_pages: Sequence[int], target_k: int,
    *, seed: int, item_key: str,
) -> tuple[list[int], list[int]]:
    """Fill a frozen ranking using only a public permutation, with no score credit."""
    if target_k < 0:
        raise ValueError("target_k must be non-negative")
    eligible = _eligible_page_ids(eligible_pages)
    selected = list(dict.fromkeys(p for p in selected_pages if p in eligible))[:target_k]
    if len(selected) == target_k:
        return selected, []
    # Hash each page independently so removing hits preserves the remaining order.
    key = f"{seed}:{item_key}:".encode("utf-8")
    remaining = sorted(eligible.difference(selected))
    remaining.sort(key=lambda p: hashlib.sha256(key + str(p).encode("ascii")).digest())
    padding = remaining[:target_k - len(selected)]
    return selected + padding, padding


def count_cutoff_ties(scored_pages: Sequence[tuple[int, float]], top_k: int) -> int:
    if not 0 < top_k < len(scored_pages):
        return 0
    cutoff = scored_pages[top_k - 1][1]
    return sum(score == cutoff for _, score in scored_pages[top_k:])


def has_consecutive_phrase(token_pair: tuple[int, int], page_ids: Sequence[int]) -> bool:
    """Check one contiguous visible run. Call separately on either side of a gap."""
    first, second = token_pair
    return any(page_ids[i] == first and page_ids[i + 1] == second
               for i in range(len(page_ids) - 1))


def _validate_bm25(k1: float, b: float) -> None:
    if not math.isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
        raise ValueError("BM25 requires finite k1 >= 0 and b in [0, 1]")


def _term_scores(
    weight: float, df: int, hits: Iterable[tuple[int, int]],
    lengths: Sequence[int], avg_len: float, k1: float, b: float,
) -> Iterator[tuple[int, float]]:
    """Score a nonempty posting list with collection-wide length and df statistics."""
    if not math.isfinite(weight):
        raise ValueError("BM25 weights must be finite")
    idf = math.log1p((len(lengths) - df + 0.5) / (df + 0.5))
    for index, tf in hits:
        norm = k1 * (1 - b + b * lengths[index] / avg_len)
        score = weight * idf * tf * (k1 + 1) / (tf + norm)
        if score > 0.0:
            yield index, score


def content_token_weights(ids, tokenizer, *, content_only=True) -> dict[int, float]:
    """A3 gives each retained token ID one vote, independent of word boundaries."""
    special = set(getattr(tokenizer, "all_special_ids", ()) or ())
    return {t: 1.0 for t in set(ids) if t not in special and
            (not content_only or tokenizer is None or _is_content_term(tokenizer.decode([t])))}


def _word_units(ids: list[int], tokenizer, content_only: bool, *, weights=None) -> dict[int, str]:
    """Map distinct A3 token IDs to their first complete normalized query word."""
    if weights is None:
        weights = content_token_weights(ids, tokenizer, content_only=content_only)
    if tokenizer is None:
        return {token: str(token) for token in weights}

    pieces = {t: tokenizer.decode([t]) for t in set(ids)}
    text = tokenizer.decode(ids)
    ends = []
    end = 0
    for token in ids:
        end += len(pieces[token])
        ends.append(end)
    # Some decoders insert spaces between tokens only when decoded together.
    if text != "".join(pieces[t] for t in ids):
        ends = [len(tokenizer.decode(ids[:i])) for i in range(1, len(ids) + 1)]

    # Reassemble all pieces for word identity only. A3 filters individual tokens.
    units = {}
    for match in re.finditer(r"[^\W_]+(?:['’-][^\W_]+)*", text):
        word = match.group().casefold()
        i = bisect_right(ends, match.start())
        while i < len(ids) and (i == 0 or ends[i - 1] < match.end()):
            token = ids[i]
            if token in weights:
                # A shared fragment has one posting contribution in A3.
                units.setdefault(token, word)
            i += 1
    for token in weights:
        units.setdefault(token, pieces[token].strip().casefold())
    return units


class Wave5PostingStore(SparsePostingStore):
    """Keep W4 archive construction and the complete A2/A3 controls unchanged."""

    def score_positive_idf(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
    ) -> list[tuple[int, float]]:
        ranked = self.score_idf(query_ids, eligible_pages=eligible_pages)
        return [(page, score) for page, score in ranked if score > 0.0]

    def score_positive_bm25(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
        k1: float = 1.2, b: float = 0.75, content_only: bool = True, tokenizer=None,
    ) -> list[tuple[int, float]]:
        ranked = self.score_bm25(query_ids, eligible_pages=eligible_pages, k1=k1, b=b,
                                 content_only=content_only, tokenizer=tokenizer)
        return [(page, score) for page, score in ranked if score > 0.0]

    def _query_pieces(self, ids: list[int], tokenizer) -> list[int]:
        """Mirror A3 preprocessing using the wrapper mask fixed at archive build."""
        if self._wrapper_suite and tokenizer is not None:
            text = tokenizer.decode(ids)
            content = strip_prompt_wrappers(text, self._wrapper_suite)
            if content != text:
                return tokenizer.encode(content, add_special_tokens=False)
        return ids

    def score_content_idf(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
        tokenizer, positive_only: bool = True,
    ) -> list[tuple[int, float]]:
        """S1 uses A3's content filter and A2's normalized FP32 IDF in [0, 1]."""
        ids = list(map(int, query_ids))
        if tokenizer is not None:
            pieces = self._query_pieces(ids, tokenizer)
            ids = [t for t in set(pieces) if _is_content_term(tokenizer.decode([t]))] or ids
        # A2's route includes unmatched terms in the denominator. Its score_idf
        # helper instead returns raw IDF, with different rounding and scale.
        pages, stats = self.route_idf(ids, eligible_pages=eligible_pages, top_k=self.num_pages)
        return [(p, s) for p, s in zip(pages, stats["scores"]) if not positive_only or s > 0.0]

    def route_content_idf(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
        tokenizer, top_k: int = 16,
    ) -> tuple[list[int], dict[str, Any]]:
        start = perf_counter()
        ranked = self.score_content_idf(query_ids, eligible_pages=eligible_pages,
                                        tokenizer=tokenizer)
        return self._route(ranked, top_k, start)

    def _weighted_hits(
        self, term_weights: Mapping[int, float], eligible: set[int], k1: float, b: float,
    ) -> Iterator[tuple[int, int, float]]:
        _validate_bm25(k1, b)
        for token, weight in sorted(term_weights.items()):
            df = self.df.get(token, 0)
            if weight <= 0 or not df:
                continue
            hits = ((p, self.posting_tfs[i]) for p, i in self._hits(token, eligible))
            for page, score in _term_scores(weight, df, hits, self._page_lengths,
                                            self.avg_page_len, k1, b):
                yield token, page, score

    def term_page_contributions(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
        k1: float = 1.2, b: float = 0.75, content_only: bool = True, tokenizer=None,
    ) -> tuple[dict[str, dict[int, float]], dict[str, int]]:
        """Sparse gate histograms and the number of distinct eligible pages per word."""
        ids = list(map(int, query_ids))
        if content_only:
            ids = self._query_pieces(ids, tokenizer)
        units = _word_units(ids, tokenizer, content_only)
        weights = dict.fromkeys(units, 1.0)
        contributions: dict[str, dict[int, float]] = {}
        for token, page, score in self._weighted_hits(weights, self._eligible(eligible_pages), k1, b):
            pages = contributions.setdefault(units[token], {})
            pages[page] = pages.get(page, 0.0) + score
        return contributions, {word: len(pages) for word, pages in contributions.items()}

    def score_weighted_terms_bm25(
        self, term_weights: Mapping[int, float], *, eligible_pages: Sequence[int],
        k1: float = 1.2, b: float = 0.75, positive_only: bool = True,
    ) -> list[tuple[int, float]]:
        eligible = self._eligible(eligible_pages)
        scores: dict[int, float] = {}
        for _, page, score in self._weighted_hits(term_weights, eligible, k1, b):
            scores[page] = scores.get(page, 0.0) + score
        return _rank(scores, scores if positive_only else eligible)


_Postings = dict[int, tuple[array, array]]


def _append_counts(postings: _Postings, index: int, counts: Counter[int]) -> None:
    for token, tf in counts.items():
        if token not in postings:
            postings[token] = array("I"), array("I")
        indices, tfs = postings[token]
        indices.append(index)
        tfs.append(tf)


def _packed_bytes(postings: _Postings, lengths: array) -> int:
    return memoryview(lengths).nbytes + sum(
        memoryview(buf).nbytes for pair in postings.values() for buf in pair
    )


def _score_sparse(
    term_weights: Mapping[int, float], postings: _Postings, lengths: array,
    avg_len: float, k1: float, b: float,
) -> dict[int, float]:
    _validate_bm25(k1, b)
    scores: dict[int, float] = {}
    for token, weight in sorted(term_weights.items()):
        if weight <= 0 or token not in postings:
            continue
        indices, tfs = postings[token]
        for index, score in _term_scores(weight, len(indices), zip(indices, tfs),
                                          lengths, avg_len, k1, b):
            scores[index] = scores.get(index, 0.0) + score
    return scores


@dataclass(frozen=True)
class CorpusPageBM25Store:
    """Independent page and document indexes built in one pass over the documents."""

    doc_ids: tuple[str, ...]
    page_to_doc: list[int]
    page_size: int
    k1: float
    b: float
    page_postings: _Postings
    page_lengths: array
    avg_page_len: float
    doc_postings: _Postings
    doc_lengths: array
    avg_doc_len: float
    page_posting_bytes: int
    doc_posting_bytes: int
    build_ms: float

    @property
    def posting_bytes(self) -> int:
        """Packed index and length arrays only, excluding Python metadata and IDs."""
        return self.page_posting_bytes + self.doc_posting_bytes

    @classmethod
    def from_documents(
        cls, doc_ids: Sequence[str], doc_token_ids: Sequence[Sequence[int]],
        *, page_size: int = PAGE_SIZE, k1: float = 1.2, b: float = 0.75,
    ) -> CorpusPageBM25Store:
        start = perf_counter()
        _validate_bm25(k1, b)
        if type(page_size) is not int or page_size <= 0:
            raise ValueError("page_size must be a positive integer")
        ids = tuple(doc_ids)
        if any(not isinstance(d, str) for d in ids) or len(set(ids)) != len(ids):
            raise ValueError("Document IDs must be unique opaque strings")
        page_to_doc = []
        page_postings: _Postings = {}
        doc_postings: _Postings = {}
        page_lengths, doc_lengths = array("I"), array("I")
        for doc, tokens in zip(range(len(ids)), doc_token_ids, strict=True):
            doc_counts: Counter[int] = Counter()
            for offset in range(0, len(tokens), page_size):
                page = tokens[offset:offset + page_size]
                counts = Counter(map(int, page))
                _append_counts(page_postings, len(page_to_doc), counts)
                page_to_doc.append(doc)
                page_lengths.append(len(page))
                doc_counts.update(counts)
            _append_counts(doc_postings, doc, doc_counts)
            doc_lengths.append(len(tokens))
        return cls(
            doc_ids=ids, page_to_doc=page_to_doc, page_size=page_size, k1=k1, b=b,
            page_postings=page_postings, page_lengths=page_lengths,
            avg_page_len=sum(page_lengths) / max(1, len(page_lengths)),
            doc_postings=doc_postings, doc_lengths=doc_lengths,
            avg_doc_len=sum(doc_lengths) / max(1, len(doc_lengths)),
            page_posting_bytes=_packed_bytes(page_postings, page_lengths),
            doc_posting_bytes=_packed_bytes(doc_postings, doc_lengths),
            build_ms=(perf_counter() - start) * 1000,
        )

    def score_pages_sparse(
        self, term_weights: Mapping[int, float], *, k1: float | None = None,
        b: float | None = None,
    ) -> dict[int, float]:
        return _score_sparse(term_weights, self.page_postings, self.page_lengths,
                             self.avg_page_len, self.k1 if k1 is None else k1,
                             self.b if b is None else b)

    def _rank_docs(
        self, scores: Mapping[int, float], excluded_ids: AbstractSet[str], top_k: int | None,
    ) -> list[tuple[str, float]]:
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be non-negative")
        candidates = ((self.doc_ids[d], score) for d, score in scores.items()
                      if self.doc_ids[d] not in excluded_ids)

        def order(pair):
            return -pair[1], pair[0]

        if top_k is not None:
            return heapq.nsmallest(top_k, candidates, key=order)
        return sorted(candidates, key=order)

    def rank_docs_from_pages(
        self, page_scores: Mapping[int, float], *, excluded_ids: AbstractSet[str] = frozenset(),
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        scores: dict[int, float] = {}
        for page, score in page_scores.items():
            if not 0 <= page < len(self.page_to_doc) or not math.isfinite(score):
                raise ValueError("Invalid scored page")
            doc = self.page_to_doc[page]
            scores[doc] = max(scores.get(doc, score), score)
        return self._rank_docs(scores, excluded_ids, top_k)

    def rank_docs_bm25(
        self, query_term_weights: Mapping[int, float], *,
        excluded_ids: AbstractSet[str] = frozenset(), top_k: int | None = None,
        k1: float | None = None, b: float | None = None,
    ) -> list[tuple[str, float]]:
        scores = _score_sparse(query_term_weights, self.doc_postings, self.doc_lengths,
                               self.avg_doc_len, self.k1 if k1 is None else k1,
                               self.b if b is None else b)
        return self._rank_docs(scores, excluded_ids, top_k)
