"""Public, physical-page inverted index and sparse Wave 4 ranking controls."""
from __future__ import annotations

from array import array
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from ctypes import c_float
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re
from time import perf_counter
from typing import Any

import torch

from hegelkv.sota_bench.open_domain_policy import _offsets
from . import contracts


_STOPWORDS = frozenset("""
    a an the and or but if as at by for from in into of on out to up with about
    above after again against all also any are around be because been before being
    below between both can could did do does doing down during each few had has
    have having he her here hers herself him himself his how i it its itself me
    more most my myself no nor not only other our ours ourselves over own same
    she should so some such than that their theirs them themselves then there
    these they this those through too under until very was we were what when
    where which while who whom whose why will would you your yours yourself
    yourselves is may might must shall please question answer system user assistant
""".split())


def _is_content_term(text: str) -> bool:
    text = text.strip().casefold()
    if text.startswith("<") and text.endswith(">"):
        return False
    word = re.sub(r"^[\W_]+|[\W_]+$", "", text)
    return bool(word) and word not in _STOPWORDS


class _TermMap(Mapping):
    """Two dictionary views of one sorted (token, start, df) directory."""

    def __init__(self, tokens: array, counts: array, starts: array | None = None):
        self.tokens, self.counts, self.starts = tokens, counts, starts

    def __len__(self):
        return len(self.tokens)

    def __iter__(self):
        return iter(self.tokens)

    def __getitem__(self, token):
        i = bisect_left(self.tokens, token)
        if i == len(self.tokens) or self.tokens[i] != token:
            raise KeyError(token)
        if self.starts is None:
            return self.counts[i]
        start = self.starts[i]
        return start, start + self.counts[i]


def _public_runs(n, visible_spans):
    """Coalesce adjacent spans before decoding so records can cross pages."""
    if visible_spans is None:
        return [(0, n)] if n else []
    runs = []
    for start, end in visible_spans:
        if not 0 <= start < end <= n or (runs and start < runs[-1][1]):
            raise ValueError("visible spans must be ordered, disjoint and within the prefix")
        if runs and start == runs[-1][1]:
            start, _ = runs.pop()
        runs.append((start, end))
    return runs


def _without_wrappers(ids, tokenizer, suite):
    """Keep the original token offsets, even if the leading wrapper spans pages."""
    text, offsets = _offsets(tokenizer, ids)
    content = contracts.strip_prompt_wrappers(text, suite)
    if not content:
        return
    start = text.rfind(content)
    if start >= 0:
        spans = [(start, start + len(content))]
    else:
        # Chat turns can also have wrappers *between* retained passages.
        blocks = SequenceMatcher(None, text, content, autojunk=False).get_matching_blocks()
        if sum(block.size for block in blocks) != len(content):
            raise ValueError("Cannot align stripped prompt to the original archive")
        spans = [(block.a, block.a + block.size) for block in blocks if block.size]
    j = 0
    for i, (lo, hi) in enumerate(offsets):
        while j < len(spans) and spans[j][1] <= lo:
            j += 1
        if j == len(spans):
            break
        if hi > spans[j][0]:
            yield i, ids[i]


def _rank(scores, pages):
    return sorted(((p, scores.get(p, 0.0)) for p in pages), key=lambda pair: (-pair[1], pair[0]))


def _rrf_scores(rankings, weights, rrf_k, eligible_pages):
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("Expected one weight per ranking")
    allowed = None if eligible_pages is None else set(eligible_pages)
    totals = {}
    for weight, ranking in zip(weights, rankings):
        seen = set()
        for rank, (page, score) in enumerate(ranking, 1):
            if page in seen or (allowed is not None and page not in allowed):
                continue
            seen.add(page)
            credit = weight / (rrf_k + rank) if score > 0 else 0.0
            totals[page] = totals.get(page, 0.0) + credit
    return _rank(totals, totals)


def rank_rrf(
    rankings: Sequence[Sequence[int]], *, weights: Sequence[float] | None = None,
    rrf_k: int = 60, top_k: int = 16, eligible_pages: Sequence[int] | None = None,
) -> list[int]:
    """Reciprocal-rank fusion over the union, with ranks starting at one."""
    scored = [[(page, 1.0) for page in ranking] for ranking in rankings]
    return zero_safe_bm25_rrf(scored, weights=weights, rrf_k=rrf_k, top_k=top_k,
                              eligible_pages=eligible_pages)


def zero_safe_bm25_rrf(
    rankings: Sequence[Sequence[tuple[int, float]]], *, weights: Sequence[float] | None = None,
    rrf_k: int = 60, top_k: int = 16, eligible_pages: Sequence[int] | None = None,
) -> list[int]:
    """Fuse scored rankings. Zero hits can fill unused slots but earn no credit."""
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    ranked = _rrf_scores(rankings, weights, rrf_k, eligible_pages)
    return [page for page, _ in ranked[:top_k]]


@dataclass(frozen=True)
class SparsePostingStore:
    """Sorted int32 postings and their directory, with no retained archive copy."""

    offsets: _TermMap
    df: _TermMap
    posting_pages: array
    posting_tfs: array
    _page_lengths: array
    avg_page_len: float
    page_size: int
    ingest_ms: float
    _wrapper_suite: str | None

    rank_rrf = staticmethod(rank_rrf)

    @property
    def num_pages(self) -> int:
        return len(self._page_lengths)

    @property
    def page_lengths(self) -> list[int]:
        return self._page_lengths.tolist()

    @property
    def posting_bytes(self) -> int:
        """Exact packed payload. df is also the length of each posting list."""
        buffers = (self.offsets.tokens, self.offsets.starts, self.df.counts,
                   self.posting_pages, self.posting_tfs, self._page_lengths)
        return sum(memoryview(buf).nbytes for buf in buffers)

    @classmethod
    def build(
        cls, token_ids: Sequence[int], *, page_size: int = 64, visible_spans=None,
        tokenizer=None, strip_wrappers: bool = False, suite: str | None = None,
        mask_r6_payloads: bool = False,
    ) -> SparsePostingStore:
        start = perf_counter()
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        if (mask_r6_payloads or strip_wrappers) and tokenizer is None:
            raise ValueError("Retrieval transforms require a tokenizer")
        if strip_wrappers and not suite:
            raise ValueError("Wrapper removal requires a suite")
        n = len(token_ids)
        lengths = array("I", [0]) * ((n + page_size - 1) // page_size)
        postings: dict[int, dict[int, int]] = {}
        for lo, hi in _public_runs(n, visible_spans):
            # Slice before any tokenizer operation, including record recognition.
            public = token_ids[lo:hi]
            ids = public.tolist() if isinstance(public, torch.Tensor) else list(map(int, public))
            if mask_r6_payloads:
                ids = contracts.normalize_r6_payloads(ids, tokenizer, page_size=page_size)
            indexed = _without_wrappers(ids, tokenizer, suite) if strip_wrappers else enumerate(ids)
            for i, token in indexed:
                page = (lo + i) // page_size
                counts = postings.setdefault(token, {})
                counts[page] = counts.get(page, 0) + 1
                lengths[page] += 1

        tokens = array("I", sorted(postings))
        starts, dfs, pages, tfs = (array("I") for _ in range(4))
        for token in tokens:
            counts = postings[token]
            starts.append(len(pages))
            dfs.append(len(counts))
            # Physical order follows the monotone traversal of the public runs.
            pages.extend(counts.keys())
            tfs.extend(counts.values())
        return cls(_TermMap(tokens, dfs, starts), _TermMap(tokens, dfs), pages, tfs,
                   lengths, sum(lengths) / max(1, len(lengths)), page_size,
                   (perf_counter() - start) * 1000, suite if strip_wrappers else None)

    def _eligible(self, eligible_pages):
        if isinstance(eligible_pages, torch.Tensor):
            eligible_pages = eligible_pages.tolist()
        if len(eligible_pages) and isinstance(next(iter(eligible_pages)), bool):
            if len(eligible_pages) != self.num_pages:
                raise ValueError("Eligibility mask length must equal num_pages")
            eligible_pages = [p for p, flag in enumerate(eligible_pages) if flag]
        return {p for p in eligible_pages if 0 <= p < self.num_pages and self._page_lengths[p]}

    def _hits(self, token, eligible):
        start, stop = self.offsets.get(token, (0, 0))
        for i in range(start, stop):
            page = self.posting_pages[i]
            if page in eligible:
                yield page, i

    def _overlap(self, terms, weights, eligible_pages, *, w3_normalizer=None):
        eligible = self._eligible(eligible_pages)
        scores = {}
        for token, weight in zip(terms, weights):
            for page, _ in self._hits(token, eligible):
                total = scores.get(page, 0.0) + weight
                scores[page] = total if w3_normalizer is None else c_float(total).value
        if w3_normalizer is not None:
            for page, total in scores.items():
                scores[page] = min(1.0, c_float(total / w3_normalizer).value)
        return _rank(scores, eligible)

    def score_idf(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
    ) -> list[tuple[int, float]]:
        """Unnormalized sum of distinct matching terms' real-valued IDF."""
        terms = sorted(set(map(int, query_ids)))
        weights = (1 + math.log((1 + self.num_pages) / (1 + self.df.get(t, 0))) for t in terms)
        return self._overlap(terms, weights, eligible_pages)

    def score_lexical(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
    ) -> list[tuple[int, float]]:
        """Wave 3 fraction of distinct query terms present."""
        terms = set(map(int, query_ids))
        counts = self._overlap(terms, [1.0] * len(terms), eligible_pages)
        return [(page, c_float(count / max(1, len(terms))).value) for page, count in counts]

    def _route(self, ranked, top_k, start):
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        selected = ranked[:top_k]
        pages = [p for p, _ in selected]
        return pages, {
            "scores": [s for _, s in selected],
            "posting_bytes": self.posting_bytes, "dense_index_bytes": 0,
            "ingest_ms": self.ingest_ms, "route_ms": (perf_counter() - start) * 1000,
        }

    def route_idf(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int], top_k: int = 16,
    ) -> tuple[list[int], dict[str, Any]]:
        """Match W3's FP32 token order, rounding and normalization, including ties."""
        start = perf_counter()
        terms = sorted(set(map(int, query_ids)))
        # Only the distinct query terms need tensors. Absent terms still count
        # in W3's denominator, whose rounding can affect stable page order.
        df = torch.tensor([self.df.get(t, 0) for t in terms], dtype=torch.float32, device="cpu")
        weights = torch.log((max(1, self.num_pages) + 1.0) / (df + 1.0)) + 1.0
        ranked = self._overlap(terms, weights.tolist(), eligible_pages,
                               w3_normalizer=weights.sum().clamp_min(1e-6).item())
        return self._route(ranked, top_k, start)

    def score_bm25(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int],
        k1: float = 1.2, b: float = 0.75, content_only: bool = False, tokenizer=None,
    ) -> list[tuple[int, float]]:
        if not math.isfinite(k1) or k1 < 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 >= 0 and b in [0, 1]")
        eligible = self._eligible(eligible_pages)
        ids = list(map(int, query_ids))
        if content_only and tokenizer is not None:
            candidates = ids
            if self._wrapper_suite:
                text = tokenizer.decode(ids)
                content = contracts.strip_prompt_wrappers(text, self._wrapper_suite)
                if content != text:
                    candidates = tokenizer.encode(content, add_special_tokens=False)
            ids = [t for t in set(candidates) if _is_content_term(tokenizer.decode([t]))] or ids
        scores = {}
        for token in sorted(set(ids)):
            df = self.df.get(token, 0)
            if not df:
                continue
            idf = math.log1p((self.num_pages - df + 0.5) / (df + 0.5))
            for page, i in self._hits(token, eligible):
                tf = self.posting_tfs[i]
                length = self._page_lengths[page]
                norm = k1 * (1 - b + b * length / self.avg_page_len)
                scores[page] = scores.get(page, 0.0) + idf * tf * (k1 + 1) / (tf + norm)
        return _rank(scores, eligible)

    def route_bm25(
        self, query_ids: Sequence[int], *, eligible_pages: Sequence[int], top_k: int = 16,
        k1: float = 1.2, b: float = 0.75, content_only: bool = False, tokenizer=None,
    ) -> tuple[list[int], dict[str, Any]]:
        start = perf_counter()
        ranked = self.score_bm25(query_ids, eligible_pages=eligible_pages, k1=k1, b=b,
                                 content_only=content_only, tokenizer=tokenizer)
        return self._route(ranked, top_k, start)
