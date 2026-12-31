"""Query-only Wave 5 association probes, sparse fusion and sensitivity controls."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import heapq
import inspect
import math
import random
import re
from time import perf_counter
from typing import AbstractSet, Any, Callable, Mapping, Sequence

import torch
from torch import Tensor

from hegelkv.v4.w4.expansion import (
    ASSOC_PROMPTS,
    NULL_PROMPTS,
    QueryAssociativeExpander,
    is_informative_content_term,
)


_CacheKey = tuple[str, str, str, str]
_Term = tuple[int, float]
_Phrase = tuple[int, int, float]
_PROMPT_WORDS = frozenset(re.findall(r"\w+", " ".join(NULL_PROMPTS).casefold()))


@dataclass(frozen=True, eq=False)
class NullLogitCache:
    """One owned CPU FP32 vector and its initialization cost per prompt key."""

    _entries: dict[_CacheKey, tuple[Tensor, float]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def cache_bytes(self) -> int:
        return sum(tensor.nbytes for tensor, _ in self._entries.values())

    @property
    def build_ms(self) -> float:
        return sum(elapsed for _, elapsed in self._entries.values())

    def get_or_compute(self, key: _CacheKey, compute_fn: Callable[[], Tensor]) -> Tensor:
        if not isinstance(key, tuple) or len(key) != 4 or not all(isinstance(k, str) for k in key):
            raise ValueError("Expected (model_id, tokenizer_digest, prompt_text, dtype_str)")
        if key not in self._entries:
            start = perf_counter()
            row = compute_fn().detach().to(device="cpu", dtype=torch.float32, copy=True)
            if row.ndim != 1:
                raise ValueError("Each null prompt must produce one next-token vector")
            self._entries[key] = row, (perf_counter() - start) * 1000
        return self._entries[key][0]


def _probe_lifts(actual: Tensor, null: Tensor, clip_max: float = 8.0) -> Tensor:
    """Preserve the probe dimension for mediator selection and batched continuations."""
    if actual.size(-1) != null.size(-1) or clip_max < 0:
        raise ValueError("Expected matching vocabularies and a nonnegative lift cap")
    dtype = torch.float64 if torch.float64 in (actual.dtype, null.dtype) else torch.float32
    actual = actual.to(dtype=dtype)
    null = null.to(device=actual.device, dtype=dtype)
    p = actual.softmax(-1)
    p_max = p.amax(-1, keepdim=True).clamp_min(1e-30)
    lift = (actual.log_softmax(-1) - null.log_softmax(-1)).clamp_(0, clip_max)
    return (p / p_max).sqrt_() * lift


def compute_full_vocab_lift(
    actual_logits: Tensor, null_logits: Tensor, *, clip_max: float = 8.0,
) -> Tensor:
    """Score every logit, including rare archive tokens, before any selection."""
    if actual_logits.ndim != 1 and (actual_logits.ndim < 2 or actual_logits.size(-2) != 2):
        raise ValueError("Expected [vocab] or [..., 2, vocab] logits")
    u = _probe_lifts(actual_logits, null_logits, clip_max)
    return u if u.ndim == 1 else u.amax(-2)


class _Vocabulary:
    """Group token variants once per tokenizer. Group zero is always excluded."""

    def __init__(self, tokenizer, token_ids, device="cpu"):
        self.by_word: dict[str, int] = {}
        self.special_ids = frozenset(getattr(tokenizer, "all_special_ids", ()))
        groups = [0] * (max(token_ids, default=-1) + 1)
        for token in token_ids:
            try:
                text = tokenizer.decode([token])
            except (IndexError, KeyError):
                continue  # Padded logit outside a decode-only vocabulary.
            if text and is_informative_content_term(text):
                key = text.strip().casefold()
                if key not in _PROMPT_WORDS:
                    groups[token] = self.by_word.setdefault(key, len(self.by_word) + 1)
        self.groups = torch.tensor(groups, dtype=torch.long, device=device)

    def masked(self, u, query_words, wrapper_token_ids):
        size = u.size(-1)
        # Qwen can pad the LM head beyond the tokenizer's vocabulary.
        groups = torch.zeros(size, device=u.device, dtype=torch.long)
        n = min(size, self.groups.numel())
        groups[:n] = self.groups[:n]
        excluded = [self.by_word.get(w.strip().casefold(), 0) for w in query_words]
        if excluded:
            allowed = torch.arange(len(self.by_word) + 1, device=u.device)
            allowed[excluded] = 0
            groups = allowed[groups]
        wrappers = [t for t in self.special_ids.union(wrapper_token_ids) if 0 <= t < size]
        if wrappers:
            groups[wrappers] = 0
        return groups


def _candidate_vocabulary(tokenizer, u, archive_token_ids=()):
    # Standalone helpers and small decode-only tokenizers need no HF vocabulary.
    positive = u > 0
    if u.ndim == 2:
        positive = positive.any(0)
    tokens = set(positive.nonzero().flatten().tolist())
    tokens.update(t for t in archive_token_ids if 0 <= t < u.size(-1))
    return _Vocabulary(tokenizer, tokens, device=u.device)


def _best(scores: Tensor, limit: int) -> list[_Term]:
    """Use topk only for the cutoff. Resolve ties in ascending token order."""
    if limit < 0:
        raise ValueError("Term limit must be nonnegative")
    if not limit or not scores.numel():
        return []
    scores = scores.masked_fill(~scores.isfinite(), 0)
    cutoff = scores.topk(min(limit, scores.numel()), sorted=False).values.amin()
    ids = ((scores > 0) & (scores >= cutoff)).nonzero().flatten()
    ids = ids[scores[ids].argsort(descending=True, stable=True)[:limit]]
    return list(zip(ids.tolist(), scores[ids].tolist()))


def _archive_scores(u: Tensor, groups: Tensor, archive_token_ids: AbstractSet[int]) -> Tensor:
    """Share the best variant lift with every matching archive posting ID."""
    archive = torch.tensor([t for t in archive_token_ids if 0 <= t < u.size(-1)],
                           dtype=torch.long, device=u.device)
    peaks = u.new_zeros((*u.shape[:-1], u.size(-1) + 1))
    peaks.scatter_reduce_(-1, groups.expand_as(u), u, reduce="amax")
    peaks[..., 0] = 0
    scores = torch.zeros_like(u)
    scores[..., archive] = peaks[..., groups[archive]]
    return scores


def _normalize(terms: list[_Term]) -> list[_Term]:
    return [(token, value / terms[0][1]) for token, value in terms]


def _e1(probe_u, groups, archive_token_ids, max_terms):
    terms = _best(_archive_scores(probe_u, groups, archive_token_ids), max_terms)
    return _normalize(terms), dict(terms)


def select_e1_terms(
    probe_u: Tensor, *, tokenizer, archive_token_ids: AbstractSet[int],
    query_words: AbstractSet[str], max_terms: int = 24,
    wrapper_token_ids: AbstractSet[int] = frozenset(),
) -> tuple[list[_Term], dict[int, float]]:
    """Cap posting IDs, each credited with its normalized spelling's maximum lift."""
    if probe_u.ndim != 1:
        raise ValueError("Expected one full-vocabulary lift vector")
    vocab = _candidate_vocabulary(tokenizer, probe_u, archive_token_ids)
    groups = vocab.masked(probe_u, query_words, wrapper_token_ids)
    return _e1(probe_u, groups, archive_token_ids, max_terms)


def _first_tokens(per_probe_u, groups, k_per_prompt):
    return [_best(row, k_per_prompt) for row in per_probe_u.masked_fill(groups == 0, 0)]


def select_mediator_first_tokens(
    per_probe_u: Tensor, *, tokenizer, query_words: AbstractSet[str], k_per_prompt: int = 2,
    wrapper_token_ids: AbstractSet[int] = frozenset(),
) -> list[list[_Term]]:
    """Select actual first-token IDs independently, without consulting an archive."""
    if per_probe_u.ndim != 2:
        raise ValueError("Expected [probes, vocab] lifts")
    vocab = _candidate_vocabulary(tokenizer, per_probe_u)
    groups = vocab.masked(per_probe_u, query_words, wrapper_token_ids)
    return _first_tokens(per_probe_u, groups, k_per_prompt)


def filter_visible_phrases(
    phrases: Sequence[_Phrase], check_adjacent_fn: Callable[[int, int], bool] | None,
) -> list[_Phrase]:
    """The caller must establish adjacency within one visible run. Fail closed."""
    if check_adjacent_fn is None:
        return []
    return [(a, b, weight) for a, b, weight in phrases if check_adjacent_fn(a, b)]


def score_combined_sparse(
    lex_scores: Mapping[int, float], exp_scores: Mapping[int, float], *,
    eligible_pages: Sequence[int], strong: bool, weak_lex_weight: float = 0.15,
    pool_k: int = 64, top_k: int = 16,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Return the proposal pool, its selected prefix, and cutoff diagnostics."""
    if min(pool_k, top_k, weak_lex_weight) < 0:
        raise ValueError("Ranking limits and lexical weight must be nonnegative")
    allowed = eligible_pages if isinstance(eligible_pages, range) else set(eligible_pages)

    def positive(scores):
        return {p: s for p, s in scores.items() if s > 0 and p in allowed}

    expansion = {} if strong else positive(exp_scores)
    if expansion:
        max_e = max(expansion.values())
        scores = {p: s / max_e for p, s in expansion.items()}
        lexical = positive(lex_scores) if weak_lex_weight else {}
        branch = "weak_e2_no_lex"
        if lexical:
            branch = "weak_e2"
            max_l = max(lexical.values())
            for page, value in lexical.items():
                scores[page] = scores.get(page, 0.0) + weak_lex_weight * value / max_l
    else:
        scores = positive(lex_scores)
        branch = "strong_lex" if strong else "weak_fallback_lex"
        if not scores:
            branch = "empty"
    pool = heapq.nsmallest(pool_k, scores, key=lambda p: (-scores[p], p))
    top = pool[:top_k]
    ties = 0
    if top_k and len(top) == top_k:
        cutoff = scores[top[-1]]
        ties = sum(s == cutoff for s in scores.values())
    return pool, top, {"pool_size": len(pool), "n_ties_at_16": ties, "branch": branch}


def build_pre_filter_derangement(
    items_families: Sequence[str], *, seed: int = 611,
) -> tuple[list[int], dict[str, Any]]:
    """Rotate contiguous shuffled family blocks by the largest block size.

    This separates every block of size <= n/2 when balanced. A majority of
    size m must reuse exactly 2m - n family members, which this rotation attains.
    """
    n = len(items_families)
    if n == 1:
        raise ValueError("A singleton has no other query for a derangement")
    rng = random.Random(seed)
    families = defaultdict(list)
    for i, family in enumerate(items_families):
        families[family].append(i)
    blocks = list(families.values())
    rng.shuffle(blocks)
    order = []
    for block in blocks:
        rng.shuffle(block)
        order.extend(block)
    offset = max(map(len, blocks), default=0)
    if offset == n:
        offset = 1
    donors = [0] * n
    for i, recipient in enumerate(order):
        donors[recipient] = order[(i + offset) % n]
    shortage = sum(items_families[i] == items_families[j] for i, j in enumerate(donors))
    return donors, {"seed": seed, "n_items": n, "same_family_shortage": shortage}


def sample_df_matched_random_cues(
    source_terms: Sequence[_Term], term_df: Mapping[int, int], num_pages: int, *,
    excluded_tokens: AbstractSet[int], seed: int = 611,
) -> tuple[list[_Term], dict[str, Any]]:
    """Sample without replacement within [2**k, 2**(k+1)) DF bins."""
    rng = random.Random(seed)
    bins = defaultdict(list)
    for token, df in term_df.items():
        if token not in excluded_tokens and 0 < df <= num_pages:
            bins[int(df).bit_length() - 1].append(token)
    sampled = []
    for source, weight in source_terms:
        df = term_df.get(source, 0)
        bucket = bins[int(df).bit_length() - 1] if 0 < df <= num_pages else []
        if bucket:
            i = rng.randrange(len(bucket))
            bucket[i], bucket[-1] = bucket[-1], bucket[i]
            sampled.append((bucket.pop(), weight))
    return sampled, {
        "seed": seed, "requested_count": len(source_terms), "sampled_count": len(sampled),
        "shortage_count": len(source_terms) - len(sampled),
    }


@dataclass(frozen=True)
class W5ExpansionOutput:
    e1_terms: list[_Term]
    e2_terms: list[_Term]
    e1_raw_u: dict[int, float]
    e2_phrases: list[_Phrase]
    mediators: list[dict[str, Any]]
    actual_probe_logits: Tensor | None
    null_cache_bytes: int
    expand_e1_ms: float
    expand_e2_ms: float
    total_expand_ms: float


def _probe_runner(model, tokenizer, device):
    """Reuse W4 left padding and forward options, including for **kwargs models."""
    runner = QueryAssociativeExpander(model, tokenizer, device=device)
    if model is None:
        return runner
    params = inspect.signature(getattr(model, "forward", model)).parameters
    # W4 sends options only when explicitly named. Some tiny LMs and model
    # wrappers accept the same controls through a variadic signature.
    if (not {"use_cache", "logits_to_keep"} <= params.keys()
            and any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())):
        def forward(input_ids, attention_mask, position_ids):
            options = {"position_ids": position_ids} if "position_ids" in params else {}
            return model(input_ids=input_ids, attention_mask=attention_mask,
                         use_cache=False, logits_to_keep=1, **options)

        runner.model = forward
    return runner


class Wave5AssociativeExpander:
    """Run the two fixed probes and at most one batched continuation step."""

    def __init__(
        self, model=None, tokenizer=None, *, device=None, model_id: str | None = None,
        tokenizer_digest: str | None = None, dtype_str: str | None = None,
        null_cache: NullLogitCache | None = None, wrapper_token_ids: AbstractSet[int] = frozenset(),
    ):
        self.tokenizer = tokenizer
        self._runner = _probe_runner(model, tokenizer, device or getattr(model, "device", "cpu"))
        self.model_id = model_id or getattr(model, "name_or_path", None) or f"model-{id(model)}"
        self.dtype_str = dtype_str or str(getattr(model, "dtype", torch.float32))
        self.null_cache = null_cache if null_cache is not None else NullLogitCache()
        self.wrapper_token_ids = frozenset(wrapper_token_ids)
        # Decode the HF vocabulary once, outside routing. The standalone
        # selectors also support tiny tokenizers with no vocabulary API.
        self._vocabulary = None
        if callable(getattr(tokenizer, "get_vocab", None)):
            vocab = tokenizer.get_vocab()
            self._vocabulary = _Vocabulary(tokenizer, sorted(vocab.values()), self._runner.device)
            if tokenizer_digest is None:
                tokenizer_digest = hashlib.sha256(repr(sorted(vocab.items())).encode()).hexdigest()
        self.tokenizer_digest = tokenizer_digest or f"tokenizer-{id(tokenizer)}"

    def _groups(self, u, archive_token_ids, query_words):
        vocab = self._vocabulary or _candidate_vocabulary(self.tokenizer, u, archive_token_ids)
        return vocab.masked(u, query_words, self.wrapper_token_ids)

    @torch.inference_mode()
    def get_null_logits(self, model_id: str, tokenizer_digest: str, dtype_str: str) -> Tensor:
        """Fill both base prompts in one model call on a cold cache."""
        batch = None

        def compute(index):
            nonlocal batch
            if batch is None:
                batch = self._runner._next_logits(NULL_PROMPTS)
            return batch[index]

        rows = []
        for i, prompt in enumerate(NULL_PROMPTS):
            key = (model_id, tokenizer_digest, prompt, dtype_str)
            rows.append(self.null_cache.get_or_compute(key, lambda i=i: compute(i)))
        return torch.stack(rows)

    def expand_from_raw_logits(
        self, actual_logits: Tensor, null_logits: Tensor, archive_token_ids: AbstractSet[int],
        *, query_words: AbstractSet[str], max_terms: int = 24,
    ) -> tuple[list[_Term], dict[int, float]]:
        """Replay donor logits with the recipient's archive and query exclusions."""
        u = compute_full_vocab_lift(actual_logits, null_logits)
        groups = self._groups(u, archive_token_ids, query_words)
        return _e1(u, groups, archive_token_ids, max_terms)

    @torch.inference_mode()
    def expand_item_e1(
        self, question: str, archive_token_ids: AbstractSet[int], *,
        query_words: AbstractSet[str], keep_logits: bool = False,
    ) -> W5ExpansionOutput:
        initial_build_ms = self.null_cache.build_ms
        start = perf_counter()
        null = self.get_null_logits(self.model_id, self.tokenizer_digest, self.dtype_str)
        build_ms = self.null_cache.build_ms - initial_build_ms
        actual = self._runner._next_logits([p.format(question=question) for p in ASSOC_PROMPTS])
        u = _probe_lifts(actual, null)
        groups = self._groups(u, archive_token_ids, query_words)
        # Retaining four scalar choices lets E2 reuse E1 without keeping logits
        # or executing the question probes a second time.
        mediators = [
            {"probe_idx": i, "first_token_id": token, "u1": value}
            for i, terms in enumerate(_first_tokens(u, groups, 2))
            for token, value in terms
        ]
        terms, raw = _e1(u.amax(0), groups, archive_token_ids, 24)
        retained = actual.detach().to(device="cpu", copy=True) if keep_logits else None
        elapsed = (perf_counter() - start) * 1000 - build_ms
        return W5ExpansionOutput(
            e1_terms=terms, e2_terms=[], e1_raw_u=raw, e2_phrases=[], mediators=mediators,
            actual_probe_logits=retained, null_cache_bytes=self.null_cache.cache_bytes,
            expand_e1_ms=elapsed, expand_e2_ms=0.0, total_expand_ms=elapsed,
        )

    @torch.inference_mode()
    def expand_item_e2(
        self, question: str, archive_token_ids: AbstractSet[int], *,
        query_words: AbstractSet[str], e1_out: W5ExpansionOutput | None = None,
        keep_logits: bool = False, check_phrase_visible: Callable[[int, int], bool] | None = None,
    ) -> W5ExpansionOutput:
        """Continue every selected prefix alongside its matched neutral prefix.

        When chaining calls, request keep_logits at E1 too if needed for replay.
        """
        if e1_out is None:
            e1_out = self.expand_item_e1(
                question, archive_token_ids, query_words=query_words, keep_logits=keep_logits
            )
        start = perf_counter()
        actual, neutral = [], []
        for entry in e1_out.mediators:
            i = entry["probe_idx"]
            suffix = self.tokenizer.decode([entry["first_token_id"]])
            actual.append(ASSOC_PROMPTS[i].format(question=question) + suffix)
            neutral.append(NULL_PROMPTS[i] + suffix)

        merged = dict(e1_out.e1_terms)
        phrases = {}
        mediators = []
        if actual:
            logits = self._runner._next_logits(actual + neutral)
            u2 = _probe_lifts(*logits.chunk(2))
            groups = self._groups(u2, archive_token_ids, query_words)
            scores = _archive_scores(u2, groups, archive_token_ids)
            max_u1 = max(m["u1"] for m in e1_out.mediators)
            for entry, row in zip(e1_out.mediators, scores):
                norm_u1 = entry["u1"] / max_u1
                seconds = _best(row, 4)
                mediators.append({**entry, "norm_u1": norm_u1, "second_raw_u": dict(seconds)})
                for token, norm_u2 in _normalize(seconds):
                    weight = math.sqrt(norm_u1 * norm_u2)
                    merged[token] = max(weight, merged.get(token, 0.0))
                    pair = (entry["first_token_id"], token)
                    phrases[pair] = max(weight, phrases.get(pair, 0.0))

        terms = sorted(merged.items(), key=lambda term: (-term[1], term[0]))[:32]
        terms = _normalize(terms)
        visible = filter_visible_phrases(
            [(a, b, w) for (a, b), w in phrases.items()], check_phrase_visible
        )
        elapsed = (perf_counter() - start) * 1000
        return W5ExpansionOutput(
            e1_terms=e1_out.e1_terms, e2_terms=terms, e1_raw_u=e1_out.e1_raw_u,
            e2_phrases=visible, mediators=mediators,
            actual_probe_logits=e1_out.actual_probe_logits if keep_logits else None,
            null_cache_bytes=self.null_cache.cache_bytes, expand_e1_ms=e1_out.expand_e1_ms,
            expand_e2_ms=elapsed, total_expand_ms=e1_out.expand_e1_ms + elapsed,
        )
