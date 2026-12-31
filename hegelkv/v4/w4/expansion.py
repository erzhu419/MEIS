"""Frozen, query-only association probes for Wave 4 retrieval."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import random
import re
from time import perf_counter
from typing import AbstractSet, Any, Sequence

import torch
from torch import Tensor

from .postings import SparsePostingStore, _is_content_term, _rrf_scores


ASSOC_PROMPTS = (
    "Name a concrete object or entity associated with the question.\n{question}\nObject or entity:",
    "Name a location or setting implied by the question.\n{question}\nLocation or setting:",
)
NULL_PROMPTS = tuple(prompt.format(question="") for prompt in ASSOC_PROMPTS)


def is_informative_content_term(token_text: str) -> bool:
    """Require lexical content, excluding numbers including scientific notation."""
    return (_is_content_term(token_text) and any(c.isalpha() for c in token_text)
            and not re.fullmatch(r"[\s+\-.,\d]+[eE][+\-]?\d+\s*", token_text))


def _candidates(actual: Tensor, null: Tensor, top_candidates: int):
    """Compute paired log-lifts for [..., 2, vocab] and transfer only candidates."""
    if actual.shape != null.shape or actual.ndim < 2 or actual.size(-2) != 2:
        raise ValueError("Expected matching logits for two actual and two null prompts")
    if top_candidates < 0:
        raise ValueError("top_candidates must be non-negative")
    # Stable selection also breaks ties at the candidate cutoff by token ID.
    ids = actual.argsort(dim=-1, descending=True, stable=True)[..., :top_candidates]
    dtype = torch.float64 if actual.dtype == torch.float64 else torch.float32
    actual_logp = actual.log_softmax(-1, dtype=dtype).gather(-1, ids)
    null_logp = null.log_softmax(-1, dtype=dtype).gather(-1, ids)
    return ids.tolist(), (actual_logp - null_logp).tolist()


def _select(ids, scores, tokenizer, archive_token_ids, max_terms):
    if max_terms < 0:
        raise ValueError("max_terms must be non-negative")
    best = {}
    for row, lifts in zip(ids, scores):
        for token, score in zip(row, lifts):
            if score > best.get(token, 0.0) and math.isfinite(score) and token in archive_token_ids:
                best[token] = score
    selected = []
    for token, score in sorted(best.items(), key=lambda item: (-item[1], item[0])):
        if len(selected) == max_terms:
            break
        if is_informative_content_term(tokenizer.decode([token])):
            selected.append((token, score))
    return selected


def select_expanded_terms(
    actual_logits: Tensor, null_logits: Tensor, *, tokenizer,
    archive_token_ids: AbstractSet[int], top_candidates: int = 256, max_terms: int = 12,
) -> list[tuple[int, float]]:
    """Select distinct public archive tokens by their strongest positive log-lift."""
    if actual_logits.ndim != 2:
        raise ValueError("Expected first next-token logits with shape [2, vocab]")
    ids, scores = _candidates(actual_logits, null_logits, top_candidates)
    return _select(ids, scores, tokenizer, archive_token_ids, max_terms)


def derangement_indices(n: int, seed: int = 42) -> list[int]:
    """Sattolo's shuffle produces one cycle without using global RNG state."""
    if n < 0 or n == 1:
        raise ValueError("A nonempty derangement requires at least two items")
    rng = random.Random(seed)
    order = list(range(n))
    for i in range(n - 1, 0, -1):
        j = rng.randrange(i)
        order[i], order[j] = order[j], order[i]
    return order


def build_shuffled_expansions(expansions, seed=42):
    """Swap the complete expansion across questions for the A8 control."""
    return [expansions[i] for i in derangement_indices(len(expansions), seed)]


@dataclass(frozen=True)
class ExpansionResult:
    """Per-question associations and the amortized cost of a single batch."""

    expanded_terms: list[tuple[int, float]]
    expand_ms: float
    batch_ms: float

    @property
    def terms(self) -> list[tuple[int, float]]:
        return self.expanded_terms


class QueryAssociativeExpander:
    """Probe a frozen causal LM once per batch. The reader inputs stay separate."""

    build_shuffled_expansions = staticmethod(build_shuffled_expansions)

    def __init__(self, model=None, tokenizer=None, *, device="cpu", top_candidates=256, max_terms=12):
        if top_candidates < 0 or max_terms < 0:
            raise ValueError("Candidate and term limits must be non-negative")
        self.model = model
        if isinstance(model, torch.nn.Module):
            model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.top_candidates = top_candidates
        self.max_terms = max_terms

    def _next_logits(self, prompts):
        if callable(self.tokenizer):
            batch = self.tokenizer(prompts, padding=True, return_tensors="pt")
            ids = batch["input_ids"]
            mask = batch.get("attention_mask")
            if mask is None:
                mask = torch.ones_like(ids)
        else:
            # The offline reader tokenizer exposes single-string encode only.
            rows = [torch.tensor(self.tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
            ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
            mask = torch.arange(ids.size(1))[None, :] < torch.tensor(list(map(len, rows)))[:, None]
        if not mask.any(dim=1).all():
            raise ValueError("Empty association prompt")
        # Left-align padding without changing the shared tokenizer. This also
        # lets Qwen skip projecting every prompt position into its vocabulary.
        order = mask.long().argsort(dim=1, stable=True)
        ids = ids.gather(1, order).to(self.device)
        mask = mask.gather(1, order).to(self.device)
        parameters = inspect.signature(getattr(self.model, "forward", self.model)).parameters
        options = {}
        if "use_cache" in parameters:
            options["use_cache"] = False
        if "logits_to_keep" in parameters:
            options["logits_to_keep"] = 1
        if "position_ids" in parameters:
            options["position_ids"] = (mask.long().cumsum(-1) - 1).clamp_min(0)
        output = self.model(input_ids=ids, attention_mask=mask, **options)
        logits = output.logits
        return logits[:, -1, :] if logits.ndim == 3 else logits

    @torch.inference_mode()
    def expand_batch(
        self, questions: Sequence[str], archive_token_ids_per_item: Sequence[AbstractSet[int]],
    ) -> list[ExpansionResult]:
        if len(questions) != len(archive_token_ids_per_item):
            raise ValueError("Expected one archive token set per question")
        if not questions:
            return []
        if self.model is None or self.tokenizer is None:
            raise ValueError("Expansion requires a model and tokenizer")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = perf_counter()
        prompts = []
        for question in questions:
            prompts.extend(p.format(question=question) for p in ASSOC_PROMPTS)
            prompts.extend(NULL_PROMPTS)
        logits = self._next_logits(prompts).reshape(len(questions), 4, -1)
        ids, scores = _candidates(logits[:, :2], logits[:, 2:], self.top_candidates)
        terms = [
            _select(tokens, lifts, self.tokenizer, archive, self.max_terms)
            for tokens, lifts, archive in zip(ids, scores, archive_token_ids_per_item)
        ]
        # Both candidate tensors have been copied to the host by this point.
        batch_ms = (perf_counter() - start) * 1000
        return [ExpansionResult(row, batch_ms / len(questions), batch_ms) for row in terms]

    def route_with_expansion(
        self, store: SparsePostingStore, query_ids: Sequence[int],
        expanded_terms: Sequence[tuple[int, float]], *, eligible_pages: Sequence[int],
        top_k: int = 16, rrf_k: int = 60, mode: str = "rrf",
    ) -> tuple[list[int], dict[str, Any]]:
        if mode not in ("orig_only", "expansion_only", "rrf"):
            raise ValueError(f"Unknown expansion mode: {mode}")
        start = perf_counter()
        rankings = []
        if mode != "expansion_only":
            rankings.append(store.score_bm25(query_ids, eligible_pages=eligible_pages,
                                             content_only=True, tokenizer=self.tokenizer))
        if mode != "orig_only":
            tokens = [token for token, score in expanded_terms if score > 0]
            rankings.append(store.score_bm25(tokens, eligible_pages=eligible_pages))
        ranked = _rrf_scores(rankings, None, rrf_k, None) if mode == "rrf" else rankings[0]
        pages, diagnostics = store._route(ranked, top_k, start)
        diagnostics["mode"] = mode
        return pages, diagnostics
