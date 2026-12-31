"""Final-question page voting for one prefix, with a single compact Route export."""
from __future__ import annotations

from copy import copy
from typing import Sequence

import torch
from torch import Tensor

from .contracts import INVALID_PAGE_ID, K_MAX_DEFAULT, Route

_Pages = Sequence[int] | Tensor


def eligible_page_mask(eligible_pages: _Pages, num_pages: int, device: torch.device) -> Tensor:
    """Normalize physical IDs or a boolean eligibility vector on the target device."""
    if num_pages < 0:
        raise ValueError("num_pages must be nonnegative")
    ids = torch.as_tensor(eligible_pages, device=device)
    if ids.ndim != 1:
        raise ValueError("expected a vector of page IDs or a boolean mask")
    if ids.dtype == torch.bool:
        if ids.numel() != num_pages:
            raise ValueError("eligibility mask length must equal num_pages")
        return ids
    if ids.numel() and (ids.is_floating_point() or ids.is_complex()):
        raise ValueError("page IDs must be integers")
    # A discard lane keeps padding and out-of-range IDs off every physical page.
    mask = torch.zeros(num_pages + 1, dtype=torch.bool, device=device)
    ids = ids.long()
    mask.scatter_(0, ids.masked_fill((ids < 0) | (ids >= num_pages), num_pages), True)
    return mask[:-1]


def _rank_votes(votes: Tensor, page_cap: int) -> Route:
    """Break ties by physical ID, then export at most 32 IDs and their counts."""
    n = votes.numel()
    key = votes.long() * (n + 1) - torch.arange(n, device=votes.device)
    order = key.topk(min(n, max(2, page_cap))).indices
    counts = votes[order]
    ranked = order[:page_cap].masked_fill(counts[:page_cap] == 0, INVALID_PAGE_ID)

    # Diagnostics describe the vote distribution before capping and the mass retained.
    total = votes.sum().clamp_min(1)
    entropy = torch.special.entr(votes.float() / total).sum()
    margin = counts[0] - counts[1] if n > 1 else counts.sum()
    coverage = counts[:page_cap].sum() / total
    stats = torch.stack((entropy, margin, coverage))
    # The immutable contract needs host tuples. Transfer only the final manifest,
    # using doubles to preserve integer IDs and counts through the packed copy.
    result = torch.cat((ranked.double(), counts[:page_cap], stats)).cpu().numpy()
    size = ranked.numel()
    pages = tuple(map(int, result[:size]))
    return Route.from_raw(
        pages, k=page_cap, scores=tuple(map(float, result[size:2 * size])),
        entropy=result[-3], margin=result[-2], coverage=result[-1],
        charged_physical_reads=sum(p >= 0 for p in pages), selector_name="gpu_vote",
    )


def _vote(slots: Tensor, eligible: Tensor, page_cap: int, slot_mask: Tensor | None) -> Route:
    if not 0 <= page_cap <= K_MAX_DEFAULT:
        raise ValueError(f"page_cap must be in [0, {K_MAX_DEFAULT}]")
    integer = not (slots.dtype == torch.bool or slots.is_floating_point() or slots.is_complex())
    if slots.ndim < 1 or (slots.numel() and not integer):
        raise ValueError("expected integer page IDs shaped [..., K]")
    device, n = slots.device, eligible.numel()
    if not n or not page_cap or not slots.numel():
        return Route.from_raw((), k=page_cap, selector_name="gpu_vote")

    # Sorting only the short K axis groups equal pages within a single slot.
    # No [layers, heads, num_pages] histogram or variable-size gathers are needed.
    pages = slots.long().sort(dim=-1).values
    safe = pages.clamp(0, n - 1)
    valid = (safe == pages) & eligible[safe]
    valid[..., 1:] &= pages[..., 1:] != pages[..., :-1]
    if slot_mask is not None:
        active = torch.as_tensor(slot_mask, dtype=torch.bool, device=device)
        # A layer or KV-head mask applies to all its query heads.
        if active.ndim >= slots.ndim:
            raise ValueError("slot_mask must exclude the K axis")
        valid &= active.reshape(*active.shape, *([1] * (slots.ndim - active.ndim)))
    votes = torch.zeros(n, dtype=torch.int32, device=device)
    votes.scatter_add_(0, safe.flatten(), valid.flatten().int())
    return _rank_votes(votes, page_cap)


@torch.inference_mode()
def gpu_vote_pages(
    per_slot_top_pages: Tensor, eligible_pages: _Pages, *, num_pages: int,
    page_cap: int = K_MAX_DEFAULT, slot_mask: Tensor | None = None,
) -> Route:
    """Vote once per eligible page in each [..., K] slot of the final question.

    Leading dimensions enumerate independent layer/query-head slots, including
    grouped query heads. True slot_mask entries vote. A vector masks layers.
    """
    slots = torch.as_tensor(per_slot_top_pages)
    eligible = eligible_page_mask(eligible_pages, num_pages, slots.device)
    return _vote(slots, eligible, page_cap, slot_mask)


@torch.inference_mode()
def select_pages_gpu_from_scores(
    layer_head_page_scores: Tensor, eligible_pages: _Pages, *, top_k: int,
    page_cap: int = K_MAX_DEFAULT, dense_layer_mask: Tensor | None = None,
) -> Route:
    """Take up to top_k finite eligible scores per slot. True dense layers abstain."""
    scores = torch.as_tensor(layer_head_page_scores)
    if top_k < 0 or scores.ndim < 1:
        raise ValueError("need nonnegative top_k and scores shaped [..., num_pages]")
    if not scores.is_floating_point():
        scores = scores.float()
    eligible = eligible_page_mask(eligible_pages, scores.size(-1), scores.device)
    masked = scores.masked_fill(~eligible | ~scores.isfinite(), -torch.inf)
    # Stable sort preserves ascending physical ID for exact score ties.
    pages = masked.argsort(dim=-1, descending=True, stable=True)[..., :top_k]
    pages = pages.masked_fill(~masked.gather(-1, pages).isfinite(), INVALID_PAGE_ID)
    active = None if dense_layer_mask is None else ~torch.as_tensor(
        dense_layer_mask, dtype=torch.bool, device=scores.device,
    )
    return _vote(pages, eligible, page_cap, active)


@torch.inference_mode()
def forward_question_hidden_no_lm_head(model, past_kv, question_ids, position_ids) -> Tensor:
    """Return decoder hidden states without projecting the question to vocabulary.

    For SparseQwenEngine, past_kv is a fresh legacy question selector that
    captures final-query proposals as each layer attends. For a causal LM,
    collect scores via decoder hooks. A Qwen DynamicCache may be reused across
    questions. Supply a disposable per-question cache for in-place backends.
    """
    from ..track2_recompress import _QuestionSelector

    if isinstance(past_kv, _QuestionSelector):
        ids, pos = model._inputs(question_ids, position_ids, past_kv.state.next_position)
        if not ids.numel():
            raise ValueError("question_ids must be nonempty")
        decoder = model.model.model
        hidden = decoder.embed_tokens(ids)
        rope = decoder.rotary_emb(hidden, pos)
        for i, layer in enumerate(decoder.layers):
            q, k, v = model._project(layer, hidden, rope)
            hidden = model._finish(layer, hidden, past_kv.attend(i, q, k, v))
        return decoder.norm(hidden)

    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    ids = torch.as_tensor(question_ids, dtype=torch.long, device=getattr(model, "device", None))
    pos = None if position_ids is None else torch.atleast_2d(
        torch.as_tensor(position_ids, dtype=torch.long, device=ids.device)
    )
    if past_kv is not None and hasattr(past_kv, "layers"):
        from transformers.cache_utils import DynamicCache

        if isinstance(past_kv, DynamicCache):
            # Qwen appends even with use_cache=False. Dynamic layers rebind
            # their tensors on append, so only the Python containers need copies.
            past_kv = copy(past_kv)
            past_kv.layers = [copy(layer) for layer in past_kv.layers]
    output = decoder(input_ids=torch.atleast_2d(ids), position_ids=pos,
                     past_key_values=past_kv, use_cache=False)
    if isinstance(output, dict):
        return output["last_hidden_state"]
    if isinstance(output, Tensor):
        return output
    return output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]


@torch.inference_mode()
def route_question_gpu(
    engine, state, question_ids: _Pages, *, method: str = "quest_flat", top_k: int = 16,
    page_cap: int = K_MAX_DEFAULT, dense_early_layers: int | None = None,
    obs_window: int = 32, beam_width: int | None = None,
) -> Route:
    """Run the frozen sparse selector on an existing prefix and vote on device."""
    from ..track2_recompress import _QuestionSelector

    if method not in ("quest_flat", "quest_decode", "quest_hiertree", "snapkv", "mean_key"):
        raise ValueError(f"unsupported question selector {method!r}")
    selector = _QuestionSelector(state, engine.heads, method, top_k, None, beam_width,
                                 dense_early_layers, obs_window)
    forward_question_hidden_no_lm_head(engine, selector, question_ids, None)
    # Dense layers leave empty rows. Retain each query head as a separate voter.
    rows = [row for row in selector.last.values() if row.size(-1)]
    slots = torch.cat(rows) if rows else state.eligible_page_ids.new_empty((0, 0))
    return gpu_vote_pages(slots, state.eligible_page_ids, num_pages=state.n_remote,
                          page_cap=page_cap)
