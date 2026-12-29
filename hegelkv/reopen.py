"""Selective certification of a fixed linear or log-sum-exp page scorer."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RivalCoverBounds:
    lo: Tensor         # [U, d]
    hi: Tensor         # [U, d]
    max_prior: Tensor  # [U]
    block_size: int


def support_fn(lo: Tensor, hi: Tensor, x: Tensor) -> Tensor:
    return torch.maximum(lo * x, hi * x).sum(-1)


def update_upper_bound(
    old_ub: Tensor, lo: Tensor, hi: Tensor, r_new: Tensor, dr: Tensor, *,
    scale: float, tau: float = 1.0, block_size: int = 1, max_prior: Tensor | float = 0.0,
) -> Tensor:
    """Intersect the cold box bound with the bound transported from the old address."""
    cold = scale * (support_fn(lo, hi, r_new) + tau * math.log(block_size)) + max_prior
    return torch.minimum(cold, old_ub + scale * support_fn(lo, hi, dr))


def certify_or_reopen(
    keys: Tensor, priors: Tensor, r_old: Tensor, dr: Tensor, incumbent_idx: int, *,
    scale: float, tau: float = 1.0, max_reopen_steps: int = 4, fanout: int = 4,
) -> dict[str, Tensor]:
    """Verify one beam nominee against [P,d] or [P,block_size,d] keys.

    A step opens one highest-bound rival subtree. Its children all enter the
    cover, or are scored exactly if they are leaves. The runner-up among exact
    pages remains a rival even after the incumbent changes. Ties and exhausted
    step budgets trigger a full scan, counted in addition to prior exact work.
    """
    if keys.ndim == 2:
        keys = keys.unsqueeze(1)
    p, block, d = keys.shape
    idx = int(incumbent_idx)
    if priors.shape != (p,) or r_old.shape != (d,) or dr.shape != (d,):
        raise ValueError("expected one prior per page and one address of key width")
    if not 0 <= idx < p or block < 1 or fanout < 2 or max_reopen_steps < 0:
        raise ValueError("invalid incumbent, block size, fanout or reopening limit")
    if scale <= 0 or tau <= 0:
        raise ValueError("scale and tau must be positive")

    # Evaluate in double precision at the actual (possibly rounded) new address.
    # A margin for input-precision roundoff forces near ties to the exact scan.
    r = (r_old + dr).double()
    old = r_old.detach().double()
    magnitude = keys.detach().abs().amax().double() * (r.detach().abs() + old.abs()).sum()
    magnitude = scale * (magnitude + tau * math.log(block)) + priors.detach().abs().amax()
    margin = (d + 4) * torch.finfo(keys.dtype).eps * magnitude

    def exact(start: int, width: int) -> Tensor:
        dots = (keys[start:start + width].double() * r).sum(-1)
        value = dots[:, 0] if block == 1 else tau * torch.logsumexp(dots / tau, dim=-1)
        return scale * value + priors[start:start + width].double()

    # Spans use the nominal width of a full subtree. Slicing clips the last
    # ragged group, so no padded key or prior can enter its extrema.
    def children(start: int, width: int) -> list[tuple[int, int]]:
        stride = width // fanout
        return [(i, stride) for i in range(start, min(start + width, p), stride)]

    @torch.no_grad()
    def bounds(spans: list[tuple[int, int]]) -> Tensor:
        if not spans:
            return r.new_empty(0)
        chunks = [keys[i:i + w] for i, w in spans]
        box = RivalCoverBounds(
            torch.stack([k.amin((0, 1)) for k in chunks]).double(),
            torch.stack([k.amax((0, 1)) for k in chunks]).double(),
            torch.stack([priors[i:i + w].amax() for i, w in spans]).double(),
            block,
        )
        # No retained bounds are required and no old dense scores are computed.
        old_ub = scale * (support_fn(box.lo, box.hi, old) + tau * math.log(block)) + box.max_prior
        return update_upper_bound(old_ub, box.lo, box.hi, r, r - old, scale=scale,
                                  tau=tau, block_size=box.block_size, max_prior=box.max_prior)

    cover = []
    width = 1
    while width < p:
        parent = width * fanout
        cover.extend((i, w) for i, w in children(idx // parent * parent, parent)
                     if not i <= idx < i + w)
        width = parent
    upper = bounds(cover)
    winner = torch.tensor(idx, device=keys.device)
    best = exact(idx, 1)[0]
    second = best.new_full((), -torch.inf)
    reopened, scored, comparisons = 0, 1, 0
    boxes = peak_boxes = len(cover)
    max_width = 1
    while True:
        comparisons += len(cover)
        max_width = max(max_width, len(cover))
        rival = second
        if cover:
            highest, position = upper.max(0)
            rival = torch.maximum(second, highest)
        certified = bool(best > rival + margin)
        if certified or reopened == max_reopen_steps or not cover:
            break
        pos = int(position)
        start, width = cover.pop(pos)
        upper = torch.cat((upper[:pos], upper[pos + 1:]))
        reopened += 1
        if width <= fanout or start + 1 == p:
            challengers = exact(start, width)
            scored += challengers.numel()
            candidates = torch.cat((best[None], challengers))
            max_width = max(max_width, candidates.numel())
            best, pick = candidates.max(0)
            winner = torch.where(pick == 0, winner, start + pick - 1)
            second = torch.maximum(second, candidates.topk(2).values[1])
        else:
            new = children(start, width)
            cover.extend(new)
            upper = torch.cat((upper, bounds(new)))
            boxes += len(new)
            peak_boxes = max(peak_boxes, len(new))

    if not certified:
        scores = exact(0, p)
        best, winner = scores.max(0)
        rival = scores.topk(2).values[1] if p > 1 else second
        scored += p
        max_width = max(max_width, p)

    counts = dict(reopened_count=reopened, scored_count=scored, max_width=max_width,
                  bound_count=boxes, queue_count=comparisons,
                  bound_bytes=peak_boxes * (2 * d + 1) * upper.element_size())
    return {
        "winner_idx": winner,
        "winner_score": best.to(keys.dtype),
        "max_rival_ub": rival,
        "certified": winner.new_tensor(certified, dtype=torch.bool),
        "exact_fallback": winner.new_tensor(not certified, dtype=torch.bool),
        **{name: winner.new_tensor(value) for name, value in counts.items()},
    }
