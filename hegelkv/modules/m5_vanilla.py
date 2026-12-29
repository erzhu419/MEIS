"""Preference-conditioned Pareto hypernetwork for the vanilla M5 views."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from hegelkv.interface import Config, DependencyStamp, Kind, Slate

ROLE = "views"


class _ModulatedLinear(nn.Module):
    """Apply W0 + U diag(h) V^T without constructing per-query matrices."""

    def __init__(self, inputs: int, outputs: int, rank: int) -> None:
        super().__init__()
        self.base = nn.Linear(inputs, outputs, bias=False)
        self.V = nn.Linear(inputs, rank, bias=False)
        self.U = nn.Linear(rank, outputs, bias=False)

    def forward(self, x: Tensor, h: Tensor) -> Tensor:
        return self.base(x) + self.U(h * self.V(x))


class ParetoHyperRouter(nn.Module):
    def __init__(self, cfg: Config, *, no_preference: bool = False) -> None:
        super().__init__()
        self.no_preference = no_preference
        self.max_picks = max(cfg.beam, cfg.top_pages)
        self.top_pages = cfg.top_pages
        self.page = cfg.page
        self.max_deps = cfg.max_deps
        d = cfg.state_dim
        rank = min(16, d)
        self.goal = nn.Embedding(cfg.n_goals, rank)
        self.hypernet = nn.Sequential(nn.Linear(rank + 3, rank), nn.Tanh())
        self.cond = _ModulatedLinear(d, d, rank)
        self.gate = nn.Parameter(torch.zeros(()))
        self.depth = _ModulatedLinear(rank, len(Kind), rank)
        self.readout = _ModulatedLinear(d, d, rank)

    def _context(self, goals: Tensor, preferences: Tensor) -> tuple[Tensor, Tensor]:
        goal = self.goal(goals)
        prefs = preferences.to(goal.dtype)
        if self.no_preference:
            prefs = torch.full_like(prefs, 1 / 3)
        return goal, self.hypernet(torch.cat((goal, prefs), dim=-1))

    def condition(self, q: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        _, h = self._context(goals, preferences)
        return q + self.gate.sigmoid() * self.cond(q, h)

    def adapt(self, features: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        _, h = self._context(goals, preferences)
        return features + self.readout(features, h)

    @torch.no_grad()
    def _greedy(
        self, logits: Tensor, slate: Slate, cost: Tensor, groups: Tensor, remaining: Tensor
    ) -> tuple[Tensor, Tensor]:
        a, c = logits.shape
        k = min(self.max_picks, c)
        valid = slate.valid
        selected = torch.zeros_like(valid)
        if not a or not k:
            return groups.new_zeros((a, k)), selected[:, :k]

        # Use the tightest copy of each repeated group ceiling. Accumulate in
        # double precision so small charges do not round away at the cap.
        _, group, sizes = torch.unique(groups, return_inverse=True, return_counts=True)
        cost = cost.double()
        cap = cost.new_full((len(sizes), cost.size(-1)), torch.inf)
        cap.scatter_reduce_(0, group[:, None].expand_as(remaining), remaining.double(), reduce="amin")
        spent = torch.zeros_like(cap)

        # Scores never change after a purchase. A stable rank breaks ties by
        # row then column, and lets each group take its best feasible item.
        order = logits.flatten().argsort(descending=True, stable=True)
        priority = torch.empty_like(order)
        priority[order] = torch.arange(a * c, device=order.device)
        priority = priority.view(a, c)
        leaf, stop = slate.kinds == Kind.LEAF, slate.kinds == Kind.STOP
        for _ in range(k * int(sizes.max())):
            fits = (spent[group, None] + cost <= cap[group, None]).all(dim=-1)
            eligible = valid & fits & ~selected & (selected.sum(1, keepdim=True) < k)
            # The executor accepts only a leading, exclusive STOP and at most
            # top_pages leaves. Reserve budget only for usable attachments.
            eligible &= ~(selected & stop).any(1, keepdim=True)
            eligible &= ~stop | ~selected.any(1, keepdim=True)
            eligible &= ~leaf | ((selected & leaf).sum(1, keepdim=True) < self.top_pages)
            best = priority.masked_fill(~eligible, a * c).amin(dim=1)
            winner = sizes.new_full(sizes.shape, a * c)
            winner.scatter_reduce_(0, group, best, reduce="amin")
            take = priority == winner[group, None]
            selected |= take
            # Two paths to one leaf in this view are one proposal.
            bought = slate.ids.masked_fill(~(take & leaf), -1).amax(1, keepdim=True)
            valid = valid & ~(leaf & (slate.ids == bought))
            # Each query pays full cost, even for an ID another query read.
            spent.index_add_(0, group, cost.masked_fill(~take[..., None], 0).sum(1))

        idx = priority.masked_fill(~selected, a * c).argsort(dim=1)[:, :k]
        return idx, selected.gather(1, idx)

    def allocate(
        self,
        slate: Slate,
        scores: Tensor,
        goals: Tensor,
        preferences: Tensor,
        groups: Tensor,
        remaining: Tensor,
    ) -> tuple[Tensor, Tensor, DependencyStamp, Tensor]:
        goal, h = self._context(goals, preferences)
        kinds = slate.kinds.masked_fill(~slate.valid, int(Kind.PAD))
        logits = scores + self.depth(goal, h).gather(1, kinds)
        # Navigation is free. A broadcast unit price in a native two-resource
        # budget means one page. Preserve explicit prices, replicated unit
        # budgets and the executor's all-zero price for an already paid ID.
        terminal = (kinds == Kind.LEAF) | (kinds == Kind.STOP)
        cost = slate.resource_cost.masked_fill(~terminal[..., None], 0)
        if cost.size(-1) == 2:
            native = remaining[:, :1] != remaining[:, 1:]
            broadcast = (cost == 1).all(-1)
            cost[..., 1].masked_fill_(native & broadcast, self.page)
        idx, mask = self._greedy(logits, slate, cost, groups, remaining)

        # Penalize concentration above the uniform load on valid candidates.
        # A finite sentinel keeps fully masked rows finite through backward.
        valid = slate.valid
        probs = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(dim=1)
        uniform = valid / valid.sum(1, keepdim=True).clamp_min(1)
        imbalance = (probs.masked_fill(~valid, 0) - uniform).square()
        aux_loss = 1e-3 * imbalance.sum() / max(1, scores.size(0))

        # A single global epoch invalidates every view together.
        ids = goals.new_full((goals.size(0), self.max_deps), -1)
        ids[:, 0] = 0
        stamps = DependencyStamp(
            ids=ids,
            versions=torch.ones_like(ids),
            valid=ids >= 0,
            overflow=torch.zeros_like(goals, dtype=torch.bool),
        )
        return idx, mask, stamps, aux_loss


def build(cfg: Config, **kwargs) -> nn.Module:
    return ParetoHyperRouter(cfg, **kwargs)
