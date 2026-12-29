"""Typed view contracts, joint physical reads and bounded view dependencies."""

from itertools import combinations
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from hegelkv.interface import Config, DependencyStamp, Kind, Slate

ROLE = "views"

# Reserve high int64 namespaces. Ordinary premise ID 0 is legal, -1 is padding.
_NAMESPACE = 1 << 60
BASE_EPOCH = _NAMESPACE
EXCEP_EPOCH = _NAMESPACE + 1
CONTRACT_EPOCH = 2 * _NAMESPACE
ALLOC_EPOCH = 3 * _NAMESPACE


_ITEMS = 6


class _Proposals(NamedTuple):
    """Two terminal offers per row, with -1 for absent or pruned group slots."""

    slots: Tensor
    bids: Tensor
    utility: Tensor
    exclusive: Tensor
    features: Tensor
    prices: Tensor


def _top_distinct(ids: Tensor, logits: Tensor, valid: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Best column per ID, then the best k IDs per view. Break ties by ID."""
    order = logits.masked_fill(~valid, -torch.inf).argsort(descending=True, stable=True)
    keys, by_id = ids.gather(1, order).sort(stable=True)
    order = order.gather(1, by_id)
    first = valid.gather(1, order)
    first[:, 1:] &= keys[:, 1:] != keys[:, :-1]
    rank = logits.gather(1, order).masked_fill(~first, -torch.inf)
    best = rank.argsort(descending=True, stable=True)[:, :k]
    pad = (0, k - best.size(1))
    return F.pad(order.gather(1, best), pad), F.pad(first.gather(1, best), pad)


def _group_sum(values: Tensor, group: Tensor, count: int) -> Tensor:
    return values.new_zeros(count, *values.shape[1:]).index_add_(0, group, values)


class TypedViewContractRouter(nn.Module):
    """Each packed row is one view. Equal group IDs share a resource ceiling."""

    BASE_EPOCH = BASE_EPOCH
    EXCEP_EPOCH = EXCEP_EPOCH
    CONTRACT_EPOCH = CONTRACT_EPOCH
    ALLOC_EPOCH = ALLOC_EPOCH

    def __init__(
        self,
        cfg: Config,
        *,
        share_reads: bool = True,
        invalidation_mode: str = "versioned",
        no_typing: bool = False,
    ) -> None:
        super().__init__()
        if invalidation_mode not in ("versioned", "full", "predicate"):
            raise ValueError(f"unknown invalidation_mode {invalidation_mode!r}")
        self.cfg = cfg
        self.share_reads = share_reads
        self.invalidation_mode = invalidation_mode
        self.no_typing = no_typing
        self.last_alloc_cols = self.last_feasible_cols = self.last_shared_dedup_count = 0
        self.register_buffer("last_unique_phys_cost", torch.empty(0, 0), persistent=False)

        n, d = cfg.n_goals, cfg.state_dim
        self.W_cond = nn.ModuleList(nn.Linear(d + 3, d, bias=False) for _ in range(n))
        self.W_adapt = nn.ModuleList(nn.Linear(d + 3, d, bias=False) for _ in range(n))
        # For joint pairs, start the views in a common address space. The
        # residual doubles the initial query signal against pooled CHILD keys.
        if cfg.top_pages > 1:
            for layer in self.W_cond:
                nn.init.eye_(layer.weight)
        self.benefit_weight = nn.Parameter(torch.empty(n, d))
        nn.init.normal_(self.benefit_weight, std=0.02 / d**0.5)

        # The last slot is padding, so a singleton and the empty set have
        # the same representation as a pair. No payloads enter this head.
        sets = [pair + (_ITEMS,) * (2 - size) for size in range(3)
                for pair in combinations(range(_ITEMS), size)]
        self.register_buffer("sets", torch.tensor(sets), persistent=False)
        self.adapter_penalty = nn.Parameter(torch.full((n,), 0.1))
        # Preserve the seeded initialization of downstream executor modules
        # when adding this head to a paired run or an M6 composition.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            self.preference_conditioner = nn.Linear(3, d)
            self.set_payoff = nn.Linear(3 * d + n, n, bias=False)
            # A small zero-centered residual leaves the initial ranking to
            # the bids while passing gradients through the public keys.
            nn.init.normal_(self.set_payoff.weight, std=0.001 / d**0.5)

        # Kind carries the depth decision in V3 (descend, stop or read a leaf).
        # Every view can traverse lateral edges. G2 has the strongest prior.
        eligible = torch.ones(n, len(Kind), dtype=torch.bool)
        eligible[:, Kind.PAD] = False
        bonus = torch.zeros(n, len(Kind))
        if not no_typing:
            eligible[0, Kind.STOP] = False
            bonus[0, Kind.LEAF] = 1.0
            bonus[0, Kind.CHILD] = 0.25
            if n > 1:
                bonus[1, Kind.STOP] = 1.0
            if n > 2:
                eligible[2, Kind.STOP] = False
                bonus[2, Kind.EDGE] = 1.0
        self.register_buffer("eligible", eligible, persistent=False)
        self.register_buffer("kind_bonus", bonus, persistent=False)

        # Contract, joint plan, base facts, exception collection (even if empty).
        dep_mask = torch.zeros(n, 4, dtype=torch.bool)
        dep_mask[:, :2] = True
        dep_mask[1:3, 2] = True
        dep_mask[2:3, 3] = True
        self.register_buffer("dep_mask", dep_mask, persistent=False)
        self.register_buffer("contract_epoch", torch.zeros(n, dtype=torch.long))
        self.register_buffer("alloc_epoch", torch.zeros((), dtype=torch.long))
        self.register_buffer("base_epoch", torch.zeros((), dtype=torch.long))
        self.register_buffer("exception_epoch", torch.zeros((), dtype=torch.long))

    @staticmethod
    def _project(layers: nn.ModuleList, x: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        # Hard dispatch selects exactly one matrix per row. Preferences are inputs
        # to that contract and cannot mix the parameters of different views.
        weights = torch.stack([layer.weight for layer in layers]).index_select(0, goals)
        inputs = torch.cat((x, preferences.to(x.dtype)), dim=-1)
        return x + torch.bmm(weights, inputs.unsqueeze(-1)).squeeze(-1)

    def condition(self, q: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        return self._project(self.W_cond, q, goals, preferences)

    def adapt(self, features: Tensor, goals: Tensor, preferences: Tensor) -> Tensor:
        return self._project(self.W_adapt, features, goals, preferences)

    def _group_slots(self, ids: Tensor, utility: Tensor, valid: Tensor, group: Tensor) -> Tensor:
        """Rank at most 2 proposals per row, without constructing a row x union table."""
        owners = group[:, None].expand_as(ids).flatten()
        if self.share_reads:
            items, inverse = torch.unique(
                torch.stack((owners, ids.flatten()), 1), dim=0, return_inverse=True
            )
            owners = items[:, 0]
        else:
            # Each (view, ID) is a separate purchase in the no-share arm.
            inverse = torch.arange(owners.numel(), device=ids.device)
        value = _group_sum(utility.masked_fill(~valid, 0).flatten(), inverse, len(owners))
        present = _group_sum(valid.long().flatten(), inverse, len(owners)) > 0
        order = value.masked_fill(~present, -torch.inf).argsort(descending=True, stable=True)
        order = order[owners[order].argsort(stable=True)]
        # Position within each group after sorting by total utility.
        position = torch.arange(len(order), device=ids.device)
        starts = F.pad(owners[order[1:]] != owners[order[:-1]], (1, 0), value=True)
        rank = position - position.masked_fill(~starts, 0).cummax(0).values
        slots = torch.empty_like(rank).scatter_(0, order, rank)[inverse].view_as(ids)
        return slots.masked_fill(~valid | (slots >= _ITEMS), -1)

    def _attachments(self, offers: _Proposals, group: Tensor, count: int) -> tuple[Tensor, Tensor]:
        """For every set, find its executable attachments in shortlist order."""
        # [views, 22, 2] in set-member order. The shortlist is best first.
        first = offers.slots[:, 0, None, None] == self.sets
        second = offers.slots[:, 1, None, None] == self.sets
        take_second = second & ~(first.any(-1) & offers.exclusive[:, None])[..., None]
        attached = first | take_second
        counts = _group_sum(attached.long(), group, count)

        # If all views prefer the same member, assign the other to the view
        # giving up the least utility. Never displace its only other buyer.
        missing = (second & (counts[group] == 0)).any(-1) & (counts[group].sum(-1) > 1)
        regret = (offers.utility[:, :1] - offers.utility[:, 1:]).masked_fill(~missing, torch.inf)
        owners = group[:, None].expand_as(regret)
        best = regret.new_full(counts.shape[:2], torch.inf)
        best.scatter_reduce_(0, owners, regret, "amin")
        row = torch.arange(len(group), device=group.device)[:, None]
        switch = row.masked_fill(~missing | (regret != best[group]), len(group))
        chosen = group.new_full(best.shape, len(group)).scatter_reduce_(0, owners, switch, "amin")
        swap = row == chosen[group]
        take = torch.stack((first.any(-1) & ~swap, take_second.any(-1) | swap), -1)
        covered = _group_sum(torch.where(swap[..., None], second, attached).long(), group, count) > 0
        return take, (covered | (self.sets == _ITEMS)).all(-1)

    def _select_sets(
        self, offers: _Proposals, goals: Tensor, preferences: Tensor, group: Tensor,
        sizes: Tensor, cap: Tensor,
    ) -> tuple[Tensor, Tensor]:
        count, d = len(cap), self.cfg.state_dim
        take, feasible = self._attachments(offers, group, count)
        # A physical slot has one price regardless of how many views attach.
        # Use the conservative envelope if proposers disagree about that price.
        present = offers.slots >= 0
        item = (group[:, None] * (_ITEMS + 1) + offers.slots.clamp_min(0)).flatten()
        width = count * (_ITEMS + 1)
        prices = offers.prices.masked_fill(~present[..., None], 0).flatten(0, 1)
        physical = prices.new_zeros(width, prices.size(-1))
        physical.scatter_reduce_(0, item[:, None].expand_as(prices), prices, "amax")
        physical = physical.view(count, _ITEMS + 1, -1)
        cost = physical[:, self.sets].sum(2)
        feasible &= (cost <= cap[:, None]).all(-1)
        # Abstain only when no executable purchase fits the remaining budget.
        feasible[:, 0] = ~feasible[:, 1:].any(1)

        # Average the proposing views' projected public keys per item. Sums
        # and products are invariant to the order of a pair. Products vanish
        # for singletons, allowing a pair to earn a distinct interaction gain.
        goal = goals.repeat_interleave(2)
        prefs = preferences.repeat_interleave(2, dim=0)
        keys = offers.features.masked_fill(~present[..., None], 0).reshape(-1, d).to(self.benefit_weight.dtype)
        keys = self.adapt(self.condition(keys, goal, prefs), goal, prefs)
        keys = _group_sum(keys.masked_fill(~present.flatten()[:, None], 0), item, width)
        size = _group_sum(present.flatten().long(), item, width)
        keys = (keys / size.clamp_min(1)[:, None]).view(count, _ITEMS + 1, d)
        left, right = keys[:, self.sets].unbind(2)
        pooled = left + right
        pref = _group_sum(preferences.float(), group, count) / sizes[:, None]
        context = self.preference_conditioner(pref.to(keys.dtype)).tanh()
        # In a joint plan one DETAIL or BASE can serve its view. Only the
        # exception view needs both the base and the override to be useful.
        delivered = take * offers.bids[:, None]
        gain = delivered.sum(-1)
        if not self.no_typing and self.cfg.top_pages > 1:
            bidders = _group_sum(present.any(1).long(), group, count)
            single = (goals < 2) & (bidders[group] > 1)
            gain = torch.where(single[:, None], delivered.amax(-1), gain)
        gain = _group_sum(gain, group * self.cfg.n_goals + goals, count * self.cfg.n_goals)
        gain = gain.view(count, self.cfg.n_goals, -1).transpose(1, 2)
        inputs = torch.cat((pooled, left * right, pooled * context[:, None], gain.to(keys.dtype)), -1)
        payoff = self.set_payoff(inputs).float()  # [groups, 22, goals]
        extra = pref.mean(-1, keepdim=True).expand(-1, max(0, self.cfg.n_goals - 3))
        weights = torch.cat((pref, extra), 1)[:, :self.cfg.n_goals]
        # Use the R5 goal loss's preference floor to value a second
        # purchase even under a one-hot preference.
        weights = 0.9 * weights + 0.1 / 3
        utility = (gain * weights[:, None]).sum(-1)
        score = utility + (payoff * weights[:, None]).sum(-1)
        score = score.masked_fill(~feasible, -torch.inf)
        if not self.no_typing and self.cfg.top_pages > 1:
            # Keep the leading DETAIL leaf in a joint plan whenever it fits,
            # even if a prior STOP has already used one purchase.
            detail = _group_sum((take[..., 0] & (goals == 0)[:, None]).long(), group, count) > 0
            required = (pref[:, 0] > 0) & (detail & feasible).any(1)
            score = score.masked_fill(required[:, None] & ~detail, -torch.inf)
        winner = score.argmax(1)
        selected = take[torch.arange(len(group), device=group.device), winner[group]]
        self.last_unique_phys_cost = cost[torch.arange(count, device=group.device), winner].detach()
        # Width includes padded sets. Feasible width is the maximum across
        # groups after masking padding, attachment conflicts and every cap.
        self.last_alloc_cols = score.size(1)
        buyers = _group_sum(selected.long().flatten(), item, width)
        duplicates = ((buyers - 1).clamp_min(0) * physical.flatten(0, 1).any(-1)).sum()
        self.last_shared_dedup_count, self.last_feasible_cols = torch.stack(
            (duplicates, feasible.sum(-1).amax())
        ).tolist()

        if not self.training:
            return selected, score.new_zeros(())
        # Train the hard selector through its soft distribution. Prices
        # affect feasibility only, and the residual cannot inflate utility.
        expected = (score.softmax(-1) * F.softplus(-utility)).sum(-1)
        return selected, 1e-3 * expected.masked_fill(feasible[:, 0], 0).sum()

    def allocate(
        self,
        slate: Slate,
        scores: Tensor,
        goals: Tensor,
        preferences: Tensor,
        groups: Tensor,
        remaining: Tensor,
    ) -> tuple[Tensor, Tensor, DependencyStamp, Tensor]:
        kinds = slate.kinds.clamp(0, len(Kind) - 1)
        terminal = (kinds == Kind.LEAF) | (kinds == Kind.STOP)
        valid = slate.valid & (slate.ids >= 0) & (slate.kinds == kinds)
        valid &= self.eligible[goals[:, None], kinds] & torch.isfinite(scores)
        valid &= torch.isfinite(slate.features).all(-1)
        valid &= (torch.isfinite(slate.resource_cost) & (slate.resource_cost >= 0)).all(-1)
        features = slate.features.masked_fill(~valid[..., None], 0)
        # Match the geometry's dot-product scale so a view's learned bias
        # does not swamp the query-specific match.
        logits = (features * self.benefit_weight[goals, None]).sum(-1) / self.cfg.state_dim**0.5
        logits = logits + scores.masked_fill(~valid, 0) + self.kind_bonus[goals[:, None], kinds]
        # Adaptation is a learned utility penalty, never a physical debit.
        logits = logits - self.adapter_penalty[goals, None] * terminal
        _, group, sizes = groups.unique(return_inverse=True, return_counts=True)
        dtype = torch.promote_types(slate.resource_cost.dtype, remaining.dtype)
        cost = slate.resource_cost.to(torch.promote_types(dtype, torch.float32))
        cap = cost.new_full((len(sizes), cost.size(-1)), torch.inf)
        cap.scatter_reduce_(0, group[:, None].expand_as(remaining), remaining.to(cost.dtype), "amin")
        self.last_unique_phys_cost = torch.zeros_like(cap)
        self.last_alloc_cols = self.last_feasible_cols = self.last_shared_dedup_count = 0
        aux = logits.flatten()[:0].sum()
        # Free paths compete locally. A STOP must beat the best continuation,
        # while a leaf needs only a place in the beam.
        navigation = (kinds == Kind.CHILD) | (kinds == Kind.EDGE)
        nav, moving = _top_distinct(slate.ids, logits, valid & navigation, self.cfg.beam)
        idx, mask = nav, moving
        if (terminal & valid).any():
            if not self.share_reads:
                # The executor zeros prior purchases. Disable this reuse too.
                cost = cost.masked_fill((cost == 0).all(-1, keepdim=True), 1)
            if cost.size(-1) == 2:
                # A broadcast unit price denotes a page in native budgets.
                # Keep an already-paid [0, 0] free, including its token price.
                native = remaining[:, :1] != remaining[:, 1:]
                broadcast = (cost == 1).all(-1)
                cost = cost.clone()
                cost[..., 1].masked_fill_(native & broadcast, self.cfg.page)
            path = logits.gather(1, nav).masked_fill(~moving, -torch.inf)
            eligible = valid & terminal & (cost <= cap[group, None]).all(-1)
            eligible &= logits >= torch.where(kinds == Kind.STOP, path[:, :1], path[:, -1:])
            # Nonnegative physical IDs and bitwise complements are disjoint.
            ids = torch.where(kinds == Kind.STOP, ~slate.ids, slate.ids)
            cols, offered = _top_distinct(ids, logits, eligible, 2)
            offered_logits = logits.gather(1, cols)
            bids = F.softplus(offered_logits).masked_fill(~offered, 0)
            stops = (kinds.gather(1, cols) == Kind.STOP) & offered
            exclusive = stops.any(1) | (self.cfg.top_pages == 1)
            if self.cfg.beam > 1:
                # A second leaf must also outrank the next displaced path.
                exclusive |= offered_logits[:, 1] < path[:, -2]
            pref = torch.cat((preferences, preferences.mean(-1, keepdim=True)), 1)
            weight = pref.gather(1, goals[:, None].clamp_max(3))
            utility = bids.detach() * (weight.detach() + 0.01)
            slots = self._group_slots(ids.gather(1, cols), utility, offered, group)
            row = torch.arange(len(goals), device=goals.device)[:, None]
            offers = _Proposals(slots, bids, utility, exclusive, features[row, cols], cost[row, cols])
            selected, loss = self._select_sets(offers, goals, preferences, group, sizes, cap)
            aux = aux + loss
            moving = moving & ~(selected & stops).any(1, keepdim=True)
            moving &= selected.sum(1, keepdim=True) < self.cfg.top_pages
            idx = torch.cat((cols, nav), 1)
            mask = torch.cat((selected, moving), 1)
            k = max(self.cfg.beam, min(2, self.cfg.top_pages))
            order = mask.long().argsort(descending=True, stable=True)[:, :k]
            idx, mask = idx.gather(1, order), mask.gather(1, order)
        idx = idx.masked_fill(~mask, 0)
        stamps = self._stamps(slate.provenance, idx, mask, goals, groups)
        return idx, mask, stamps, aux / max(1, goals.numel())

    def _stamps(
        self, dep: DependencyStamp, idx: Tensor, mask: Tensor, goals: Tensor, groups: Tensor
    ) -> DependencyStamp:
        # Even a decision to read nothing can depend on an empty collection.
        epoch_ids = torch.stack((
            CONTRACT_EPOCH + goals, ALLOC_EPOCH + groups,
            torch.full_like(goals, BASE_EPOCH), torch.full_like(goals, EXCEP_EPOCH),
        ), dim=1)
        epoch_versions = torch.stack((
            self.contract_epoch[goals], self.alloc_epoch.expand_as(goals),
            self.base_epoch.expand_as(goals), self.exception_epoch.expand_as(goals),
        ), dim=1)
        if not dep.ids.size(1):
            idx, mask = idx[:, :0], mask[:, :0]
        rows = torch.arange(len(goals), device=goals.device)[:, None]
        support = dep.valid[rows, idx] & mask.unsqueeze(-1)
        overflow = (dep.overflow[rows, idx] & mask).any(1)
        ids = torch.cat((epoch_ids, dep.ids[rows, idx].flatten(1)), dim=1)
        versions = torch.cat((epoch_versions, dep.versions[rows, idx].flatten(1)), dim=1)
        valid = torch.cat((self.dep_mask[goals], support.flatten(1)), dim=1)

        # Sort by (ID, version) to coalesce identical premises across paths.
        # Never truncate before deduplication or silently drop a dependency.
        order = versions.argsort(dim=1)
        ids = ids.masked_fill(~valid, -1).gather(1, order)
        ids, by_id = ids.sort(dim=1, descending=True, stable=True)
        versions = versions.gather(1, order.gather(1, by_id))
        keep = ids >= 0
        keep[:, 1:] &= (ids[:, 1:] != ids[:, :-1]) | (versions[:, 1:] != versions[:, :-1])
        h = self.cfg.max_deps
        overflow |= keep.sum(1) > h
        slots = keep.long().argsort(dim=1, descending=True, stable=True)[:, :h]
        valid = keep.gather(1, slots)
        pad = (0, h - slots.size(1))
        return DependencyStamp(
            ids=F.pad(ids.gather(1, slots).masked_fill(~valid, -1), pad, value=-1),
            versions=F.pad(versions.gather(1, slots).masked_fill(~valid, 0), pad),
            valid=F.pad(valid, pad),
            overflow=overflow,
        )

    def bump_exception_epoch(self) -> None:
        self.exception_epoch.add_(1)

    def bump_base_epoch(self) -> None:
        self.base_epoch.add_(1)

    def bump_contract_epoch(self, goal_id: int) -> None:
        if not 0 <= goal_id < self.cfg.n_goals:
            raise ValueError(f"unknown goal {goal_id}")
        self.contract_epoch[goal_id].add_(1)

    def bump_alloc_epoch(self) -> None:
        """Change the shared allocation policy across all groups."""
        self.alloc_epoch.add_(1)

    def compute_invalidated_mask(self, stamps: DependencyStamp, changed_ids: Tensor) -> Tensor:
        """Check explicit premise edits and compare snapshots to live epochs.

        A 1-D edit set applies to all views. A matrix gives each row its own
        padded edit set. External premise versions are owned by the proposer,
        which signals their changes by ID in the frozen ABI.
        """
        if self.invalidation_mode == "full":
            return torch.ones_like(stamps.overflow)
        ids, versions = stamps.ids, stamps.versions
        valid = stamps.valid & (ids >= 0)
        if self.invalidation_mode == "predicate":
            valid &= ids != EXCEP_EPOCH

        changed_ids = changed_ids.to(device=ids.device, dtype=ids.dtype)
        if changed_ids.ndim <= 1:
            edited = torch.isin(ids, changed_ids)
        else:
            edited = (ids.unsqueeze(-1) == changed_ids.unsqueeze(-2)).any(-1)
        contract = ids - CONTRACT_EPOCH
        is_contract = (contract >= 0) & (contract < self.cfg.n_goals)
        is_plan = (ids >= ALLOC_EPOCH) & (ids < ALLOC_EPOCH + _NAMESPACE)
        stale = is_contract & (versions != self.contract_epoch[contract.clamp(0, self.cfg.n_goals - 1)])
        stale |= is_plan & (versions != self.alloc_epoch)
        stale |= (ids == BASE_EPOCH) & (versions != self.base_epoch)
        stale |= (ids == EXCEP_EPOCH) & (versions != self.exception_epoch)
        return stamps.overflow | (valid & (edited | stale)).any(-1)


def build(cfg: Config, **kwargs) -> nn.Module:
    return TypedViewContractRouter(cfg, **kwargs)
