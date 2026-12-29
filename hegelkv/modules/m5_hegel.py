"""Typed view contracts, joint physical reads and bounded view dependencies."""
from __future__ import annotations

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


class _AllocationStats(NamedTuple):
    physical: Tensor
    dedup_count: Tensor
    alloc_cols: int
    feasible_cols: Tensor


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
        self.adapt_cost = 0.1
        self.last_alloc_cols = self.last_feasible_cols = self.last_shared_dedup_count = 0
        self.register_buffer("last_unique_phys_cost", torch.empty(0, 0), persistent=False)

        n, d = cfg.n_goals, cfg.state_dim
        self.W_cond = nn.ModuleList(nn.Linear(d + 3, d, bias=False) for _ in range(n))
        self.W_adapt = nn.ModuleList(nn.Linear(d + 3, d, bias=False) for _ in range(n))
        self.benefit_weight = nn.Parameter(torch.empty(n, d))
        nn.init.normal_(self.benefit_weight, std=0.02 / d**0.5)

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

    def _bids(
        self, slate: Slate, scores: Tensor, goals: Tensor, preferences: Tensor
    ) -> tuple[Tensor, Tensor]:
        kinds = slate.kinds.clamp(0, len(Kind) - 1)
        valid = slate.valid & (slate.ids >= 0) & (slate.kinds == kinds)
        valid &= self.eligible[goals[:, None], kinds] & torch.isfinite(scores)
        valid &= torch.isfinite(slate.features).all(-1)
        valid &= (torch.isfinite(slate.resource_cost) & (slate.resource_cost >= 0)).all(-1)
        features = slate.features.masked_fill(~valid.unsqueeze(-1), 0)
        logits = (features * self.benefit_weight[goals, None]).sum(-1)
        logits = logits + scores.masked_fill(~valid, 0) + self.kind_bonus[goals[:, None], kinds]
        # The ABI has three preference coordinates. Additional contracts receive
        # the mean weight and still have their own projections and versions.
        weights = torch.cat((preferences, preferences.mean(-1, keepdim=True)), -1)
        weight = weights.gather(1, goals[:, None].clamp_max(3)).clamp_min(0)
        return (F.softplus(logits) * weight).masked_fill(~valid, 0), valid

    @staticmethod
    def _union_columns(ids: Tensor, bids: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Map each group-local ID to its best eligible column in each row."""
        batch, rows, capacity = ids.shape
        ordered, perm = ids.flatten(1).sort(dim=1)
        # Consecutive equal IDs get one union slot regardless of column order.
        starts = F.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0))
        rank = starts.long().cumsum(1)
        slots = torch.empty_like(rank).scatter_(1, perm, rank).view_as(ids)
        shape = (batch, rows, rows * capacity)
        best = bids.new_full(shape, -1)
        best.scatter_reduce_(2, slots, bids.detach().masked_fill(~valid, -1), "amax")
        winner = valid & (bids == best.gather(2, slots))
        columns = torch.arange(capacity, device=ids.device).expand_as(ids)
        chosen = ids.new_full(shape, capacity)
        chosen.scatter_reduce_(2, slots, columns.masked_fill(~winner, capacity), "amin")
        return chosen.clamp_max(capacity - 1), chosen < capacity

    def _greedy(
        self, ids: Tensor, bids: Tensor, valid: Tensor, cost: Tensor, cap: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, _AllocationStats]:
        """Run independent equal-size groups in parallel, one purchase per round."""
        batch, rows, capacity = ids.shape
        cols, available = self._union_columns(ids, bids, valid)
        bids = bids.gather(2, cols)
        reads = cost.gather(2, cols.unsqueeze(-1).expand(*cols.shape, cost.size(-1)))
        reads = reads.masked_fill(~available.unsqueeze(-1), 0)
        if self.share_reads:
            # A physical ID has one cost. Take the conservative envelope if
            # proposers disagree, excluding absent and inadmissible occurrences.
            shared_cost = reads.amax(1)
            attachments = ids.new_zeros(batch, cols.size(2))
        physical = torch.zeros_like(cap, dtype=cost.dtype)
        feasible_cols = ids.new_zeros(())
        count = ids.new_zeros(batch, rows)
        idx = ids.new_zeros(batch, rows, self.cfg.beam)
        aux = bids.new_zeros(())
        group = torch.arange(batch, device=ids.device)
        rank = torch.arange(rows, device=ids.device)
        slot = torch.arange(self.cfg.beam, device=ids.device)
        adapters = (rank + 1 if self.share_reads else torch.ones_like(rank)).to(cost.dtype)

        for _ in range(rows * min(capacity, self.cfg.beam)):
            active = available & (count < self.cfg.beam).unsqueeze(-1)
            # Diminishing marginal value as this view accumulates support.
            gain = bids / (1 + count.unsqueeze(-1))
            if self.share_reads:
                # Each union slot is one (group, ID). Later attachments only
                # pay for adaptation, even when made in a different round.
                marginal = shared_cost.masked_fill(attachments[..., None] > 0, 0)
                reads = marginal[:, None].expand_as(reads)
                # At a fixed adapter count k, the top k active bids maximize
                # summed benefit. Price every prefix, including partial fits.
                ordered, order = gain.masked_fill(~active, -1).sort(
                    dim=1, descending=True, stable=True
                )
                gain = ordered.clamp_min(0).cumsum(1)
                active = ordered >= 0

            # Count adapters before multiplying to avoid rounding a sequence
            # of small debits differently from an equivalent joint purchase.
            total_adapt = (count.sum(1, keepdim=True) + adapters) * self.adapt_cost
            used = physical[:, None, None] + reads + total_adapt[:, :, None, None]
            feasible = active & (used <= cap[:, None, None]).all(-1)
            # Scalarize only for ranking. Every resource must fit independently.
            charge = reads + (adapters * self.adapt_cost)[None, :, None, None]
            roi = gain / (charge.sum(-1) + 1e-8)
            roi = roi.masked_fill(~feasible, torch.finfo(roi.dtype).min).flatten(1)
            feasible_cols = torch.maximum(feasible_cols, feasible.flatten(1).sum(1).amax())
            if self.training:
                # Soft expected residual loss. A finished group contributes
                # exactly zero, including when every proposal was masked.
                loss = F.softplus(-gain).masked_fill(~feasible, 0)
                aux = aux + (roi.softmax(1) * loss.flatten(1)).sum()

            winner = roi.argmax(1)
            k, item = winner // cols.size(2), winner % cols.size(2)
            buy = feasible[group, k, item]
            physical = torch.where(buy[:, None], physical + reads[group, k, item], physical)
            if self.share_reads:
                attach = torch.zeros_like(count, dtype=torch.bool)
                attach.scatter_(1, order[group, :, item], rank <= k[:, None])
                attachments[group, item] += buy * (k + 1)
            else:
                attach = rank == k[:, None]
            attach &= buy[:, None]
            write = attach.unsqueeze(-1) & (slot == count.unsqueeze(-1))
            idx = torch.where(write, cols[group, :, item].unsqueeze(-1), idx)
            available[group, :, item] &= ~attach
            count += attach
        dedup_count = ids.new_zeros(())
        if self.share_reads:
            # Zero-cost directory moves never perform a physical read.
            dedup_count = ((attachments - 1).clamp_min(0) * shared_cost.any(-1)).sum()
        stats = _AllocationStats(physical.detach(), dedup_count, roi.size(1), feasible_cols)
        return idx, slot < count.unsqueeze(-1), aux, stats

    def allocate(
        self,
        slate: Slate,
        scores: Tensor,
        goals: Tensor,
        preferences: Tensor,
        groups: Tensor,
        remaining: Tensor,
    ) -> tuple[Tensor, Tensor, DependencyStamp, Tensor]:
        bids, valid = self._bids(slate, scores, goals, preferences)
        idx = goals.new_zeros(goals.numel(), self.cfg.beam)
        mask = torch.zeros_like(idx, dtype=torch.bool)
        # Retain a zero gradient for an empty slate without reducing large bids.
        aux = bids.flatten()[:0].sum()
        _, owner, sizes = groups.unique(return_inverse=True, return_counts=True)
        # Preserve the precision of the budget when pricing low-precision reads.
        dtype = torch.promote_types(slate.resource_cost.dtype, remaining.dtype)
        cost = slate.resource_cost.to(torch.promote_types(dtype, torch.float32))
        if cost.size(-1) >= 2:
            # A scalar directory price can arrive broadcast as [1, 1]. A leaf
            # always requires a full page of physical tokens.
            tokens = cost[..., 1]
            cost = cost.clone()
            cost[..., 1] = torch.where(slate.kinds == Kind.LEAF, tokens.clamp_min(self.cfg.page), tokens)
        physical = cost.new_zeros(len(sizes), cost.size(-1))
        dedup_count = goals.new_zeros(())
        alloc_cols = 0
        feasible_cols = goals.new_zeros(())
        if slate.ids.numel():
            # Pack by cardinality to bound union storage by each group's slate.
            packed = owner.argsort(stable=True)
            starts = sizes.cumsum(0) - sizes
            for size in sizes.unique().tolist():
                same_size = sizes == size
                offsets = starts[same_size, None] + torch.arange(size, device=groups.device)
                rows = packed[offsets]
                cap = remaining[rows].amin(1)
                idx[rows], mask[rows], loss, stats = self._greedy(
                    slate.ids[rows], bids[rows], valid[rows], cost[rows], cap
                )
                aux = aux + loss
                physical[same_size] = stats.physical
                dedup_count += stats.dedup_count
                alloc_cols = max(alloc_cols, stats.alloc_cols)
                feasible_cols = torch.maximum(feasible_cols, stats.feasible_cols)
        # One physical vector per sorted group ID, excluding adapter charges.
        # Independent groups run in parallel, so report peak reduction widths.
        self.last_unique_phys_cost = physical
        self.last_shared_dedup_count = int(dedup_count)
        self.last_alloc_cols = alloc_cols
        self.last_feasible_cols = int(feasible_cols)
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
