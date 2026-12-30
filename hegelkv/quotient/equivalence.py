"""Bounded, row-local equivalence classes on a balanced directory."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..interface import Config, NodeBank


class EquivalencePartitioner(nn.Module):
    """Each member implicitly represents itself. Store only its other class members."""

    K = 8

    def __init__(self, cfg: Config, *, init_tau: float = 0.55) -> None:
        super().__init__()
        d = cfg.state_dim
        self.degree = max(1, min(cfg.degree, 2))
        # The identity projection and public hash must leave the model RNG alone.
        with torch.random.fork_rng(devices=[]):
            self.equiv_proj = nn.Linear(d, d, bias=False)
        nn.init.eye_(self.equiv_proj.weight)
        generator = torch.Generator().manual_seed(419)
        self.register_buffer("planes", torch.randn(d, 4, generator=generator))
        self.register_buffer("rank_weights", torch.randn(d, generator=generator))
        p = (min(max(init_tau, 0.260001), 0.939999) - 0.25) / 0.70
        self.raw_tau = nn.Parameter(torch.tensor(math.log(p / (1 - p))))
        self.quotient_off = self.sham_quotient = False
        self.last_active_count: int = 0
        self.last_eligible_count: int = 0
        self.last_active_rate: float = 0.0

    @property
    def tau(self) -> Tensor:
        return 0.25 + 0.70 * self.raw_tau.float().sigmoid()

    def set_quotient_off(self, flag: bool) -> None:
        self.quotient_off = bool(flag)

    def set_sham_quotient(self, flag: bool) -> None:
        self.sham_quotient = bool(flag)

    @staticmethod
    def _postings(bucket: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
        """Stable sort by (level, bucket, signature, node id) and invert it."""
        by_bucket = bucket.gather(1, order).argsort(dim=1, stable=True)
        posting = order.gather(1, by_bucket)
        index = torch.arange(order.size(1), device=order.device).expand_as(order)
        return posting, torch.empty_like(order).scatter_(1, posting, index)

    @torch.no_grad()
    def _partition(self, e, eligible, level, start, end, tau, widths):
        n, u = eligible.shape
        row = torch.arange(n, device=e.device)[:, None, None]
        index = torch.arange(u, device=e.device).expand(n, -1)
        bits = (e @ self.planes.float() > 0).long()
        code = (bits * bits.new_tensor([1, 2, 4, 8])).sum(-1)
        bucket = 17 * level + code.masked_fill(~eligible, 16)
        signature = (e * self.rank_weights.float()).sum(-1)
        posting, rank = self._postings(bucket, signature.argsort(dim=1, stable=True))

        # Each level occupies its original interval. Eligible postings precede
        # the sentinel bucket. Slide at either boundary to keep up to K peers.
        first = torch.maximum(start, torch.minimum(rank - self.K // 2, end - self.K - 1))
        slot = first[..., None] + torch.arange(self.K, device=e.device)
        slot = slot + (slot >= rank[..., None]).long()
        live = eligible[..., None] & (slot < end[..., None])
        probe = posting[row, torch.where(live, slot, rank[..., None])]
        # Pre-sort by ID so stable score ties have a deterministic outcome.
        probe = probe.masked_fill(~live, -1).sort(-1).values
        neighbor = e[row, probe.clamp_min(0)]
        sim = (e.unsqueeze(2) * neighbor).sum(-1).masked_fill(probe < 0, -torch.inf)
        best = sim.argsort(dim=-1, descending=True, stable=True)[..., :self.degree]
        top = probe.gather(-1, best).masked_fill(sim.gather(-1, best) <= tau, -1)
        reverse = top[row, top.clamp_min(0)]
        mutual = (reverse == index[..., None, None]).any(-1)
        adj = top.masked_fill(~mutual, -1)
        if self.degree == 1:
            return adj

        # A triangle exhausts the two mutual links of all three vertices,
        # hence all such cliques are disjoint. Never close an open chain.
        a, b = adj.unbind(-1)
        triangle = (a >= 0) & (b >= 0) & (adj[row.squeeze(-1), a.clamp_min(0)] == b[..., None]).any(-1)

        # Phase (rank - start) % (K + 1) is independent of earlier level
        # widths. Sources K+1 apart have disjoint forward windows, and
        # windows never cross level boundaries.
        forward = (adj >= 0) & (rank[row, adj.clamp_min(0)] > rank[..., None])
        mate = torch.full_like(index, -1)
        rows = row.squeeze(-1)
        by_level = posting.split(widths, dim=1)
        for i in range(min(self.K + 1, max(widths))):
            src = torch.cat([part[:, i::self.K + 1] for part in by_level], dim=1)
            dst = adj[rows, src]
            free = forward[rows, src] & (mate[row, dst.clamp_min(0)] < 0)
            chosen = torch.where(free[..., 0], dst[..., 0], dst[..., 1])
            take = free.any(-1) & ~triangle[rows, src] & (mate[rows, src] < 0)
            # Inactive sources write back their current value at their own ID.
            other = torch.where(take, chosen, src)
            previous = mate[rows, src]
            mate.scatter_(1, src, torch.where(take, other, previous))
            mate.scatter_(1, other, torch.where(take, src, previous))
        pair = torch.stack((mate, torch.full_like(mate, -1)), -1)
        return torch.where(triangle[..., None], adj, pair)

    @torch.no_grad()
    def _sham(self, peers, eligible, level, start, end):
        # Rotate each peer in physical order among eligible nodes other
        # than the recipient. This permutation preserves distinct slots.
        index = torch.arange(eligible.size(1), device=peers.device).expand_as(eligible)
        posting, rank = self._postings(2 * level + (~eligible).long(), index)
        row = torch.arange(len(peers), device=peers.device)[:, None, None]
        own = rank[..., None]
        pos = rank[row, peers.clamp_min(0)]
        count = (end - start - 1).clamp_min(1)[..., None]
        pos = pos - (pos > own).long() - start[..., None]
        pos = start[..., None] + (pos + (count + 1) // 2) % count
        pos = pos + (pos >= own).long()
        return posting[row, torch.where(peers >= 0, pos, own)].masked_fill(peers < 0, -1)

    def forward(self, bank: NodeBank, levels: list[tuple]) -> tuple[Tensor, Tensor, Tensor]:
        if self.quotient_off or bank.ids.size(1) <= 1:
            self.last_active_count = self.last_eligible_count = 0
            self.last_active_rate = 0.0
            peers = bank.ids.new_full((*bank.ids.shape, self.degree), -1)
            return peers, peers >= 0, peers.new_zeros(peers.shape, dtype=torch.float32)

        with torch.autocast(device_type=bank.key.device.type, enabled=False):
            centered, masks, labels, starts, ends = [], [], [], [], []
            offset = 0
            for ell, (ids, _, _, key, _, _) in enumerate(levels):
                valid = ids >= 0
                count = valid.sum(1, keepdim=True)
                key = key.float().masked_fill(~valid[..., None], 0)
                # Boolean indexing preserves node order. Reduce each row separately
                # so padding cannot change the reduction order and break peer ties.
                rows = key[valid].double().split(count.flatten().tolist())
                mean = torch.stack([
                    row.mean(0) if row.size(0) else row.sum(0) for row in rows
                ]).to(key.dtype)
                delta = key - mean[:, None]
                # This also excludes the root, whose level has width one.
                keep = valid & (count >= 2) & (delta.norm(dim=-1) > 1e-3)
                centered.append(delta.masked_fill(~keep[..., None], 0))
                masks.append(keep)
                width = ids.size(1)
                labels.append(ids.new_full((width,), ell))
                starts.append(ids.new_full((width,), offset))
                ends.append((offset + keep.sum(1, keepdim=True)).expand(-1, width))
                offset += width
            eligible = torch.cat(masks, 1)
            level, start, end = torch.cat(labels), torch.cat(starts), torch.cat(ends, 1)
            projected = F.linear(torch.cat(centered, 1), self.equiv_proj.weight.float())
            e = F.normalize(projected, dim=-1, eps=1e-4).masked_fill(~eligible[..., None], 0)
            tau = self.tau
            widths = [mask.size(1) for mask in masks]
            peers = self._partition(e, eligible, level, start, end, tau, widths)
            if self.sham_quotient:
                peers = self._sham(peers, eligible, level, start, end)
            valid = peers >= 0
            counts = torch.stack((valid.any(-1).sum(), eligible.sum()))
            self.last_active_count, self.last_eligible_count = counts.tolist()
            self.last_active_rate = self.last_active_count / max(self.last_eligible_count, 1)

            # Only selection is discrete. Recompute the retained similarities
            # from live embeddings, including for the sham intervention.
            row = torch.arange(len(peers), device=e.device)[:, None, None]
            sim = (e.unsqueeze(2) * e[row, peers.clamp_min(0)]).sum(-1)
            weight = torch.sigmoid(8.0 * (sim - tau)).masked_fill(~valid, 0)
            if self.sham_quotient:
                order = sim.detach().masked_fill(~valid, -torch.inf).argsort(dim=-1, descending=True, stable=True)
                peers, weight = peers.gather(-1, order), weight.gather(-1, order)
            return peers, valid, weight
