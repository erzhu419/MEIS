"""Poincaré scoring with same-level equivalence classes and two traversal policies."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ..executor import HegelKVExecutor, _Directory, _duplicate_purchases
from ..interface import Config, DependencyStamp, EdgeBank, Kind, NodeBank, Slate
from ..modules.m4_vanilla import PoincareHierarchy, expmap0, poincare_distance
from .equivalence import EquivalencePartitioner


@dataclass(frozen=True)
class _QuotientNodeBank(NodeBank):
    # The executor subsets every tensor in vars(bank) by batch row on edits.
    # Keep this shared [U] vector outside that dictionary.
    __slots__ = ("node_level",)

    peer_ids: Tensor
    peer_valid: Tensor
    peer_weight: Tensor
    node_level: Tensor


@dataclass
class _Rates:
    """Detached counts shared by the indexer and scorer for one evaluation cell."""

    active_nodes: int = 0
    eligible_nodes: int = 0
    overrides: int = 0
    candidates: int = 0


class PoincareQuotientGeometry(PoincareHierarchy):
    def __init__(self, cfg: Config, **kwargs):
        super().__init__(cfg, **kwargs)
        self.rates = _Rates()
        self.last_override_rate = 0.0

    def score(self, q: Tensor, slate: Slate) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(device_type=q.device.type, enabled=False):
            # The representative alone determines the query update and the
            # scale regularizer, even when a peer wins the score comparison.
            base, tq, _, aux = super().score(q, slate)
            scores = base
            params = slate.edge_params
            gv = None
            if {"glued_slot_valid", "glued_slot_weight"} <= params.keys():
                gv = params["glued_slot_valid"].bool()
            overrides = 0
            if {"quotient_peer_features", "quotient_peer_valid", "quotient_peer_weight"} <= params.keys():
                pv = params["quotient_peer_valid"].bool()
                if bool(pv.any()):
                    pf = params["quotient_peer_features"].float().masked_fill(~pv[..., None], 0)
                    # The outer toll already pays for the exact reverse link.
                    # A prepended slot can have a zero source ID but is never glued.
                    waive = ~pv
                    if gv is not None and {"glued_source_id", "quotient_peer_ids"} <= params.keys():
                        reverse = params["quotient_peer_ids"] == params["glued_source_id"][..., None]
                        waive |= gv[..., None] & reverse
                    pw = params["quotient_peer_weight"].float().masked_fill(waive, 1)
                    c, temp = self.curvature, self.temperature
                    vq = self._tangent(q.float(), self.query_radius)
                    vf = self._tangent(pf, self.feature_radius)
                    x = expmap0(vq, c)[:, None, None]
                    y = expmap0(vf, c)
                    if self.euclidean_limit:
                        dist_sq = 4.0 * (x - y).square().sum(-1)
                    else:
                        dist_sq = poincare_distance(x, y, c).square()
                    content = (vq[:, None, None] * vf).sum(-1)
                    peer = -dist_sq / temp + self.content_scale.float() * content
                    peer = peer + pw.clamp_min(1e-12).log()
                    has_peer = pv.any(-1)
                    best = peer.masked_fill(~pv, -torch.inf).amax(-1)
                    best = torch.where(has_peer, best, base)
                    scores = torch.where(has_peer, torch.maximum(base, best), base)
                    overrides = ((scores.detach() > base.detach() + 1e-6) & slate.valid & has_peer).sum().item()
            total = slate.valid.sum().item()
            self.last_override_rate = overrides / max(total, 1)
            self.rates.overrides += overrides
            self.rates.candidates += total

            if gv is not None:
                gw = params["glued_slot_weight"].float().masked_fill(~gv, 1)
                scores = torch.where(gv, scores + gw.clamp_min(1e-12).log(), scores)
            guard = torch.where(slate.kinds == Kind.EDGE, torch.full_like(scores, 12.), torch.zeros_like(scores))
            return scores, tq, guard, aux


class QuotientDirectory(_Directory):
    def __init__(
        self, cfg: Config, mode: str = "glued", *, init_tau: float = 0.55, allow_stop: bool = False,
    ) -> None:
        if mode not in ("glued", "portal"):
            raise ValueError(f"unknown quotient mode {mode!r}")
        # Keep the vanilla STOP prior and avoid registering a lateral toll.
        super().__init__(cfg, allow_stop=allow_stop)
        self.mode = mode
        self.lateral = mode == "portal" and cfg.degree > 0
        self.edge_bias = 0.0
        self.partitioner = EquivalencePartitioner(cfg, init_tau=init_tau)
        self.rates = _Rates()

    def set_quotient_off(self, flag: bool) -> None:
        self.partitioner.set_quotient_off(flag)

    def set_sham_quotient(self, flag: bool) -> None:
        self.partitioner.set_sham_quotient(flag)

    def reset_quotient_stats(self, counts: _Rates | None = None) -> None:
        # Resume a diagnostic prefix without breaking the scorer's shared reference.
        counts = counts or _Rates()
        self.rates.active_nodes = counts.active_nodes
        self.rates.eligible_nodes = counts.eligible_nodes
        self.rates.overrides = counts.overrides
        self.rates.candidates = counts.candidates

    def quotient_active_rate(self) -> float:
        return self.rates.active_nodes / max(self.rates.eligible_nodes, 1)

    def quotient_override_stats(self) -> dict[str, float]:
        return dict(quotient_active_rate=self.quotient_active_rate(),
                    quotient_override_rate=self.rates.overrides / max(self.rates.candidates, 1))

    def _peers(self, bank, levels):
        # Suppress the built-in neighbor scaffold when super().index is lateral.
        return None

    def index(self, redacted_pages, complete):
        bank, _, aux = super().index(redacted_pages, complete)
        # Recover views of exactly the levels concatenated by _Directory.
        widths = [complete.size(1)]
        while widths[-1] > 1:
            widths.append((widths[-1] + self.cfg.fanout - 1) // self.cfg.fanout)
        fields = (bank.ids, bank.span, bank.children, bank.key, bank.summary, bank.radius)
        levels = list(zip(*(x.split(widths, dim=1) for x in fields)))
        node_level = torch.cat([bank.ids.new_full((w,), i) for i, w in enumerate(widths)])
        peers, valid, weight = self.partitioner(bank, levels)
        self.rates.active_nodes += self.partitioner.last_active_count
        self.rates.eligible_nodes += self.partitioner.last_eligible_count
        bank = _QuotientNodeBank(**vars(bank), peer_ids=peers, peer_valid=valid,
                                 peer_weight=weight, node_level=node_level)
        edges = None
        if self.lateral:
            recipient = bank.ids[..., None].expand_as(peers)
            endpoints = torch.stack((peers, recipient), -1).masked_fill(~valid[..., None], -1)
            params = dict(err_eps=torch.zeros_like(weight), lip_L=torch.ones_like(weight),
                          peer_weight=weight, peer_valid=valid)
            edges = EdgeBank(endpoints, valid, valid.long(), params)
        return bank, edges, aux

    @staticmethod
    def _in_frontier(row, node, targets, width):
        """Membership in the same packed (sequence, query) row, even at beam one."""
        keys = (row * width + node).sort().values
        wanted = row[:, None] * width + targets
        pos = torch.searchsorted(keys, wanted)
        return F.pad(keys, (0, 1), value=-1)[pos] == wanted

    def _glued(self, bank, row, node):
        children = bank.children[row, node]
        partner = bank.peer_ids[row, node, 0]
        has = bank.peer_valid[row, node, 0]
        busy = self._in_frontier(row, node, partner[:, None], bank.ids.size(1)).squeeze(1)
        ids = bank.children[row, partner.clamp_min(0)].masked_fill(~(has & ~busy)[:, None], -1)
        weight = bank.peer_weight[row, node, 0, None].expand_as(ids)

        # Only an unpaired parent of leaves may open individual leaf links.
        fallback = (bank.node_level[node] == 1) & ~has
        origin = torch.where(fallback[:, None], children, node[:, None])
        leaf = (row[:, None], children.clamp_min(0), 0)
        live = (children >= 0) & bank.peer_valid[leaf]
        ids = torch.where(fallback[:, None], bank.peer_ids[leaf].masked_fill(~live, -1), ids)
        weight = torch.where(fallback[:, None], bank.peer_weight[leaf], weight)

        # Prefer the existing vertical offer, then the earliest extra slot
        # in this query. A different query can independently use the same ID.
        offers = torch.cat((children, ids), 0)
        keys = row.repeat(2)[:, None] * bank.ids.size(1) + offers
        repeated = _duplicate_purchases(keys.masked_fill(offers < 0, -1).flatten()).view_as(offers)
        ids = ids.masked_fill(repeated[len(row):], -1)
        kinds = torch.where(bank.node_level[ids.clamp_min(0)] == 0, int(Kind.LEAF), int(Kind.CHILD))
        return ids, kinds, weight, torch.zeros_like(ids), origin

    def _portals(self, bank, edges, row, node):
        if edges is None:
            ids = node[:, None][:, :0]
            return ids, ids, ids.float(), ids, ids
        donor, recipient = edges.endpoints[row, node].unbind(-1)
        # Read the live mask at proposal time, including physical edge drops.
        live = (edges.live[row, node] & (recipient == node[:, None])
                & (donor >= 0) & (donor < bank.ids.size(1)))
        live &= bank.ids[row[:, None], donor.clamp(0, bank.ids.size(1) - 1)] >= 0
        live &= ~self._in_frontier(row, node, donor, bank.ids.size(1))
        weight = edges.params["peer_weight"][row, node]
        # Two frontier members of a triangle can offer the same third node.
        # Prefer the highest weight within a query, breaking ties by offer order.
        keys = (row[:, None] * bank.ids.size(1) + donor).masked_fill(~live, -1)
        order = weight.detach().flatten().argsort(descending=True, stable=True)
        live.view(-1)[order] &= ~_duplicate_purchases(keys.flatten()[order])
        ids = donor.masked_fill(~live, -1)
        version = edges.version[row, node].masked_fill(~live, 0)
        return ids, torch.full_like(ids, int(Kind.EDGE)), weight, version, recipient

    def propose(self, bank: _QuotientNodeBank, edges: EdgeBank | None, frontier: Tensor, q: Tensor) -> Slate:
        row, node = frontier.unbind(-1)
        base = super().propose(bank, None, frontier, q)
        f = self.cfg.fanout
        if self.partitioner.quotient_off:
            # Also disable a previously indexed bank or a replayed edge ledger.
            width = f if self.mode == "glued" else min(2, self.cfg.degree)
            extra = node.new_full((len(node), width), -1)
            origin = extra
            kind = version = torch.zeros_like(extra)
            weight = bank.peer_weight.new_zeros(extra.shape)
        elif self.mode == "glued":
            extra, kind, weight, version, origin = self._glued(bank, row, node)
        else:
            extra, kind, weight, version, origin = self._portals(bank, edges, row, node)

        def insert(vertical, additional):
            # Preserve vanilla's optional summary purchase after both blocks.
            return torch.cat((vertical[:, :f], additional, vertical[:, f:]), 1)

        present = extra >= 0
        ids = insert(base.ids, extra)
        valid = insert(base.valid, present)
        kinds = insert(base.kinds, kind.masked_fill(~present, int(Kind.PAD)))
        source = bank.key[row[:, None], extra.clamp_min(0)].masked_fill(~present[..., None], 0)
        features = insert(base.features, source)
        bias = insert(base.score_bias, base.score_bias.new_zeros(extra.shape))
        versions = insert(base.provenance.versions.squeeze(-1), version)
        deps = DependencyStamp(ids[..., None], versions[..., None], valid[..., None], torch.zeros_like(valid))
        purchase = ((kinds == Kind.LEAF) | (kinds == Kind.STOP)).to(features.dtype)
        cost = torch.stack((purchase, purchase * self.cfg.page), -1)

        # STOP buys the current summary. Peer comparisons apply to node
        # destinations in both the vertical and the additional slots.
        at = (row[:, None], ids.clamp_min(0))
        pv = bank.peer_valid[at] & (valid & (kinds != Kind.STOP))[..., None]
        if self.partitioner.quotient_off:
            pv = torch.zeros_like(pv)
        peers = bank.peer_ids[at].masked_fill(~pv, -1)
        pf = bank.key[row[:, None, None], peers.clamp_min(0)].masked_fill(~pv[..., None], 0)
        params = dict(
            quotient_peer_ids=peers, quotient_peer_valid=pv, quotient_peer_features=pf,
            quotient_peer_weight=bank.peer_weight[at].masked_fill(~pv, 0),
            glued_slot_valid=insert(torch.zeros_like(base.valid), present),
            glued_slot_weight=insert(weight.new_zeros(base.ids.shape), weight.masked_fill(~present, 0)),
            glued_source_id=insert(torch.full_like(base.ids, -1), origin.masked_fill(~present, -1)),
        )
        if self.mode == "portal":
            eps = torch.zeros_like(bias)
            params.update(err_eps=eps, err=eps, lip_L=torch.ones_like(eps), is_edge=(kinds == Kind.EDGE) & valid)
        return Slate(ids, kinds, valid, features, cost, params, deps, bias)


def build_quotient_arm(
    arm: str, cfg: Config, flags: dict, *, use_reopen: bool = False, use_address_sketch: bool = False,
    stop_cost: float = 0.0, uniform_page_pool: bool = False,
) -> HegelKVExecutor:
    options = dict(flags)
    mode = arm.removeprefix("m4_quotient_")
    init_tau = options.pop("init_tau", 0.55)
    off = options.pop("quotient_off", False)
    sham = options.pop("sham_quotient", False)
    geometry = PoincareQuotientGeometry(cfg, **options)
    topology = QuotientDirectory(cfg, mode, init_tau=init_tau, allow_stop=True)
    topology.set_quotient_off(off)
    topology.set_sham_quotient(sham)
    geometry.rates = topology.rates
    return HegelKVExecutor(
        cfg, topology=topology, geometry=geometry, use_reopen=use_reopen,
        use_address_sketch=use_address_sketch, stop_cost=stop_cost, uniform_page_pool=uniform_page_pool,
    )
