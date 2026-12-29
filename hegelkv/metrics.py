"""Dataset-level reductions for the MEIS v3 evaluation runner."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from .interface import REQUIRED_PEAK_KEYS, REQUIRED_TOTAL_KEYS, Telemetry


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


class TelemetryAccumulator:
    """Sum counters and weight scalar diagnostics by queries."""

    def __init__(self) -> None:
        self.totals = dict.fromkeys(REQUIRED_TOTAL_KEYS, 0)
        self.peaks = dict.fromkeys(REQUIRED_PEAK_KEYS, 0)
        self._extra_sums: dict[str, float] = {}
        self._extra_weights: dict[str, int] = {}
        self._extra_counts: dict[str, int] = {}

    def update(self, telemetry: Telemetry) -> None:
        # Transfer scalar counters together, keeping them in int64 all the way
        # to the host (byte counts in particular can exceed float precision).
        totals, peaks = telemetry.totals, telemetry.peaks
        counts = {k: v.long() for k, v in telemetry.extra.items()
                  if k.startswith("trunc_") or k in ("leaf_attachments", "distinct_group_pages", "fetched_pages")}
        counters = torch.stack([*totals.values(), *peaks.values(), *counts.values()]).tolist()
        batch = dict(zip(totals, counters))
        for key, count in batch.items():
            self.totals[key] = self.totals.get(key, 0) + count
        for key, peak in zip(peaks, counters[len(totals):]):
            self.peaks[key] = max(self.peaks.get(key, 0), peak)
        for key, count in zip(counts, counters[len(totals) + len(peaks):]):
            self._extra_counts[key] = self._extra_counts.get(key, 0) + count

        weight = batch["queries"]
        # Per-query read diagnostics are reduced with labels by the evaluator.
        extras = {k: v for k, v in telemetry.extra.items()
                  if k not in counts and k not in ("type_private", "record_page", "paid_pages", "first_edge",
                                                   "effective_write_rate_1e4")}
        if weight and extras:
            values = torch.stack([v.detach().mean(dtype=torch.float64) for v in extras.values()])
            for key, value in zip(extras, values.tolist()):
                self._extra_sums[key] = self._extra_sums.get(key, 0.0) + weight * value
                self._extra_weights[key] = self._extra_weights.get(key, 0) + weight

    @property
    def extra(self) -> dict[str, float]:
        averages = {key: total / self._extra_weights[key] for key, total in self._extra_sums.items()}
        # Write opportunities vary per sequence independently of query count.
        averages["effective_write_rate_1e4"] = _ratio(
            self.totals.get("effective_writes_1e4", 0), self.totals["eligible"])
        return {**averages, **self._extra_counts}


def compute_summary_metrics(
    acc: TelemetryAccumulator, *, b0_joint_route: float | None = None
) -> dict[str, float]:
    """Compute rates from the full population, with zero for absent opportunities."""
    t, p = acc.totals, acc.peaks
    queries = t["queries"]
    visits = t["node_scores"] + t["edge_scores"]
    terminals = t["terminal_count"]
    depth_sum = t["terminal_depth_sum"]
    # Subtract before converting the integer moments to floating point.
    variance = _ratio(terminals * t["terminal_depth_sq_sum"] - depth_sum**2, terminals**2)
    width = max(p["joint_route"], p["joint_remote"], p["joint_local"])
    metrics = {
        **acc.extra,
        "mean_tokens_read": _ratio(t["token_reads"], queries),
        "mean_nodes_visited": _ratio(visits, queries),
        "early_stop_rate": _ratio(t["stops"], queries),
        "write_rate": _ratio(t["writes"], t["eligible"]),
        "blanket_touched_frac": _ratio(t["inspected"], t["revision_population"]),
        "blanket_nodes_per_rev": _ratio(t["inspected"], t["revision_population"]),
        "hop_rate": _ratio(t["hops"], queries),
        "trunc_rate": _ratio(t["truncations"], queries),
        "depth_mean": _ratio(depth_sum, terminals),
        "depth_std": math.sqrt(max(0.0, variance)),
        "joint_route_peak": float(p["joint_route"]),
        "joint_remote_peak": float(p["joint_remote"]),
        "joint_local_peak": float(p["joint_local"]),
        "executed_tile_peak": float(p["executed_tile"]),
        "max_width_envelope": float(width),
        "padded_frac": _ratio(t["padded_scores"], visits + t["padded_scores"]),
    }
    if b0_joint_route is not None:
        metrics["block_shrink_ratio"] = _ratio(b0_joint_route, width)
    return metrics


def _rate(indicator: Tensor) -> float:
    return _ratio(indicator.count_nonzero().item(), indicator.numel())


def r3_causal_contrast(
    live_changed: Tensor, copy_changed: Tensor, joint_exact: Tensor
) -> dict[str, float]:
    """Reduce eligible live changes, spurious copy changes and scene-level hits."""
    live = _rate(live_changed)
    copy = _rate(copy_changed)
    return {
        "live_change_rate": live,
        "copy_spurious_rate": copy,
        "causal_contrast": live - copy,
        "joint_exact_rate": _rate(joint_exact),
    }


def pareto_hypervolume_3d(points: list[tuple[float, float, float]]) -> float:
    """Volume of the union of origin-anchored accuracy boxes, by exact x slabs."""
    if any(not 0.0 <= value <= 1.0 for point in points for value in point):
        raise ValueError("goal accuracies must be fractions in [0, 1]")
    by_y = sorted(points, key=lambda point: point[1], reverse=True)
    volume = left = 0.0
    for right in sorted({x for x, _, _ in points}):
        area = height = 0.0
        for x, y, z in by_y:
            # Wider rectangles already cover the first 'height' units of z.
            if x >= right and z > height:
                area += y * (z - height)
                height = z
        volume += (right - left) * area
        left = right
    return volume


def worst_goal_floor(points: list[tuple[float, float, float]]) -> float:
    """Best achievable minimum goal accuracy at a single preference."""
    return float(max((min(point) for point in points), default=0.0))


def rand50_reference() -> dict:
    """Expected cold coverage for a fair coin over {DETAIL,BASE} and {BASE,override}."""
    endpoints = [(1., 1., 0.), (0., 1., 1.)]
    mixture = tuple((a + b) / 2 for a, b in zip(*endpoints))
    return {
        "rand50_reference": "idealized packed cold coverage",
        "rand50_pareto_hv": pareto_hypervolume_3d([mixture]),
        "rand50_worst_floor": worst_goal_floor([mixture]),
    }


def edge_single_summary(host: Tensor, hybrid: Tensor, labels: Tensor, expected: Tensor,
                        branch: Tensor) -> dict:
    """Score single-permission interventions on scalar R3 queries."""
    valid = labels.ne(-100) & expected.ne(-100)
    changed = valid & labels.ne(expected)
    eligible = changed & host.eq(labels)
    controls = valid & ((branch == 2) | (branch == 3))
    correct = hybrid.eq(expected)
    flip = host.ne(hybrid)
    return {
        "eligible_changed": changed.sum().item(),
        "host_correct_changed": eligible.sum().item(),
        "joint_changed_rate": _rate((host.eq(labels) & correct)[changed]),
        "redirect_rate": _rate(correct[eligible]),
        "collateral_flip_rate": _rate(flip[valid & ~changed]),
        "df_collateral_flip_rate": _rate(flip[controls]),
    }


def interchange_summary(
    host_preds: Tensor, donor_preds: Tensor, target_host: Tensor, target_donor: Tensor
) -> dict[str, float]:
    """Compare natural host and donor-intervened predictions per aligned query.

    Inputs are [queries] for scalar answers or [..., slots] for multi-slot
    answers. Only slots supervised in both conditions enter the comparison.
    """
    if not (host_preds.shape == donor_preds.shape == target_host.shape == target_donor.shape):
        raise ValueError("interchange predictions and targets must have matching shapes")
    if target_host.ndim == 1:
        host_preds, donor_preds = host_preds[:, None], donor_preds[:, None]
        target_host, target_donor = target_host[:, None], target_donor[:, None]

    slots = target_host.ne(-100) & target_donor.ne(-100)
    valid = slots.any(dim=-1)
    changed = ((target_host != target_donor) & slots).any(dim=-1)
    flipped = ((host_preds != donor_preds) & slots).any(dim=-1)
    host_correct = ((host_preds == target_host) | ~slots).all(dim=-1)
    donor_correct = ((donor_preds == target_donor) | ~slots).all(dim=-1)
    return {
        "redirect_rate": _rate((flipped & donor_correct)[changed]),
        "collateral_flip_rate": _rate(flipped[valid & ~changed]),
        "exact_match": _rate((host_correct & donor_correct)[valid]),
    }
