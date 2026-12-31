"""Nested semantic page selection and a development-calibrated read budget."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from statistics import pstdev

import torch
from torch import Tensor
from torch.nn.functional import normalize

from .contracts import INVALID_PAGE_ID, Route


BUDGETS = (8, 16, 32)


def _similarity(pages: Tensor) -> Tensor:
    pooled = normalize(pages.float().mean(dim=1), dim=-1)
    return (pooled @ pooled.T).clamp_min_(0)


@torch.no_grad()
def nested_coverage_routes(
    candidate_pages: Sequence[int] | Tensor,
    subqueries: Tensor,
    page_vectors: Tensor,
    *,
    weights: Tensor | Sequence[float] | None = None,
    index_bytes: int | None = None,
    proposal_scores: Tensor | None = None,
) -> dict[int, Route]:
    """Rank once and take nested prefixes. Neighbors consume ordinary slots.

    Pass the scout's eligible shortlist, question [J,D], full directory [P,T,D]
    and optionally its combined proposal scores [P]. Nonfinite scores are
    ineligible. Ties keep shortlist order. Weights default to a uniform mean.
    Supply the scan's byte count to include any auxiliary lexical postings.
    """
    device = page_vectors.device
    ids = torch.as_tensor(candidate_pages, dtype=torch.long, device=device)
    if ids.ndim != 1 or page_vectors.ndim != 3 or subqueries.ndim != 2:
        raise ValueError("expected page IDs [C], directory [P,T,D] and queries [J,D]")
    q = subqueries.to(device=device, dtype=torch.float32)
    w = (q.new_full((len(q),), 1 / max(1, len(q))) if weights is None
         else torch.as_tensor(weights, device=device, dtype=q.dtype))
    if w.shape != (len(q),):
        raise ValueError("one weight is required per subquery")
    n_pages = len(page_vectors)
    if index_bytes is None:
        index_bytes = page_vectors.nbytes
    if proposal_scores is not None and proposal_scores.shape != (n_pages,):
        raise ValueError("expected one proposal score per physical page")
    if not len(ids) or not n_pages:
        return {k: Route.from_raw([], k=k, index_bytes=index_bytes, selector_name="coverage")
                for k in BUDGETS}

    # Preserve the first occurrence of each physical ID before applying any cap.
    pos = torch.arange(len(ids), device=device)
    duplicate = ((ids[:, None] == ids) & (pos[:, None] > pos)).any(dim=1)
    available = (ids >= 0) & (ids < n_pages) & ~duplicate
    safe_ids = ids.clamp(0, n_pages - 1)
    pages = page_vectors.index_select(0, safe_ids).float()
    similarity = _similarity(pages)
    matches = (pages @ q.T).amax(dim=1).clamp_min_(0)
    scores = (matches @ w if proposal_scores is None
              else proposal_scores.to(device).index_select(0, safe_ids).float())
    available &= scores.isfinite()

    # Fixed iteration count avoids inspecting device scalars in the greedy loop.
    # After exhaustion argmax is arbitrary. Mask those slots before export.
    n_steps = min(len(ids), BUDGETS[-1])
    live = pos[:n_steps] < available.sum()
    best = torch.zeros_like(w)
    redundancy = q.new_zeros(len(ids))
    order = []
    for _ in range(n_steps):
        priority = (matches - best).clamp_min_(0) @ w - 0.1 * redundancy
        pick = priority.masked_fill_(~available, -torch.inf).argmax().view(1)
        order.append(pick)
        available.scatter_(0, pick, False)
        best = torch.maximum(best, matches.index_select(0, pick)[0])
        redundancy = torch.maximum(redundancy, similarity.index_select(0, pick)[0])

    chosen = torch.cat(order)
    ranked = ids[chosen].masked_fill(~live, INVALID_PAGE_ID)
    coverage = matches[chosen].cummax(0).values @ w
    # Transfer only the compact ranking and its diagnostics for immutable Routes.
    rows = torch.stack((ranked.double(), scores[chosen], coverage)).cpu().tolist()
    page_ids, values, cumulative = rows
    routes = {}
    for k in BUDGETS:
        n = sum(pid >= 0 for pid in page_ids[:k])
        top = sorted(values[:n], reverse=True)
        masses = [math.exp(s - top[0]) for s in top]
        total = sum(masses)
        entropy = -sum(m / total * math.log(m / total) for m in masses if m)
        routes[k] = Route.from_raw(
            page_ids[:n], k=k, scores=values[:n], charged_physical_reads=n,
            coverage=cumulative[n - 1] if n else 0.0, entropy=entropy,
            margin=top[0] - top[1] if n >= 2 else 0.0, index_bytes=index_bytes,
            selector_name="coverage",
        )
    return routes


def _route_features(route: Route) -> dict[str, float]:
    pages = route.chronological_pages()
    return dict(margin=route.margin, entropy=route.entropy, coverage=route.coverage,
                page_dispersion=pstdev(pages) if pages else 0.0)


@torch.no_grad()
def budget_features(
    routes: Mapping[int, Route], page_vectors: Tensor, *, lexical_scores: Tensor | None = None,
) -> dict[str, float]:
    """Use all three coverage values and fixed-16 proposal/dispersion statistics.

    Lexical agreement is the fraction of selected pages with positive unigram
    overlap. Redundancy is the mean positive cosine over distinct page pairs.
    """
    route = routes[16]
    features = _route_features(route)
    features.update({f"coverage_{k}": routes[k].coverage for k in BUDGETS})
    ids = torch.tensor(route.chronological_pages(), device=page_vectors.device, dtype=torch.long)
    n = len(ids)
    if n > 1:
        sim = _similarity(page_vectors.index_select(0, ids))
        features["redundancy"] = float((sim.sum() - sim.trace()) / (n * (n - 1)))
    if lexical_scores is not None and n:
        features["lexical_agreement"] = float(lexical_scores[ids].gt(0).float().mean())
    return features


_FEATURES = (
    "score_gap", "margin", "entropy", "coverage", "coverage_8", "coverage_16",
    "coverage_32", "lexical_agreement", "redundancy", "session_dispersion", "page_dispersion",
)
_FORBIDDEN = ("gold", "recall", "evidence", "benchmark", "suite", "world", "correct")
_Input = Mapping[str, float] | Route
_Outcome = Mapping[int, float] | Sequence[float]


def _vector(features: _Input) -> list[float]:
    if isinstance(features, Route):
        features = _route_features(features)
    for key in features:
        if str(key).lower().startswith(_FORBIDDEN) or key not in _FEATURES:
            raise ValueError(f"forbidden budget feature {key!r}")
    row = [float(features.get(name, 0.0)) for name in _FEATURES]
    if not all(map(math.isfinite, row)):
        raise ValueError("budget features must be finite")
    return row


class AdaptiveBudgetController:
    """Fit three regularized logistic models to paired development reader outcomes.

    Supply measured time per K in a common unit. The default uses page counts as
    a cost proxy. An unfitted controller has equal priors for all three budgets.
    """

    def __init__(self, times: Mapping[int, float] | None = None):
        self.times = {k: float(k if times is None else times[k]) for k in BUDGETS}
        if any(not math.isfinite(t) or t < 0 for t in self.times.values()):
            raise ValueError("budget times must be finite and nonnegative")
        self.cost_lambda = 0.0
        self._coef = torch.zeros((len(_FEATURES) + 1, len(BUDGETS)), dtype=torch.float64)

    def fit(self, dev_features: Sequence[_Input], dev_outcomes: Sequence[_Outcome]) -> None:
        """Fit only on separate synthetic development scenes, one row per question.

        Outcome rows contain reader success in K=8,16,32 order or keyed by K.
        The model and calibration remain fixed during inference.
        """
        if not len(dev_features) or len(dev_features) != len(dev_outcomes):
            raise ValueError("expected nonempty paired development rows")
        x = torch.tensor([_vector(row) for row in dev_features], dtype=torch.float64)
        y = torch.tensor([[float(row[k]) for k in BUDGETS] if isinstance(row, Mapping)
                          else list(map(float, row)) for row in dev_outcomes], dtype=x.dtype)
        if y.shape != (len(x), 3) or not ((y >= 0) & (y <= 1)).all():
            raise ValueError("expected three success rates in [0, 1] per question")

        # Newton iterations with unit L2 regularization keep even all-success
        # or all-failure budgets finite. Fold standardization into the weights.
        mean, scale = x.mean(0), x.std(0, correction=0).clamp_min(1e-6)
        design = torch.cat([x.new_ones((len(x), 1)), (x - mean) / scale], dim=1)
        eye = torch.eye(design.size(1), dtype=x.dtype)
        coef = torch.zeros_like(self._coef)
        for beta, target in zip(coef.T, y.T):
            for _ in range(12):
                p = (design @ beta).sigmoid()
                gradient = design.T @ (p - target) + beta
                hessian = design.T @ (design * (p * (1 - p))[:, None]) + eye
                beta.sub_(torch.linalg.solve(hessian, gradient))
        coef[1:] /= scale[:, None]
        coef[0] -= mean @ coef[1:]
        self._coef = coef
        self.cost_lambda = 0.0

    def predict_proba(self, route: _Input) -> dict[int, float]:
        x = torch.tensor([1.0, *_vector(route)], dtype=self._coef.dtype)
        return dict(zip(BUDGETS, (x @ self._coef).sigmoid().tolist()))

    def _choose(self, probabilities: Mapping[int, float], cost: float) -> int:
        # max preserves first occurrence on ties, and BUDGETS is ascending.
        return max(BUDGETS, key=lambda k: probabilities[k] - cost * self.times[k])

    def choose_budget(self, route: _Input, *, cost_lambda: float | None = None) -> int:
        cost = self.cost_lambda if cost_lambda is None else cost_lambda
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("cost_lambda must be finite and nonnegative")
        return self._choose(self.predict_proba(route), cost)

    def calibrate_lambda(
        self, dev_features: Sequence[_Input], dev_outcomes: Sequence[_Outcome],
        target_mean_k: float = 16.0,
    ) -> float:
        """Fit the chooser and freeze the first feasible cost interval on development."""
        if not BUDGETS[0] <= target_mean_k <= BUDGETS[-1]:
            raise ValueError("target mean must be between 8 and 32")
        self.fit(dev_features, dev_outcomes)
        rows = [self.predict_proba(x) for x in dev_features]
        # Decisions change only at pairwise utility crossings. Check both ties
        # and open intervals, even if measured latency is nonmonotone in K.
        times = self.times
        crossings = {(p[a] - p[b]) / (times[a] - times[b]) for p in rows
                     for a, b in combinations(BUDGETS, 2) if times[a] != times[b]}
        points = [0.0] + sorted(c for c in crossings if c > 0)
        for left, right in zip(points, points[1:] + [points[-1] + 1]):
            for cost in (left, (left + right) / 2):
                if sum(self._choose(p, cost) for p in rows) <= target_mean_k * len(rows):
                    self.cost_lambda = cost
                    return cost
        raise ValueError("target mean is infeasible with the supplied budget times")


def shuffled_budget_control(
    chosen_ks: Sequence[int], lengths: Sequence[int], seed: int = 401,
) -> list[int]:
    """Permute assignments independently within each exact length stratum."""
    if len(chosen_ks) != len(lengths):
        raise ValueError("each budget requires a length")
    groups = defaultdict(list)
    for i, length in enumerate(lengths):
        groups[int(length)].append(i)
    rng = random.Random(seed)
    result = list(map(int, chosen_ks))
    for indices in groups.values():
        values = [result[i] for i in indices]
        rng.shuffle(values)
        for i, value in zip(indices, values):
            result[i] = value
    return result
