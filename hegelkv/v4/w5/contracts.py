"""Public dispatch, physical read audits and paired evaluation for Wave 5."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
import math
import random
import re
from typing import Any

from hegelkv.v4.w4.contracts import (
    W4ByteAccounting,
    W4TimingStats,
    W4TraceRecord,
    assert_finite_json,
    assert_paired_geometry_inputs,
    file_or_dir_digest,
    gpu_identity,
    normalize_r6_payloads,
    paired_route_hash_rope_independent,
    prompt_hash,
    resolve_gsafe_cap,
    software_ref,
    strip_prompt_wrappers,
    survivor_hash,
)

__all__ = [
    "W4ByteAccounting", "W4TimingStats", "W4TraceRecord", "assert_finite_json",
    "assert_paired_geometry_inputs", "file_or_dir_digest", "gpu_identity",
    "normalize_r6_payloads", "paired_route_hash_rope_independent", "prompt_hash",
    "resolve_gsafe_cap", "software_ref", "strip_prompt_wrappers", "survivor_hash",
    "DEV_SEED", "CONFIRM_SEED", "PAGE_SIZE", "SINK_TOKENS", "LOCAL_WINDOW",
    "W5_SUPPORTED_LAYOUTS", "ABSTENTION_STATUSES", "BOOTSTRAP_RESAMPLES",
    "TypedDispatchDecision", "validate_dispatch_decision", "validate_public_selector_inputs",
    "validate_no_duplicate_reads", "validate_chronological_reads", "validate_eligible_reads",
    "validate_no_hidden_page_access", "validate_group_identity", "validate_archive_version",
    "validate_detached_scoring", "paired_bootstrap_ci", "cluster_bootstrap_ci",
    "exact_mcnemar_two_sided", "holm_adjust", "wilson_interval", "exact_clopper_pearson_interval",
]

DEV_SEED = 601
CONFIRM_SEED = 611
PAGE_SIZE = 64
SINK_TOKENS = 64
LOCAL_WINDOW = 512
W5_SUPPORTED_LAYOUTS = ("Gsafe", "D")
ABSTENTION_STATUSES = frozenset({
    "ambiguous", "revoked", "missing", "conflicting", "unauthorized", "unlinked",
})
BOOTSTRAP_RESAMPLES = 10000


@dataclass(frozen=True)
class TypedDispatchDecision:
    modality: str
    status: str
    selected_pages: tuple[int, ...]
    abstained: bool
    reason: str = ""
    fallback_used: bool = False
    fallback_cost_bytes: int = 0

    def __post_init__(self) -> None:
        # A caller's mutable list must not change a validated decision.
        object.__setattr__(self, "selected_pages", tuple(self.selected_pages))


def _check_page_ids(pages: Sequence[int]) -> None:
    if any(type(p) is not int or p < 0 for p in pages):
        raise ValueError("Physical page IDs must be non-negative integers")


def validate_dispatch_decision(
    decision: TypedDispatchDecision, *, allow_redacted_fallback: bool = False,
) -> None:
    if decision.modality not in ("structured_record", "ordinary_text"):
        raise ValueError(f"Unknown dispatch modality: {decision.modality}")
    if type(decision.abstained) is not bool or type(decision.fallback_used) is not bool:
        raise ValueError("Dispatch flags must be booleans")
    if type(decision.fallback_cost_bytes) is not int or decision.fallback_cost_bytes < 0:
        raise ValueError("Fallback cost must be a non-negative byte count")
    _check_page_ids(decision.selected_pages)
    if decision.status == "active":
        if decision.abstained or decision.fallback_used:
            raise ValueError("Active dispatch cannot abstain or use fallback")
        if decision.modality == "structured_record" and len(decision.selected_pages) != 1:
            raise ValueError("An active structured record requires exactly one page")
    elif decision.status in ABSTENTION_STATUSES:
        if not decision.abstained or decision.selected_pages or decision.fallback_used:
            raise ValueError("Abstention must select no pages and use no fallback")
    elif decision.status == "fallback_redacted":
        if allow_redacted_fallback is not True or not decision.fallback_used:
            raise ValueError("Redacted fallback requires explicit authorization and accounting")
    else:
        raise ValueError(f"Unknown dispatch status: {decision.status}")


_FORBIDDEN_SELECTOR_KEYS = frozenset({
    "suite", "split", "split_kind", "gold", "gold_answers", "gold_ids", "gold_page",
    "offsets", "needle_span", "directive_page", "directive_start", "directive_end",
    "item_index", "test_id", "exp_id", "label", "answer", "answer_ids", "stale",
    "stale_page", "gold_position", "stale_position", "item_id", "question_id",
    "suite_name", "split_name", "item_key",
})
_SCORING_FIELD = re.compile(r"(?:^|_)(?:gold|answers?|labels?|stale)(?:_|$)")


def _field_names(value: Any):
    """Include nested diagnostics and per-candidate records in the audit."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            if isinstance(key, str):
                # Treat goldPage and answer.ids like their snake_case spellings.
                key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
                yield re.sub(r"\W+", "_", key).casefold()
            yield from _field_names(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from _field_names(child)


def validate_public_selector_inputs(params: Mapping[str, Any]) -> None:
    for key in _field_names(params):
        if key in _FORBIDDEN_SELECTOR_KEYS or _SCORING_FIELD.search(key):
            raise ValueError(f"Forbidden selector input: {key}")


def validate_detached_scoring(selector_record: Mapping[str, Any]) -> None:
    for key in _field_names(selector_record):
        if _SCORING_FIELD.search(key):
            raise ValueError(f"Scoring field in selector record: {key}")


def validate_no_duplicate_reads(physical_read_ids: Sequence[int]) -> None:
    _check_page_ids(physical_read_ids)
    if len(set(physical_read_ids)) != len(physical_read_ids):
        raise ValueError("Duplicate physical read")


def validate_chronological_reads(physical_read_ids: Sequence[int]) -> None:
    _check_page_ids(physical_read_ids)
    if any(a >= b for a, b in pairwise(physical_read_ids)):
        raise ValueError("Physical reads must be strictly chronological")


def _eligible_page_ids(eligible_pages: Sequence[int]) -> set[int]:
    """Accept W4 eligibility masks without interpreting False and True as pages 0 and 1."""
    if hasattr(eligible_pages, "tolist"):
        eligible_pages = eligible_pages.tolist()
    if len(eligible_pages) and isinstance(next(iter(eligible_pages)), bool):
        if not all(isinstance(flag, bool) for flag in eligible_pages):
            raise ValueError("Cannot mix page IDs and eligibility flags")
        return {page for page, allowed in enumerate(eligible_pages) if allowed}
    _check_page_ids(eligible_pages)
    return set(eligible_pages)


def validate_eligible_reads(
    physical_read_ids: Sequence[int], eligible_pages: Sequence[int],
) -> None:
    _check_page_ids(physical_read_ids)
    if not set(physical_read_ids).issubset(_eligible_page_ids(eligible_pages)):
        raise ValueError("Ineligible physical read")


def validate_no_hidden_page_access(
    physical_read_ids: Sequence[int], visible_token_spans: Sequence[tuple[int, int]],
    page_size: int = PAGE_SIZE,
) -> None:
    """Require each complete physical page to lie in the union of half-open spans."""
    if type(page_size) is not int or page_size <= 0:
        raise ValueError("Page size must be a positive integer")
    _check_page_ids(physical_read_ids)
    runs: list[tuple[int, int]] = []
    for lo, hi in sorted(visible_token_spans):
        if type(lo) is not int or type(hi) is not int or not 0 <= lo < hi:
            raise ValueError("Invalid visible token span")
        if runs and lo <= runs[-1][1]:
            start, end = runs.pop()
            lo, hi = start, max(end, hi)
        runs.append((lo, hi))
    for page in physical_read_ids:
        start = page * page_size
        if not any(lo <= start and start + page_size <= hi for lo, hi in runs):
            raise ValueError(f"Physical read exposes hidden tokens on page {page}")


def validate_group_identity(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> None:
    if not rows or not keys:
        raise ValueError("Group identity requires rows and keys")
    for key in keys:
        expected = rows[0].get(key)
        if expected is None or (isinstance(expected, str) and not expected.strip()):
            raise ValueError(f"Missing group identity: {key}")
        if any(row.get(key) != expected for row in rows):
            raise ValueError(f"Mismatched group identity: {key}")


def validate_archive_version(expected: str, actual: str) -> None:
    if not isinstance(expected, str) or not expected.strip() or actual != expected:
        raise ValueError("Missing or mismatched archive version")


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")


def _bootstrap(
    units: list[tuple[float, int]], n_resamples: int, seed: int, alpha: float,
) -> dict[str, float]:
    """Percentile interval with linearly interpolated empirical quantiles."""
    _check_alpha(alpha)
    if not units or any(count <= 0 or not math.isfinite(total) for total, count in units):
        raise ValueError("Each bootstrap unit must contain finite observations")
    if type(n_resamples) is not int or n_resamples <= 0 or type(seed) is not int:
        raise ValueError("Expected a positive resample count and an integer seed")

    def mean(sample):
        return math.fsum(total for total, _ in sample) / sum(n for _, n in sample)

    rng = random.Random(seed)
    n = len(units)
    draws = sorted(mean(rng.choices(units, k=n)) for _ in range(n_resamples))

    def quantile(q):
        index = (n_resamples - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        weight = index - lo
        return (1 - weight) * draws[lo] + weight * draws[hi]

    return {
        "mean": mean(units), "lo": quantile(alpha / 2), "hi": quantile(1 - alpha / 2),
        "n": n, "seed": seed, "n_resamples": n_resamples,
    }


def paired_bootstrap_ci(
    diffs: Sequence[float], *, n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = CONFIRM_SEED, alpha: float = 0.05,
) -> dict[str, float]:
    """Resample complete paired differences. The reported n counts pairs."""
    return _bootstrap([(float(d), 1) for d in diffs], n_resamples, seed, alpha)


def cluster_bootstrap_ci(
    clusters: Mapping[Any, Sequence[float]], *, n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = CONFIRM_SEED, alpha: float = 0.05,
) -> dict[str, float]:
    """Resample whole clusters, weighting each item equally. The reported n counts clusters."""
    units = [(math.fsum(clusters[k]), len(clusters[k])) for k in sorted(clusters, key=repr)]
    return _bootstrap(units, n_resamples, seed, alpha)


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Double the smaller binomial tail, keeping the counts exact until division."""
    if type(b) is not int or type(c) is not int or min(b, c) < 0:
        raise ValueError("Discordant counts must be non-negative integers")
    if abs(b - c) <= 1:
        return 1.0
    n = b + c
    tail = term = 1
    for i in range(1, min(b, c) + 1):
        term = term * (n - i + 1) // i
        tail += term
    return tail / (1 << (n - 1))


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be in [0, 1]")
    n = len(p_values)
    adjusted = [0.0] * n
    maximum = 0.0
    for rank, index in enumerate(sorted(range(n), key=p_values.__getitem__)):
        maximum = max(maximum, (n - rank) * p_values[index])
        adjusted[index] = min(1.0, maximum)
    return adjusted


def _check_binomial(k: int, n: int) -> None:
    if type(k) is not int or type(n) is not int or n <= 0 or not 0 <= k <= n:
        raise ValueError("Expected integer counts with 0 <= k <= n and n > 0")


def wilson_interval(
    k: int, n: int, *, z: float = 1.959963984540054,
) -> tuple[float, float]:
    _check_binomial(k, n)
    if not math.isfinite(z * z) or z <= 0:
        raise ValueError("z must be finite and positive")
    p = k / n
    center = k + z * z / 2
    radius = z * math.sqrt(k * (1 - p) + z * z / 4)
    denom = n + z * z
    return (0.0 if k == 0 else (center - radius) / denom,
            1.0 if k == n else (center + radius) / denom)


def _binomial_lower(k: int, n: int, tail: float) -> float:
    """Invert I_p(k, n-k+1) = Pr[Binomial(n, p) >= k] for tail < 1/2."""
    if k == 0:
        return 0.0
    log_choose = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    # At p = k/n, k is a median. Within this bracket the PMF decreases above k.
    lo, hi = 0.0, k / n
    for _ in range(64):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        prob = term = math.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))
        for j in range(k, n):
            term *= (n - j) * p / ((j + 1) * (1 - p))
            if prob + term == prob:
                break
            prob += term
        if prob < tail:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def exact_clopper_pearson_interval(
    k: int, n: int, *, alpha: float = 0.05,
) -> tuple[float, float]:
    _check_binomial(k, n)
    _check_alpha(alpha)
    tail = alpha / 2
    try:
        from scipy.stats import beta
    except ImportError:
        return _binomial_lower(k, n, tail), 1.0 - _binomial_lower(n - k, n, tail)
    return (0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1)),
            1.0 if k == n else float(beta.isf(tail, k + 1, n - k)))
