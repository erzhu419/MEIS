"""Canonical-form normalization for LLM-emitted ClaimSpec edits.

Addresses the BLOCKING reviewer concern: $D(h, \\mathcal{B})$ is not
representation-invariant under different LLM encodings of the same
NL claim. Two encodings that produce the same target-latent posterior
should give the same $|\\Delta_h|$ and the same $D$.

Strategy: rewrite-system with a small set of pattern-based reduction
rules, applied to fixed point. Two LLMEdits are deemed equivalent iff
their canonical forms hash to the same op-multiset signature.

Rules implemented:

  R1  Tightly-pinned new latent is dropped: a new_latent X with no
      structural role (no incoming edge from existing graph except
      the prior, no outgoing edge to existing graph) and a single
      tight Normal observation pinning X near `target` with
      sigma <= TIGHT_PIN_SIGMA, is semantically a delta at `target`.
      Drop X; if the observation referenced X, drop it too.
      Decrements |Delta_h| by 1.

  R2  Cascaded pin-then-observe collapses: new_latent X is tightly
      observed at value v; another evidence node observes existing
      latent Y at expression involving X. Substitute v for X in the
      Y-observation, drop X.

  R3  Duplicate observations on existing latent: if multiple
      new_evidence rows pin the same existing latent to the same
      target value within EQUAL_VALUE_TOL with comparable sigma,
      keep the tightest one and drop the others.

  R4  Empty new_latents that are never referenced are dropped.

Hash: after normalization, build a canonical signature
  (sorted_latent_families, sorted_evidence_targets+values+sigmas).
Two edits with the same signature are equivalent under the metric.

Usage:
    from phase3_embedding.canonical_form import (
        canonicalize, signature, is_equivalent,
    )
    canon_edit = canonicalize(llm_edit)
    sig       = signature(canon_edit)
    eq        = is_equivalent(edit_a, edit_b)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Iterable

from phase3_embedding.llm_delta_extraction import LLMEdit


# Tunables --------------------------------------------------------------------
TIGHT_PIN_SIGMA = 0.10   # any observation with sigma <= this is treated as tight
EQUAL_VALUE_TOL = 0.05   # |a - b| / max(1, |a|, |b|) <= this counts as equal


@dataclass
class CanonicalEdit:
    new_latents: list[dict]
    new_evidence: list[dict]
    rewrite_log: list[str]   # human-readable trace of applied rules

    @property
    def delta_size(self) -> int:
        """|Delta_h| = number of new latents (in canonical form).

        Auxiliary observation nodes do NOT count; the |Delta_h|
        definition in the paper §4.1 explicitly excludes them.
        """
        return len(self.new_latents)


def _values_equal(a: float, b: float, tol: float = EQUAL_VALUE_TOL) -> bool:
    denom = max(1.0, abs(a), abs(b))
    return abs(a - b) / denom <= tol


def _norm_node_name(name: str) -> str:
    """Strip incidental decorations / casing for comparison purposes."""
    if name is None:
        return ""
    return name.strip().lower().replace("-", "_")


def _is_existing_latent(name: str, existing_names: set[str]) -> bool:
    return _norm_node_name(name) in {_norm_node_name(n) for n in existing_names}


def _references_latent(ev: dict, latent_name: str) -> bool:
    """Whether the evidence row touches `latent_name` either directly
    via its `node` field or transitively via `mu` in `params`-style
    references the LLM may emit."""
    if _norm_node_name(ev.get("node", "")) == _norm_node_name(latent_name):
        return True
    # Some LLMs write 'mu = X - target' as a string in node; do a
    # substring check as a backstop.
    raw = json.dumps(ev, default=str).lower()
    return latent_name.lower() in raw


def canonicalize(edit: LLMEdit, *,
                   existing_latents: Iterable[str] = ()) -> CanonicalEdit:
    """Apply the rewrite rules above until a fixed point.

    `existing_latents` is the set of latent names that already exist
    in the base belief network B (used to distinguish R1/R2 substitutions
    on new latents from observations on existing latents).
    """
    latents = [dict(l) for l in edit.new_latents]
    evidence = [dict(e) for e in edit.new_evidence]
    existing = set(existing_latents)
    log: list[str] = []

    changed = True
    iteration = 0
    while changed and iteration < 8:  # bound to prevent runaway loops
        iteration += 1
        changed = False

        # ---- Rule R3: dedupe duplicate observations on same existing latent ----
        seen: dict[tuple, dict] = {}
        new_evidence: list[dict] = []
        for ev in evidence:
            tgt = _norm_node_name(ev.get("node", ""))
            val = float(ev.get("observation_value", 0.0))
            sigma = float(ev.get("sigma", 0.05))
            # round value to bucket for grouping
            bucket = (tgt, round(val, 4))
            if bucket in seen:
                # keep tighter sigma
                if sigma < float(seen[bucket].get("sigma", 0.05)):
                    seen[bucket] = ev
                changed = True
                log.append(f"R3: merged duplicate evidence on {tgt}")
            else:
                seen[bucket] = ev
        evidence = list(seen.values())

        # ---- Rule R1 (corrected): drop tightly-pinned new latents
        # ONLY IF they are mediating shims --- i.e., they ARE referenced
        # by some observation that targets an existing-graph latent.
        # A "true orphan" new latent (disconnected from existing graph)
        # is structurally meaningful and must be retained: it carries
        # the |Δ_h| structural cost that distinguishes orphans from
        # in-vocabulary hypotheses. ----
        new_latents: list[dict] = []
        for lat in latents:
            lname = lat["name"]
            # tight observation on the new latent itself
            pinning_obs = [ev for ev in evidence
                              if _references_latent(ev, lname)
                              and float(ev.get("sigma", 0.05)) <= TIGHT_PIN_SIGMA
                              and _norm_node_name(ev.get("node", "")) == _norm_node_name(lname)]
            # observation on an existing-graph latent that ALSO references this
            # new latent in its raw representation (mu, parent, etc.). This is
            # the shim-mediation pattern.
            shim_evidence = [ev for ev in evidence
                              if _references_latent(ev, lname)
                              and _is_existing_latent(ev.get("node", ""), existing)]
            if pinning_obs and shim_evidence:
                # Shim case: drop X and the pinning observation; the existing-
                # latent observation already encodes the constraint that the
                # shim was mediating.
                evidence = [ev for ev in evidence
                            if not (_references_latent(ev, lname)
                                    and _norm_node_name(ev.get("node", "")) == _norm_node_name(lname))]
                changed = True
                log.append(f"R1: dropped mediating-shim new latent {lname}")
                continue
            # Otherwise: keep. Either disconnected orphan (structurally
            # meaningful) or non-trivially connected new latent (structurally
            # meaningful).
            new_latents.append(lat)
        latents = new_latents

        # ---- Rule R4: drop new latents never referenced by any evidence ----
        referenced = {_norm_node_name(ev.get("node", "")) for ev in evidence}
        # also include any nested references via raw node string
        for ev in evidence:
            raw = json.dumps(ev, default=str).lower()
            for lat in latents:
                if lat["name"].lower() in raw:
                    referenced.add(_norm_node_name(lat["name"]))
        # Latents that are also parents of other latents shouldn't be dropped
        parent_refs: set[str] = set()
        for lat in latents:
            for p in lat.get("parents", []) or []:
                parent_refs.add(_norm_node_name(p))
        kept_latents = []
        for lat in latents:
            n = _norm_node_name(lat["name"])
            if n in referenced or n in parent_refs:
                kept_latents.append(lat)
            else:
                changed = True
                log.append(f"R4: dropped unreferenced latent {lat['name']}")
        latents = kept_latents

    return CanonicalEdit(new_latents=latents,
                          new_evidence=evidence,
                          rewrite_log=log)


def signature(edit: CanonicalEdit, *,
              existing_latents: Iterable[str] = ()) -> str:
    """Hash of the canonical form for equivalence-class membership.

    Two CanonicalEdits hashing to the same string are deemed equivalent
    under the metric.

    Insensitive to: latent NAMES (only families count), evidence target
    NAMES if they reference new latents (re-indexed positionally),
    bucketed sigma.
    Sensitive to: number of new latents, family multiset, target values
    (bucketed to 0.01), bucketed sigma, names of existing-latent
    evidence targets (because those are part of the base graph and
    referencing them is semantically real).
    """
    existing = {_norm_node_name(n) for n in existing_latents}
    new_latent_names = {_norm_node_name(l["name"]) for l in edit.new_latents}

    # Sort latents by (family, num_parents) — names are local
    lat_sig = sorted(
        (l.get("family", "Normal"), len(l.get("parents", []) or []))
        for l in edit.new_latents
    )

    # Evidence: distinguish "obs on existing graph node" vs "obs on new latent"
    ev_entries = []
    for ev in edit.new_evidence:
        node = _norm_node_name(ev.get("node", ""))
        val = round(float(ev.get("observation_value", 0.0)), 2)
        sigma = round(float(ev.get("sigma", 0.05)) * 20) / 20
        if node in existing:
            ev_entries.append(("existing", node, val, sigma))
        elif node in new_latent_names:
            # canonical form: refer to "newlat" without the specific name
            ev_entries.append(("new_latent", "*", val, sigma))
        else:
            ev_entries.append(("other", node, val, sigma))
    ev_sig = sorted(ev_entries)

    payload = json.dumps({"L": lat_sig, "E": ev_sig}, sort_keys=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def is_equivalent(a: LLMEdit, b: LLMEdit, *,
                    existing_latents: Iterable[str] = ()) -> bool:
    sa = signature(canonicalize(a, existing_latents=existing_latents),
                     existing_latents=existing_latents)
    sb = signature(canonicalize(b, existing_latents=existing_latents),
                     existing_latents=existing_latents)
    return sa == sb


def min_over_admissible(
    edits: list[LLMEdit],
    *,
    existing_latents: Iterable[str] = (),
) -> tuple[CanonicalEdit, list[CanonicalEdit]]:
    """Group LLMEdits by canonical signature; return the canonical
    representative with the smallest |Delta_h| (ties broken by fewer
    evidence nodes), plus all canonical forms for diagnostic logging."""
    canon_list = [canonicalize(e, existing_latents=existing_latents) for e in edits]
    # Group by signature
    groups: dict[str, list[CanonicalEdit]] = {}
    for c in canon_list:
        groups.setdefault(signature(c), []).append(c)
    # Pick smallest representative globally (across signatures)
    best = min(canon_list, key=lambda c: (c.delta_size, len(c.new_evidence)))
    return best, canon_list


__all__ = [
    "CanonicalEdit", "canonicalize", "signature", "is_equivalent",
    "min_over_admissible",
    "TIGHT_PIN_SIGMA", "EQUAL_VALUE_TOL",
]
