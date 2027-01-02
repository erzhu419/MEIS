"""Host-side grounding and eligibility for structured memory."""

from __future__ import annotations

from collections import defaultdict

from .contracts import ATMSGraphSpec, StructuredRecord


def compute_grounded_support(
    grounded_roots: set[str],
    proofs: dict[str, list[tuple[str, ...]]],
    revoked_nodes: set[str] | None = None,
) -> set[str]:
    """Compute the least fixed point of the unrevoked OR-of-AND proofs."""
    revoked = revoked_nodes or set()
    active = grounded_roots - revoked
    # Each clause counts down independently. A cycle can only start from a
    # grounded root, an empty clause, or an alternative proof outside the cycle.
    waiting: dict[str, list[tuple[str, int]]] = defaultdict(list)
    remaining: list[int] = []
    for node, clauses in proofs.items():
        if node in revoked or node in active:
            continue
        for clause in clauses:
            premises = set(clause)
            if not premises:
                active.add(node)
                break
            index = len(remaining)
            remaining.append(len(premises))
            for premise in premises:
                waiting[premise].append((node, index))

    pending = list(active)
    while pending:
        premise = pending.pop()
        for node, index in waiting.get(premise, ()):
            remaining[index] -= 1
            if remaining[index] == 0 and node not in active:
                active.add(node)
                pending.append(node)
    return active


def compute_impact_region(
    seeds: set[str],
    old_edges: set[tuple[str, str]],
    new_edges: set[tuple[str, str]],
) -> set[str]:
    """Include the seeds and all downstream nodes, even across deleted edges."""
    children: dict[str, list[str]] = defaultdict(list)
    for source, target in old_edges | new_edges:
        children[source].append(target)
    impacted = set(seeds)
    pending = list(seeds)
    while pending:
        source = pending.pop()
        for node in children.get(source, ()):
            if node not in impacted:
                impacted.add(node)
                pending.append(node)
    return impacted


def evaluate_graph_eligibility(spec: ATMSGraphSpec) -> tuple[set[str], dict[str, bool]]:
    """Return the grounded set and the eligibility of each declared node."""
    active = compute_grounded_support(
        set(spec.grounded_roots),
        {node: list(clauses) for node, clauses in spec.proofs.items()},
        set(spec.revoked_nodes),
    )
    return active, {node: node in active for node in spec.nodes}


def compute_record_eligibility(
    records: tuple[StructuredRecord, ...], graph: ATMSGraphSpec | None
) -> tuple[bool, ...]:
    """Resolve support in record order without consulting training labels."""
    if graph is None:
        return (True,) * len(records)
    _, eligible = evaluate_graph_eligibility(graph)
    return tuple(eligible.get(record.support_node, False) for record in records)
