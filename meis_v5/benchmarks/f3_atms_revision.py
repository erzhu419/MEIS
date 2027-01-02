"""Grounded revision trajectories and arbitrary-address C3 capacity probes."""

from __future__ import annotations

import math
import random
from collections.abc import Iterable

from meis_v5.config import ModelConfig
from meis_v5.contracts import ATMSGraphSpec, BatchSample, MemoryContext, StructuredRecord

from . import family, family_indices, make_sample

ABSTAIN_ID = 8
ROOT, PROOF, REVOKE, RESTORE, EDGE, DELETE, CONFIRM = range(9, 16)
F3_STEPS = {
    "chain": 2,
    "alternative": 7,
    "circular": 2,
    "deleted_edge": 2,
    "version_replacement": 2,
    "conflicting_scopes": 2,
    "same_payload": 2,
    "aliasing": 2,
}


def _grounded(graph: ATMSGraphSpec) -> set[str]:
    """Least fixed point from roots, recomputed from scratch after each update."""
    revoked = set(graph.revoked_nodes)
    live = set(graph.grounded_roots) - revoked
    while True:
        new = {
            node for node, clauses in graph.proofs.items()
            if node not in live and node not in revoked
            and any(live.issuperset(clause) for clause in clauses)
        }
        if not new:
            return live
        live.update(new)


def _graph(case: str, step: int) -> ATMSGraphSpec:
    roots = ("A",)
    proofs = {}
    revoked = ()
    deleted = ()
    if case == "chain":
        proofs = {"B": (("A",),), "C": (("B",),)}
        if step == 2:
            revoked = ("A",)
    elif case == "alternative":
        # Initial state, then revoke/confirm, revoke/confirm, restore/confirm.
        roots = ("A", "B", "D", "E")
        first = "A"
        if step >= 2:
            revoked = ("A",)
        if step >= 4:
            revoked += ("D",)
        if step >= 6:
            first = "A2"
            roots += (first,)
            deleted = (("A", "C"),)
        proofs = {"C": ((first, "B"), ("D", "E"))}
    elif case == "circular":
        roots = ("A", "B")
        proofs = {"C": (("A",), ("B", "C"))}
        if step == 2:
            revoked = ("A",)
    elif case == "deleted_edge":
        proofs = {"C": (("A",),) if step == 1 else ()}
        if step == 2:
            deleted = (("A", "C"),)
    elif case == "version_replacement":
        roots = ("C",)
        if step == 2:
            roots += ("C2",)
            revoked = ("C",)
    elif case == "conflicting_scopes":
        roots = ("C", "X")
    elif case == "same_payload":
        roots = ("C", "X")
        revoked = ("X",) if step == 1 else ("C",)
    elif case == "aliasing":
        # Identical directed edges and revocation, different clause partitions.
        roots = ("A", "B")
        revoked = ("A",)
        proofs = {"C": (("A",), ("B",)) if step == 1 else (("A", "B"),)}

    edges = tuple((src, dst) for dst, clauses in proofs.items()
                  for clause in clauses for src in clause)
    old = tuple(edge for edge in edges if edge[0] != "A2") + deleted
    return ATMSGraphSpec(roots + tuple(proofs), roots, proofs, revoked, old, edges)


def phi_b(sample: BatchSample) -> tuple:
    """Old interface retaining directed dependencies but losing AND-group IDs."""
    def project(header):
        return tuple(token for i, token in enumerate(header) if i < 2 or header[i - 2] != EDGE)

    return tuple((project(r.header_token_ids), r.payload_token_ids)
                 for r in sample.memory.records)


def make_f3_sample(
    seed: int = 0, *, split: str = "train", family_index: int | None = None,
    case: str | None = None, step: int | None = None, tier: str = "typed",
    seq_len: int | None = None, chunk_size: int = 64,
) -> BatchSample:
    """Build a matched snapshot. Steps are one-based and share a family's values."""
    if tier not in ("typed", "learned"):
        raise ValueError("tier must be typed or learned")
    family_id, rng = family("f3", split, seed, family_index)
    # Drawing both defaults unconditionally preserves replay by explicit case/step.
    default_case = rng.choice(tuple(F3_STEPS))
    if case is None:
        case = default_case
    if case not in F3_STEPS:
        raise ValueError(f"unknown F3 case: {case}")
    default_step = rng.randint(1, F3_STEPS[case])
    if step is None:
        step = default_step
    if not 1 <= step <= F3_STEPS[case]:
        raise ValueError(f"invalid step {step} for {case}")

    graph = _graph(case, step)
    live = _grounded(graph)
    # Use the same public names, record order and codes across revisions.
    names = ["A", "B", "C", "D", "E", "A2", "C2", "X"]
    node_id = dict(zip(names, rng.sample(range(32, 128), len(names))))
    code = dict(zip(names, rng.sample(range(256, 496), len(names))))
    if case == "same_payload":
        code["X"] = code["C"]
    scope, other_scope = rng.sample(range(16, 24), 2)
    group = rng.sample(range(128, 256), 2)
    rng.shuffle(names)
    query_scope = other_scope if case == "conflicting_scopes" and step == 2 else scope
    query = (query_scope, node_id["C"])
    if case == "alternative" and step in (3, 5, 7):
        query = (CONFIRM,) + query

    records = []
    for name in names:
        if name not in graph.nodes:
            continue
        entity = "C" if name == "X" else name[0]
        record_scope = other_scope if case == "conflicting_scopes" and name == "X" else scope
        epoch = 2 if name.endswith("2") else 1
        header = [record_scope, node_id[entity], node_id[name], 24 + epoch]
        if name in graph.grounded_roots:
            header.append(RESTORE if epoch == 2 else ROOT)
        else:
            header.append(PROOF)
            for index, clause in enumerate(graph.proofs[name]):
                for premise in clause:
                    header.extend((EDGE, node_id[premise], group[index]))
            for src, dst in graph.old_edges:
                if dst == name and (src, dst) not in graph.new_edges:
                    header.extend((DELETE, node_id[src]))
        if name in graph.revoked_nodes:
            header.append(REVOKE)
        records.append(StructuredRecord(
            record_id=name, role="terminal", canonical_role="value",
            scope_id=str(record_scope), entity_id=entity, relation="value", epoch=epoch,
            physical_pos=len(records), binding_key=name, header_token_ids=tuple(header),
            payload_token_ids=(code[name],), support_node=name, is_valid_gt=name in live,
            is_binding_header=True, is_terminal_record=True,
        ))

    targets = tuple(r.record_id for r in records if r.is_valid_gt
                    and r.entity_id == "C" and r.scope_id == str(query_scope))
    answer = (code[targets[0]],) if targets else (ABSTAIN_ID,)
    memory = MemoryContext(
        records=tuple(records), graph=graph if tier == "typed" else None,
        eligible_mask=(tuple(r.support_node in live for r in records) if tier == "typed"
                       else (True,) * len(records)),
        query_scope_id=str(query_scope) if tier == "typed" else None,
        query_entity_id="C" if tier == "typed" else None,
        valid_binding_ids=targets, valid_terminal_ids=targets,
        valid_paths=tuple((name, name) for name in targets),
    )
    return make_sample(
        "f3_atms", family_id, memory, query, answer, seq_len=seq_len, chunk_size=chunk_size,
        meta={"case": case, "step": step, "tier": tier, "supported": bool(targets)},
    )


def generate_f3_eval_set(
    split: str, n_families: int, tier: str, cfg: ModelConfig, seed: int,
) -> list[BatchSample]:
    """Keep every revision and aliasing contrast within its parent family."""
    return [
        make_f3_sample(seed, split=split, family_index=index, case=case, step=step,
                       tier=tier, chunk_size=cfg.chunk_size)
        for index in family_indices(split, n_families)
        for case, count in F3_STEPS.items()
        for step in range(1, count + 1)
    ]


def _digits(value: int, size: int, offset: int, radix: int) -> tuple[int, ...]:
    """Fixed-width public addresses or private symbols, including A > 240."""
    digits = []
    while True:
        value, digit = divmod(value, radix)
        digits.append(offset + digit)
        if size <= radix:
            return tuple(reversed(digits))
        size = (size + radix - 1) // radix


def make_c3_capacity_sweep(
    n_records_list: Iterable[int], alphabet_size: int, seed: int, *,
    state_bits: int | None = None,
) -> list[BatchSample]:
    """Draw N independent uniform symbols and query one uniformly random address."""
    if alphabet_size < 2 or (state_bits is not None and state_bits <= 0):
        raise ValueError("alphabet_size must be >= 2 and state_bits must be positive")
    sweep = []
    for n in n_records_list:
        if n < 1:
            raise ValueError("N must be positive")
        rng = random.Random(f"capacity:{seed}:{n}:{alphabet_size}")
        records = tuple(
            StructuredRecord(
                record_id=str(i), role="terminal", canonical_role="value",
                scope_id="0", entity_id=str(i), relation="value", epoch=1,
                physical_pos=i, binding_key=str(i), support_node=str(i),
                header_token_ids=_digits(i, n, 16, 240),
                payload_token_ids=_digits(rng.randrange(alphabet_size), alphabet_size, 256, 240),
                is_binding_header=True, is_terminal_record=True,
            )
            for i in range(n)
        )
        target = rng.choice(records)
        key = target.record_id
        memory = MemoryContext(
            records=records, valid_binding_ids=(key,), valid_terminal_ids=(key,),
            valid_paths=((key, key),), eligible_mask=(True,) * n,
        )
        info_bits = n * math.log2(alphabet_size)
        meta = {"case": "capacity", "N": n, "alphabet_size": alphabet_size, "info_bits": info_bits}
        if state_bits is not None:
            meta.update(state_bits=state_bits, chi=info_bits / state_bits)
        sweep.append(make_sample(
            "f3_atms", f"c3_{seed}_{n}_{alphabet_size}", memory,
            target.header_token_ids, target.payload_token_ids, meta=meta,
        ))
    return sweep
