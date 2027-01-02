"""Paired presentation interventions on the same public key-to-record map."""

from __future__ import annotations

from ..config import ModelConfig
from ..contracts import ATMSGraphSpec, BatchSample, MemoryContext, StructuredRecord
from . import draw_codes, family, family_indices, make_sample

CONDITIONS = tuple(f"M{i}" for i in range(1, 8))
MASK_ID = 511
_SLOTS = range(16)


def make_f2_sample(
    seed: int = 0,
    *,
    split: str = "train",
    condition: str = "M1",
    retrieval_controlled: bool = False,
    end_to_end: bool | None = None,
    seq_len: int | None = None,
    chunk_size: int = 64,
    family_index: int | None = None,
) -> BatchSample:
    """Vary the display while keeping the parent query and target fixed.

    Every displayed record is supported under its own binding key. The query
    selects one key, so a validity mask cannot reveal which record to read.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown F2 condition: {condition}")
    if end_to_end is None:
        end_to_end = not retrieval_controlled
    if end_to_end == retrieval_controlled:
        raise ValueError("Select exactly one of retrieval_controlled and end_to_end")

    family_id, rng = family("f2", split, seed, family_index)
    target, alternate = rng.sample(_SLOTS, 2)
    scope = rng.randrange(16, 32)
    entities = rng.sample(range(32, 64), 16)
    keys = rng.sample(range(64, 128), 16)
    query = (scope, keys[target])
    codes = draw_codes(rng, 31)
    payloads = codes[:16]
    display = tuple(_SLOTS)
    if condition == "M1":
        display = (target,)
    elif condition == "M2":
        display = tuple(sorted((target, alternate)))
    elif condition in ("M3", "M5"):
        for i in _SLOTS:
            if i != target:
                payloads[i] = (
                    (MASK_ID,) * 4
                    if condition == "M5"
                    else tuple(rng.randrange(496, MASK_ID) for _ in range(4))
                )

    def present() -> BatchSample:
        records = tuple(
            StructuredRecord(
                record_id=f"r{entities[i]}",
                role="terminal",
                canonical_role="terminal",
                scope_id=f"s{scope}",
                entity_id=f"e{entities[i]}",
                relation="value",
                epoch=0,
                physical_pos=pos,
                binding_key=f"k{keys[i]}",
                header_token_ids=(scope, entities[i], keys[i]),
                payload_token_ids=payloads[i],
                support_node=f"r{entities[i]}",
                is_binding_header=True,
                is_terminal_record=True,
            )
            for pos, i in enumerate(display)
        )
        roots = tuple(r.binding_key for r in records)
        graph = ATMSGraphSpec(
            nodes=roots + tuple(r.support_node for r in records),
            grounded_roots=roots,
            proofs={r.support_node: ((r.binding_key,),) for r in records},
        )
        authorized = next(r for r in records if r.header_token_ids[-1] == query[-1])
        rid = authorized.record_id
        memory = MemoryContext(
            records=records,
            graph=graph,
            valid_binding_ids=(rid,),
            valid_terminal_ids=(rid,),
            valid_paths=((rid, rid),),
            eligible_mask=(True,) * len(records),
        )
        meta = {
            "condition": condition,
            "retrieval_controlled": retrieval_controlled,
            "end_to_end": end_to_end,
        }
        if retrieval_controlled:
            meta["authorized_record_id"] = rid
        return make_sample(
            "f2_interference", family_id, memory, query, authorized.payload_token_ids,
            seq_len=seq_len, chunk_size=chunk_size, meta=meta,
        )

    sample = present()
    if condition in ("M6", "M7"):
        if condition == "M6":
            fresh = iter(codes[16:])
            for i in _SLOTS:
                if i != target:
                    payloads[i] = next(fresh)
        else:
            keys[target], keys[alternate] = keys[alternate], keys[target]
        twin = present()
        sample.cf_input_ids = twin.input_ids
        sample.cf_memory = twin.memory
        sample.cf_preserves_answer = condition == "M6"
        sample.meta = {**sample.meta, "cf_answer_ids": payloads[keys.index(query[-1])]}
    return sample


def generate_f2_eval_set(
    split: str, n_families: int, cfg: ModelConfig, seed: int, *,
    retrieval_controlled: bool = False,
) -> list[BatchSample]:
    """Return all seven paired conditions for each parent family."""
    return [
        make_f2_sample(
            seed, split=split, condition=condition, family_index=i, chunk_size=cfg.chunk_size,
            retrieval_controlled=retrieval_controlled,
        )
        for i in family_indices(split, n_families)
        for condition in CONDITIONS
    ]
