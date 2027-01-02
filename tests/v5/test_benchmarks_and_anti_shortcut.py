"""Regime S falsifiers, paired interventions and offline LM staging tests."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import replace
from itertools import product

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer

from meis_v5.benchmarks.f1_binding import (
    generate_f1_eval_set, make_f1_isolated_access_sample, make_f1_sample,
    simultaneous_access_ceiling,
)
from meis_v5.benchmarks.f2_interference import CONDITIONS, MASK_ID, generate_f2_eval_set, make_f2_sample
from meis_v5.benchmarks.f3_atms_revision import (
    ABSTAIN_ID, generate_f3_eval_set, make_c3_capacity_sweep, make_f3_sample, phi_b,
)
from meis_v5.config import (
    ANS_ID, DOC_SEP_ID, EOS_ID, QUERY_SEP_ID, SPECIAL_TOKEN_IDS, ModelConfig, TrainConfig,
)
from meis_v5.data_mix import RegimeSDataMixer
from meis_v5.stage_lm_data import split_fineweb_documents, stage_from_documents, train_tokenizer


def _answer(sample):
    assert sample.input_ids[sample.answer_mask][0].item() == ANS_ID
    assert sample.input_ids[0, sample.memory.query_start_idx].item() == QUERY_SEP_ID
    return tuple(sample.target_ids[sample.answer_mask].tolist())


def _check_splits(suite, make):
    groups = []
    for split, prefix, size in (("train", "tr", 128), ("dev", "dv", 128), ("eval", "ev", 512)):
        ids = {make(seed=i, split=split).family_id for i in range(size)}
        assert len(ids) == size
        assert all(key.startswith(f"{suite}_{prefix}_") for key in ids)
        assert all(ids.isdisjoint(other) for other in groups)
        groups.append(ids)


def _check_records(records):
    headers, payloads = set(), set()
    for pos, r in enumerate(records):
        assert r.physical_pos == pos
        headers.update(r.header_token_ids)
        payloads.update(r.payload_token_ids)
    assert headers.isdisjoint(payloads)
    assert all(8 < token < 256 for token in headers)
    assert all(256 <= token < ModelConfig.tiny().vocab_size for token in payloads)


def _check_f1_directory(memory):
    records = memory.records
    _check_records(records)
    bindings = [records[i] for i in memory.pass1_candidate_indices if memory.eligible_mask[i]]
    terminals = [r for r, live in zip(records, memory.eligible_mask) if live and r.is_terminal_record]
    assert len(records) >= 24 and len(bindings) >= 8 and len(terminals) == 16
    assert all(r.is_binding_header and not r.is_terminal_record for r in bindings)
    assert sum(r.record_id in memory.valid_binding_ids for r in bindings) == 1
    return bindings, terminals


def test_f1_counterbalance_and_no_dag_shortcut():
    _check_splits("f1", make_f1_sample)
    cells, edges, slots, rank = Counter(), Counter(), Counter(), Counter()
    samples = generate_f1_eval_set("eval", 512, ModelConfig.tiny(), 501)
    assert len(samples) == 3 * 512
    for sample in samples:
        records, m = sample.memory.records, sample.meta
        assert sample.kind == "f1_binding"
        _check_f1_directory(sample.memory)
        assert all(len(r.payload_token_ids) == 4 for r in records)
        # Resolve from the public query and headers alone, including the deeper hops.
        start = sample.memory.query_start_idx
        query = tuple(sample.input_ids[0, start + 1:start + 4].tolist())
        root, = [r for r in records if r.header_token_ids[:3] == query]
        peers = sorted(r.header_token_ids[-1] for r in records if r.header_token_ids[:2] == query[:2])
        key = root.header_token_ids[-1]
        assert peers.index(key) ^ m["focal_role"] == m["binding_bit"]
        for _ in range(m["depth"] - 1):
            link, = [r for r in records if r.is_binding_header and r.header_token_ids[1] == key]
            key = link.header_token_ids[-1]
        terminal, = [r for r in records if r.is_terminal_record and r.header_token_ids[-1] == key]
        assert _answer(sample) == terminal.payload_token_ids
        assert sample.memory.valid_paths == ((root.record_id, terminal.record_id),)
        assert int(terminal.entity_id) == m["active_id"]
        if m["depth"] > 2 or m["layout"] != "std":
            continue
        other, = [r for r in records if r.entity_id == str(m["alternate_id"])]
        assert m["display_order"] == (terminal.physical_pos > other.physical_pos)
        assert m["active_more_recent"] == (terminal.epoch > other.epoch)
        cells[(m["binding_bit"], m["focal_role"], m["display_order"], m["role_swap"],
               m["active_more_recent"], m["scope_id"] - 16, m["depth"] - 1)] += 1
        edges[m["active_id"], m["alternate_id"]] += 1
        slots[terminal.physical_pos] += 1
        rank[terminal.payload_token_ids > other.payload_token_ids] += 1

    assert cells == Counter({cell: 4 for cell in product(range(2), repeat=7)})
    assert set(slots) == set(range(24))
    assert max(slots.values()) - min(slots.values()) == 1
    assert rank == {False: 256, True: 256}
    # Every edge has its reverse with the same weight. Every total order scores 50%.
    assert all(a != b and edges[b, a] == count for (a, b), count in edges.items())
    assert sum(count for (a, b), count in edges.items() if a < b) == 256
    assert {s.meta["depth"] for s in samples} == {1, 2, 3, 4}
    for std, reord in zip(samples[::3], samples[1::3]):
        assert std.family_id == reord.family_id and _answer(std) == _answer(reord)
        assert [r.record_id for r in std.memory.records] == [r.record_id for r in reversed(reord.memory.records)]
    for split in ("train", "dev"):
        assert {make_f1_sample(i, split=split).meta["depth"] for i in range(128)} == {1, 2}
        for depth in (3, 4):
            with pytest.raises(ValueError):
                make_f1_sample(split=split, depth=depth)


def test_f1_isolated_access_ceiling():
    assert simultaneous_access_ceiling() == 31 / 256 == 0.12109375
    assert simultaneous_access_ceiling(k=0) == 1 / 16
    assert simultaneous_access_ceiling(k=16) == 1
    indices, answers, symbols = Counter(), Counter(), Counter()
    for seed in range(4096):
        sample = make_f1_isolated_access_sample(seed, split="train", chunk_size=16)
        memory = sample.memory
        bindings, terminals = _check_f1_directory(memory)
        resolver, = [r for r in bindings if r.header_token_ids[0] == 32]
        assert memory.isolate_query_segment and all(memory.eligible_mask)
        assert torch.equal(sample.boundary_pos, torch.arange(sample.input_ids.size(1))[None] % 16)
        assert sample.input_ids[0, memory.query_start_idx:].tolist() == [QUERY_SEP_ID, 32, ANS_ID]
        assert sample.doc_ids[0, memory.query_start_idx - 1] != sample.doc_ids[0, memory.query_start_idx]
        j = int(resolver.binding_key)
        assert resolver.header_token_ids == (32, 16 + j)
        assert [r.header_token_ids for r in terminals] == [(16 + i,) for i in range(16)]
        assert _answer(sample) == terminals[j].payload_token_ids
        indices[j] += 1
        answers[_answer(sample)[0]] += 1
        symbols.update(r.payload_token_ids[0] for r in terminals)
    for counts, first, expected in ((indices, 0, 256), (answers, 256, 256), (symbols, 256, 4096)):
        assert set(counts) == set(range(first, first + 16))
        assert max(abs(n - expected) for n in counts.values()) < 5 * math.sqrt(expected)


def test_f2_m1_to_m7_invariants():
    _check_splits("f2", make_f2_sample)
    samples = generate_f2_eval_set("eval", 1, ModelConfig.tiny(), 501)
    assert tuple(s.meta["condition"] for s in samples) == CONDITIONS
    assert len({s.family_id for s in samples}) == len({_answer(s) for s in samples}) == 1
    for sample, size in zip(samples, (1, 2, 16, 16, 16, 16, 16)):
        records = sample.memory.records
        assert sample.kind == "f2_interference" and len(records) == size
        _check_records(records)
        assert sample.meta["end_to_end"] and "authorized_record_id" not in sample.meta
        key = sample.input_ids[0, sample.memory.query_start_idx + 2].item()
        target, = [r for r in records if r.header_token_ids[-1] == key]
        assert target.payload_token_ids == _answer(sample)
        assert sample.memory.valid_terminal_ids == (target.record_id,)
        if sample.meta["condition"] not in ("M3", "M5"):
            assert len({r.payload_token_ids for r in records}) == size
            assert all(len(r.payload_token_ids) == 4 and max(r.payload_token_ids) < 496 for r in records)
    _, _, m3, m4, m5, m6, m7 = samples
    controlled = make_f2_sample(501, split="eval", family_index=0, condition="M4", retrieval_controlled=True)
    assert controlled.meta["authorized_record_id"] == m4.memory.valid_terminal_ids[0]
    assert torch.equal(m4.input_ids, controlled.input_ids)
    assert m6.cf_preserves_answer and not m7.cf_preserves_answer
    assert m6.cf_memory.graph == m6.memory.graph
    old = {r.payload_token_ids for r in m4.memory.records}
    for sample in (m6, m7):
        assert sample.memory.records == m4.memory.records
        assert not torch.equal(sample.input_ids, sample.cf_input_ids)
        cf_target, = [r for r in sample.cf_memory.records if r.record_id in sample.cf_memory.valid_terminal_ids]
        assert cf_target.payload_token_ids == sample.meta["cf_answer_ids"]
        assert (cf_target.payload_token_ids == _answer(sample)) == sample.cf_preserves_answer
    assert len({r.payload_token_ids for r in m6.cf_memory.records}) == 16
    for filler, base, masked, fresh, swapped in zip(
        m3.memory.records, m4.memory.records, m5.memory.records, m6.cf_memory.records, m7.cf_memory.records
    ):
        assert filler.header_token_ids == base.header_token_ids == masked.header_token_ids == fresh.header_token_ids
        assert swapped.payload_token_ids == base.payload_token_ids
        if base.record_id in m4.memory.valid_terminal_ids:
            assert base == fresh == masked == filler
            assert swapped.binding_key != base.binding_key
        else:
            assert min(filler.payload_token_ids) >= 496 and MASK_ID not in filler.payload_token_ids
            assert masked.payload_token_ids == (MASK_ID,) * 4
            assert fresh.payload_token_ids not in old


def test_f3_atms_7step_circular_and_tiers():
    _check_splits("f3", make_f3_sample)
    # Expected *complete* active sets, including collateral roots and stale versions.
    expected = {
        "chain": ["ABC", ""],
        "alternative": ["ABCDE", "BCDE", "BCDE", "BE", "BE", ("A2", "B", "C", "E"), ("A2", "B", "C", "E")],
        "circular": ["ABC", "B"],
        "deleted_edge": ["AC", "A"],
        "version_replacement": ["C", ("C2",)],
        "conflicting_scopes": ["CX", "CX"],
        "same_payload": ["C", "X"],
        "aliasing": ["BC", "B"],
    }
    wanted = {(case, step): set(nodes) for case, steps in expected.items()
              for step, nodes in enumerate(steps, 1)}
    for seed in range(8):
        typed, learned = [generate_f3_eval_set("eval", 1, tier, ModelConfig.tiny(), seed)
                          for tier in ("typed", "learned")]
        by_case = {(s.meta["case"], s.meta["step"]): s for s in typed}
        assert by_case.keys() == wanted.keys()
        for sample, public in zip(typed, learned, strict=True):
            m, p = sample.memory, public.memory
            _check_records(m.records)
            assert torch.equal(sample.input_ids, public.input_ids)
            assert torch.equal(sample.target_ids, public.target_ids)
            assert m.records == p.records and m.graph is not None and p.graph is None
            active = wanted[sample.meta["case"], sample.meta["step"]]
            mask = tuple(r.support_node in active for r in m.records)
            assert mask == m.eligible_mask == tuple(r.is_valid_gt for r in p.records)
            assert p.eligible_mask == (True,) * len(p.records)
            assert {r.support_node for r in m.records} == set(m.graph.nodes)
            scope = str(sample.input_ids[0, -3].item())
            valid = [r for r in m.records if r.support_node in active and r.entity_id == "C" and r.scope_id == scope]
            assert m.valid_terminal_ids == tuple(r.record_id for r in valid)
            assert _answer(sample) == (valid[0].payload_token_ids if valid else (ABSTAIN_ID,))
        assert by_case["alternative", 1].memory.graph.proofs["C"] == (("A", "B"), ("D", "E"))
        assert by_case["circular", 2].memory.graph.proofs["C"] == (("A",), ("B", "C"))
        deleted = by_case["deleted_edge", 2].memory.graph
        assert ("A", "C") in deleted.old_edges and ("A", "C") not in deleted.new_edges
        for case in ("version_replacement", "conflicting_scopes", "same_payload"):
            a, b = by_case[case, 1], by_case[case, 2]
            assert a.memory.valid_terminal_ids != b.memory.valid_terminal_ids
            assert (_answer(a) == _answer(b)) == (case == "same_payload")
        a, b = by_case["aliasing", 1], by_case["aliasing", 2]
        assert phi_b(a) == phi_b(b) and _answer(a) != _answer(b)
        assert not torch.equal(a.input_ids, b.input_ids)
    for probe in make_c3_capacity_sweep([4, 16, 256], 16, 13, state_bits=128):
        n = len(probe.memory.records)
        assert probe.meta["N"] == n and probe.meta["info_bits"] == 4 * n
        assert probe.meta["chi"] == 4 * n / 128
        assert len({r.header_token_ids for r in probe.memory.records}) == n
    assert make_c3_capacity_sweep([7], 3, 1)[0].meta["info_bits"] == 7 * math.log2(3)


def test_data_mix_proportions_and_boundary_pos(tmp_path):
    cfg, train = ModelConfig.tiny(), TrainConfig()
    with pytest.raises(FileNotFoundError):
        RegimeSDataMixer(None, cfg, train, 42)
    mix = RegimeSDataMixer(None, cfg, train, 42, allow_synthetic_text_for_unit_test=True)
    counts = Counter()
    for step in range(256):
        sample = mix.next_sample(64, step)
        counts[sample.kind] += 1
        assert sample.input_ids.shape == sample.target_ids.shape == (1, 64)
        assert sample.doc_ids.shape == sample.boundary_pos.shape == (1, 64)
        assert torch.equal(sample.boundary_pos, torch.arange(64)[None] % cfg.chunk_size)
        if sample.kind != "text":
            assert _answer(sample)
        assert sample.input_ids.max() < cfg.vocab_size
    assert counts == {"text": 128, "f1_binding": 64, "f2_interference": 32, "f3_atms": 32}
    resumed = RegimeSDataMixer(None, cfg, train, 42, allow_synthetic_text_for_unit_test=True)
    assert torch.equal(resumed.next_sample(64, 255).input_ids, sample.input_ids)

    # A document continues across a batch boundary, then both kinds of separator
    # occur off the physical chunk grid.
    ids = list(range(10, 81)) + [DOC_SEP_ID, 201, 202, EOS_ID] + list(range(300, 400))
    for split in ("fineweb_train", "fineweb_val", "wikitext103_val"):
        np.asarray(ids, dtype="<u2").tofile(tmp_path / f"{split}.bin")
    train = replace(train, stage1_end_update=1, global_tokens_per_update=16384)
    real = RegimeSDataMixer(tmp_path, ModelConfig(), train, 501)
    for split in ("fineweb_val", "wikitext103_val"):
        first, second = real.get_val_text_batches(split, 64, 2)
        assert first.input_ids.tolist() == [ids[:64]]
        assert first.target_ids.tolist() == [ids[1:65]]
        assert first.boundary_pos.tolist() == [list(range(64))]
        assert second.boundary_pos.tolist() == [list(range(64))]
        assert second.doc_ids.tolist() == [[0] * 8 + [1] * 3 + [2] * 53]
        assert second.target_ids[0, 6:11].tolist() == [DOC_SEP_ID, -100, 202, EOS_ID, -100]
    offset = 0
    for step in range(16):
        length = 2048 if step < 8 else 4096
        sample = real.next_sample(length, step)
        assert sample.input_ids.shape == (1, length)
        if sample.kind == "text":
            assert sample.meta["offset"] == offset
            assert sample.input_ids[0, 0].item() == ids[offset % len(ids)]
            offset += length


def test_stage_lm_data_manifest_helper(tmp_path):
    train = "alpha beta gamma delta <doc_sep> " * 60
    held = "zzzzzyyyyy " * 32
    fineweb = [{"id": "held", "text": held}, {"id": "held", "text": "duplicate"},
               {"id": "train", "text": train}]
    assert list(split_fineweb_documents(fineweb)) == [("val", "held", held), ("train", "train", train)]
    wiki = ["wikipedia article " * 30]
    sizes = dict(train_tokens=80, val_tokens=18, wikitext_tokens=24, vocab_size=320)
    manifest = stage_from_documents(tmp_path, fineweb, wiki, **sizes)
    assert manifest == json.loads((tmp_path / "dataset_manifest.json").read_text())
    assert manifest["overlap"] == 0
    tokenizer = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    assert all(tokenizer.token_to_id(t) == i for t, i in SPECIAL_TOKEN_IDS.items())
    assert tokenizer.get_vocab() == train_tokenizer([train], 320).get_vocab()
    for name, entry in manifest["files"].items():
        assert entry["sha256"] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    for name, count, end in (("fineweb_train.bin", 80, DOC_SEP_ID),
                             ("fineweb_val.bin", 18, DOC_SEP_ID), ("wikitext103_val.bin", 24, EOS_ID)):
        values = np.fromfile(tmp_path / name, dtype="<u2")
        assert len(values) == manifest["files"][name]["tokens"] == count
        assert manifest["files"][name]["documents"] == 1
        assert values[-1] == end and end not in values[:-1]
    assert stage_from_documents(tmp_path, [], [], skip_existing=True, **sizes) == manifest
    path = tmp_path / "fineweb_train.bin"
    path.write_bytes(bytes(path.stat().st_size))
    assert stage_from_documents(tmp_path, fineweb, wiki, skip_existing=True, **sizes) == manifest
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["files"][path.name]["sha256"]
    with pytest.raises(RuntimeError, match="FineWeb"):
        stage_from_documents(tmp_path, [], wiki, **sizes)
    with pytest.raises(RuntimeError, match="WikiText"):
        stage_from_documents(tmp_path, fineweb, [], **sizes)
