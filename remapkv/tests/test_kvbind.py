"""Offline development fixtures for CausalKVBind training, evaluation and readback."""

import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from remapkv import core
from remapkv.regime2 import kvbind_eval_gates as gates
from remapkv.regime2 import kvbind_router as kb
from remapkv.regime2 import kvbind_runner as runner
from remapkv.regime2 import nope_router_runner as stage
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2.rope_adapter import RopeAdapter, hash_prefix_kv
from remapkv.regime2.stage0a_runner import _load, _worlds


ROOT = Path(__file__).resolve().parents[2]
PILOTS = ROOT / "remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/scripts"
FROZEN = {
    "remapkv/core.py": "11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76",
    "remapkv/phase2_benchmark.py": "c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98",
    "remapkv/regime2/rope_adapter.py": "a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215",
    "remapkv/regime2/stage0a_benchmark.py": "c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18",
    "remapkv/regime2/stage0a_runner.py": "56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6",
}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1382)
        yield


@pytest.fixture
def tiny():
    tok = stage.TinyTokenizer()
    model, _, opts = _load("tiny", "cpu", torch.float32)
    model.resize_token_embeddings(tok.vocab_size, mean_resizing=False)
    return RopeAdapter(model, "oracle_evidence", **opts).eval(), tok


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def test_frozen_files_untouched():
    assert {name: _sha((ROOT / name).read_bytes()) for name in FROZEN} == FROZEN


@torch.no_grad()
def test_suffix_causality_all_arms():
    assert kb.ALL_ARMS == ("a4_wy", "a4_innov", "a2_gdn", "a3_residual", "slot_memory",
                           "query_blind", "c0_static", "a4_additive")
    writer = torch.randn(2, 89, 64)
    changed = torch.randn_like(writer)
    # Include cuts inside chunks, exactly on a boundary and at the partial tail.
    positions = dict(M_I=13, M_B=32, M_D=69, M_F=89)
    shared = set()
    for arm in kb.ALL_ARMS:
        torch.random.default_generator.manual_seed(99)
        router = kb.KVBindRouter(32, 16, arm, chunk_size=16).eval()
        shared.add(kb.shared_init_sha256(router))
        if arm == "a4_innov":
            router.stats.weight.fill_(.8)
        bound = router._bind(*router._streams(writer))
        cuts, latch = router.build_state_with_cuts(writer, positions, return_latch=True)
        assert latch is None
        state, alpha = router.build_state(writer)
        assert torch.equal(cuts["M_F"], state), arm
        assert (router.last_decay_tensor is None) == (arm != "a2_gdn")
        for name, pos in positions.items():
            if name == "M_F":
                continue
            mutated = torch.cat((writer[:, :pos], changed[:, pos:]), dim=1)
            other = router._bind(*router._streams(mutated))
            for a, b in zip(bound, other, strict=True):
                assert torch.equal(a[:, :pos], b[:, :pos]), (arm, name)
                assert not torch.equal(a[:, pos:], b[:, pos:])
            replay = router.build_state_with_cuts(mutated, positions)
            assert torch.equal(cuts[name], replay[name]), (arm, name)
            tail, rates = router.build_state(mutated)
            assert torch.equal(alpha[:, :pos], rates[:, :pos])
            assert torch.equal(tail, replay["M_F"])
    assert len(shared) == 1


def _backward(router, writer, archive, questions, gold, page_size, excluded, **scan_options):
    """Take a single update and retain gradients on both input streams and every parameter."""
    inputs = dict(writer=writer, archive=archive, **{f"q{i}": q for i, q in enumerate(questions)})
    inputs = {k: v.detach().clone().requires_grad_() for k, v in inputs.items()}
    state, alpha = router.build_state(inputs["writer"], **scan_options)
    addresses = router.encode_archive_addresses(inputs["archive"])
    outputs = [router.score_pages(inputs[f"q{i}"], state, addresses, page_size,
                                  archive.size(1) // page_size, excluded, return_query=True)
               for i in range(len(questions))]
    logits, queries = zip(*outputs)
    logits = torch.stack(logits, dim=1)
    loss = F.cross_entropy(logits.transpose(1, 2), gold) + .1 * alpha.mean()
    loss.backward()
    grads = {name: p.grad for name, p in {**inputs, **dict(router.named_parameters())}.items()
             if p.grad is not None}
    torch.optim.SGD(router.parameters(), lr=.001).step()
    return dict(state=state, alpha=alpha, logits=logits, query=torch.cat(queries), loss=loss), grads


def _compare(lhs, rhs):
    assert lhs.keys() == rhs.keys()
    for name in lhs:
        assert lhs[name].shape == rhs[name].shape, name
        assert (lhs[name] - rhs[name]).abs().max().item() < 1e-5, name


def test_gdn_gamma_one_matches_wy_forward_and_backward():
    wy = kb.KVBindRouter(32, 16, chunk_size=16)
    gdn = kb.KVBindRouter(32, 16, "a2_gdn", chunk_size=16, grad_checkpoint=True)
    kb.copy_shared_init(wy, gdn)
    writer = torch.randn(2, 67, 64)
    args = (writer, torch.randn(1, 64, 64), (torch.randn(1, 9, 64),), torch.tensor([[1], [2]]), 8, (5,))
    expected, grad = _backward(wy, *args)
    actual, actual_grad = _backward(gdn, *args, decay_override="one")
    _compare(expected, actual)
    _compare(grad, actual_grad)
    for name in ("writer", "q0", "gate_bias", "bind_qk.weight", "bind_kk.weight", "rel_pos_bias"):
        assert grad[name].abs().max() > 0
    assert torch.equal(gdn.last_decay_tensor, torch.ones(2, 67))
    assert not gdn.last_decay_tensor.requires_grad
    assert gdn.last_mean_alpha == actual["alpha"].detach().mean()
    with torch.no_grad():
        gdn.decay_bias.fill_(-7.)
    cuts, decay = gdn.build_state_with_cuts(writer, {"end": 67}, decay_override="init_bias", return_decay=True)
    state, _, native = gdn.build_state(writer, return_decay=True)
    assert torch.equal(decay, torch.tensor(9.5).sigmoid().expand_as(decay))
    assert native.max() < .1 and not torch.equal(state, cuts["end"])
    for router, override in ((wy, "one"), (gdn, "unknown")):
        with pytest.raises(ValueError):
            router.build_state(writer, decay_override=override)
        with pytest.raises(ValueError):
            router.build_state_with_cuts(writer, {}, decay_override=override)


def test_slot_memory_temperature_symmetry_and_ema_ref():
    slot = kb.KVBindRouter(16, 8, "slot_memory")
    write, read = slot.slot_write_log_scale, slot.slot_read_log_scale
    assert write is not read and write.requires_grad and read.requires_grad
    assert write.exp() == read.exp() == 8.
    torch.testing.assert_close(slot.K_slot @ slot.K_slot.mT, torch.eye(8))
    assert not slot.V_slot.any()
    K = torch.eye(8).expand(2, -1, -1)
    V = torch.randn_like(K)
    keys, values = (F.normalize(torch.randn(2, 13, 8), dim=-1) for _ in range(2))
    alpha = torch.rand(2, 13)
    state = torch.cat((K, K), dim=1)
    # Basis values expose the attention distribution directly.
    q = K[:, 0]
    result = slot._read_query(q, None, state, False)
    assert result[:, 0].min() > .9
    _, single = slot._write_slots(K, torch.zeros_like(V), q[:, None], q[:, None], torch.ones(2, 1))
    torch.testing.assert_close(single[..., 0], result)
    (result[:, 0].sum() + single[:, 0, 0].sum()).backward()
    assert write.grad.abs() > 0 and read.grad.abs() > 0
    for sw, sr in ((8, 8), (1, 64), (64, 1)):
        if sw != 8:
            with torch.no_grad():
                write.fill_(10. if sw == 64 else -10.)
                read.fill_(10. if sr == 64 else -10.)
        # Assignment always uses the chunk-start key. Only the EMA runs recursively.
        k_ref, v_ref = K, V
        for t in range(keys.size(1)):
            key, value = keys[:, t:t+1], values[:, t:t+1]
            w = (sw * (K * key).sum(-1)).softmax(-1) * alpha[:, t:t+1]
            k_ref = torch.lerp(k_ref, key, w[..., None])
            v_ref = torch.lerp(v_ref, value, w[..., None])
        k, v = slot._write_slots(K, V, keys, values, alpha)
        torch.testing.assert_close(k, F.normalize(k_ref, dim=-1))
        torch.testing.assert_close(v, v_ref)
        torch.testing.assert_close(slot._read_query(q, None, state, False), (sr * q).softmax(-1))
    wide = kb.KVBindRouter(16, 8, "slot_memory", n_slots=12)
    torch.testing.assert_close(wide.K_slot.norm(dim=1), torch.ones(12))


def test_a3_residual_aligned_init_and_zero_state():
    master = kb.KVBindRouter(32, 16)
    router = kb.KVBindRouter(32, 16, "a3_residual")
    assert torch.equal(router.res_up.weight, router.W_addr.weight.T)
    assert not torch.equal(router.W_addr.weight, master.W_addr.weight)
    kb.copy_shared_init(master, router)
    assert torch.equal(router.res_up.weight, master.W_addr.weight.T)
    assert router.res_up.weight.data_ptr() != router.W_addr.weight.data_ptr()
    assert router.W_addr.weight.data_ptr() != master.W_addr.weight.data_ptr()
    assert router.res_log_beta.exp() == 1.
    q, state = torch.randn(1, 7, 64), torch.randn(2, 16, 16)
    addr = router.encode_archive_addresses(torch.randn(1, 64, 64))
    zero = router.score_pages(q, state, addr, 8, 8, zero_state=True)
    assert torch.equal(zero[0], zero[1])
    logits = router.score_pages(q, state, addr, 8, 8)
    stats = router.last_a3_stats
    for key in ("beta", "pre_norm_ratio", "post_norm_ratio", "cosine_to_r"):
        assert torch.isfinite(stats[key]).all() and not stats[key].requires_grad
    assert stats["beta"] == 1.
    assert (stats["post_norm_ratio"] - 1.).abs().max() < .001
    F.cross_entropy(logits, torch.tensor([1, 2])).backward()
    for p in (router.res_up.weight, router.res_log_beta):
        assert torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    assert not router.W_addr.weight.requires_grad and not router.W_ent.weight.requires_grad


@torch.no_grad()
def test_a4_additive_matches_sequential_ref():
    wy = kb.KVBindRouter(32, 16, chunk_size=24, init_bias=8.)
    router = kb.KVBindRouter(32, 16, "a4_additive", chunk_size=24, init_bias=8.)
    kb.copy_shared_init(wy, router)
    assert kb.shared_init_sha256(router) == kb.shared_init_sha256(wy)
    assert router.state_dict().keys() == wy.state_dict().keys()
    # Coherent writes force an active projection before a differently directed tail.
    writer = torch.cat((torch.randn(2, 1, 64).expand(-1, 24, -1), torch.randn(2, 17, 64)), 1)
    state, alpha = router.build_state(writer)
    assert torch.equal(alpha, wy.build_state(writer)[1])
    keys, values = [core.signed_norm(x)[0] for x in router._bind(*router._streams(writer))]
    ref = torch.zeros_like(state).double()
    for i in range(writer.size(1)):
        ref += alpha[:, i, None, None].double() * values[:, i, :, None].double() * keys[:, i, None, :].double()
        if i == 23:
            assert (ref.norm(dim=(1, 2)) > 16).all()
        if i == 23 or i + 1 == writer.size(1):
            ref = core.frobenius_project(ref, 16.).float().double()
    torch.testing.assert_close(state, ref.float(), rtol=0., atol=1e-6)


def test_pilot_to_production_replay(tiny, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(PILOTS))
    import pilot_causal_kvbind_full as pilot

    reader, tok = tiny
    pair = stage.make_exchangeable_pair(tok, 512, "dev", 711, page_size=32, local_window=64)
    old_host, old_item = pilot.pilot._prefill(reader, tok, pair)
    host, item = runner._prefill(reader, tok, pair)
    assert hash_prefix_kv(old_host.prefix_kv) == hash_prefix_kv(host.prefix_kv)
    old_inputs = pilot._inputs(reader, old_item)
    inputs = runner._inputs(reader, item)
    torch.testing.assert_close(inputs, old_inputs, atol=0., rtol=0.)
    assert old_item.gold_pages == item.gold_pages
    scoring = (torch.tensor(item.gold_pages), reader.page_size, item.excluded_pages)
    for arm in ("a4_wy", "a4_innov", "a2_gdn", "query_blind", "c0_static"):
        old = pilot.CausalKVBindDualRouter(64, 16, arm, init_bias=-3.5)
        router = kb.KVBindRouter(64, 16, arm)
        router.load_state_dict(old.state_dict(), strict=True)
        before = stage._weights_sha(router)
        expected, grad = _backward(old, *old_inputs, *scoring)
        actual, actual_grad = _backward(router, *inputs, *scoring)
        _compare(expected, actual)
        _compare(grad, actual_grad)
        _compare(old.state_dict(), router.state_dict())
        assert before != stage._weights_sha(router)
    assert all(not p.requires_grad and p.grad is None for p in reader.backbone.parameters())


@pytest.mark.parametrize("make", [stage.make_exchangeable_pair, stage.make_crossed_quartet])
@torch.no_grad()
def test_redaction_isolation_and_controls(tiny, monkeypatch, make):
    reader, tok = tiny
    doc = make(tok, 512, "dev", 217, page_size=32, local_window=64)
    worlds = _worlds(doc) if isinstance(doc, bench.Pair) else doc.worlds
    codes = {worlds[0].prefix_ids[p:p+4] for p in doc.payload_positions}
    # Observe input IDs at the actual backbone boundary, including suffix prefills.
    observed = []
    capture = reader._capture

    def record(input_ids, *args, **kwargs):
        observed.append(tuple(input_ids[0].tolist()))
        return capture(input_ids, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(reader, "_capture", record)
        host, item = runner._prefill(reader, tok, doc)
    writer, archive, questions = runner._inputs(reader, item)
    h12, h0 = writer.chunk(2, -1)
    embed = reader.backbone.get_input_embeddings()
    assert torch.equal(h0, embed(item.writer_ids))
    neutral = list(worlds[0].prefix_ids)
    outside = torch.ones(512, dtype=torch.bool)
    for j, page in enumerate(item.excluded_pages):
        span = slice(page * 32, (page + 1) * 32)
        outside[span] = False
        neutral[span] = bench._fill(tok, 32, random.Random("v5.2/neutral"))[1]
        for stream in (h12, h0):
            assert not torch.equal(stream[0, span], stream[1 << j, span])
            for i in range(len(worlds)):
                assert torch.equal(stream[i, span], stream[i & (1 << j), span])
    assert torch.equal(writer[:, outside], writer[:1, outside].expand_as(writer[:, outside]))
    assert item.archive_ids[0].tolist() == neutral[:archive.size(1)]
    assert hash_prefix_kv(host.prefix_kv) == hash_prefix_kv(reader.prefill(torch.tensor([neutral])).prefix_kv)
    # Only the real, neutral decoder host is allowed to see archive codes.
    observed.remove(tuple(neutral))
    mask = bench._encode(tok, "0") * 4
    assert any(len(row) > max(doc.payload_positions) for row in observed)
    for row in observed:
        assert codes.isdisjoint(zip(row, row[1:], row[2:], row[3:]))
        if len(row) > max(doc.payload_positions):
            assert all(row[p:p+4] == mask for p in doc.payload_positions)
    for row in item.writer_ids.tolist():
        assert codes.isdisjoint(zip(row, row[1:], row[2:], row[3:]))
        assert all(tok.decode(row[p:p+4]) == "XXXX" for p in doc.payload_positions)

    for arm in kb.ALL_ARMS:
        router = kb.KVBindRouter(64, 16, arm, n_slots=4)
        account = kb.state_accounting(router)
        readable = {"slot_memory": 2 * 4 * 16, "c0_static": 0}.get(arm, 16**2)
        aux = 16**2 if arm == "a4_innov" else 0
        assert account["readable_scalars"] == readable
        assert account["aux_support_scalars"] == aux
        assert account["total_state_scalars"] == readable + aux
        if arm not in ("query_blind", "c0_static"):
            continue
        state, alpha = router.build_state(writer)
        addr = router.encode_archive_addresses(archive)
        options = (addr, reader.page_size, archive.size(1) // reader.page_size, item.excluded_pages)
        scores = router.score_pages(questions[0], state, *options)
        if arm == "query_blind":
            assert torch.equal(scores, router.score_pages(torch.full_like(questions[0], math.nan), state, *options))
        else:
            assert not state.any() and not alpha.any()
            flipped = router.score_pages(questions[0], state.flip(0), *options)
            assert torch.equal(scores, flipped)
            if isinstance(doc, bench.Pair):
                pred = scores.argmax(-1).tolist()
                gold, unrelated = zip(*item.gold_pages)
                metrics = stage._paired_metrics(pred, pred, flipped.argmax(-1).tolist(), pred, gold, unrelated)
                assert metrics["genuine_donor_redirect"] == metrics["paired"] == 0.


PANELS = ["--eval-pairs", "1", "--crossed-pairs", "1", "--eval-16k-pairs", "0", "--crossed-16k-pairs", "0"]


def _tiny_args(tmp_path, mode, arms, crossed=1):
    return ["--model-path", "tiny", "--device", "cpu", "--phase", "smoke", "--seed", "7",
            "--mode", mode, "--ckpt-dir", str(tmp_path / "weights"), "--arms", ",".join(arms),
            "--seq-len", "512", "--n-cache", "2", "--steps", "1", "--batch-size", "1",
            "--copy-steps", "1", "--val-pairs", "1", "--val-crossed", str(crossed),
            "--out-json", str(tmp_path / f"{mode}.json"), *PANELS]


def test_protocol_presets_and_panel_counts(tmp_path):
    base = ["--ckpt-dir", str(tmp_path), "--out-json", str(tmp_path / "unused.json")]
    for preset in ("stageC", "stageC_exch_only", "stageC_mech", "stageD_train", "stageD_eval"):
        # Parse only. No Stage C or Stage D documents are generated.
        extra = ["--unlock-sealed-test", "--confirmation-manifest", "freeze.json"] if preset == "stageD_eval" else []
        args = runner._arguments([*base, "--preset", preset, *extra])
        assert (args.seq_len, args.n_cache, args.steps, args.batch_size, args.copy_steps) == (4096, 800, 1200, 2, 60)
        assert args.arms == {"stageC_exch_only": ("a4_wy",), "stageC_mech": ("a4_wy", "a4_additive")}.get(
            preset, kb.PRIMARY_ARMS)
        assert args.val_pairs == 16 and args.val_crossed == (0 if preset == "stageC_exch_only" else 8)
        assert args.train_mix == ("exchangeable" if preset == "stageC_exch_only" else "mixed")
        assert args.eval_checkpoints == ("final,best" if preset == "stageC" else "final")
        assert args.gdn_decay_clamps == args.reader_diagnostics == (preset in ("stageC", "stageD_eval"))
        assert args.split == ("test" if preset == "stageD_eval" else "dev")
        if preset.startswith("stageD"):
            assert args.mode == preset.split("_")[1] and args.phase == "stageD_test"
            assert not args.calibrate_length_reader
        if args.mode != "train":
            counts = args.eval_pairs, args.crossed_pairs, args.eval_16k_pairs, args.crossed_16k_pairs
            assert counts == ((256, 128, 128, 64) if preset == "stageD_eval" else (128, 64, 64, 32))
    assert runner._arguments([*base, *PANELS[:-1], "65"]).crossed_16k_pairs == 65
    for flags in (PANELS[:-2], [*PANELS[:-1], "-1"], ["--preset", "stageC", "--steps", "42"],
                  ["--preset", "stageC_exch_only", "--val-crossed", "1"], ["--preset", "stageD_eval"],
                  ["--preset", "stageD_eval", "--unlock-sealed-test"],
                  ["--preset", "stageD_eval", "--unlock-sealed-test", "--confirmation-manifest", "freeze.json",
                   "--calibrate-length-reader"]):
        with pytest.raises(SystemExit):
            runner._arguments([*base, *flags])
    with pytest.raises(SystemExit):
        runner._arguments(["--preset", "stageD_eval", "--unlock-sealed-test",
                           "--confirmation-manifest", "freeze.json", *base[2:]])
    with pytest.raises(SystemExit):
        runner._arguments([*base, *PANELS, "--preset", "custom", "--mode", "eval", "--split", "test",
                           "--unlock-sealed-test", "--confirmation-manifest", "freeze.json"])
    with pytest.raises(SystemExit):
        runner._arguments([*base, *PANELS, "--mode", "eval", "--split", "test",
                           "--unlock-sealed-test", "--eval-checkpoints", "final,best"])


def test_paired_mechanism_control_and_cache_sentinels(tmp_path):
    arms = runner._preset("stageC_mech")["arms"]
    assert arms == ("a4_wy", "a4_additive")
    args = _tiny_args(tmp_path, "train_and_eval", arms)
    for sentinel in ("", "None"):
        assert runner._arguments([*args, "--cache-dir", sentinel]).cache_dir is None
    # Exercise the paired preset's arm list and seed namespace on short development panels.
    report = runner.main([*args, "--phase", "stageC_mech", "--reader-diagnostics"])
    for arm in arms:
        record = report["arms"][arm]
        assert record["shared_init_sha256"] == report["shared_init_sha256"]
        assert record["presentation_order_sha256"] == report["presentation_order_sha256"]
        assert record["trainable_params"] - record["effective_trainable_params"] == report["settings"]["d_state"] ** 2
    assert report["reader_diagnostics"]["4k"]["seq_len"] == 512
    assert report["model_weight_sha256"] == report["cache_key"]["model_weight_sha256"] == "tiny"
    assert report["copy_reader_sha256_before_eval"] == report["copy_reader_sha256_after_eval"]
    gates.verify_report(tmp_path / "train_and_eval.json")


def test_large_exact_quantiles_and_floor_fraction():
    n = 17_000_000
    values = torch.zeros(n)
    values[:n // 2] = 1
    stats = runner._gamma_stats([values])
    assert stats["q05"] == stats["q25"] == 0
    assert stats["q50"] == stats["decay_floor_hit_frac"] == stats["sat_one_frac"] == .5
    assert stats["q75"] == stats["q95"] == 1
    assert runner._distribution([5., 0., 2., 4.]) == pytest.approx(
        dict(n=4, min=0., max=5., mean=2.75, q10=.6, median=3., q90=4.7))


def test_model_weight_identity(tmp_path):
    model = tmp_path / "model"
    assert runner._model_weight_sha256(model) == runner._model_weight_sha256("tiny") == "tiny"
    model.mkdir()
    (model / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="weight"):
        runner._model_weight_sha256(model)
    weights = model / "model.safetensors"
    weights.write_bytes(b"abc")
    args = runner._arguments([*_tiny_args(tmp_path, "train", ["a4_wy"]), "--model-path", str(model)])
    before = runner._cache_key(args, stage.TinyTokenizer())
    assert before["model_weight_sha256"] == stage._sha(
        [("config.json", 2, _sha(b"{}")), ("model.safetensors", 3, _sha(b"abc"))])
    weights.write_bytes(b"abd")
    after = runner._cache_key(args, stage.TinyTokenizer())
    assert before["model_revision_sha256"] == after["model_revision_sha256"]
    assert before["model_weight_sha256"] != after["model_weight_sha256"]
    assert stage._sha(before) != stage._sha(after)


def _freeze_inputs(tmp_path):
    # Real serialized tensors and locked schedules, without training or opening any panels.
    backbone, tok, opts = _load("tiny", "cpu", torch.float32)
    reader = RopeAdapter(backbone, "oracle_evidence", **opts).eval()
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"synthetic backbone")
    dirs = []
    for seed in range(91, 96):
        directory = tmp_path / f"train_{seed}"
        dirs.append(directory)
        args = runner._arguments(["--preset", "stageD_train", "--seed", str(seed), "--model-path", str(model),
                                  "--ckpt-dir", str(directory), "--out-json", str(tmp_path / "unused.json")])
        key = runner._cache_key(args, tok)
        master = runner._new_router(args, reader, "a4_wy")
        copy = runner._new_copy(reader, opts)
        train = dict(training_settings=runner._training_settings(args), frozen_files_sha256=FROZEN,
                     implementation_sha256=runner._implementation_sha256(), cache_key=key,
                     cache_key_sha256=stage._sha(key), model_weight_sha256=key["model_weight_sha256"],
                     presentation_order_sha256=stage._sha(["order", seed]), copy_reader_lengths=[4096] * 60,
                     artifacts={}, arms={})
        for name, module in (("shared_init", master), ("copy_reader", copy.adapters)):
            entry = runner._save_weights(directory, name, module.state_dict())
            train["artifacts"][name] = entry
            for field in ("sha256", "file_sha256"):
                train[name + "_" + field] = entry[field]
        for arm in args.arms:
            router = runner._new_router(args, reader, arm)
            kb.copy_shared_init(master, router)
            entry = runner._save_weights(directory, "arm_" + arm + "_final", router.state_dict())
            final = dict(entry, step=args.steps, val_joint4=1., val_crossed_all3=1., val_ce=.01, mean_alpha=.01)
            train["arms"][arm] = dict(final=final, validation=[final], best=dict(final, diagnostic_only=True),
                                      shared_init_sha256=train["shared_init_sha256"],
                                      presentation_order_sha256=train["presentation_order_sha256"],
                                      gradients_finite=True, frozen_projections_immutable=True)
        runner._json(directory / "train_manifest.json", train)
    summary = tmp_path / "stageC.json"
    runner._json(summary, dict(stage="stageC", seeds=[82, 83, 84], verification=dict(passed=True),
                               gates={"stageC": {"passed": True}}))
    audit = tmp_path / "audit.md"
    audit.write_text("Synthetic audit verdict: PASS_P0_ZERO")
    auth = tmp_path / "authorization.json"
    runner._json(auth, dict(audit_report_path=audit.name, audit_report_sha256=_sha(audit.read_bytes()),
                            audit_verdict="PASS_P0_ZERO"))
    return SimpleNamespace(dirs=dirs, model=model, reader=reader, tok=tok, opts=opts, summary=summary,
                           auth=auth, audit=audit, path=tmp_path / "stageD_confirmation_manifest.json")


def test_freeze_before_sealed_dispatch(tmp_path, monkeypatch):
    f = _freeze_inputs(tmp_path)
    args = runner._arguments(["--preset", "stageD_eval", "--unlock-sealed-test", "--seed", "91",
                              "--ckpt-dir", str(f.dirs[0]), "--model-path", str(f.model),
                              "--confirmation-manifest", str(f.path), "--out-json", str(tmp_path / "out.json")])
    calls = []
    monkeypatch.setattr(runner, "_eval_panels", lambda *a: calls.append("intercepted"))

    def evaluate():
        return runner._evaluate(args, f.reader, f.tok, f.opts, runner._cache_key(args, f.tok),
                                FROZEN, runner._namespace_seeds(args), [])

    with pytest.raises(RuntimeError, match="confirmation"):
        evaluate()
    manifest = gates.main(["--freeze-stageD", "--ckpt-dirs", *map(str, f.dirs), "--stageC-summary", str(f.summary),
                           "--audit-authorization", str(f.auth), "--out-json", str(f.path)])
    assert set(manifest["seeds"]) == set(map(str, range(91, 96)))
    assert sum(len(s["final"]) for s in manifest["seeds"].values()) == 35
    assert manifest["stageC_summary_sha256"] == _sha(f.summary.read_bytes())
    assert manifest["audit_verdict_verified_in_report"] is True
    assert [manifest["seeds"][str(i)]["ckpt_dir"] for i in range(91, 96)] == list(map(str, f.dirs))
    assert gates._load_confirmation(f.path)[0] == manifest
    original = f.path.read_bytes()
    for field, value in (("stageC_gate_passed", False), ("audit_verdict", "FAIL_P0_FOUND"),
                         ("model_weight_sha256", "0" * 64), ("stageC_summary_sha256", "f" * 64),
                         ("implementation_sha256", {}), ("frozen_files_sha256", {})):
        runner._json(f.path, dict(manifest, **{field: value}))
        with pytest.raises(RuntimeError, match="confirmation"):
            evaluate()
    for seed, field in (("95", "missing"), ("94", "copy_reader_sha256"), ("95", "arm"),
                        ("95", "train_manifest_sha256"), ("91", "duplicate"),
                        ("91", "arm"), ("91", "train_manifest_sha256"), ("91", "shared_init_sha256"),
                        ("91", "copy_reader_file_sha256"), ("91", "copy_reader_sha256")):
        changed = json.loads(original)
        entry = changed["seeds"][seed]
        if field == "missing":
            del entry["final"]["slot_memory"]
        elif field == "duplicate":
            changed["seeds"] = dict.fromkeys(changed["seeds"], entry)
        elif field == "arm":
            entry["final"]["a4_wy"]["sha256"] = "f" * 64
        else:
            entry[field] = "f" * 64
        # Even a rewritten inventory checksum must not defeat the per-seed checks.
        changed["inventory_sha256"] = stage._sha(changed["seeds"])
        runner._json(f.path, changed)
        with pytest.raises(RuntimeError, match="confirmation"):
            evaluate()
    f.path.write_bytes(original)
    # Even on a partially mounted worker, all locally available manifests and current weights matter.
    f.dirs[1].rename(tmp_path / "unmounted_92")
    for path in (f.summary, f.auth, f.audit, f.dirs[0] / "train_manifest.json",
                 f.dirs[-1] / "train_manifest.json", f.dirs[0] / "arm_a4_wy_final.pt",
                 f.model / "model.safetensors"):
        data = path.read_bytes()
        path.write_bytes(data + b" ")
        with pytest.raises(RuntimeError):
            evaluate()
        path.write_bytes(data)
    assert not calls
    # A remote worker may only have the current shard and the two authorization files.
    for path in (*f.dirs[2:], f.audit):
        path.rename(path.with_suffix(".unmounted"))
    for value in (False, 1, None):
        changed = dict(manifest, audit_verdict_verified_in_report=value)
        if value is None:
            del changed["audit_verdict_verified_in_report"]
        runner._json(f.path, changed)
        with pytest.raises(RuntimeError, match="confirmation"):
            evaluate()
    f.path.write_bytes(original)
    report = evaluate()
    assert calls == ["intercepted"] and report["confirmation_manifest_sha256"] == _sha(original)


def test_freeze_requires_distinct_seed_inventories(tmp_path):
    f = _freeze_inputs(tmp_path)
    manifest = gates.build_confirmation_manifest(f.dirs, f.summary, f.auth, f.path)
    # With no local paths, each individual digest must still be unique across all seeds.
    for entry in manifest["seeds"].values():
        del entry["ckpt_dir"]
    manifest["inventory_sha256"] = stage._sha(manifest["seeds"])
    runner._json(f.path, manifest)
    assert gates._load_confirmation(f.path)[0] == manifest
    portable = f.path.read_bytes()
    fields = [("train_manifest_sha256",), ("shared_init_sha256",), ("copy_reader_sha256",)]
    fields.extend(("final", arm, digest) for arm in runner.PRIMARY_ARMS for digest in ("sha256", "file_sha256"))
    for keys in fields:
        changed = json.loads(portable)
        src, dst = changed["seeds"]["91"], changed["seeds"]["95"]
        for key in keys[:-1]:
            src, dst = src[key], dst[key]
        dst[keys[-1]] = src[keys[-1]]
        changed["inventory_sha256"] = stage._sha(changed["seeds"])
        runner._json(f.path, changed)
        with pytest.raises(AssertionError, match="duplicate"):
            gates._load_confirmation(f.path)

    # Duplicate real reader weights with consistent tensor, file and manifest hashes.
    src, dst = f.dirs[:2]
    (dst / "copy_reader.pt").write_bytes((src / "copy_reader.pt").read_bytes())
    train = json.loads((dst / "train_manifest.json").read_bytes())
    entry = json.loads((src / "train_manifest.json").read_bytes())["artifacts"]["copy_reader"]
    train["artifacts"]["copy_reader"] = entry
    for field in ("sha256", "file_sha256"):
        train["copy_reader_" + field] = entry[field]
    runner._json(dst / "train_manifest.json", train)
    with pytest.raises(AssertionError, match="duplicate"):
        gates.build_confirmation_manifest(f.dirs, f.summary, f.auth, tmp_path / "duplicate.json")


def test_freeze_rejects_contradictory_audit_text(tmp_path):
    f = _freeze_inputs(tmp_path)
    manifest = gates.build_confirmation_manifest(f.dirs, f.summary, f.auth, f.path)
    auth = json.loads(f.auth.read_bytes())
    for verdict in ("Undecided", "FAIL_P0_FOUND", "PASS_P0_ZERO\nFAIL_P0_FOUND"):
        f.audit.write_text(verdict)
        auth["audit_report_sha256"] = manifest["audit_report_sha256"] = _sha(f.audit.read_bytes())
        runner._json(f.auth, auth)
        manifest["audit_authorization_sha256"] = _sha(f.auth.read_bytes())
        runner._json(f.path, manifest)
        with pytest.raises(AssertionError, match="audit report"):
            gates.build_confirmation_manifest(f.dirs, f.summary, f.auth, tmp_path / "unauthorized.json")
        with pytest.raises(AssertionError, match="audit report"):
            gates._load_confirmation(f.path)


def test_freeze_builder_rejects_incomplete_or_modified_inputs(tmp_path):
    f = _freeze_inputs(tmp_path)

    def build(dirs=f.dirs):
        gates.build_confirmation_manifest(dirs, f.summary, f.auth, f.path)

    with pytest.raises(AssertionError, match="five"):
        build(f.dirs[:-1])
    with pytest.raises(AssertionError, match="duplicate"):
        build([f.dirs[0]] * 5)
    for path, keys, value in ((f.summary, ("gates", "stageC", "passed"), False),
                              (f.auth, ("audit_verdict",), "FAIL_P0_FOUND"),
                              (f.auth, ("audit_report_sha256",), "0" * 64),
                              (f.dirs[0] / "train_manifest.json", ("training_settings", "lr"), .05),
                              (f.dirs[0] / "train_manifest.json", ("training_settings", "eval_pairs"), 256),
                              (f.dirs[1] / "train_manifest.json", ("implementation_sha256",), {}),
                              (f.dirs[2] / "train_manifest.json", ("frozen_files_sha256",), {})):
        original = path.read_bytes()
        data = target = json.loads(original)
        for key in keys[:-1]:
            target = target[key]
        target[keys[-1]] = value
        runner._json(path, data)
        with pytest.raises(AssertionError):
            build()
        path.write_bytes(original)
    weights = f.dirs[0] / "copy_reader.pt"
    torch.save({"altered": torch.ones(2)}, weights)
    with pytest.raises(AssertionError, match="file SHA-256"):
        build()
    path = f.dirs[0] / "train_manifest.json"
    train = json.loads(path.read_bytes())
    train["artifacts"]["copy_reader"]["file_sha256"] = train["copy_reader_file_sha256"] = _sha(weights.read_bytes())
    runner._json(path, train)
    with pytest.raises(AssertionError, match="tensor SHA-256"):
        build()
    assert not f.path.exists()


def test_fail_closed_guards_and_phase_disjointness(tmp_path, monkeypatch):
    assert runner.verify_frozen_files() == FROZEN
    with monkeypatch.context() as patch:
        patch.setitem(runner.FROZEN_FILE_SHA256, "remapkv/core.py", "0" * 64)
        with pytest.raises(RuntimeError):
            runner.verify_frozen_files()
    for mode in ("train", "train_and_eval", "eval"):
        unlock = ["--unlock-sealed-test"] if mode != "eval" else []
        with pytest.raises(SystemExit):
            runner._arguments([*_tiny_args(tmp_path, mode, ["a4_wy"]), "--split", "test", *unlock])
    seen = set()
    for phase in ("stageC_dev", "stageC_exch_only", "stageC_mech", "stageD_test", "smoke"):
        for seed in (82, 83, 84, 91, 92, 93, 94, 95):
            for ns in stage._NAMESPACES:
                fresh = runner.phase_namespace_seed(phase, seed, ns)
                digest = hashlib.sha256(f"kvbind_v1/{phase}/{seed}/{ns}".encode()).digest()
                assert fresh == int.from_bytes(digest[:8], "big") >> 1
                assert fresh != stage.namespace_seed(seed, ns) and fresh not in seen
                seen.add(fresh)

    training = [*_tiny_args(tmp_path, "train", ["a4_wy"], 0), "--train-mix", "exchangeable",
                "--cache-dir", str(tmp_path / "cache")]
    trained = runner.main(training)
    assert trained["validation_cache"]["crossed"] == trained["cache"]["crossed"] == 0
    assert trained["checkpoint_selection"] == ["val_joint4", "-val_ce"]
    val = trained["arms"]["a4_wy"]["validation"][-1]
    assert all(val[k] is None for k in ("val_crossed_both", "val_crossed_all3", "val_crossed_ce"))
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_train", lambda *a, **kw: pytest.fail("resume retrained a completed arm"))
        runner.main([*training, "--resume"])

    # A cache hit must verify all three layers before accepting any tensor.
    cache, = (tmp_path / "cache").glob("*.pt")
    args = runner._arguments(training)
    key = runner._cache_key(args, stage.TinyTokenizer())
    assert {"model_path", "model_revision_sha256", "generator_sha256", "tokenizer_sha256",
            "feature_builder_sha256", "phase", "seed", "seq_len", "n_cache", "train_mix",
            "val_pairs", "val_crossed"} <= key.keys()
    report = {"cache_key": key}
    runner._cache(args, None, None, {}, report)
    assert report["cache_hit"]
    original = cache.read_bytes()
    for corrupt in ("key", "manifest", "tensor"):
        cache.write_bytes(original)
        payload = torch.load(cache, weights_only=True)
        if corrupt == "key":
            payload["key"]["phase"] = "different"
            payload["digest"] = stage._sha([payload["key"], payload["metadata"]])
        elif corrupt == "manifest":
            payload["metadata"]["cache_sha256"] = "0" * 64
        else:
            payload["train"][0]["writer_ids"][0, 0] += 1
        torch.save(payload, cache)
        with pytest.raises(ValueError, match="cache"):
            runner._cache(args, None, None, {}, report)
    cache.write_bytes(original)

    path = tmp_path / "weights/arm_a4_wy_final.pt"
    state = torch.load(path, weights_only=True)
    state["gate_bias"] += 1.
    evaluation = [*_tiny_args(tmp_path, "eval", ["a4_wy"], 0), "--train-mix", "exchangeable"]
    # Alter a checkpoint only after it has been verified and loaded.
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_eval_panels", lambda *a, **kw: torch.save(state, path))
        with pytest.raises(RuntimeError, match="SHA-256"):
            runner.main(evaluation)
    with pytest.raises(RuntimeError, match="SHA-256"):
        runner.main(evaluation)
    with pytest.raises(RuntimeError):
        runner.main([*training, "--resume"])
    # A valid file digest cannot substitute for the saved tensor identity.
    manifest_path = path.with_name("train_manifest.json")
    manifest = json.loads(manifest_path.read_bytes())
    for ck in ("final", "best"):
        manifest["arms"]["a4_wy"][ck]["file_sha256"] = _sha(path.read_bytes())
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="tensor SHA-256"):
        runner.main(evaluation)
    assert not (tmp_path / "eval.json").exists()


def test_partial_resume_requires_identical_features(tmp_path, monkeypatch):
    argv = _tiny_args(tmp_path, "train", ["a4_wy", "a4_additive"])
    train = runner._train
    started = []

    def interrupted(args, router, *rest):
        started.append(router.arm)
        if router.arm == "a4_additive" and len(started) == 2:
            raise InterruptedError("simulated interruption")
        return train(args, router, *rest)

    monkeypatch.setattr(runner, "_train", interrupted)
    with pytest.raises(InterruptedError):
        runner.main(argv)
    path = tmp_path / "weights/train_manifest.json"
    before = path.read_bytes()
    assert list(json.loads(before)["arms"]) == ["a4_wy"]
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_features_sha256", lambda items: "0" * 64)
        with pytest.raises(RuntimeError, match="resume cache"):
            runner.main([*argv, "--resume"])
    assert path.read_bytes() == before
    finished = runner.main([*argv, "--resume"])
    assert started == ["a4_wy", "a4_additive", "a4_additive"]
    assert finished["arms"]["a4_wy"] == json.loads(before)["arms"]["a4_wy"]


def test_separate_calibrated_reader(tmp_path, monkeypatch):
    # Keep the actual optimizer schedule but substitute short train documents
    # for the expensive long prefills. Track the lengths requested by the CLI.
    pair = stage._pair
    lengths = []

    def short_pair(args, reader, tok, length, split, seed, index):
        assert split == "train"
        lengths.append(length)
        return pair(args, reader, tok, 512, split, seed, index)

    monkeypatch.setattr(stage, "_pair", short_pair)
    report = runner.main([*_tiny_args(tmp_path, "train_and_eval", ["a4_wy"]),
                          "--calibrate-length-reader", "--reader-diagnostics"])
    assert lengths == [512] + [4096] * 30 + [16384] * 30
    assert len(report["length_calibrated_copy_reader_losses"]) == 60
    assert (tmp_path / "weights/length_calibrated_copy_reader.pt").is_file()
    diagnostic = report["length_calibrated_copy_gen"]
    assert diagnostic["diagnostic_only"] and diagnostic["reader_sha256"] != report["copy_reader_sha256"]
    assert diagnostic["reader_diagnostics"]["4k"]["n"] == report["reader_diagnostics"]["4k"]["n"] == 8
    primary = report["arms"]["a4_wy"]
    for name, metric in (("eval_4k", "joint4"), ("crossed_4k", "crossed_all3_quartet")):
        assert "copy_gen_" + metric in primary[name] and metric in diagnostic[name]
        assert diagnostic[name]["checkpoint_sha256"] == primary["final"]["sha256"]
    gates.verify_report(tmp_path / "train_and_eval.json")


def test_exact_long_decay_intervals():
    # Exercise the long-document geometry without a quadratic CPU model prefill.
    tok = stage.TinyTokenizer()
    gamma = torch.linspace(.9999, 1., 16384).expand(4, -1).clone()
    gamma[0, -1] = 0.
    for make in (stage.make_exchangeable_pair, stage.make_crossed_quartet):
        doc = make(tok, 16384, "dev", 1043, page_size=64, local_window=512)
        if isinstance(doc, bench.Pair):
            c = doc.control_doc
            spans = dict(init_to_query=(c.initial_span[1], 16384), directive_to_query=(c.directive_end, 16384))
            first, stop = (max(c.archive_record_pages) + 1) * 64, c.init_page * 64
        else:
            a, b = sorted(doc.directive_pages)
            spans = dict(init_to_query=((doc.init_page + 1) * 64, 16384),
                         directive_to_query=((b + 1) * 64, 16384), upd1_to_upd2=((a + 1) * 64, b * 64))
            first, stop = (max(doc.payload_positions) // 64 + 1) * 64, doc.init_page * 64
        if first < stop:
            spans["filler_pre_init"] = first, stop
        spans["filler_post_dir"] = spans["directive_to_query"]
        actual = runner._decay_intervals(doc, gamma[:2] if isinstance(doc, bench.Pair) else gamma)
        assert actual.keys() == spans.keys()
        for key, (start, end) in spans.items():
            cost = -math.fsum(math.log(max(g, 1e-12)) for g in gamma[0, start:end].tolist())
            assert actual[key]["D"][0] == pytest.approx(cost, abs=1e-12)
            assert actual[key]["R"][0] == pytest.approx(math.exp(-cost), rel=1e-12)


def test_reader_digit_margins_and_late_pages(monkeypatch):
    tok = stage.TinyTokenizer()
    tok.eos_token_id = 1
    pair = stage.make_exchangeable_pair(tok, 16384, "dev", 1043, page_size=64, local_window=512)
    answers = {p: a for _, _, p, a in runner._gold_requests(pair, tok)}
    reader = SimpleNamespace(page_size=64, local_window=512)
    host = SimpleNamespace(writer_hidden=torch.empty(1, 16384, 0))

    def teacher(reader, host, q, answer, page, excluded):
        logits = torch.zeros(4, tok.vocab_size)
        logits[range(4), list(answer)] = 3.
        logits[3, tok.eos_token_id] = 8.
        logits[3, ord(".")] = 6.
        logits[3, ord("0") if answer[-1] != ord("0") else ord("1")] = 4.
        return logits

    def decode(endpoint, intervention, q, page):
        return answers[page] if page < 108 else answers[page][:-1] + (tok.eos_token_id,)

    monkeypatch.setattr(runner, "_teacher", teacher)
    requests = {}
    runner._inspect_reader(requests, reader, "copy", pair, tok, host, "dev", (), decode, runner._digit_candidates(tok))
    summary = runner._reader_summary(requests, 16384)
    assert sum(q["n"] for q in summary["quartiles"].values()) == summary["n"] == 3
    assert summary["page_108"]["<108"]["forced_gold_accuracy"] == 1.
    assert summary["page_108"][">=108"]["forced_gold_accuracy"] == 0.
    assert summary["first_wrong_digit"]["4"] == summary["errors"] > 0
    assert summary["mean_digit4_margin_vs_eos"] == -5.
    assert summary["mean_digit4_margin_vs_punct"] == -3.
    assert summary["mean_digit4_margin_vs_top_other_digit"] == -1.
    prob = math.exp(3) / (tok.vocab_size - 1 + math.exp(3))
    last = math.exp(3) / (tok.vocab_size - 4 + sum(math.exp(x) for x in (3, 4, 6, 8)))
    assert summary["mean_digit_probs"] == pytest.approx([prob, prob, prob, last])


def test_seed_statistics_and_gate_boundaries():
    for n, critical in ((3, 4.302652729696142), (5, 2.776445)):
        sample = gates._stats(list(range(n)))
        mean, std = (n - 1) / 2, math.sqrt(n * (n + 1) / 12)
        assert sample["mean"] == mean and sample["std"] == pytest.approx(std)
        radius = critical * std / math.sqrt(n)
        assert sample["ci95"] == pytest.approx([mean - radius, mean + radius], abs=1e-12)
    assert gates._stats([1., None, 1.])["mean"] is None

    def uniform(value):
        return gates._stats([value] * 5)

    metrics = ("route_paired", "route_unrelated_ctrl", "route_unrelated_rev", "route_joint4",
               "crossed_both_targets_quartet", "crossed_all3_quartet", "route_genuine_donor_redirect",
               "copy_gen_rerouted_rebind_retain", "copy_gen_joint4", "copy_gen_crossed_all3_quartet")
    stats, diffs = {}, {}
    for arm, score in (("a4_wy", 1.), ("a2_gdn", .92), ("a3_residual", .90), ("slot_memory", .88)):
        stats[arm] = {length: {k: uniform(score) for k in metrics} for length in ("4k", "16k")}
        diffs[arm] = {length: {k: uniform(1 - score) for k in metrics} for length in ("4k", "16k")}
    assert all(g["passed"] for g in gates._decision("stageD", stats, diffs, {"ok": True}).values())
    stats["a4_wy"]["16k"]["copy_gen_joint4"] = uniform(.69)
    diffs["a2_gdn"]["4k"]["route_joint4"] = uniform(-.03)
    outcome = gates._decision("stageD", stats, diffs, {"ok": True})
    assert outcome["D1"]["passed"] and not outcome["D2"]["passed"] and not outcome["D3"]["passed"]
    assert outcome["D3"]["superiority"]["passed"] and not outcome["D3"]["noninferiority"]["passed"]
    stats["a4_wy"]["16k"]["route_paired"]["ci95"][0] = .85
    assert not gates._decision("stageD", stats, diffs, {"ok": True})["D1"]["passed"]


def test_end_to_end_train_eval_and_gates_roundtrip(tmp_path, monkeypatch):
    splits = []
    generate = stage._make_document

    def track(tok, length, split, *args, **kwargs):
        assert split != "test"
        splits.append(split)
        return generate(tok, length, split, *args, **kwargs)

    monkeypatch.setattr(stage, "_make_document", track)
    runner.main(_tiny_args(tmp_path, "train", kb.ALL_ARMS))
    assert set(splits) == {"train", "dev"}
    splits.clear()
    directory = tmp_path / "weights"
    manifest = json.loads((directory / "train_manifest.json").read_bytes())
    assert set(manifest["arms"]) == set(kb.ALL_ARMS)
    static = manifest["arms"]["c0_static"]
    assert static["trainable_params"] == static["effective_trainable_params"]
    assert manifest["frozen_files_sha256"] == FROZEN and len(manifest["copy_reader_losses"]) == 1
    assert manifest["arms"]["a2_gdn"]["decay_history"][0]["step"] == 1
    assert not list(tmp_path.rglob("cache*.pt"))
    entries = [*manifest["artifacts"].values(), *(v["final"] for v in manifest["arms"].values())]
    for entry in entries:
        path = directory / entry["file"]
        assert _sha(path.read_bytes()) == entry["file_sha256"]
        weights = torch.load(path, weights_only=True, map_location="cpu")
        digest = hashlib.sha256()
        for name, tensor in sorted(weights.items()):
            digest.update(name.encode())
            digest.update(tensor.reshape(-1).contiguous().view(torch.uint8).numpy())
        assert digest.hexdigest() == entry["sha256"]

    def snapshot():
        return {p.name: _sha(p.read_bytes()) for p in directory.iterdir() if p.is_file()}

    before = snapshot()
    teacher = runner._teacher
    calls = []

    def count_teacher(reader, host, q, answer, page, excluded):
        calls.append((hash_prefix_kv(host.prefix_kv), q, page))
        return teacher(reader, host, q, answer, page, excluded)

    monkeypatch.setattr(runner, "_teacher", count_teacher)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a, **kw: pytest.fail("evaluation updated weights"))
    runner.main([*_tiny_args(tmp_path, "eval", kb.ALL_ARMS), "--split", "dev",
                 "--eval-checkpoints", "final,best", "--gdn-decay-clamps", "--reader-diagnostics"])
    assert set(splits) == {"dev"} and snapshot() == before
    path = tmp_path / "eval.json"
    report = json.loads(path.read_bytes())
    assert report["prefix_kv_immutable"] is True
    assert report["copy_reader_sha256_before_eval"] == report["copy_reader_sha256_after_eval"] == manifest[
        "copy_reader_sha256"]
    ledger = tmp_path / report["examples"]
    blob = ledger.read_bytes()
    raw = gzip.decompress(blob)
    assert blob == gzip.compress(raw, mtime=0)
    assert report["examples_gz_sha256"] == _sha(blob) and report["examples_sha256"] == _sha(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    assert report["example_count"] == len(rows) == 4 * len(kb.ALL_ARMS) + 4
    for row in rows:
        arm, ck = row["arm"], row["checkpoint"]
        run = report["arms"][arm]
        panel = ("best_" if ck == "best" else "") + ("eval_4k" if row["kind"] == "pair" else "crossed_4k")
        cell = run[panel]
        assert cell["prefix_kv_immutable"] is True
        assert cell["checkpoint"] == ck and cell.get("diagnostic_only", False) == (ck == "best")
        assert row["checkpoint_sha256"] == cell["checkpoint_sha256"] == run[ck]["sha256"]
        if row["kind"] == "pair":
            bal = cell["balanced_routing"]
            hits = sum(p == g for p, g in zip(row["p_nat"], row["gold_pages"], strict=True))
            hits += row["p_unrel"].count(row["unrelated_gold_page"])
            assert bal["accuracy"] == hits / 4 and bal["checkpoint"] == ck
            assert bal["checkpoint_sha256"] == row["checkpoint_sha256"]
        if arm.startswith("a2_gdn"):
            telemetry = cell["gdn_decay_telemetry"]
            assert {"q05", "q25", "q50", "q75", "q95", "sat_one_frac"} <= telemetry["gamma"].keys()
            if arm == "a2_gdn_clamp_one":
                assert telemetry["gamma"]["sat_one_frac"] == 1.
                for interval in telemetry["intervals"].values():
                    assert interval["D"]["max"] == 0. and interval["R"]["min"] == 1.
            if arm == "a2_gdn_clamp_init":
                assert telemetry["gamma"]["mean"] == torch.tensor(9.5).sigmoid().item()

    reader = report["reader_diagnostics"]["4k"]
    # A pair has two target pages and one unrelated page. A quartet has 2+2+1.
    assert len(reader["requests"]) == len(set(calls)) == len(calls) == 8
    assert len(reader["mean_digit_probs"]) == 4
    for request in reader["requests"]:
        assert all(0 <= p <= 1 for p in request["digit_probs"])
        assert request["query_distance_pages"] == request["n_remote"] - request["gold_page"]
        assert request["forced_gold_exact"] == (request["first_wrong_digit"] is None)
        for target in ("punct", "top_other_digit"):
            assert math.isfinite(request["digit4_margin_vs_" + target])

    out = tmp_path / "summary.json"
    gates.main(["--stage", "stageC", "--jsons", str(path), "--out-json", str(out)])
    summary = json.loads(out.read_bytes())
    assert summary["verification"]["passed"] and summary["verification"]["unique_documents"] == 2
    assert not summary["gates"]["stageC"]["passed"]  # A valid smoke ledger cannot authorize Stage D.
    with pytest.raises(AssertionError):
        gates.verify_report(path, "stageD")
    with pytest.raises(AssertionError, match="overlap"):
        gates.evaluate("stageC", [path], reference_s81_dir=tmp_path)
    other = tmp_path / "other.json"
    other_ledger = tmp_path / "other_examples.jsonl.gz"
    # Use the second seed's real RNG stream, keeping the duplicated document hashes.
    settings = dict(report["settings"], seed=8)
    namespaces = runner._namespace_seeds(SimpleNamespace(**settings))
    duplicate = []
    for r in rows:
        name = "eval_4k" if r["kind"] == "pair" else "crossed_4k"
        relabeled = dict(r, seed=random.Random(namespaces[name]).getrandbits(63))
        if r["kind"] == "pair":
            relabeled["rebind_seed"] = random.Random(namespaces["rebind/512"]).getrandbits(63)
        duplicate.append(json.dumps(relabeled) + "\n")
    _write_synthetic_ledger(other, dict(report, settings=settings, namespace_seeds=namespaces),
                            "".join(duplicate).encode())
    with pytest.raises(AssertionError, match="overlap"):
        gates.evaluate("stageC", [path, other])
    # Keep document identities consistent across all arms and recompute both ledger hashes.
    for field, value, reason in (("excluded_pages", [14], "pages"),
                                 ("fresh_answer_ids", None, "fresh answer")):
        edited = []
        for r in rows:
            if r["kind"] == "pair":
                r = dict(r, **{field: value if value is not None else r["answer_ids"][::-1]})
            edited.append(json.dumps(r) + "\n")
        _write_synthetic_ledger(other, dict(report), "".join(edited).encode())
        with pytest.raises(AssertionError, match=reason):
            gates.verify_report(other)
    # Rehash a changed prediction while retaining the original rates. Hash
    # verification alone cannot detect this inconsistency.
    row = next(r for r in rows if r["kind"] == "pair")
    row["p_nat"][0] = row["gold_pages"][int(row["p_nat"][0] == row["gold_pages"][0])]
    edited = "".join(json.dumps(r) + "\n" for r in rows).encode()
    compressed = gzip.compress(edited, mtime=0)
    other_ledger.write_bytes(compressed)
    other.write_text(json.dumps(dict(report, examples=other_ledger.name, examples_sha256=_sha(edited),
                                     examples_gz_sha256=_sha(compressed))))
    with pytest.raises(AssertionError):
        gates.verify_report(other)
    # A changed summary is detected even though both ledger hashes still match.
    report["arms"]["a4_wy"]["best_eval_4k"]["balanced_routing"]["accuracy"] += .01
    path.write_text(json.dumps(report))
    with pytest.raises(AssertionError):
        gates.verify_report(path)
    report["examples_sha256"] = "0" * 64
    path.write_text(json.dumps(report))
    with pytest.raises(AssertionError, match="examples_sha256"):
        gates.verify_report(path)


def _synthetic_outcome(crossed, arm, other, miss=False):
    """Small artificial codebook. No benchmark generator or model is involved."""
    def tokens(pages):
        return [[p % 10] * 4 for p in pages]

    blind = arm == "query_blind"
    if crossed:
        gold = [[1, 3, other], [2, 3, other], [1, 4, other], [2, 4, other]]
        pages = [[1] * 3] * 4 if blind else [gold[0]] * 4 if arm == "c0_static" else gold
        pred = [tokens(w) for w in pages]
        row = dict(kind="crossed", entities=["A", "B", "C"], excluded_pages=[9, 10],
                   gold_pages=gold, answer_ids=[tokens(w) for w in gold], p_nat=pages,
                   gen_token_ids=dict(copy=pred, frozen=pred))
        scores = runner._crossed_scores(pages, gold)
        generated = runner._crossed_scores(pred, row["answer_ids"])
        scores.update(p0_eq_p1_rate=float(blind), p0_eq_p1_eq_p2_rate=float(blind))
    else:
        nat = [1, 1] if miss or arm == "c0_static" else [1, 2]
        unrel = nat if blind else [other, other]
        fresh = tokens([p + 5 for p in nat])
        pred = dict(gen_nat=tokens(nat), gen_swap=tokens(nat[::-1]), gen_zero=tokens([1, 1]),
                    gen_unrel=tokens(unrel), gen_fresh_fixed=fresh, gen_fresh_rerouted=fresh)
        cuts = ("M_I", "M_B", "M_D", "M_F")
        row = dict(kind="pair", entities=["A", "B"], excluded_pages=[9], init_target_first=True,
                   gold_pages=[1, 2], answer_ids=tokens([1, 2]), fresh_answer_ids=tokens([6, 7]),
                   unrelated_gold_page=other, unrelated_answer_ids=tokens([other])[0],
                   p_nat=nat, p_zero=[1, 1], p_swap=nat[::-1], p_unrel=unrel, p_fresh_rerouted=nat,
                   p_U_cuts=dict.fromkeys(cuts, unrel), m_U_cuts=dict.fromkeys(cuts, [1., 1.]),
                   read_norm=[1., 1.], gen_token_ids=dict(copy=pred, frozen=pred),
                   prefix_sha256="a" * 64, fresh_prefix_sha256="b" * 64)
        routing = stage._paired_metrics(nat, row["p_zero"], nat[::-1], unrel, row["gold_pages"], [other] * 2)
        scores = {"route_" + k: v for k, v in routing.items()}
        scores.update(mean_read_norm=1., route_rerouted_rebind_paired=routing["paired"],
                      route_rebind_page_change_rate=0., M_I_A_first=int(blind), M_I_A_second=int(not blind),
                      p_nat_eq_p_unrel_w0=int(blind), p_nat_eq_p_unrel_w1=int(blind), p_nat_eq_p_unrel_rate=int(blind))
        generated = stage._paired_metrics(pred["gen_nat"], pred["gen_zero"], pred["gen_swap"], pred["gen_unrel"],
                                          row["answer_ids"], [row["unrelated_answer_ids"]] * 2)
        generated.update(fixed_page_rebind_paired=generated["paired"], rerouted_rebind_paired=generated["paired"])
    for endpoint in ("copy_gen", "frozen_gen"):
        scores.update({f"{endpoint}_{k}": v for k, v in generated.items()})
    return dict(row, metrics=dict(scores, mean_alpha=.01))


def _write_synthetic_ledger(path, report, raw):
    ledger = path.with_name(path.stem + "_examples.jsonl.gz")
    compressed = gzip.compress(raw, compresslevel=1, mtime=0)
    ledger.write_bytes(compressed)
    report.update(examples=ledger.name, examples_sha256=_sha(raw), examples_gz_sha256=_sha(compressed),
                  example_count=raw.count(b"\n"))
    path.write_text(json.dumps(report, default=str))


def _synthetic_study_seed(directory, study, seed, confirmation):
    path = directory / f"s{seed}.json"
    flags = ["--preset", "stageC"] if study == "stageC" else [
        "--preset", "stageD_eval", "--unlock-sealed-test", "--confirmation-manifest", str(confirmation)]
    checkpoint_dir = directory / f"train_{seed}"
    args = runner._arguments([*flags, "--seed", str(seed), "--model-path", str(directory / "model"),
                              "--ckpt-dir", str(checkpoint_dir), "--out-json", str(path)])
    seeds = runner._namespace_seeds(args)
    if study == "stageD":
        raw = (checkpoint_dir / "train_manifest.json").read_bytes()
        report = json.loads(raw)
        report.update(train_manifest_sha256=_sha(raw), confirmation_manifest_sha256=_sha(confirmation.read_bytes()))
    else:
        cache = runner._cache_key(args, stage.TinyTokenizer())
        cache.update(model_weight_sha256=stage._sha("model"), model_revision_sha256=stage._sha("revision"))
        report = dict(training_settings=runner._training_settings(args), frozen_files_sha256=FROZEN,
                      implementation_sha256=runner._implementation_sha256(), cache_key=cache,
                      cache_key_sha256=stage._sha(cache), model_weight_sha256=cache["model_weight_sha256"],
                      train_manifest_sha256=stage._sha(seed), copy_reader_lengths=[4096] * 60, arms={}, artifacts={})
        for name in ("shared_init", "copy_reader"):
            digest = report[name + "_sha256"] = stage._sha([name, seed])
            file_digest = report[name + "_file_sha256"] = stage._sha([name, seed, "file"])
            report["artifacts"][name] = dict(file=name + ".pt", sha256=digest, file_sha256=file_digest)
        for arm in args.arms:
            final = dict(step=args.steps, val_joint4=1., val_crossed_all3=1., val_ce=.01, mean_alpha=.01,
                         sha256=stage._sha([seed, arm]), file=f"arm_{arm}_final.pt", file_sha256=stage._sha([arm, seed]))
            report["arms"][arm] = dict(validation=[final], final=final, best=dict(final, diagnostic_only=True),
                                       frozen_projections_immutable=True, gradients_finite=True)
    report.update(settings=vars(args), namespace_seeds=seeds, production_model=True, backbone_frozen=True,
                  prefix_kv_immutable=True, doc_hashes={}, reader_diagnostics={},
                  reader_settings=dict(page_size=64, local_window=512),
                  cache=dict(seed=random.Random(seeds["cache"]).getrandbits(63)),
                  validation_cache=dict(seed=random.Random(seeds["validation"]).getrandbits(63)))
    for when in ("before", "after"):
        report[f"copy_reader_sha256_{when}_eval"] = report["copy_reader_sha256"]

    arms = report["arms"]
    for clamp, override in (("a2_gdn_clamp_one", "one"), ("a2_gdn_clamp_init", "init_bias")):
        arms[clamp] = dict(final=arms["a2_gdn"]["final"], diagnostic_only=True, decay_override=override,
                           gradients_finite=True)
    history = arms["a4_wy"]["train"] = []
    warm = args.lr_warmup_steps
    for step in range(1, args.steps + 1):
        phase = (step - 1 - warm) / (args.steps - warm)
        scale = step / warm if step <= warm else .55 + .45 * math.cos(math.pi * phase)
        history.append(dict(step=step, loss=.02, ce=.01, grad_norm=.1, lr=args.lr * scale,
                            lambda_sparse=runner._sparse_weight(args, "a4_wy", step)))
    gamma = runner._gamma_stats([torch.tensor([9.5]).sigmoid()])
    arms["a2_gdn"]["decay_history"] = [dict(step=i, **gamma) for i in (50, 250, 500, 750, 1000, 1200)]

    raw = bytearray()
    for label, length, other in (("4k", 4096, 5), ("16k", 16384, 115)):
        requests = {}
        rebind = random.Random(seeds[f"rebind/{length}"])
        for crossed in (False, True):
            name = ("crossed_" if crossed else "eval_") + label
            n = getattr(args, gates._PANELS[name])
            panel_seed = random.Random(seeds[name]).getrandbits(63)
            pages = (1, 2, 3, 4, other) if crossed else (1, 2, other)
            docs = []
            for i in range(n):
                digest = stage._sha([seed, name, i])
                doc = dict(index=i, prefix_sha256=digest, seed=panel_seed, seq_len=length, split=args.split)
                if not crossed:
                    doc.update(rebind_seed=rebind.getrandbits(63), fresh_prefix_sha256=stage._sha(digest))
                docs.append(doc)
                for entity, p in zip("AABBC" if crossed else "AAB", pages, strict=True):
                    ids = [p % 10] * 4
                    requests[digest, entity, p] = dict(
                        prefix_sha256=digest, entity=entity, gold_page=p, answer_ids=ids, generated_ids=ids,
                        forced_gold_exact=True, first_wrong_digit=None, digit_probs=[1.] * 4,
                        digit4_margin_vs_eos=1., digit4_margin_vs_punct=1., digit4_margin_vs_top_other_digit=1.)
            report["doc_hashes"][name] = sorted(d["prefix_sha256"] for d in docs)
            for arm, run in arms.items():
                good = _synthetic_outcome(crossed, arm, other)
                # All recurrent leaders tie at 93.75% paired, with perfect unrelated retention.
                miss = (_synthetic_outcome(False, arm, other, miss=True) if not crossed and
                        arm in (*gates._RECURRENT, *gates._CLAMPS) else good)
                for ck in args.eval_checkpoints.split(","):
                    if ck == "best" and arm in gates._CLAMPS:
                        continue
                    rows = [dict(miss if i % 16 == 0 else good, **doc, arm=arm, checkpoint=ck,
                                 checkpoint_sha256=run[ck]["sha256"]) for i, doc in enumerate(docs)]
                    panel = runner._panel_summary(rows, [])
                    if arm.startswith("a2_gdn"):
                        one = arm == "a2_gdn_clamp_one"
                        d = 0. if one else .1
                        intervals = ["init_to_query", "directive_to_query", "filler_post_dir"]
                        if crossed:
                            intervals.append("upd1_to_upd2")
                        count = len(rows) * (4 if crossed else 2)
                        dist = dict(D=runner._distribution([d] * count), R=runner._distribution([math.exp(-d)] * count))
                        panel["gdn_decay_telemetry"] = dict(
                            gamma=runner._gamma_stats([torch.ones(1)]) if one else gamma,
                            intervals=dict.fromkeys(intervals, dist))
                    run[("best_" if ck == "best" else "") + name] = panel
                    for row in rows:
                        raw.extend((json.dumps(row) + "\n").encode())
        report["reader_diagnostics"][label] = runner._reader_summary(requests, length)
    _write_synthetic_ledger(path, report, bytes(raw))
    return path


def test_impossible_interventions_and_short_generations():
    pair = _synthetic_outcome(False, "a4_wy", 5)
    for ids in (*pair["answer_ids"], pair["unrelated_answer_ids"]):
        for replacements in ([ids, [7] * 4], [[6] * 4, ids]):
            with pytest.raises(AssertionError, match="fresh answer"):
                gates._pair(dict(pair, fresh_answer_ids=replacements), 56)
    for change in (dict(fresh_answer_ids=pair["answer_ids"]), dict(excluded_pages=[]),
                   dict(unrelated_gold_page=9), dict(gold_pages=[0, 2]),
                   dict(fresh_answer_ids=pair["answer_ids"][::-1]),
                   dict(fresh_answer_ids=[[6] * 4] * 2)):
        with pytest.raises(AssertionError):
            gates._pair(dict(pair, **change), 56)
    pair["gen_token_ids"]["copy"]["gen_nat"][0] = [1, 2, 3]
    with pytest.raises(AssertionError):
        gates._pair(pair, 56)
    crossed = _synthetic_outcome(True, "a4_wy", 5)
    for change in (dict(gold_pages=crossed["gold_pages"][:1] * 4), dict(excluded_pages=[9, 9]),
                   dict(excluded_pages=[3, 9]), dict(answer_ids=crossed["answer_ids"][:2] * 2)):
        with pytest.raises(AssertionError):
            gates._crossed(dict(crossed, **change), 56)
    crossed["gen_token_ids"]["copy"][0][0] = [1] * 3
    with pytest.raises(AssertionError):
        gates._crossed(crossed, 56)
    crossed = _synthetic_outcome(True, "a4_wy", 5)
    crossed["answer_ids"][-1][-1] = [8] * 4  # E2 must remain unchanged.
    with pytest.raises(AssertionError):
        gates._crossed(crossed, 56)


@pytest.mark.parametrize("length,size,window,limit", [
    (512, 32, 64, 14), (513, 32, 64, 15), (4096, 64, 512, 56), (16384, 64, 512, 248)])
def test_remote_page_bounds(length, size, window, limit):
    n_remote = gates._remote_pages(length, dict(page_size=size, local_window=window))
    assert n_remote == limit
    pair = _synthetic_outcome(False, "a4_wy", 5)
    crossed = _synthetic_outcome(True, "a4_wy", 5)
    gates._pair(dict(pair, p_nat=[1, limit - 1]), n_remote)
    gates._crossed(dict(crossed, p_nat=[[1, 2, limit - 1]] * 4), n_remote)
    for page in (0, 9, limit, 9999):
        bad = [1, page]
        cuts = pair["p_U_cuts"]
        changes = [dict(gold_pages=bad), dict(unrelated_gold_page=page), dict(p_nat=bad),
                   dict(p_zero=[page, page]), dict(p_swap=bad), dict(p_fresh_rerouted=bad),
                   dict(p_unrel=bad, p_U_cuts=dict(cuts, M_F=bad))]
        changes.extend(dict(p_U_cuts=dict(cuts, **{key: bad})) for key in cuts if key != "M_F")
        if page != 9:
            changes.append(dict(excluded_pages=[page]))
            with pytest.raises(AssertionError, match="pages"):
                gates._crossed(dict(crossed, excluded_pages=[10, page]), n_remote)
        for change in changes:
            with pytest.raises(AssertionError, match="pages"):
                gates._pair(dict(pair, **change), n_remote)
        with pytest.raises(AssertionError, match="pages"):
            gates._crossed(_synthetic_outcome(True, "a4_wy", page), n_remote)
        for world in range(4):
            predicted = list(crossed["p_nat"])
            predicted[world] = [1, 3, page]
            with pytest.raises(AssertionError, match="pages"):
                gates._crossed(dict(crossed, p_nat=predicted), n_remote)


def _assert_diagnostic_reconciliation(verified, monkeypatch):
    seed = min(verified)
    evidence = verified[seed]
    arms = evidence.report["arms"]
    gdn, one, init = (arms[k] for k in ("a2_gdn", "a2_gdn_clamp_one", "a2_gdn_clamp_init"))
    telemetry = gdn["crossed_4k"]["gdn_decay_telemetry"]
    interval = telemetry["intervals"]["upd1_to_upd2"]
    n = interval["D"]["n"]

    def rejected(source, field, value=None):
        with monkeypatch.context() as patch:
            if value is None:
                patch.delitem(source, field)
            else:
                patch.setitem(source, field, value)
            assert not all(gates._diagnostics(seed, evidence).values()), field

    assert all(gates._diagnostics(seed, evidence).values())
    rejected(one, "decay_override", "init_bias")
    rejected(init, "decay_override", "one")
    rejected(init["eval_4k"], "gdn_decay_telemetry", one["eval_4k"]["gdn_decay_telemetry"])
    init_stats = init["eval_4k"]["gdn_decay_telemetry"]
    rejected(init_stats, "gamma", runner._gamma_stats([torch.tensor([.99994])]))
    rejected(init_stats["gamma"], "min", init_stats["gamma"]["min"] - 2e-5)
    if "best" in evidence.report["settings"]["eval_checkpoints"]:
        rejected(gdn["best_crossed_16k"], "gdn_decay_telemetry")
    for key in ("q05", "q25", "q50", "q75", "q95", "mean", "min", "max", "sat_one_frac"):
        rejected(telemetry["gamma"], key)
    for field in ("D", "R"):
        for key in ("n", "mean", "median", "q10", "q90", "min", "max"):
            rejected(interval[field], key)
    rejected(telemetry["gamma"], "sat_one_frac", math.nan)
    rejected(telemetry["gamma"], "q50", .5)
    rejected(telemetry["intervals"], "upd1_to_upd2",
             dict(D=runner._distribution([10.] * n), R=runner._distribution([.2] * n)))
    rejected(interval["D"], "mean", 10.)
    rejected(interval["R"], "mean", .2)
    rejected(interval["R"], "min", 0.)
    rejected(interval["R"], "max", 1.)
    # Bounds hold, but the middle quantiles disagree.
    rejected(interval, "D", runner._distribution([0.] + [.2] * (n - 2) + [1.]))
    reader = evidence.report["reader_diagnostics"]["16k"]
    rejected(reader, "page_108", {label: {"n": group["n"]} for label, group in reader["page_108"].items()})


def test_reader_request_reconciliation(monkeypatch):
    margins = ["digit4_margin_vs_" + suffix for suffix in ("eos", "punct", "top_other_digit")]
    rows = [dict(prefix_sha256="a" * 64, entity="A", gold_page=p, answer_ids=[1, 2, 3, 4],
                 generated_ids=generated, forced_gold_exact=wrong is None, first_wrong_digit=wrong,
                 digit_probs=[.2, .3, .4, .5], **dict.fromkeys(margins, float(p - 108)))
            for p, generated, wrong in ((107, [1, 2, 3, 4], None), (108, [1, 0, 3, 0], 2))]
    summary = runner._reader_summary(dict(enumerate(rows)), 16384)

    def valid():
        expected = {(r["prefix_sha256"], r["entity"], r["gold_page"], tuple(r["answer_ids"])) for r in rows}
        return gates._valid_reader(summary, expected, 16384, 248)

    assert valid()
    for field in ("digit_probs", "forced_gold_exact", "first_wrong_digit", *margins):
        with monkeypatch.context() as patch:
            patch.delitem(rows[0], field)
            assert not valid(), field
    for field, value in (("gold_page", 0), ("gold_page", 248), ("digit_probs", [1.] * 3),
                         ("digit_probs", [1.1] * 4), ("forced_gold_exact", 0), ("forced_gold_exact", True),
                         ("first_wrong_digit", 4), ("generated_ids", rows[1]["answer_ids"]), (margins[0], math.inf)):
        with monkeypatch.context() as patch:
            patch.setitem(rows[1], field, value)
            assert not valid(), field
    for group in (summary, *summary["page_108"].values()):
        for field in ("n", "errors", "forced_gold_accuracy", "first_wrong_digit", "mean_digit_probs",
                      *("mean_" + k for k in margins)):
            with monkeypatch.context() as patch:
                value = group[field]
                if field == "first_wrong_digit":
                    patch.setitem(value, "1", 1)
                else:
                    patch.setitem(group, field, [.9] * 4 if field == "mean_digit_probs" else value + .1)
                assert not valid(), field
    # An empty band still requires all summary fields, with null accuracy, probabilities and margins.
    rows = rows[:1]
    summary = runner._reader_summary(dict(enumerate(rows)), 16384)
    assert valid()
    del summary["page_108"][">=108"]["mean_digit_probs"]
    assert not valid()


def _assert_study_integrity(study, verified, monkeypatch, confirmation):
    def passes():
        return all(gates._integrity(study, verified, confirmation).values())

    report = verified[min(verified)].report
    settings, trained = report["settings"], report["training_settings"]
    arms, reader = report["arms"], report["reader_diagnostics"]
    wy, gdn = arms["a4_wy"], arms["a2_gdn"]
    one = arms["a2_gdn_clamp_one"]["eval_4k"]["gdn_decay_telemetry"]
    init = arms["a2_gdn_clamp_init"]["crossed_16k"]["gdn_decay_telemetry"]
    assert passes()
    for field, value in (("d_bind", 64), ("lr", .002), ("lambda_qdiv", 0.)):
        # Keep the two sources consistent so this specifically exercises the locked recipe.
        with monkeypatch.context() as patch:
            for source in (settings, trained):
                patch.setitem(source, field, value)
            assert not passes(), field
    for key, value in (("seed", 0), ("generator_sha256", "0" * 64), ("feature_builder_sha256", "0" * 64)):
        bad_cache = dict(report["cache_key"], **{key: value})
        with monkeypatch.context() as patch:
            patch.setitem(report, "cache_key", bad_cache)
            patch.setitem(report, "cache_key_sha256", stage._sha(bad_cache))
            assert not passes(), key
    history = wy["train"]
    changes = [
        (trained, "seed", 0), (settings, "preset", "custom"), (report, "cache_key_sha256", "c" * 64),
        (report["cache"], "seed", 0), (report["validation_cache"], "seed", 0),
        (report["reader_settings"], "page_size", 32), (report["reader_settings"], "local_window", 64),
        (wy, "train", [dict(row, lr=0.) for row in history]),
        (history[0], "lr", 0.), (history[49], "lr", .00099), (history[-1], "lr", .0001),
        (history[149], "lambda_sparse", .001), (history[150], "lambda_sparse", 0.),
        (history[-1], "lambda_sparse", .12 - 2e-9),
        (gdn, "decay_history", gdn["decay_history"][1:]), (gdn["decay_history"][0], "q05", -1.),
        (gdn["eval_16k"], "gdn_decay_telemetry", {}), (one["gamma"], "min", .99),
        (init["gamma"], "min", .9), (init["intervals"], "upd1_to_upd2", {}),
        (one["intervals"]["init_to_query"]["R"], "max", 1.5),
        (report, "reader_diagnostics", {}), (reader["16k"], "page_108", {}),
        (reader["4k"], "requests", reader["4k"]["requests"][:-1]),
        (reader["4k"], "mean_digit_probs", [1.] * 3), (wy, "train", wy["train"][1:]),
        (wy["train"][0], "grad_norm", math.inf),
        *((wy[name], "mean_alpha", .00049) for name in ("final", "eval_4k", "eval_16k")),
    ]
    for source, key, value in changes:
        with monkeypatch.context() as patch:
            patch.setitem(source, key, value)
            assert not passes(), key
    with monkeypatch.context() as patch:
        key = dict(report["cache_key"], model_weight_sha256="a" * 64)
        patch.setitem(report, "cache_key", key)
        patch.setitem(report, "cache_key_sha256", stage._sha(key))
        patch.setitem(report, "model_weight_sha256", key["model_weight_sha256"])
        assert not gates._integrity(study, verified)["model_weight_sha256"]


def _assert_seed_provenance(path, study):
    report = json.loads(path.read_bytes())
    raw = gzip.decompress((path.parent / report["examples"]).read_bytes())
    # Change the same seed for every arm/checkpoint sharing this document, and rehash both layers.
    second = json.loads(raw.split(b"\n", 2)[1])
    for field in ("seed", "rebind_seed"):
        old = f'"{field}": {second[field]}'.encode()
        _write_synthetic_ledger(path, report, raw.replace(old, f'"{field}": 0'.encode()))
        with pytest.raises(AssertionError, match="seed mismatch"):
            gates.verify_report(path, study)
    report["namespace_seeds"]["master_init"] = 0
    _write_synthetic_ledger(path, report, raw)
    with pytest.raises(AssertionError, match="namespace seed"):
        gates.verify_report(path, study)


def _assert_comparative_preservation(summary):
    stats, diffs = summary["statistics"], summary["paired_differences"]
    # WY loses unrelated accuracy against one tied leader. D1 and D3 noninferiority still pass.
    leader = summary["gates"]["D3"]["best_recurrent"]["16k"][-1]
    for delta, passed in ((-10 / 128, False), (-.02, False), (-.019, True)):
        stats["a4_wy"]["16k"]["route_unrelated_rev"] = gates._stats([1 + delta] * 5)
        stats["a4_wy"]["16k"]["route_joint4"] = gates._stats([1 + delta] * 5)
        diffs[leader]["16k"]["route_unrelated_rev"] = gates._stats([delta] * 5)
        diffs["a2_gdn"]["16k"]["route_joint4"] = gates._stats([1 + delta - .9375] * 5)
        outcome = gates._decision("stageD", stats, diffs, {})
        assert outcome["D1"]["passed"] and outcome["D3"]["noninferiority"]["passed"]
        assert outcome["D3"]["superiority"]["checks"]["16k.unrelated_preserved"] is passed
        assert outcome["D3"]["superiority"]["passed"] is outcome["D3"]["passed"] is passed


@pytest.mark.parametrize("study,seeds,panels,examples", [
    ("stageC", range(82, 85), 192, 13824), ("stageD", range(91, 96), 180, 25920)])
def test_full_synthetic_study(tmp_path, monkeypatch, study, seeds, panels, examples):
    confirmation = None
    if study == "stageD":
        f = _freeze_inputs(tmp_path)
        confirmation = f.path
        gates.build_confirmation_manifest(f.dirs, f.summary, f.auth, confirmation)
    paths = [_synthetic_study_seed(tmp_path, study, seed, confirmation) for seed in seeds]
    verified = {}
    read = gates._verify

    def capture(path, stage):
        result = read(path, stage)
        verified[result.report["settings"]["seed"]] = result
        return result

    # Keep the verified inputs for isolated metadata mutations without rereading 40k rows per case.
    with monkeypatch.context() as patch:
        patch.setattr(gates, "_verify", capture)
        summary = gates.evaluate(study, paths, confirmation_manifest=confirmation)
    assert summary["seeds"] == list(seeds)
    assert summary["verification"]["panels"] == panels and summary["verification"]["examples"] == examples
    for gate in summary["gates"].values():
        assert gate["passed"], [k for k, passed in gate["checks"].items() if not passed]
    _assert_study_integrity(study, verified, monkeypatch, confirmation)
    _assert_diagnostic_reconciliation(verified, monkeypatch)
    if study == "stageD":
        _assert_comparative_preservation(summary)
        with monkeypatch.context() as patch:
            patch.setattr(gates, "_verify", lambda path, stage: verified[int(path.stem[1:])])
            # Agreement among reported hashes alone cannot authorize any Stage D gate.
            assert gates._integrity(study, verified)["confirmation_manifest_verified"] is False
            missing = gates.evaluate(study, paths)["gates"]
            assert set(missing) == {"D1", "D2", "D3"}
            for gate in missing.values():
                assert not gate["passed"] and gate["checks"]["confirmation_manifest_verified"] is False
                assert gate["checks"]["confirmation_manifest_sha256"] is True
            report = verified[95].report
            for obj, key in ((report, "copy_reader_sha256"), (report["artifacts"]["copy_reader"], "sha256"),
                             (report["arms"]["a3_residual"]["final"], "file_sha256"),
                             (report, "confirmation_manifest_sha256")):
                with monkeypatch.context() as change:
                    change.setitem(obj, key, "0" * 64)
                    with pytest.raises(AssertionError, match="confirmation"):
                        gates.evaluate(study, paths, confirmation_manifest=confirmation)
    else:
        # Well-formed but incomplete evidence fails the gate and requests a nonzero exit only in strict mode.
        out = tmp_path / "incomplete.json"
        with pytest.raises(SystemExit) as exc:
            gates.main(["--stage", study, "--jsons", str(paths[0]), "--out-json", str(out), "--strict-exit"])
        assert exc.value.code == 2 and json.loads(out.read_bytes())["gates"]["stageC"]["passed"] is False
    _assert_seed_provenance(paths[0], study)
