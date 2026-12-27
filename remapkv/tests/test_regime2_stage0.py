"""Stage 0A CPU contracts with a randomly initialized, offline Qwen2."""

import hashlib
import json
import math
from itertools import combinations
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import (
    ARM_NAMES, TRAINABLE_ARMS, RopeAdapter, adapter_resource_profile,
    hash_prefix_kv, project_qkv, sparse_attention,
)

LAYERS = (1, 2)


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
        torch.random.default_generator.manual_seed(19)
        yield


@pytest.fixture
def model():
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
    )).eval()


def adapter(model, arm="remapkv", **kwargs):
    return RopeAdapter(model, arm, writer_layer=1, adapted_layers=LAYERS,
                       page_size=8, top_k=1, local_window=11, verify=True, **kwargs)


def tokens(n):
    return torch.randint(128, (2, n))


def activate_outputs(reader):
    """Simulate training beyond step zero without relying on parameter names."""
    with torch.no_grad():
        for p in reader.parameters():
            if p.requires_grad and p.ndim == 2 and not p.count_nonzero():
                p.normal_(std=0.3)


def test_hash_every_prefix_byte_across_cache_formats():
    keys, values = ([torch.randn(2, 2, 5, 16).bfloat16() for _ in range(3)] for _ in range(2))
    layers = tuple(zip(keys, values))
    legacy = SimpleNamespace(key_cache=keys, value_cache=values)
    modern = SimpleNamespace(layers=[SimpleNamespace(keys=k, values=v) for k, v in layers])
    expected = hashlib.sha256()
    for layer in layers:
        for tensor in layer:
            expected.update(tensor[:, :, :4].contiguous().view(torch.uint8).numpy().tobytes())
    for cache in (layers, legacy, modern):
        assert hash_prefix_kv(cache, 4) == expected.hexdigest()
    keys[0][:, :, 4].zero_()
    assert hash_prefix_kv(layers, 4) == expected.hexdigest()
    values[-1][1, 1, 3, 15] += 1
    assert hash_prefix_kv(layers, 4) != expected.hexdigest()


@pytest.mark.parametrize("arm", ARM_NAMES)
@torch.no_grad()
def test_prefix_immutable_and_incremental_online_decode(model, arm):
    assert len(set(ARM_NAMES)) == 7
    reader = adapter(model, arm)
    activate_outputs(reader)
    prefix, question = reader.prefill(tokens(67)), tokens(5)
    assert len(prefix.prefix_kv) == 3
    before = hash_prefix_kv(prefix.prefix_kv)
    kwargs = {"oracle_pages": torch.tensor([1, 3])} if arm == "oracle_evidence" else {}
    full = reader(prefix, question, **kwargs)
    prompt = reader(prefix, question[:, :-1], state=full.state, **kwargs)
    final = reader(prefix, question[:, -1:], state=full.state, online_kv=prompt.online_kv, **kwargs)
    assert hash_prefix_kv(prefix.prefix_kv) == before
    assert all(k.size(2) == v.size(2) == 5 for k, v in final.online_kv)
    torch.testing.assert_close(prompt.logits, full.logits[:, :-1], atol=1e-5, rtol=0)
    torch.testing.assert_close(final.logits, full.logits[:, -1:], atol=1e-5, rtol=0)


def test_verifier_catches_writes_and_oracle_cannot_enter_training(model):
    reader = adapter(model)
    prefix, q = reader.prefill(tokens(65)), tokens(3)
    with pytest.raises(ValueError):
        reader(prefix, q, oracle_pages=torch.tensor([1, 2]))
    with pytest.raises(ValueError):
        adapter(model, "oracle_evidence")(prefix, q)

    def corrupt(module, args, result):
        prefix.prefix_kv[-1][1][0, 0, 0, 0] += 1

    with (model.model.layers[1].self_attn.q_proj.register_forward_hook(corrupt),
          pytest.raises((AssertionError, RuntimeError))):
        reader(prefix, q)


@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@torch.no_grad()
def test_step_zero_dense_and_fixed_budget_sparse_references(model, dtype, tol):
    model.to(dtype)
    xs, q = tokens(66), tokens(5)
    dense, sparse = adapter(model, "dense_frozen"), adapter(model, "sparse_frozen")
    prefix = dense.prefill(xs)
    reference = model(torch.cat((xs, q), 1)).logits[:, -q.size(1):]
    torch.testing.assert_close(dense(prefix, q).logits, reference, atol=tol, rtol=0)
    baseline = sparse(prefix, q)
    assert not torch.equal(reference, baseline.logits)
    for arm in TRAINABLE_ARMS:
        out = adapter(model, arm)(prefix, q)
        torch.testing.assert_close(out.logits, baseline.logits, atol=tol, rtol=0)
        assert set(out.page_scores) == set(LAYERS)
        for layer in LAYERS:
            torch.testing.assert_close(out.page_scores[layer], baseline.page_scores[layer], atol=tol, rtol=0)
        if arm == "remapkv":
            assert out.state.M.dtype == out.state.G.dtype == torch.float32


def test_actual_rotary_logit_shift_and_optional_native_normalization(model):
    attn = model.model.layers[1].self_attn
    h, delta = torch.randn(1, 2, 64), torch.randn(1, 2, 64)
    cos, sin = model.model.rotary_emb(h, torch.tensor([[13, 49]]))
    q0, k0, v0 = project_qkv(attn, h, cos, sin)
    q, k, v = project_qkv(attn, h, cos, sin, delta_q=delta)
    assert torch.equal(k, k0) and torch.equal(v, v0)

    def rotation(t):
        c, s = (torch.diag(x[0, t, :8]) for x in (cos, sin))
        return torch.cat((torch.cat((c, -s), 1), torch.cat((s, c), 1)), 0)

    # Query head 3 uses KV group 1. Use the projected key *before* rotation.
    raw_key = attn.k_proj(h)[0, 0, 16:]
    expected = delta[0, 1, 48:] @ rotation(1).T @ rotation(0) @ raw_key / math.sqrt(16)
    actual = (q[0, 3, 1] - q0[0, 3, 1]) @ k[0, 1, 0] / math.sqrt(16)
    assert expected.abs() > 1e-4
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

    attn.q_norm, attn.k_norm = torch.nn.LayerNorm(16), torch.nn.LayerNorm(16)
    q, k, _ = project_qkv(attn, h, cos, sin, delta_q=delta)
    raw_q = (attn.q_proj(h) + delta)[0, 1, 48:]
    torch.testing.assert_close(q[0, 3, 1], rotation(1) @ attn.q_norm(raw_q))
    torch.testing.assert_close(k[0, 1, 0], rotation(0) @ attn.k_norm(raw_key))


def test_rotary_gqa_page_maxima_joint_softmax_and_causal_online_union():
    # Page 2 straddles the local boundary. Page 3 is fully local, with a
    # deliberately dominant score so it must be excluded from remote top-k.
    q = torch.randn(1, 4, 2, 4)
    q[..., 0] = 1
    q.requires_grad_()
    k, v = torch.randn(1, 2, 13, 4), torch.randn(1, 2, 13, 4)
    k[0, 0, 6, 0], k[0, 1, 0, 0], k[:, :, 9, 0] = 10, 10, 15
    result, pages = sparse_attention(q, k, v, 11, page_size=3, top_k=1, local_window=4)
    assert pages.shape == (1, 2, 2, 4)
    for group, remote in enumerate(([6], [0, 1, 2])):
        heads = q[0, 2 * group:2 * group + 2]
        logits = heads @ k[0, group].T / 2
        for page, start in enumerate(range(0, 11, 3)):
            score = logits[:, :, start:min(start + 3, 11)].amax((0, 2))
            torch.testing.assert_close(pages[0, group, :, page], score)
        for t in range(2):
            ids = [*remote, *range(7, 12 + t)]
            expected = logits[:, t, ids].softmax(-1) @ v[0, group, ids]
            torch.testing.assert_close(result[0, group * 2:group * 2 + 2, t], expected)
    # Backpropagate through a page which was not selected in either group.
    pages[..., 1].sum().backward()
    assert torch.isfinite(q.grad).all() and q.grad.norm() > 0


def test_oracle_reserves_one_slot_without_changing_page_logits_or_budget():
    q = torch.ones(2, 2, 1, 2)
    k = torch.zeros(2, 1, 8, 2)
    k[:, :, 2:4] = 1
    v = torch.arange(8.).view(1, 1, 8, 1).expand(2, 1, 8, 2)
    kwargs = dict(page_size=2, top_k=1, local_window=1)
    normal, scores = sparse_attention(q, k, v, 7, **kwargs)
    forced, same = sparse_attention(q, k, v, 7, oracle_pages=torch.tensor([0, 2]), **kwargs)
    assert torch.equal(scores, same) and not torch.equal(normal, forced)
    # The forced page, one local token and one online token all have score 0.
    assert torch.equal(forced[0], torch.full_like(forced[0], (0 + 1 + 6 + 7) / 4))
    assert torch.equal(forced[1], torch.full_like(forced[1], (4 + 5 + 6 + 7) / 4))


@torch.no_grad()
def test_all_pages_budget_at_step_zero_recovers_dense_qwen(model):
    xs, q = tokens(67), tokens(3)
    expected = model(torch.cat((xs, q), 1)).logits[:, -3:]
    for arm in TRAINABLE_ARMS:
        reader = RopeAdapter(model, arm, writer_layer=1, adapted_layers=LAYERS,
                             page_size=8, top_k=10, local_window=11)
        out = reader(reader.prefill(xs), q)
        torch.testing.assert_close(out.logits, expected, atol=1e-5, rtol=0)


@pytest.mark.parametrize("arm", TRAINABLE_ARMS)
@torch.no_grad()
def test_only_residual_arms_perturb_shared_layer_input_and_online_kv(model, arm):
    reader = adapter(model, arm)
    prefix, q = reader.prefill(tokens(67)), tokens(6)
    seen = []
    layer = model.model.layers[1]
    with layer.input_layernorm.register_forward_pre_hook(lambda m, x: seen.append(x[0].clone())):
        frozen = reader(prefix, q)
        activate_outputs(reader)
        active = reader(prefix, q)
    residual = arm in ("residual_recurrent", "gdn_residual")
    assert torch.equal(*seen) is not residual
    for before, after in zip(frozen.online_kv[1], active.online_kv[1]):
        assert torch.equal(before, after) is not residual
    assert not torch.equal(frozen.logits, active.logits)


@torch.no_grad()
def test_prefix_state_causality_tail_flush_and_matched_donor_intervention(model):
    reader = adapter(model)
    activate_outputs(reader)
    xs, q = tokens(65), tokens(4)
    prefix = reader.prefill(xs)
    digest = hash_prefix_kv(prefix.prefix_kv)
    a, b = reader(prefix, q), reader(prefix, q.flip(1))
    truncated = reader.build_state(reader.prefill(xs[:, :64]))
    for state in ("M", "G"):
        x = getattr(a.state, state)
        assert x.shape == (2, 32, 32)
        assert torch.equal(x, getattr(b.state, state))
        assert not torch.allclose(x, getattr(truncated, state))
    assert a.state.M.norm(dim=(-2, -1)).max() <= 16.00001
    donor = reader.build_state(reader.prefill(tokens(65)))
    swapped = reader(prefix, q, state_override=donor)
    assert not torch.equal(a.logits, swapped.logits)
    torch.testing.assert_close(swapped.logits, reader(prefix, q, state=donor).logits)
    zero = reader(prefix, q, state_override="zero")
    torch.testing.assert_close(zero.logits, adapter(model, "sparse_frozen")(prefix, q).logits)
    assert hash_prefix_kv(prefix.prefix_kv) == digest


def test_parameter_and_adapter_flop_parity(model):
    real = Qwen2Config(hidden_size=1536, num_hidden_layers=28,
                       num_attention_heads=12, num_key_value_heads=2)
    assert set(TRAINABLE_ARMS) == {"attuner_qlora", "residual_recurrent", "gdn_residual", "remapkv"}
    for cfg, layers in ((model.config, LAYERS), (real, (12, 16, 20, 24))):
        ref = adapter_resource_profile(cfg, "remapkv", adapted_layers=layers)
        for arm in TRAINABLE_ARMS:
            profile = adapter_resource_profile(cfg, arm, adapted_layers=layers)
            if cfg is model.config:
                reader = adapter(model, arm)
                assert profile == reader.adapter_resource_profile()
                assert profile["trainable_params"] == sum(p.numel() for p in reader.parameters() if p.requires_grad)
            for metric in ("trainable_params", "estimated_adapter_flops_per_token"):
                assert ref[metric] > 0 and abs(profile[metric] / ref[metric] - 1) <= .08


@pytest.mark.parametrize("arm", ["remapkv", "residual_recurrent", "gdn_residual"])
def test_block_writer_against_sequential_equations(model, arm):
    writer = adapter(model, arm).adapters.writer
    xs = torch.randn(2, 77, 64)
    result = writer(xs)
    M = torch.zeros(2, 32, 32)
    G = torch.zeros_like(M)

    def admission(x, support, response, innovation):
        stats = torch.stack((support, response, innovation), -1)
        return x + (stats @ writer.stats.weight.T).squeeze(-1)

    for block in xs.split(32, dim=1):
        z = writer.project(F.silu(writer.features(block.mean(1))))
        if arm == "gdn_residual":
            k, v = F.normalize(z[:, :32]), F.normalize(z[:, 32:64])
            M = z[:, 65, None, None].sigmoid() * M
            gate = z[:, 64].sigmoid()
            error = v - torch.einsum("bij,bj->bi", M, k)
            M = M + torch.einsum("b,bi,bj->bij", gate, error, k)
        else:
            probe = torch.zeros_like(z[:, :32])  # This check only uses the state after the write.
            step = core.mode_s_step(M, G, probe, probe, z[:, :32], z[:, 32:64], z[:, 64],
                                    torch.eye(32), admission, tau=.4, max_frob_norm=16.)
            M, G = step.M, step.G
    torch.testing.assert_close(result.M, M)
    if arm == "gdn_residual":
        assert result.G is None
    else:
        torch.testing.assert_close(result.G, G)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("arm", TRAINABLE_ARMS)
def test_joint_supervision_through_checkpointed_online_layers(model, arm, device):
    model.to(device)
    reader = adapter(model, arm, gradient_checkpointing=True)
    prefix = reader.prefill(tokens(69).to(device))
    q, answer, gold = tokens(7).to(device), tokens(3).to(device), torch.tensor([1, 2], device=device)
    assert not prefix.writer_hidden.requires_grad and not any(p.requires_grad for p in model.parameters())
    teacher = adapter(model, "dense_frozen")(prefix, q).logits[:, -3:].detach()
    trainable = [p for p in reader.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        out = reader(prefix, q)
        for scores in out.page_scores.values():
            scores.retain_grad()
        loss = runner.training_loss(out, answer, gold, teacher)
        student = out.logits[:, -3:]
        ce = F.cross_entropy(student.flatten(0, 1), answer.flatten())
        kl = F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction="none").sum(-1).mean()
        route = torch.stack([
            -s[i, :, -3:, :].log_softmax(-1)[..., page].mean()
            for s in out.page_scores.values() for i, page in enumerate(gold)
        ]).mean()
        torch.testing.assert_close(runner.training_loss(out, answer, gold, lambda_kl=0, lambda_route=0), ce)
        torch.testing.assert_close(loss, ce + .25 * kl + .5 * route)
        assert kl > 0 and route > 0
        loss.backward()
        for scores in out.page_scores.values():
            assert torch.isfinite(scores.grad).all() and scores.grad.norm() > 0
        assert all(p.grad is None for p in model.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
        active = sum(p.grad.norm() > 0 for p in trainable)
        if step == 0:
            initial = active
            assert initial > 0
        else:
            assert active > initial  # The read/write factors now receive gradients.
        opt.step()


@pytest.mark.parametrize("seq_len", [256, 512, 4096, 16384])
def test_benchmark_counterfactual_content_and_exact_page_metadata(seq_len):
    tokenizer = bench.TinyTokenizer()
    pair = bench.make_pair(tokenizer, seq_len, "dev", 17)
    assert pair == bench.make_pair(tokenizer, seq_len, "dev", 17)
    a, b = pair.control_doc, pair.revision_doc
    assert a.archive == b.archive and a.suffix != b.suffix
    assert a.archive_len == b.archive_len < seq_len
    assert a.prefix_ids[:a.archive_len] == b.prefix_ids[:b.archive_len]
    assert a.question_ids == b.question_ids and a.question == b.question
    assert a.unrelated_question_ids == b.unrelated_question_ids != a.question_ids
    assert a.unrelated_answer_ids == b.unrelated_answer_ids
    assert a.answer == b.stale and a.stale == b.answer and a.answer != b.answer
    assert a.gold_page == b.stale_page and b.gold_page == a.stale_page
    assert len(a.answer_ids) == len(b.answer_ids) == len(a.unrelated_answer_ids)
    for world in (a, b):
        assert tokenizer.decode(world.prefix_ids) == world.archive + world.suffix
        assert tokenizer.decode(world.question_ids) == world.question
        assert len(world.prefix_ids) == world.query_position == seq_len
        assert world.retrieval_distance == seq_len - world.gold_position
        assert world.gold_page != world.stale_page
        for code, ids, pos, page in ((world.answer, world.answer_ids, world.gold_position, world.gold_page),
                                     (world.stale, world.stale_ids, world.stale_position, world.stale_page)):
            assert code in world.archive and code not in world.suffix + world.question
            assert world.prefix_ids[pos:pos + len(ids)] == ids
            assert pos // 64 == (pos + len(ids) - 1) // 64 == page


def test_split_isolation_and_balanced_order():
    tokenizer = bench.TinyTokenizer()
    panels = []
    for split in ("train", "dev", "test"):
        worlds = [bench.make_pair(tokenizer, 512, split, 13, index=i).control_doc for i in range(12)]
        assert sum(w.gold_position < w.stale_position for w in worlds) == 6
        assert len({w.update_recency for w in worlds}) > 1
        entities = {x for w in worlds for x in (w.entity, w.unrelated_entity)}
        codes = {x for w in worlds for x in (w.answer, w.stale, w.unrelated_answer)}
        templates = {w.relation for w in worlds}
        panels.append((entities, codes, templates))
    for a, b in combinations(panels, 2):
        assert all(not (x & y) for x, y in zip(a, b))


def test_diagnostic_payload_changes_and_uniform_position_translation(model):
    pair = bench.make_pair(bench.TinyTokenizer(), 512, "test", 41)
    stripped, swapped = bench.strip_evidence_payloads(pair), bench.swap_archive_payloads(pair)
    for name in ("control_doc", "revision_doc"):
        original, removed, exchanged = (getattr(p, name) for p in (pair, stripped, swapped))
        assert removed.answer == original.answer and exchanged.answer == original.stale
        assert exchanged.stale == original.answer
        for doc in (removed, exchanged):
            assert doc.suffix == original.suffix and doc.question_ids == original.question_ids
            assert doc.prefix_ids[doc.archive_len:] == original.prefix_ids[original.archive_len:]
            assert bench.TinyTokenizer().decode(doc.prefix_ids) == doc.archive + doc.suffix
        for code in (original.answer, original.stale):
            assert code not in removed.archive
        for pos, ids in ((original.gold_position, original.stale_ids), (original.stale_position, original.answer_ids)):
            assert exchanged.prefix_ids[pos:pos + len(ids)] == ids
            assert removed.prefix_ids[pos:pos + len(ids)] not in (original.answer_ids, original.stale_ids)

    reader = adapter(model)
    activate_outputs(reader)
    xs, q = tokens(69), tokens(5)
    ids = torch.arange(69)[None]
    shifted = bench.shift_position_ids(ids, 37)
    assert torch.equal(ids, torch.arange(69)[None]) and torch.equal(shifted, ids + 37)
    baseline, translated = reader.prefill(xs), reader.prefill(xs, position_ids=shifted)
    assert not torch.equal(translated.prefix_kv[0][0], baseline.prefix_kv[0][0])
    torch.testing.assert_close(reader(baseline, q).logits, reader(translated, q).logits, atol=1e-5, rtol=0)


def test_verify_only_cli_distinguishes_numeric_checks_from_oracle_competence(tmp_path):
    output = tmp_path / "verify.json"
    runner.main(["--verify-only", "--model-path", "tiny", "--seq-len", "256", "--eval-pairs", "1",
                 "--seed", "9", "--device", "cpu", "--dtype", "fp32", "--out-json", str(output)])
    run = json.loads(output.read_text())
    assert run["mode"] == "verify-only" and not run["reports"] and not run["verified"]
    report, = run["verification"]
    assert report["prefix_kv_sha256_before"] == report["prefix_kv_sha256_after"]
    assert report["resource_parity"] and report["zero_adapter_equivalent"]
    for path in ("dense", "sparse"):
        diffs = report["zero_adapter_max_abs_diff"][path]
        assert set(diffs) == set(TRAINABLE_ARMS) and max(diffs.values()) <= 1e-5
    # Random weights cannot pass this fixed paired decoding canary.
    assert not report["oracle_competent"] and not report["passed"]
    assert report["evidence_removed"] and report["stripped_exact"] == 0


def test_two_step_smoke_cli(tmp_path):
    output = tmp_path / "smoke.json"
    runner.main(["--smoke", "--model-path", "tiny", "--steps", "2", "--arm", "remapkv",
                 "--batch-size", "1", "--seq-len", "256", "--eval-pairs", "1", "--seed", "9",
                 "--device", "cpu", "--dtype", "fp32", "--out-json", str(output)])
    run = json.loads(output.read_text())
    json.dumps(run, allow_nan=False)
    report, = run["reports"]
    assert report["arm"] == "remapkv" and report["steps"] == 2
    for key in ("both_worlds_exact", "control_exact", "revision_exact", "stale_answer_rate"):
        assert 0 <= report[key] <= 1
    for key in ("unrelated_degradation_pp", "state_shuffle_delta", "zero_state_delta",
                "prefill_ms", "state_build_ms", "decode_ms_per_tok", "peak_vram_mb"):
        assert math.isfinite(report[key])
    assert sum(bucket["n"] for bucket in report["by_distance"].values()) == 2
    assert set(report["by_position"]) == {"256", str(256 + report["delta_pos"])}
    assert "gate" in run


def pilot_rows():
    return [
        dict(arm=arm, seed=seed, seq_len=length, mode="pilot", split="test", production_model=True,
             model_path=runner.MODEL_PATH, dtype="bf16", lr=3e-4, lambda_route=.5, lambda_kl=.25,
             steps=1500, batch_size=4, eval_pairs=1024, oracle_both_worlds_exact=.85,
             prefix_kv_immutable=True, zero_adapter_equivalent=True, resource_parity=True,
             both_worlds_exact=(.98 if length == 16384 and arm == "remapkv" else .95),
             unrelated_degradation_pp=2., state_shuffle_delta=.015, stripped_exact=.01)
        for seed in (31, 32, 33) for length in (4096, 16384) for arm in TRAINABLE_ARMS
    ]


def test_pilot_boundaries_and_incomplete_panels():
    rows = pilot_rows()
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["decision"] == "GO" and all(gate["checks"].values())
    assert runner.evaluate_stage0a_gate(rows[1:])["decision"] == "INCOMPLETE"
    assert runner.evaluate_stage0a_gate(rows + rows)["decision"] == "INVALID"
    rows[0]["steps"] = 1499
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INCOMPLETE"


@pytest.mark.parametrize("field,value,decision", [
    ("prefix_kv_immutable", False, "INVALID"),
    ("zero_adapter_equivalent", False, "INVALID"),
    ("resource_parity", False, "INVALID"),
    ("lambda_kl", 0., "INVALID"),
    ("oracle_both_worlds_exact", .84, "DIAGNOSTICALLY_INADEQUATE"),
    ("unrelated_degradation_pp", 2.1, "STOP"),
    ("stripped_exact", .011, "STOP"),
    ("state_shuffle_delta", .0149, "STOP"),
    ("both_worlds_exact", .979, "STOP"),
])
def test_pilot_kill_switch(field, value, decision):
    rows = pilot_rows()
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 16384:
            r[field] = value
    assert runner.evaluate_stage0a_gate(rows)["decision"] == decision


def test_insufficient_headroom_short_context_regression_and_paired_uncertainty():
    rows = pilot_rows()
    rows[0]["both_worlds_exact"] = .951
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "DIAGNOSTICALLY_INADEQUATE"
    rows[0]["both_worlds_exact"] = .95
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 4096:
            r["both_worlds_exact"] = .949
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "STOP"
    rows = pilot_rows()
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 16384:
            r["both_worlds_exact"] = {31: 1., 32: 1., 33: .94}[r["seed"]]
    result = runner.evaluate_stage0a_gate(rows)
    comparison = result["lengths"]["16384"]["comparisons"]["attuner_qlora"]
    assert comparison["advantage_pp"] == pytest.approx(3.)
    assert comparison["paired_95_lower_pp"] < 0
    assert result["decision"] == "STOP"
