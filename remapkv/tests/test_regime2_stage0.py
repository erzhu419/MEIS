"""Stage 0A contracts with offline Qwen2 fixtures and CUDA memory canaries."""

import gc
import hashlib
import json
import math
import re
from collections import Counter
from itertools import combinations, product
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen2Config, Qwen2ForCausalLM

from remapkv import core
from remapkv.regime2 import stage0a_benchmark as bench
from remapkv.regime2 import stage0a_runner as runner
from remapkv.regime2.rope_adapter import (
    ARM_NAMES, BLOCK, DEFAULT_LAYERS, STATEFUL_QUERY_ARMS, TRAINABLE_ARMS,
    PrefixWriter, RopeAdapter, State, _support, adapter_resource_profile,
    fingerprint_prefix_kv, hash_prefix_kv, project_qkv, sparse_attention,
)

LAYERS = (1, 2)
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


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
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(19)
        if devices:
            torch.cuda.manual_seed(19)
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
        assert fingerprint_prefix_kv(cache, 4) == expected.hexdigest()
    keys[0][:, :, 4].zero_()
    assert hash_prefix_kv(layers, 4) == expected.hexdigest()
    values[-1][1, 1, 3, 15] += 1
    assert hash_prefix_kv(layers, 4) != expected.hexdigest()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA fingerprint")
def test_cuda_fingerprint_every_bit_and_prefix_boundaries():
    kv = tuple(tuple(torch.randn(1, 2, 67, 16).bfloat16().cuda() for _ in range(2)) for _ in range(3))
    digest = fingerprint_prefix_kv(kv)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert digest == fingerprint_prefix_kv(kv, 67)
    assert digest != fingerprint_prefix_kv(kv[::-1])
    assert digest != fingerprint_prefix_kv(tuple((v, k) for k, v in kv))
    partial = fingerprint_prefix_kv(kv, 66)
    assert partial == fingerprint_prefix_kv(tuple((k[:, :, :-1].contiguous(), v[:, :, :-1].contiguous())
                                                  for k, v in kv))
    for layer in (kv[0], kv[-1]):
        for tensor in layer:
            words = tensor.view(torch.int16).flatten()
            for position in (0, words.numel() // 2, words.numel() - 1):
                words[position].bitwise_xor_(1)
                assert fingerprint_prefix_kv(kv) != digest
                assert (fingerprint_prefix_kv(kv, 66) == partial) == (position == words.numel() - 1)
                words[position].bitwise_xor_(1)
                assert fingerprint_prefix_kv(kv) == digest
    # Unaligned start and a partial final word. Include the final byte.
    tail = torch.arange(18, device="cuda", dtype=torch.uint8)[1:].view(1, 1, 17, 1)
    short = ((tail, tail.clone()),)
    before = fingerprint_prefix_kv(short)
    assert before == fingerprint_prefix_kv(((tail.clone(), tail.clone()),))
    tail[..., -1, :].bitwise_xor_(128)
    assert before != fingerprint_prefix_kv(short)
    with pytest.raises(ValueError, match="prefix length"):
        fingerprint_prefix_kv(short, 18)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("shift", [0, 128])
@torch.no_grad()
def test_shared_prefill_matches_independent_prefixes(model, device, dtype, tol, shift):
    reader = adapter(model.to(device=device, dtype=dtype)).eval()
    activate_outputs(reader)
    archive = tokens(55).to(device)
    suffixes = (tokens(12).to(device), tokens(12).to(device))
    question = tokens(5).to(device)
    positions = bench.shift_position_ids(torch.arange(67, device=device)[None], shift) if shift else None
    lengths = []

    def capture_lengths(module, inputs, kwargs):
        lengths.append(kwargs["input_ids"].size(1))

    with model.model.register_forward_pre_hook(capture_lengths, with_kwargs=True):
        prefixes = reader.prefill_pair(archive, suffixes, position_ids=positions)
    assert lengths == [55, 12, 12]
    for prefix, suffix in zip(prefixes, suffixes):
        full = reader.prefill(torch.cat((archive, suffix), 1), positions)
        assert torch.equal(prefix.next_position, full.next_position)
        assert prefix.next_position.item() == 67 + shift
        torch.testing.assert_close(prefix.prefix_kv, full.prefix_kv, atol=tol, rtol=0)
        torch.testing.assert_close(prefix.writer_hidden, full.writer_hidden, atol=tol, rtol=0)
        torch.testing.assert_close(reader(prefix, question).logits, reader(full, question).logits,
                                   atol=tol, rtol=0)
    a, b = prefixes
    before = hash_prefix_kv(b.prefix_kv)
    for layer_a, layer_b in zip(a.prefix_kv, b.prefix_kv):
        for ta, tb in zip(layer_a, layer_b):
            assert ta.data_ptr() != tb.data_ptr()
            ta.zero_()
    assert a.writer_hidden.data_ptr() != b.writer_hidden.data_ptr()
    assert hash_prefix_kv(b.prefix_kv) == before


@pytest.mark.parametrize("arm", ARM_NAMES)
@torch.no_grad()
def test_prefix_immutable_and_incremental_online_decode(model, arm):
    assert len(set(ARM_NAMES)) == 9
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
        assert torch.equal(out.logits, baseline.logits)
        assert set(out.page_scores) == set(LAYERS)
        for layer in LAYERS:
            torch.testing.assert_close(out.page_scores[layer], baseline.page_scores[layer], atol=tol, rtol=0)
        if arm in STATEFUL_QUERY_ARMS:
            assert out.state.M.dtype == out.state.G.dtype == torch.float32


@pytest.mark.parametrize("depth", [3, 28])
@torch.no_grad()
def test_every_layer_reads_shared_prefix_and_routes_at_step_zero(model, depth):
    assert DEFAULT_LAYERS is None
    config = model.config
    config.num_hidden_layers = depth
    config.layer_types = ["full_attention"] * depth
    model = Qwen2ForCausalLM(config).eval()
    options = dict(page_size=8, top_k=1, local_window=11)
    frozen = RopeAdapter(model, "sparse_frozen", **options)
    assert frozen.writer_layer == (12 if depth == 28 else 1)
    prefix = frozen.prefill(tokens(69))
    before = hash_prefix_kv(prefix.prefix_kv)
    question = tokens(5)
    baseline = frozen(prefix, question)
    layers = tuple(range(depth))
    assert tuple(baseline.page_scores) == layers
    for arm in (*TRAINABLE_ARMS, "oracle_evidence"):
        reader = RopeAdapter(model, arm, **options).eval()
        assert reader.adapted_layers == layers
        if arm == "oracle_evidence":
            out = reader(prefix, question, oracle_pages=torch.tensor([2, 3]))
            assert not torch.equal(out.logits, baseline.logits)
        else:
            assert tuple(reader.adapters.reads) == tuple(map(str, layers))
            out = reader(prefix, question)
            assert torch.equal(out.logits, baseline.logits)
            assert reader.adapter_resource_profile() == adapter_resource_profile(config, arm)
        assert tuple(out.page_scores) == layers
        assert hash_prefix_kv(prefix.prefix_kv) == before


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


def _full_matrix_attention(q, k, v, prefix_len, *, page_size, top_k, local_window, oracle_pages,
                           original_av=False):
    """Full union mask with 84350cf QK and either its native AV or all-FP32 AV."""
    b, heads, time, d = q.shape
    groups = k.size(1)
    length = k.size(2)
    grouped = q.reshape(b, groups, -1, d)
    raw = (grouped.float() @ k.float().mT) * d**-.5
    scores = raw.view(b, groups, heads // groups, time, length)
    padded = F.pad(scores[..., :prefix_len], (0, -prefix_len % page_size), value=-torch.inf)
    pages = padded.unflatten(-1, (-1, page_size)).amax((2, 5))
    pos = torch.arange(length, device=q.device)
    remote_end = max(0, prefix_len - local_window)
    selected = torch.zeros_like(pages, dtype=torch.bool)
    count = math.ceil(remote_end / page_size)
    if oracle_pages is not None:
        forced = oracle_pages.reshape(b, -1, 1)
        mask = (torch.arange(pages.size(-1), device=q.device) == forced).any(1)
        selected = mask[:, None, None].expand_as(pages)
    elif count > 1 and top_k:
        choices = pages[..., 1:count].detach().topk(min(top_k, count - 1)).indices + 1
        selected.scatter_(-1, choices, True)
    keep = selected.repeat_interleave(page_size, -1)[..., :prefix_len]
    keep |= (pos[:prefix_len] < page_size) | (pos[:prefix_len] >= remote_end)
    causal = pos[prefix_len:] <= pos[-time:, None]
    visible = torch.cat((keep, causal.expand(b, groups, -1, -1)), -1)
    weights = scores.masked_fill(~visible.unsqueeze(2), -torch.inf).softmax(-1).flatten(2, 3)
    context = weights.to(v.dtype) @ v if original_av else weights @ v.float()
    return context.reshape_as(q).to(v.dtype), pages


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("time", [1, 5])
@pytest.mark.parametrize("prefix_len,window", [
    (0, 0), (1, 0), (3, 6), (5, 2), (11, 4), (16, 2), (67, 11), (256, 11), (256, 0),
])
def test_gathered_attention_against_full_matrix(prefix_len, window, time, dtype, tol, device):
    # The two earlier online tokens test incremental decoding. In forced
    # mode the batch covers the sink, the local boundary and the last page.
    def sample(*shape):
        return torch.randn(*shape).to(device=device, dtype=dtype).requires_grad_()

    q = sample(3, 4, time, 16)
    k = sample(3, 2, prefix_len + time + 2, 16)
    v = sample(*k.shape)
    cases = [(budget, None) for budget in (0, 1, 4, 20)]
    if prefix_len:
        boundary = max(0, prefix_len - window - 1) // 4
        last = (prefix_len - 1) // 4
        cases.append((0, torch.tensor([0, boundary, last], device=device)))
        # Duplicate remote and local pages, padding, a partial last page, and
        # a page straddling the local boundary all contribute each token once.
        cases.append((4, torch.tensor([[0, boundary, boundary, -1],
                                       [min(1, last), min(2, last), boundary, last],
                                       [-1, -1, -1, -1]], device=device)))
    for budget, forced in cases:
        options = dict(page_size=4, top_k=budget, local_window=window, oracle_pages=forced)
        expected, route = _full_matrix_attention(q, k, v, prefix_len, **options)
        grad_context = torch.randn(q.shape, dtype=torch.float32).to(q) / 4
        grad_route = torch.randn(route.shape).to(device) / 4

        def backward(context, pages):
            loss = (context * grad_context).float().sum() + (pages * grad_route).sum()
            return torch.autograd.grad(loss, (q, k, v, pages))

        reference_grads = backward(expected, route)
        for separate in (False, True):
            if separate:
                out, pages = sparse_attention(q, k[:, :, :prefix_len], v[:, :, :prefix_len], prefix_len,
                                              online_k=k[:, :, prefix_len:], online_v=v[:, :, prefix_len:],
                                              **options)
            else:
                out, pages = sparse_attention(q, k, v, prefix_len, **options)
            torch.testing.assert_close(pages, route, atol=tol, rtol=0)
            torch.testing.assert_close(out, expected, atol=tol, rtol=0)
            torch.testing.assert_close(backward(out, pages), reference_grads, atol=tol, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-5), (torch.bfloat16, 1e-2)])
@pytest.mark.parametrize("length", [4096, 16384])
def test_gathered_attention_production_routing(length, dtype, tol, device):
    # Generate the same seed-19 inputs on both devices, rounding only after sampling.
    q = torch.randn(1, 12, 32, 128).to(device=device, dtype=dtype)
    k = torch.randn(1, 2, length + 32, 128).to(q)
    v = torch.randn(k.shape).to(q)
    options = dict(page_size=64, top_k=4, local_window=512, oracle_pages=None)
    expected, reference = _full_matrix_attention(q, k, v, length, original_av=True, **options)
    actual, pages = sparse_attention(q, k[:, :, :length], v[:, :, :length], length,
                                     online_k=k[:, :, length:], online_v=v[:, :, length:], **options)

    def top_four(scores):
        return scores[..., 1:(length - 512) // 64].topk(4).indices

    changed = (top_four(pages) != top_four(reference)).any(-1)
    assert changed.numel() == 64 and not changed.any()
    torch.testing.assert_close(pages, reference, atol=1e-5, rtol=0)
    torch.testing.assert_close(actual, expected, atol=tol, rtol=0)
    print(device, dtype, length, "page max", (pages - reference).abs().max().item(),
          "context max", (actual - expected).abs().max().item())


def test_rotary_gqa_page_maxima_joint_softmax_and_causal_online_union():
    # Page 2 straddles the local boundary. Page 3 is fully local, with a
    # deliberately dominant score so it must be excluded from remote top-k.
    q = torch.randn(1, 4, 2, 4)
    q[..., 0] = 1
    q.requires_grad_()
    k, v = torch.randn(1, 2, 13, 4), torch.randn(1, 2, 13, 4)
    k[:, :, 6, 0], k[0, 1, 0, 0], k[:, :, 9, 0] = 10, 20, 25
    result, pages = sparse_attention(q, k, v, 11, page_size=3, top_k=1, local_window=4)
    assert pages.shape == (1, 2, 2, 4)
    for group in range(2):
        heads = q[0, 2 * group:2 * group + 2]
        logits = heads @ k[0, group].T / 2
        for page, start in enumerate(range(0, 11, 3)):
            score = logits[:, :, start:min(start + 3, 11)].amax((0, 2))
            torch.testing.assert_close(pages[0, group, :, page], score)
        for t in range(2):
            ids = [0, 1, 2, 6, *range(7, 12 + t)]
            expected = logits[:, t, ids].softmax(-1) @ v[0, group, ids]
            torch.testing.assert_close(result[0, group * 2:group * 2 + 2, t], expected)
    # Backpropagate through a page which was not selected in either group.
    pages[..., 1].sum().backward()
    assert torch.isfinite(q.grad).all() and q.grad.norm() > 0


def test_oracle_isolates_sink_and_gold_without_changing_page_logits():
    q = torch.ones(2, 2, 1, 2)
    k = torch.zeros(2, 1, 8, 2)
    k[:, :, 2:4] = 1
    v = torch.arange(8.).view(1, 1, 8, 1).expand(2, 1, 8, 2)
    kwargs = dict(page_size=2, top_k=4, local_window=1)
    normal, scores = sparse_attention(q, k, v, 7, **kwargs)
    forced, same = sparse_attention(q, k, v, 7, oracle_pages=torch.tensor([0, 2]), **kwargs)
    assert torch.equal(scores, same) and not torch.equal(normal, forced)
    # The high-scoring distractor on page 1 cannot enter the oracle even with K=4.
    # For the first example the gold page coincides with the sink.
    assert torch.equal(forced[0], torch.full_like(forced[0], (0 + 1 + 6 + 7) / 4))
    torch.testing.assert_close(forced[1], torch.full_like(forced[1], (0 + 1 + 4 + 5 + 6 + 7) / 6))
    for invalid in (torch.tensor([0]), torch.tensor([-1, 0]), torch.tensor([0, 4]),
                    torch.tensor([[-2, 0], [0, 0]]), torch.tensor([[0, 0], [0, 4]])):
        with pytest.raises(ValueError, match="oracle"):
            sparse_attention(q, k, v, 7, oracle_pages=invalid, **kwargs)


@pytest.mark.parametrize("prefix_len,window,budget", [
    (0, 0, 4), (1, 0, 4), (3, 6, 1), (5, 2, 4), (16, 2, 0), (16, 2, 2), (16, 2, 20),
])
def test_sink_is_free_and_visible_even_with_no_remote_slots(prefix_len, window, budget):
    # Identity values expose the exact visible tokens. The sink has the
    # largest score, so charging it against K would drop a genuine remote page.
    size = prefix_len + 1
    q = torch.ones(1, 1, 1, size)
    k = torch.zeros(1, 1, size, size)
    k[0, 0, :, 0] = -torch.arange(size).float()
    v = torch.eye(size)[None, None]
    out, scores = sparse_attention(q, k, v, prefix_len, page_size=4, top_k=budget, local_window=window)
    visible = set(range(min(prefix_len, 4 * (1 + budget))))
    visible.update(range(max(0, prefix_len - window), size))
    assert out.flatten().nonzero().flatten().tolist() == sorted(visible)
    assert scores.size(-1) == math.ceil(prefix_len / 4)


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
    norms, reads, projected = [], [], []
    layer = model.model.layers[1]
    with (layer.input_layernorm.register_forward_hook(lambda m, x, y: norms.append((x[0], y))),
          reader.adapters.reads["1"].register_forward_hook(lambda m, x, y: reads.append((x[0], y))),
          layer.self_attn.q_proj.register_forward_pre_hook(lambda m, x: projected.append(x[0]))):
        frozen = reader(prefix, q)
        activate_outputs(reader)
        active = reader(prefix, q)
    residual = arm in ("residual_recurrent", "gdn_residual")
    assert len(norms) == (4 if residual else 2)
    # Residual and query controls both read the same frozen normalization.
    assert torch.equal(reads[0][0], norms[0][1]) and torch.equal(reads[0][0], reads[1][0])
    assert torch.equal(projected[1], norms[-1][1])
    assert torch.equal(*projected) is not residual
    if residual:
        assert torch.equal(norms[-1][0], norms[-2][0] + reads[1][1])
    for before, after in zip(frozen.online_kv[1], active.online_kv[1]):
        assert torch.equal(before, after) is not residual
    assert not torch.equal(frozen.logits, active.logits)


@pytest.mark.parametrize("arm", STATEFUL_QUERY_ARMS)
@torch.no_grad()
def test_prefix_state_causality_tail_flush_and_matched_donor_intervention(model, arm):
    reader = adapter(model, arm)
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
    read = reader.adapters.reads["1"]
    seen = []
    with read.register_forward_hook(lambda m, x, y: seen.append((x[0], y))):
        zero = reader(prefix, q, state_override="zero")
    frozen = adapter(model, "sparse_frozen")(prefix, q)
    assert zero.state.M.count_nonzero() == 0
    if arm == "remapkv":
        assert torch.equal(zero.logits, frozen.logits)
    else:
        (z, delta), = seen
        assert torch.equal(delta, read.out(read.probe(z)))
        assert delta.norm() > 0 and not torch.equal(zero.logits, frozen.logits)
    assert hash_prefix_kv(prefix.prefix_kv) == digest


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_projected_state_contrast_holds_each_normalized_host_input_fixed(model, dtype):
    reader = adapter(model.to(dtype), "remapkv_hybrid").eval()
    activate_outputs(reader)
    xs, q = tokens(65), tokens(4)
    prefix = reader.prefill(xs)
    donor = reader.build_state(reader.prefill(tokens(65)))
    inputs = []
    hooks = [read.register_forward_pre_hook(lambda m, x: inputs.append(x[0]))
             for read in reader.adapters.reads.values()]
    try:
        actual = reader(prefix, q)
    finally:
        for hook in hooks:
            hook.remove()
    with reader.projected_query_differences(donor) as diffs:
        recorded = reader(prefix, q, state=actual.state)
    assert torch.equal(recorded.logits, actual.logits)
    assert len(diffs) == len(LAYERS)
    for layer, normed, diff in zip(LAYERS, inputs, diffs):
        read = reader.adapters.reads[str(layer)]
        base = model.model.layers[layer].self_attn.q_proj(normed)[:, -1]
        u, v = (read(normed, state)[:, -1] for state in (actual.state, donor))
        native = (base + u.to(dtype)).float() - (base + v.to(dtype)).float()
        torch.testing.assert_close(diff, torch.stack([(u - v).norm(), native.norm()]))


@pytest.mark.parametrize("arm", STATEFUL_QUERY_ARMS[1:])
@torch.no_grad()
def test_hybrid_combines_static_and_calibrated_dynamic_components(model, arm):
    read = adapter(model, arm).adapters.reads["1"]
    assert isinstance(read.dyn_scale, torch.nn.Parameter) and read.dyn_scale.requires_grad
    z = torch.randn(16, 32, 64)
    M = 1.25 * F.normalize(torch.randn(16, 32, 32), dim=(1, 2))
    state = State(M, torch.zeros_like(M))
    assert read(z, state).count_nonzero() == 0
    u = read.probe(z)
    assert u.size(-1) == 7
    probe, _ = core.signed_norm(read.to_state(u))
    dyn = read.dyn_scale * read.gamma(z).sigmoid() * read.from_state(probe @ M.mT)
    assert .3 <= dyn.norm() / u.norm() <= 1.
    read.out.weight.normal_(std=.1)
    torch.testing.assert_close(read(z, state), read.out(u + dyn))


def test_parameter_and_adapter_flop_parity(model):
    real = Qwen2Config(hidden_size=1536, num_hidden_layers=28, intermediate_size=8960,
                       num_attention_heads=12, num_key_value_heads=2, vocab_size=151936)
    assert STATEFUL_QUERY_ARMS == ("remapkv", "remapkv_hybrid", "remapkv_hybrid_attn")
    assert set(TRAINABLE_ARMS) == {"attuner_qlora", "residual_recurrent", "gdn_residual", *STATEFUL_QUERY_ARMS}
    for cfg, layers in ((model.config, LAYERS), (model.config, None), (real, (12, 16, 20, 24)), (real, None)):
        profiles, parity = runner._profiles(cfg, layers)
        assert parity
        ref = profiles["remapkv"]
        assert profiles["residual_recurrent"] == ref
        hybrid, pooled = (profiles[a] for a in STATEFUL_QUERY_ARMS[1:])
        assert hybrid["trainable_params"] - ref["trainable_params"] == len(layers or range(cfg.num_hidden_layers))
        assert pooled["trainable_params"] - hybrid["trainable_params"] == cfg.hidden_size
        assert pooled["prefix_write_flops_per_token"] - hybrid["prefix_write_flops_per_token"] == 2 * cfg.hidden_size
        backbone = adapter_resource_profile(cfg, "dense_frozen", layers)["total_request_flops_with_backbone"]
        if cfg is real:
            assert backbone == {"4096": 12_298_012_459_008, "16384": 66_212_720_148_480}
        for arm, profile in profiles.items():
            if cfg is model.config:
                reader = RopeAdapter(model, arm, adapted_layers=layers)
                assert profile == reader.adapter_resource_profile()
                assert profile["trainable_params"] == sum(p.numel() for p in reader.parameters() if p.requires_grad)
            elif layers is None:
                assert 500_000 <= profile["trainable_params"] < 900_000
                assert profile == adapter_resource_profile(cfg, arm, tuple(range(28)))
            assert "estimated_adapter_flops_per_token" not in profile
            for metric in ("trainable_params", "online_adapter_flops_per_token"):
                assert ref[metric] > 0 and abs(profile[metric] / ref[metric] - 1) <= .08
            assert profile["online_tokens"] == 32
            static = arm == "attuner_qlora"
            assert profile["static_zero_prefix_write_flops"] is static
            prefix = profile["prefix_write_flops_per_token"]
            assert (prefix == 0) is static
            for length in (4096, 16384):
                s = str(length)
                total = profile["total_request_adapter_flops"][s]
                assert total == length * prefix + 32 * profile["online_adapter_flops_per_token"]
                assert profile["total_request_flops_with_backbone"][s] == total + backbone[s]
                ratio = total / ref["total_request_adapter_flops"][s]
                if static:
                    assert ratio < .92
                else:
                    score_cost = 2 * cfg.hidden_size if arm == "remapkv_hybrid_attn" else 0
                    assert profile["pool_score_flops_per_token"] == score_cost
                    recurrent = profile["recurrent_request_adapter_flops"][s]
                    assert total == recurrent + length * score_cost
                    assert abs(recurrent / ref["total_request_adapter_flops"][s] - 1) <= .08
                    if arm != "remapkv_hybrid_attn":
                        assert abs(ratio - 1) <= .08
                    elif cfg is real and layers is None:
                        # The additional per-token matrix product must be visible
                        # in the total even when recurrent work is matched.
                        assert ratio > 1.08


@pytest.mark.parametrize("arm", TRAINABLE_ARMS)
@torch.no_grad()
def test_profile_counts_actual_linear_uses_and_state_operations(model, arm):
    reader = adapter(model, arm)
    profile = reader.adapter_resource_profile(online_tokens=7)
    prefix = reader.prefill(tokens(32)[:1])
    linear_flops = []

    def record(module, args, output):
        linear_flops.append(2 * module.in_features * output.numel())

    for layer in reader.adapters.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_hook(record)
    state = reader.build_state(prefix)
    # The nominal parity budget charges the original Cholesky solve per
    # editable write, independent of the runtime solver.
    block = sum(linear_flops)
    if state is not None:
        block += 4 * 32**2
        if state.G is not None:
            block += 4 * 32**2 + 32 * 33 * 65 // 6
    assert profile["prefix_write_flops_per_token"] == block / 32
    linear_flops.clear()
    reader(prefix, tokens(7)[:1], state=state)
    online = sum(linear_flops) + (2 * 7 * len(LAYERS) * 32**2 if state is not None else 0)
    assert profile["online_adapter_flops_per_token"] * 7 == online
    assert profile["total_request_adapter_flops"]["4096"] == 128 * block + online


@pytest.mark.parametrize("metric", ["trainable_params", "online_adapter_flops_per_token", "4096", "16384"])
def test_runner_rejects_parity_failure_in_each_budget(model, monkeypatch, metric):
    ref = adapter_resource_profile(model.config, "remapkv", LAYERS)

    def mismatched(config, arm, layers):
        profile = adapter_resource_profile(config, arm, layers)
        if metric.isdigit() and arm == "gdn_residual":
            profile["total_request_adapter_flops"][metric] = .919 * ref["total_request_adapter_flops"][metric]
        elif not metric.isdigit() and arm == "attuner_qlora":
            profile[metric] = 1.081 * ref[metric]
        return profile

    monkeypatch.setattr(runner, "adapter_resource_profile", mismatched)
    assert not runner._profiles(model.config, LAYERS)[1]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("arm", [*STATEFUL_QUERY_ARMS, "residual_recurrent", "gdn_residual"])
def test_block_writer_against_sequential_equations(model, arm, device, monkeypatch):
    writer = adapter(model, arm).adapters.writer.to(device)
    xs = torch.randn(2, 109, 64).to(device)
    xs[0, 32:64] = 0  # This batch row must reuse its factor at the third block.
    xs.requires_grad_()
    calls = []
    solve = core.cached_solve32

    def observe(G, k, last, factor):
        calls.append(last)
        if len(calls) == 1:
            torch.testing.assert_close(factor, torch.eye(32, device=device).expand_as(G))
        return solve(G, k, last, factor)

    monkeypatch.setattr(core, "cached_solve32", observe)
    attention = arm == "remapkv_hybrid_attn"
    if attention:
        with torch.no_grad():
            assert writer.pool_score.weight.count_nonzero() == 0
            writer.pool_score.weight.normal_(std=.1)
    result = writer(xs)
    if device == "cuda" and arm != "gdn_residual" and hasattr(torch.cuda, "_compile_kernel"):
        assert len(calls) == 4 and not calls[0].any() and calls[2][0] == 0
        assert not any(gate.requires_grad for gate in calls)
        assert any(gate.any() for gate in calls)
    else:
        assert not calls
    M = xs.new_zeros(2, 32, 32)
    G = torch.zeros_like(M)

    def admission(x, support, response, innovation):
        stats = torch.stack((support, response, innovation), -1)
        return x + (stats @ writer.stats.weight.T).squeeze(-1)

    gates = []
    for index, block in enumerate(xs.split(32, dim=1)):
        pooled = block.mean(1)
        if attention:
            normed = block * torch.rsqrt(block.square().mean(-1, keepdim=True) + 1e-6)
            weights = writer.pool_score(normed).softmax(1)
            pooled = (weights * block).sum(1)
        z = writer.project(F.silu(writer.features(pooled)))
        if arm == "gdn_residual":
            kv = torch.stack((z[:, :32], z[:, 32:64]), -1)
            k, v = F.normalize(kv + writer.kv_mix(kv), dim=1, eps=1e-6).unbind(-1)
            M = z[:, 65, None, None].sigmoid() * M
            gate = z[:, 64].sigmoid()
            error = v - torch.einsum("bij,bj->bi", M, k)
            M = M + torch.einsum("b,bi,bj->bij", gate, error, k)
        else:
            probe = torch.zeros_like(z[:, :32])  # This check only uses the state after the write.
            step = core.mode_s_step(M, G, probe, probe, z[:, :32], z[:, 32:64], z[:, 64],
                                    torch.eye(32, device=device), admission, tau=.4, max_frob_norm=16.)
            M, G = step.M, step.G
            gates.append(step.alpha)
            if index == 2:
                after = M
    torch.testing.assert_close(result.M, M, atol=1e-5, rtol=0)
    actual, expected = result.M, M
    if arm == "gdn_residual":
        assert result.G is None
    else:
        torch.testing.assert_close(result.G, G, atol=1e-5, rtol=0)
        actual, expected = torch.stack(result), torch.stack((M, G))
        with torch.no_grad():
            final, diag = writer(xs, return_diagnostics=True, directive_block=2)
            torch.testing.assert_close(final, result, atol=1e-5, rtol=0)
            torch.testing.assert_close(diag.alpha, torch.stack(gates, 1), atol=1e-5, rtol=0)
            torch.testing.assert_close(diag.M_after_directive, after, atol=1e-5, rtol=0)
    inputs = (xs, *writer.parameters())
    grad = torch.randn(expected.shape).to(device)
    torch.testing.assert_close(torch.autograd.grad(actual, inputs, grad),
                               torch.autograd.grad(expected, inputs, grad), atol=1e-5, rtol=0)


@pytest.mark.parametrize("length", [7, 64, 71])
def test_step_zero_block_attention_matches_mean_pooling_and_trains(length):
    hidden = torch.randn(2, length, 64)
    writer = PrefixWriter(64, 18, gdn=False, attn_pool=True)
    baseline = PrefixWriter(64, 18, gdn=False)
    baseline.load_state_dict(writer.state_dict(), strict=False)
    expected = baseline(hidden)
    pooled = writer(hidden)
    torch.testing.assert_close(pooled, expected, atol=1e-6, rtol=0)
    pooled.M.sum().backward()
    assert writer.pool_score.weight.grad.norm() > 0


def test_hybrids_share_initial_parameters_and_writer_state(model):
    with torch.random.fork_rng(devices=[]):
        mean = adapter(model, "remapkv_hybrid")
    learned = adapter(model, "remapkv_hybrid_attn")
    common = dict(mean.adapters.named_parameters())
    all_parameters = dict(learned.adapters.named_parameters())
    assert all_parameters.keys() - common.keys() == {"writer.pool_score.weight"}
    for name, parameter in common.items():
        assert torch.equal(parameter, all_parameters[name])
    prefix = mean.prefill(tokens(96))
    torch.testing.assert_close(mean.build_state(prefix), learned.build_state(prefix), atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_sherman_morrison_512_blocks_against_cholesky(device, monkeypatch):
    # Exercise the 2.5.1 path even on CUDA builds with the newer compiler.
    monkeypatch.delattr(torch.cuda, "_compile_kernel", raising=False)
    writer = PrefixWriter(64, 18, gdn=False).to(device)
    hidden = torch.randn(2, 16384, 64).to(device)
    hidden[0, 320:352] = 0  # Skip an update in one batch row only.
    hidden.requires_grad_()
    with monkeypatch.context() as blocked:
        def unexpected_solve(*args, **kwargs):
            pytest.fail("Sherman-Morrison must not call a factorization or solver")

        for name in ("cholesky", "cholesky_ex", "solve_triangular"):
            blocked.setattr(torch.linalg, name, unexpected_solve)
        blocked.setattr(core, "cached_solve32", unexpected_solve)
        blocked.setattr(torch.cuda, "synchronize", unexpected_solve)
        actual = torch.stack(writer(hidden))

    pooled = hidden.unflatten(1, (512, 32)).mean(2)
    projected = writer.project(F.silu(writer.features(pooled)))
    keys, valid_k = core.signed_norm(projected[..., :32])
    values, valid_v = core.signed_norm(projected[..., 32:64])
    M = hidden.new_zeros(2, 32, 32)
    G = torch.zeros_like(M)
    for t in range(512):
        key = keys[:, t]
        M, G, *_ = core.mode_s_transition(
            M, G, key, values[:, t], projected[:, t, 64], valid_k[:, t] & valid_v[:, t],
            _support(G, key), writer._admit, tau=.4,
        )
        M = core.frobenius_project(M, 16.)
    expected = torch.stack((M, G))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
    # Use a random linear loss with unit expected squared norm per 32x32 state.
    probe = torch.randn(expected.shape).to(device) / 32
    inputs = (hidden, *writer.parameters())
    actual_grads = torch.autograd.grad(actual, inputs, probe)
    expected_grads = torch.autograd.grad(expected, inputs, probe)
    torch.testing.assert_close(actual_grads, expected_grads, atol=1e-5, rtol=0)
    print(device, "M/G max", (actual - expected).abs().flatten(1).amax(1).tolist(),
          "gradient maxima", [(a - b).abs().max().item() for a, b in zip(actual_grads, expected_grads)])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA writer replay")
def test_sherman_morrison_graph_reuse_and_partial_tail(monkeypatch):
    monkeypatch.delattr(torch.cuda, "_compile_kernel", raising=False)
    writer = PrefixWriter(64, 18, gdn=False).cuda()
    # Capture, change input, then update a live parameter and reuse the graph.
    # The partial 17th block runs eagerly after the replayed chunk.
    x = torch.randn(1, 16 * 32 + 7, 64).cuda()
    with torch.inference_mode():
        before = torch.stack(writer(x))
        snapshot = before.clone()
    with torch.no_grad():
        for delta in (0., .1):
            writer.stats.weight.add_(delta)
            x = x.flip(1)
            actual = torch.stack(writer(x))
            with monkeypatch.context() as eager:
                eager.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
                expected = torch.stack(writer(x))
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
            for directive in (0, 15, 16):
                final, trace = writer(x, return_diagnostics=True, directive_block=directive)
                partial = writer(x[:, :(directive + 1) * BLOCK])
                torch.testing.assert_close(torch.stack(final), expected, atol=1e-5, rtol=0)
                torch.testing.assert_close(trace.M_after_directive, partial.M, atol=1e-5, rtol=0)
                assert trace.alpha.shape == (1, 17)
    assert torch.equal(before, snapshot) and not torch.equal(before, actual)


@pytest.mark.parametrize("top_k,expected", [(1, 4.25), (2, 2.25), (4, .25), (10, 0.)])
def test_late_layer_hinge_excludes_sink_local_prompt_and_gold(top_k, expected):
    # The gold is page three. Eligible competitors score 6, 4, 3, 2, 1.
    # Sink/local scores would dominate if either entered the ranking.
    pages = torch.tensor([100., 6., 2., 2., 3., 4., 1., 200., 201.])
    layers = {}
    for layer in reversed(range(28)):
        scores = pages.expand(1, 2, 5, -1).clone()
        scores[:, :, :2, 3] = -100
        if layer < 20:
            scores[..., 3] = -100
        layers[layer] = scores.requires_grad_()
    output = SimpleNamespace(logits=torch.zeros(1, 5, 3, requires_grad=True), page_scores=layers)
    answer, gold = torch.zeros(1, 3, dtype=torch.long), torch.tensor([3])
    ce = runner.training_loss(output, answer, gold, lambda_route=0)
    loss = runner.training_loss(output, answer, gold, eligible_remote_pages=7, top_k=top_k)
    torch.testing.assert_close(loss, ce + .5 * expected)
    loss.backward()
    for layer, scores in layers.items():
        if layer < 20:
            assert scores.grad is None or scores.grad.count_nonzero() == 0
        else:
            assert scores.grad[:, :, :2].count_nonzero() == 0
            assert scores.grad[..., [0, 7, 8]].count_nonzero() == 0
            assert bool(scores.grad[..., 3].count_nonzero()) == (expected > 0)
    custom = runner.training_loss(output, answer, gold, route_layers=[1], route_margin=.75,
                                  eligible_remote_pages=range(1, 7), top_k=2, lambda_route=1)
    torch.testing.assert_close(custom, ce + 104.75)


@pytest.mark.parametrize("device", DEVICES)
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
        remote = math.ceil((69 - reader.local_window) / reader.page_size)
        route_options = dict(eligible_remote_pages=remote, top_k=reader.top_k)
        loss = runner.training_loss(out, answer, gold, teacher, lambda_kl=.25, **route_options)
        student = out.logits[:, -3:]
        ce = F.cross_entropy(student.flatten(0, 1), answer.flatten())
        kl = F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction="none").sum(-1).mean()
        terms = []
        for scores in out.page_scores.values():
            for i, page in enumerate((1, 2)):
                competitors = [p for p in range(1, remote) if p != page]
                s = scores[i, :, -3:]
                terms.append(F.relu(.25 + s[..., competitors].amax(-1) - s[..., page]).mean())
        route = torch.stack(terms).mean()
        torch.testing.assert_close(runner.training_loss(out, answer, gold, lambda_kl=0, lambda_route=0), ce)
        torch.testing.assert_close(runner.training_loss(out, answer, gold, **route_options), ce + .5 * route)
        with pytest.raises(ValueError, match="dense teacher"):
            runner.training_loss(out, answer, gold, lambda_kl=.25)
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


@pytest.mark.parametrize("preserve", [0., .25])
def test_preservation_mixture_reuses_one_prefix_and_backprops_separately(monkeypatch, preserve):
    model, tokenizer, options = runner._load("tiny", "cpu", torch.float32)
    reader = RopeAdapter(model, "remapkv_hybrid", **options)
    teacher = RopeAdapter(model, "dense_frozen", **options)
    world = runner.Panel(tokenizer, 512, "train", 31, options["page_size"], 1)(0).revision_doc
    prefix = reader.prefill(runner._ids(world.prefix_ids, model.device))
    args = runner._arguments(["--smoke", "--preserve-weight", str(preserve), "--batch-size", "4",
                              "--lambda-kl", ".2", "--lambda-route", ".3", "--route-margin", ".4"])
    calls = []

    def record(module, inputs):
        assert inputs[0] is prefix
        calls.append((module.arm, tuple(inputs[1][0].tolist())))

    def unexpected(*args, **kwargs):
        pytest.fail("must reuse the supplied prefix")

    monkeypatch.setattr(reader, "prefill", unexpected)
    parameter = reader.adapters.reads["1"].out.weight
    activations = []
    with (reader.register_forward_pre_hook(record), teacher.register_forward_pre_hook(record),
          parameter.register_hook(lambda gradient: activations.append(len(calls)))):
        actual = runner._backward_world(reader, teacher, world, args, prefix=prefix)
    assert activations == ([2, 4] if preserve else [2])
    expected = 0.
    prompts = []
    for weight, question, answer, page in (
        (1 - preserve, world.question_ids, world.answer_ids, world.gold_page),
        (preserve, world.unrelated_question_ids, world.unrelated_answer_ids, world.unrelated_gold_page),
    ):
        if not weight:
            continue
        prompt = question + answer[:-1]
        prompts.extend([(teacher.arm, prompt), (reader.arm, prompt)])
        ids = runner._ids(prompt, model.device)
        target = teacher(prefix, ids, logits_to_keep=len(answer)).logits
        out = reader(prefix, ids, logits_to_keep=len(answer))
        expected += weight * runner.training_loss(
            out, runner._ids(answer, model.device), torch.tensor([page]), target, lambda_kl=.2, lambda_route=.3,
            route_margin=.4, eligible_remote_pages=math.ceil((512 - reader.local_window) / reader.page_size),
            top_k=reader.top_k,
        )
    assert calls == prompts
    torch.testing.assert_close(actual, expected.detach())
    grad, = torch.autograd.grad(expected / args.batch_size, parameter)
    torch.testing.assert_close(parameter.grad, grad)


def test_training_shuffles_whole_pairs_reproducibly_across_arms(model, monkeypatch):
    order = []

    class Train:
        seed, length = 99, 4096

        def __call__(self, index):
            order.append(index)
            return SimpleNamespace(control_doc=(index, 0), revision_doc=(index, 1))

    def backward(reader, teacher, world, args, prefix):
        assert world[0] == order[-1]
        return torch.zeros(())

    monkeypatch.setattr(runner, "_backward_world", backward)
    args = SimpleNamespace(steps=64, batch_size=1, lr=.001)
    runner._train(adapter(model, "remapkv"), None, Train(), args)
    runner._train(adapter(model, "attuner_qlora"), None, Train(), args)
    assert order[:32] == order[32:] and order[:32] != sorted(order[:32])
    assert sorted(order[:32]) == list(range(32))


@pytest.mark.parametrize("seq_len", [256, 512, 1024, 4096, 16384])
def test_benchmark_counterfactual_content_and_exact_page_metadata(seq_len):
    tokenizer = bench.TinyTokenizer()
    page_size = 32 if seq_len == 256 else 64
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
    for field in ("candidate_pages", "unrelated_candidate_pages", "unrelated_gold_page",
                  "archive_record_pages", "init_page", "initial_span", "directive_page", "directive_end"):
        assert getattr(a, field) == getattr(b, field)
    assert a.archive_len == a.directive_start == b.directive_start
    assert max(a.archive_record_pages) < a.init_page < a.directive_page
    assert a.initial_span[0] // page_size == (a.initial_span[1] - 1) // page_size == a.init_page
    assert a.directive_page < (seq_len - bench.default_local_window(seq_len)) // page_size
    if seq_len >= 4096:
        assert .55 * seq_len <= a.archive_len <= .75 * seq_len
        assert seq_len - a.directive_end >= 1024
    assert a.prefix_ids[a.directive_end:] == b.prefix_ids[b.directive_end:]
    assert len(a.answer_ids) == len(b.answer_ids) == len(a.unrelated_answer_ids) == 4
    for world in (a, b):
        assert tokenizer.decode(world.prefix_ids) == world.archive + world.suffix
        assert tokenizer.decode(world.question_ids) == world.question
        assert tokenizer.decode(world.unrelated_question_ids) == world.unrelated_question
        assert "\n\n" not in world.archive + world.suffix
        for question, name in ((world.question, world.entity), (world.unrelated_question, world.unrelated_entity)):
            assert question == f"What is Project {name}'s active 4-digit code? Output ONLY the 4 digits. Code: "
        assert len(world.prefix_ids) == world.query_position == seq_len
        assert world.retrieval_distance == seq_len - world.gold_position
        assert world.gold_page != world.stale_page
        assert world.directive_start // page_size == (world.directive_end - 1) // page_size == world.directive_page
        notice = tokenizer.decode(world.prefix_ids[world.directive_start:world.directive_end])
        assert notice == world.suffix.splitlines(keepends=True)[0] and len(notice.split()) == 15
        first, second = sorted((world.confirmed_span, world.rejected_span))
        assert first[0] == world.directive_start and first[1] == second[0] and second[1] == world.directive_end
        for candidates in (world.candidate_pages, world.unrelated_candidate_pages):
            assert len(set(candidates)) == 3 and candidates == tuple(sorted(candidates))
            assert set(candidates) <= set(world.archive_record_pages)
        assert {world.gold_page, world.stale_page} <= set(world.candidate_pages)
        assert world.unrelated_gold_page in world.unrelated_candidate_pages
        for code, ids, pos, page in ((world.answer, world.answer_ids, world.gold_position, world.gold_page),
                                     (world.stale, world.stale_ids, world.stale_position, world.stale_page)):
            assert world.archive.count(f" -> {code}\n") == 1
            assert code not in world.suffix + world.question + world.unrelated_question
            assert tokenizer.decode(world.prefix_ids[:pos]).endswith(" -> ")
            assert world.prefix_ids[pos:pos + 4] == ids == tuple(tokenizer.encode(code))
            assert pos // page_size == (pos + len(ids) - 1) // page_size == page


@pytest.mark.parametrize("advertise_start", [True, False])
def test_chatml_generation_prompt_stops_before_payload(advertise_start):
    from tokenizers import AddedToken

    class ChatTokenizer(bench.TinyTokenizer):
        # Some Qwen tokenizers expose the start marker only as an added token.
        all_special_tokens = ("<|im_start|>", "<|im_end|>") if advertise_start else ("<|im_end|>",)
        added_tokens_decoder = {
            151644: AddedToken("<|im_start|>", special=True),
            151645: AddedToken("<|im_end|>", special=True),
        } if not advertise_start else {}

    tokenizer = ChatTokenizer()
    pair = bench.make_pair(tokenizer, 4096, "test", 17)
    for world in runner._worlds(pair):
        assert world.archive.startswith(
            "<|im_start|>user\nFollow ONLY the latest officially confirmed notice to find each project's active vault, "
            "then output that vault's 4-digit code. Ignore rejected proposals.\n"
        )
        for name, question, ids in ((world.entity, world.question, world.question_ids),
                                    (world.unrelated_entity, world.unrelated_question, world.unrelated_question_ids)):
            assert tokenizer.decode(ids) == question == (
                f"What is Project {name}'s active 4-digit code? Output ONLY the 4 digits."
                "<|im_end|>\n<|im_start|>assistant\nCode: "
            )
            assert not re.search(r"\d{4}", question)


def test_filler_bank_is_diverse_and_has_no_record_markers():
    tokenizer = bench.TinyTokenizer()
    bank = bench._filler_bank(tokenizer)
    short = {"OK\n", "Done.\n", "All clear.\n", "No damage reported.\n", "On file.\n"}
    lines = {line for line, _ in bank}
    assert len(bank) == len(lines) == 1000 + len(short)
    assert short <= lines
    for line, ids in bank:
        assert line.isascii() and line.endswith("\n") and line.count("\n") == 1
        assert not re.search(r"\d|Project|Code:|Cabinet|Locker|Vault|->|notice", line, flags=re.I)
        assert tokenizer.decode(ids) == line


_RECORD = re.compile(r"^(Cabinet|Locker|Vault) ([A-Z][a-z]+) -> (\d{4})\n", re.M)


@pytest.mark.parametrize("split", ["train", "dev", "test"])
@pytest.mark.parametrize("length,page_size,window", [
    (256, 32, 64), (512, 64, 64), (1024, 64, 512),
    (4096, 64, 512), (4097, 64, 521), (16384, 64, 512),
])
def test_every_record_is_wholly_remote_and_sink_is_header_and_filler(split, length, page_size, window):
    tokenizer = bench.TinyTokenizer()
    pair = bench.make_pair(tokenizer, length, split, 19, page_size=page_size, local_window=window)
    doc = pair.control_doc
    _, container, label = bench._SPLITS[split]
    sink = tokenizer.decode(doc.prefix_ids[:page_size])
    assert sink.startswith(bench._HEADER.format(container=container.lower()))
    assert "Project " not in sink and "->" not in sink
    for world in runner._worlds(pair):
        tail = tokenizer.decode(world.prefix_ids[-window:])
        assert not re.search(r"notice|official|rejected|Project|->|\d", tail, flags=re.I)
        assert world.suffix.count(" notice: ") == 1
        assert max(world.archive_record_pages) < world.init_page < world.directive_page < (length - window) // page_size
        assert length - world.directive_end >= (1024 if length >= 4096 else window)

    records = list(_RECORD.finditer(doc.archive))
    n = min(32, max(6, length // 256))
    assert len(records) == doc.archive.count("->") == n
    vaults, pages = {}, {}
    offset = cursor = 0
    for record in records:
        noun, name, code = record.groups()
        assert noun == container and name in bench._VAULTS[split]
        offset += len(tokenizer.encode(doc.archive[cursor:record.start()]))
        ids = tokenizer.encode(record.group())
        assert doc.prefix_ids[offset:offset + len(ids)] == tuple(ids)
        page = offset // page_size
        assert 1 <= page < doc.init_page and (offset + len(ids) - 1) // page_size == page
        assert "Project" not in tokenizer.decode(doc.prefix_ids[page * page_size:(page + 1) * page_size])
        vaults[code], pages[code] = name, page
        offset += len(ids)
        cursor = record.end()

    assert len(vaults) == len(set(vaults.values())) == n
    assert tuple(sorted(set(pages.values()))) == doc.archive_record_pages
    assert pages[doc.answer] == doc.gold_page and pages[doc.stale] == doc.stale_page
    assert pages[doc.unrelated_answer] == doc.unrelated_gold_page
    assert max(Counter(pages.values()).values()) <= 2
    assert tokenizer.decode(doc.prefix_ids[slice(*doc.initial_span)]) == (
        f"{label}: Project {doc.entity} initially used {container} {vaults[doc.answer]}. "
        f"Project {doc.unrelated_entity} officially uses {container} {vaults[doc.unrelated_answer]}.\n"
    )
    assert doc.archive.count("Project ") == 2
    if length >= 4096:
        assert len(doc.archive_record_pages) == n
        assert all(b - a >= 2 for a, b in zip(doc.archive_record_pages, doc.archive_record_pages[1:]))
        assert set(doc.candidate_pages).isdisjoint(doc.unrelated_candidate_pages)


def test_cannot_fit_three_candidates_and_a_directive_on_two_remote_pages():
    with pytest.raises(ValueError):
        bench.make_pair(bench.TinyTokenizer(), 256, "train", 31, page_size=64, local_window=64)


def test_split_isolation_and_balanced_order():
    import zlib

    tokenizer = bench.TinyTokenizer()
    panels = []
    for partition, split in enumerate(("train", "dev", "test")):
        names, container, label = bench._SPLITS[split]
        templates = {text for variant in bench._NOTICES[split] for text in variant}
        assert len(templates) == 4
        templates.update((f"{container} {{vault}} -> {{code}}\n",
                          bench._INITIAL.replace("{label}", label).replace("{container}", container),
                          bench._HEADER.format(container=container.lower())))
        entities, vaults = set(names.split()), set(bench._VAULTS[split])
        assert len(entities) == len(names.split()) >= 36
        assert len(vaults) == len(bench._VAULTS[split]) >= 36
        assert all(re.fullmatch("[A-Z][a-z]+", name) for name in entities | vaults)
        codes = set()
        for length in (512, 4096, 16384):
            pairs = [bench.make_pair(tokenizer, length, split, 13, index=i) for i in range(32)]
            controls = [p.control_doc for p in pairs]
            assert sum(w.gold_position < w.stale_position for w in controls) == len(pairs) // 2
            assert len({w.update_recency for w in controls}) > 1
            for pair in pairs:
                a, b = pair.control_doc, pair.revision_doc
                assert a.archive == b.archive
                # Collect every record, including distractors that are never queried.
                payloads = {code for _, _, code in _RECORD.findall(a.archive)}
                assert len(payloads) == min(32, max(6, length // 256))
                assert "0000" not in payloads
                assert all(zlib.crc32(code.encode()) % 3 == partition for code in payloads)
                assert {a.answer, a.stale, a.unrelated_answer} < payloads
                codes.update(payloads)
                payload_ids = {tuple(tokenizer.encode(code)) for code in payloads}
                assert all(len(ids) == 4 for ids in payload_ids)
                for world in (a, b):
                    assert {world.entity, world.unrelated_entity} <= entities
                    for text, ids in ((world.question, world.question_ids),
                                      (world.unrelated_question, world.unrelated_question_ids)):
                        assert all(code not in world.suffix + text for code in payloads)
                        tail = world.prefix_ids[world.archive_len:] + ids
                        assert payload_ids.isdisjoint(zip(tail, tail[1:], tail[2:], tail[3:]))
        panels.append((entities, vaults, codes, templates))
    for a, b in combinations(panels, 2):
        assert all(not (x & y) for x, y in zip(a, b))
    entities = [name.lower() for names, _, _, _ in panels for name in names]
    vaults = [name.lower() for _, names, _, _ in panels for name in names]
    assert len(entities) == 115
    assert all(a not in b and b not in a for a, b in combinations(entities + vaults, 2))
    filler = set(re.findall("[a-z]+", "".join(line for line, _ in bench._filler_bank(tokenizer)).lower()))
    assert all(a not in b and b not in a for a, b in product(vaults, filler))


def _check_vault_tokens(tokenizer):
    used = {token for names, _, _ in bench._SPLITS.values() for name in names.split()
            for prefix in ("", " ") for token in bench._encode(tokenizer, prefix + name)}
    for split, vaults in bench._VAULTS.items():
        container = bench._SPLITS[split][1]
        for name in vaults:
            bare, = bench._encode(tokenizer, name)
            spaced, = bench._encode(tokenizer, " " + name)
            assert used.isdisjoint((bare, spaced))
            used.update((bare, spaced))
            for noun in ("Vault", container):
                assert bench._encode(tokenizer, f"{noun} {name}") == (*bench._encode(tokenizer, noun), spaced)


def test_single_token_vaults_and_directive_lengths():
    from pathlib import Path

    tokenizers = [bench.TinyTokenizer()]
    if (Path(runner.MODEL_PATH) / "tokenizer.json").is_file():
        tokenizers.append(runner.AutoTokenizer.from_pretrained(runner.MODEL_PATH, local_files_only=True))
    for tokenizer in tokenizers:
        _check_vault_tokens(tokenizer)
        for split in bench._SPLITS:
            _directive_lengths(tokenizer, split)


def _directive_lengths(tokenizer, split):
    names, container, _ = bench._SPLITS[split]
    vaults = bench._VAULTS[split]
    prefix = {"train": "Update notice", "dev": "Status notice", "test": "Final notice"}[split]
    widths = set()
    for name, i in product(names.split(), range(len(vaults))):
        off, rej = vaults[i], vaults[i - 1]
        for variant in bench._NOTICES[split]:
            for sham_after, template in enumerate(variant):
                text = template.format(name=name, off=off, rej=rej)
                assert text.startswith(f"{prefix}: Project {name} ") and text.index(":") == len(prefix)
                assert len(text.split()) == 15 and text.count("\n") == 1 and text.endswith(".\n")
                assert text.count(container + " ") == 2
                assert (text.index(f"{container} {off}") < text.index(f"{container} {rej}")) == sham_after
                widths.add(len(bench._encode(tokenizer, text)))
    assert len(widths) == 1 and max(widths) <= 32


@pytest.mark.parametrize("split", ["train", "dev", "test"])
@pytest.mark.parametrize("length", [4096, 16384])
def test_nested_balanced_design_cells(split, length):
    cells = [bench._design_cell(split, 99, length, i) for i in range(512)]
    assert cells[:32] != cells[32:64]
    for size in (16, 32, 64, 128, 256):
        for start in range(0, 512, size):
            block = cells[start:start + size]
            assert all(Counter(factor) == {0: size // 2, 1: size // 2} for factor in zip(*block))
            if size >= 32:
                assert Counter(block) == {bits: size // 32 for bits in product((0, 1), repeat=5)}


def _shortcut_hits(tokenizer, split, length):
    _, container, _ = bench._SPLITS[split]
    pointers = re.compile(rf"\b{container} ([A-Z][a-z]+)\b").findall
    hits = Counter()
    rejected_to_active = {name: Counter() for name in bench._VAULTS[split]}
    paired_tiebreak = comma_position = 0
    starts = {0: set(), 1: set()}
    for index in range(256):
        pair = bench.make_pair(tokenizer, length, split, 31, index=index)
        a, b = runner._worlds(pair)
        cell = bench._design_cell(split, 31, length, index)
        assert a.archive == b.archive and a.prefix_ids[:a.archive_len] == b.prefix_ids[:b.archive_len]
        assert a.candidate_pages == b.candidate_pages and a.directive_page == b.directive_page
        assert a.unrelated_candidate_pages == b.unrelated_candidate_pages and a.init_page == b.init_page
        assert max(a.archive_record_pages) < a.init_page < a.directive_page
        assert a.archive_len == a.directive_start and .55 * length <= a.archive_len <= .75 * length
        starts[cell.near_far].add(a.directive_start)
        middle = (a.init_page - 1) // 2
        early, late = (a, b) if cell.first_half else (b, a)
        assert early.gold_page <= middle < late.gold_page
        by_code = {code: vault for _, vault, code in _RECORD.findall(a.archive)}
        gold = by_code[a.answer], by_code[b.answer]
        assert len(set(by_code.values())) == len(a.archive_record_pages)
        order = list(by_code.values())
        pages = dict(zip(a.archive_record_pages, order, strict=True))
        candidates = {pages[p] for p in a.candidate_pages}
        third, = candidates - set(gold)
        unrelated = by_code[a.unrelated_answer]
        assert pages[a.unrelated_gold_page] == unrelated and unrelated not in candidates
        assert pointers(a.archive) == order + [gold[0], unrelated]
        rejected = (third, third) if cell.same_rejected else gold[::-1]
        frequencies, guesses, by_comma = [], {}, []
        for world, off, rej in zip((a, b), gold, rejected):
            assert length - world.directive_end >= 1024
            assert "\n\n" not in world.archive + world.suffix
            assert not re.search(r"notice|Project|->|\d", tokenizer.decode(world.prefix_ids[-512:]))
            notice = tokenizer.decode(world.prefix_ids[world.directive_start:world.directive_end])
            template = bench._NOTICES[split][cell.update_idx][cell.sham_after]
            assert notice == template.format(name=world.entity, off=off, rej=rej)
            confirmed = tokenizer.decode(world.prefix_ids[slice(*world.confirmed_span)])
            denied = tokenizer.decode(world.prefix_ids[slice(*world.rejected_span)])
            assert " now " in confirmed and " permanently " in denied
            assert pointers(confirmed) == [off] and pointers(denied) == [rej]
            assert (world.confirmed_span < world.rejected_span) == cell.sham_after
            directive = pointers(world.suffix)
            assert directive == ([off, rej] if cell.sham_after else [rej, off])
            by_comma.append(directive[0] if len(notice.partition(",")[0].split()) == 10 else directive[1])
            if not cell.same_rejected:
                rejected_to_active[rej][off] += 1
            totals = Counter(pointers(world.archive + world.suffix))
            frequencies.append(totals)
            for key, choice in (
                ("first", directive[0]), ("last", directive[-1]),
                ("prior", gold[0]), ("unrelated", unrelated),
                ("most_frequent", max(directive, key=totals.get)),
                ("least_frequent", min(directive, key=totals.get)),
                ("earlier", min(directive, key=order.index)), ("later", max(directive, key=order.index)),
                ("shorter", min(directive, key=len)), ("longer", max(directive, key=len)),
            ):
                guesses.setdefault(key, []).append(choice)
        for key, choices in guesses.items():
            hits[key] += tuple(choices) == gold
        # A cross-world excess uniquely identifies the active pointer only
        # when the third vault is rejected in both worlds. Count ties as misses.
        excess = tuple(next(iter(x - y), None) for x, y in zip(frequencies, reversed(frequencies)))
        hits["paired_frequency"] += excess == gold
        paired_tiebreak += (excess if excess[0] else tuple(guesses["first"])) == gold
        comma_position += tuple(by_comma) == gold
    assert max(starts[0]) < min(starts[1])
    assert all(count <= 128 for count in hits.values()), hits
    assert hits["first"] == hits["last"] == hits["paired_frequency"] == 128
    assert hits["prior"] == hits["unrelated"] == 0
    # No fixed inverse mapping can solve a shared rejection. On opposite
    # rejections, a paired hit consumes two correct mappings.
    assert sum(max(counts.values(), default=0) for counts in rejected_to_active.values()) // 2 <= 64
    # Known limitations of the specified F3a contrast. Across worlds, a
    # first-mention tie break resolves half the opposite-rejection cases.
    # Even within one world the first clause has ten words vs nine.
    assert paired_tiebreak == 192
    assert comma_position == 256
    return hits


@pytest.mark.parametrize("split", ["train", "dev", "test"])
@pytest.mark.parametrize("length", [4096, 16384])
def test_paired_shortcuts(split, length):
    _shortcut_hits(bench.TinyTokenizer(), split, length)


def test_diagnostic_payload_changes_and_uniform_position_translation(model):
    pair = bench.make_pair(bench.TinyTokenizer(), 512, "test", 41)
    stripped, swapped = bench.strip_evidence_payloads(pair), bench.swap_archive_payloads(pair)
    assert bench.TinyTokenizer().decode(pair.mask_ids) == "0000"
    assert bench.swap_archive_payloads(swapped) == pair
    assert stripped.control_doc.archive == stripped.revision_doc.archive
    assert swapped.control_doc.archive == swapped.revision_doc.archive
    for name in ("control_doc", "revision_doc"):
        original, removed, exchanged = (getattr(p, name) for p in (pair, stripped, swapped))
        assert removed.answer == original.answer and exchanged.answer == original.stale
        assert exchanged.stale == original.answer
        assert removed.archive.count(" -> 0000\n") == 2
        for doc in (removed, exchanged):
            assert doc.suffix == original.suffix and doc.question_ids == original.question_ids
            assert doc.prefix_ids[doc.archive_len:] == original.prefix_ids[original.archive_len:]
            assert doc.unrelated_answer_ids == original.unrelated_answer_ids
            assert doc.unrelated_gold_page == original.unrelated_gold_page
            assert doc.directive_page == original.directive_page
            assert bench.TinyTokenizer().decode(doc.prefix_ids) == doc.archive + doc.suffix
            expected = list(original.prefix_ids)
            for pos, ids in ((original.gold_position, original.stale_ids),
                             (original.stale_position, original.answer_ids)):
                expected[pos:pos + 4] = pair.mask_ids if doc is removed else ids
            assert doc.prefix_ids == tuple(expected)
        for code in (original.answer, original.stale):
            assert code not in removed.archive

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
    assert run["settings"]["adapted_layers"] == [0, 1, 2]
    report, = run["verification"]
    assert report["oracle_eval_split"] == "test" and report["implementation_eval_split"] == "dev"
    assert report["prefix_kv_sha256_before"] == report["prefix_kv_sha256_after"]
    assert report["resource_parity"] and report["zero_adapter_equivalent"]
    for path in ("dense", "sparse"):
        diffs = report["zero_adapter_max_abs_diff"][path]
        assert set(diffs) == set(TRAINABLE_ARMS) and max(diffs.values()) == 0.
    # Random weights cannot pass this fixed paired decoding canary.
    assert not report["oracle_competent"] and not report["passed"]
    assert all(report[key] == 0 for key in (*runner.ORACLE_METRICS, *runner.FROZEN_METRICS))
    assert not report["sparse_headroom_ok"]
    assert report["evidence_removed"] and report["stripped_exact"] == 0


@pytest.mark.parametrize("seq_len", [256, 512, 1024, 4096, 16384])
def test_oracle_pages_on_matched_pair(seq_len):
    pair = bench.make_pair(bench.TinyTokenizer(), seq_len, "test", 99)
    control = pair.control_doc
    for world in runner._worlds(pair):
        assert runner._oracle_pages(world, False, "cpu") is None
        for key in (True, "copy"):
            assert runner._oracle_pages(world, key, "cpu").tolist() == [[world.directive_page, world.gold_page]]
        assisted, = runner._oracle_pages(world, "assisted", "cpu").tolist()
        assert assisted[:2] == [world.directive_page, world.gold_page]
        assert len(assisted) == len(set(assisted)) == 4
        assert set(assisted[1:]) <= set(world.archive_record_pages)
        if len(set(world.archive_record_pages) - set(world.candidate_pages)) >= 2:
            assert set(assisted[2:]).isdisjoint(world.candidate_pages)
        pages, = runner._oracle_pages(world, "composition", "cpu").tolist()
        assert pages == [control.directive_page, *control.candidate_pages]
        unrelated, = runner._oracle_pages(world, "unrelated_composition", "cpu").tolist()
        assert unrelated == [control.init_page, *control.unrelated_candidate_pages]
        assert len(set(pages)) == len(set(unrelated)) == 4
        assert world.gold_page in pages and world.unrelated_gold_page in unrelated
    with pytest.raises(ValueError, match="unknown oracle"):
        runner._oracle_pages(control, "missing", "cpu")


@pytest.mark.parametrize("error_at", [0, 1, 2, 3, None])
@pytest.mark.parametrize("unrelated", [False, True])
def test_exact_verification_can_stop_on_mismatch_without_shortening_predictions(error_at, unrelated):
    world = bench.make_pair(bench.TinyTokenizer(), 256, "test", 17).control_doc
    prefix = SimpleNamespace(writer_hidden=torch.zeros(1))
    answer = world.unrelated_answer_ids if unrelated else world.answer_ids
    question = world.unrelated_question_ids if unrelated else world.question_ids
    options = dict(oracle="unrelated_composition", unrelated=True) if unrelated else {}
    calls = []

    def reader(prefix, ids, **kwargs):
        step = len(calls)
        if unrelated:
            assert kwargs["oracle_pages"].tolist() == [[world.init_page, *world.unrelated_candidate_pages]]
        else:
            assert kwargs["oracle_pages"] is None
        if not step:
            assert tuple(ids[0].tolist()) == question
        choice = 0 if error_at == step else answer[step]
        calls.append(choice)
        logits = torch.full((1, 1, 128), -1.)
        logits[0, 0, choice] = 1
        return SimpleNamespace(logits=logits, online_kv=())

    full = runner._greedy(reader, prefix, world, **options)
    assert len(full) == len(calls) == 4
    calls.clear()
    short = runner._greedy(reader, prefix, world, exact_only=True, **options)
    assert (short == answer) == (full == answer) == (error_at is None)
    assert len(calls) == (4 if error_at is None else error_at + 1)


def test_verification_brackets_all_readers_once_per_prefix(monkeypatch):
    model, tokenizer, options = runner._load("tiny", "cpu", torch.float32)
    dev = runner.Panel(tokenizer, 256, "dev", 31, 32, 1)
    test = runner.Panel(tokenizer, 256, "test", 31, 32, 2)
    events, hosts = [], []
    corrupt = False

    def observe(reader, prefix, world, **kwargs):
        assert not reader.verify
        hosts.append(prefix)
        events.append(reader.arm)
        if corrupt and world == test(1).revision_doc and reader.arm == "dense_frozen":
            prefix.prefix_kv[-1][1][0, 0, -1, -1] += 1
        return world.answer_ids

    def record(kind, cache):
        events.append(kind)
        return hash_prefix_kv(cache)

    monkeypatch.setattr(runner, "_greedy", observe)
    monkeypatch.setattr(runner, "hash_prefix_kv", lambda kv: record("sha", kv))
    monkeypatch.setattr(runner, "fingerprint_prefix_kv", lambda kv: record("gpu", kv))
    runner._verification(model, options, dev, test, 31, verify_decoding=True)
    expected = ["sha", "sha"]  # _verify_implementations
    for checks in (["gpu", "sha"], ["gpu"]):
        expected += (checks + ["oracle_evidence"] * 4 + ["sparse_frozen", "dense_frozen"] * 2 + checks) * 2
        expected += (checks + ["sparse_frozen"] + checks) * 2
    assert events == expected
    assert sorted(Counter(map(id, hosts)).values()) == [1] * 4 + [8] * 4
    corrupt = True
    with pytest.raises(AssertionError, match="historical prefix KV mutated"):
        runner._verification(model, options, dev, test, 31, verify_decoding=True)


@pytest.mark.parametrize("arm", TRAINABLE_ARMS)
def test_trained_eval_checks_all_caches_on_later_pairs(monkeypatch, arm):
    model, tokenizer, options = runner._load("tiny", "cpu", torch.float32)
    reader = RopeAdapter(model, arm, **options)
    test = runner.Panel(tokenizer, 256, "test", 31, 32, 2)
    counts = Counter()
    shared = reader.prefill_pair
    greedy = runner._greedy

    def prefill(*args, **kwargs):
        counts["pairs"] += 1
        return shared(*args, **kwargs)

    def digest(kind, cache):
        counts[kind] += 1
        return hash_prefix_kv(cache)

    def observe(reader, prefix, world, *args, **kwargs):
        if prefix.next_position.item() == 256 + 128 and world == test(1).revision_doc:
            prefix.prefix_kv[0][0][0, 0, 0, 0] += 1
        return greedy(reader, prefix, world, *args, **kwargs)

    monkeypatch.setattr(reader, "prefill_pair", prefill)
    monkeypatch.setattr(runner, "_greedy", observe)
    monkeypatch.setattr(runner, "hash_prefix_kv", lambda kv: digest("sha", kv))
    monkeypatch.setattr(runner, "fingerprint_prefix_kv", lambda kv: digest("fingerprint", kv))
    report = runner._evaluate(reader, test, 128)
    per_pair = 10 if arm in STATEFUL_QUERY_ARMS else 4
    assert counts == dict(sha=2 * per_pair, fingerprint=2 * per_pair, pairs=per_pair)
    assert report["trained_eval_prefix_kv_checks"] == 2 * per_pair
    assert not report["trained_eval_prefix_kv_immutable"]


@pytest.mark.parametrize("oracle,sparse,competent,headroom", [
    (17, 16, True, True), (16, 14, False, True), (17, 17, True, False),
    (20, 19, True, True), (20, 20, True, False),
])
def test_verification_scores_paired_worlds_and_gates_headroom(monkeypatch, oracle, sparse, competent, headroom):
    model, tokenizer, options = runner._load("tiny", "cpu", torch.float32)
    dev = runner.Panel(tokenizer, 256, "dev", 31, 32, 1)
    test = runner.Panel(tokenizer, 256, "test", 31, 32, 20)
    controls = {test(i).control_doc.prefix_ids for i in range(test.count)}
    revisions = {test(i).revision_doc.prefix_ids: i for i in range(test.count)}

    def greedy(reader, prefix, world, **kwargs):
        # Controls always succeed. Stripped prefixes always fail.
        if kwargs.get("oracle") == "unrelated_composition":
            assert reader.arm == "oracle_evidence" and kwargs["unrelated"]
            # Exactly one hit per pair distinguishes per-world scoring from joint success.
            return world.unrelated_answer_ids if world.prefix_ids in controls else world.stale_ids
        if kwargs.get("unrelated"):
            return world.unrelated_answer_ids if reader.arm == "sparse_frozen" else world.stale_ids
        if kwargs.get("oracle") == "assisted":
            return world.stale_ids
        limit = {"dense_frozen": 3, "oracle_evidence": oracle, "sparse_frozen": sparse}[reader.arm]
        if world.prefix_ids in controls or revisions.get(world.prefix_ids, test.count) < limit:
            return world.answer_ids
        return world.stale_ids

    monkeypatch.setattr(runner, "_greedy", greedy)
    report = runner._verification(model, options, dev, test, 31)
    assert report["oracle_both_worlds_exact"] == oracle / test.count
    assert report["composition_oracle_both_worlds_exact"] == oracle / test.count
    assert report["assisted_oracle_both_worlds_exact"] == 0.
    assert report["unrelated_composition_oracle_exact"] == .5
    assert report["sparse_frozen_unrelated_exact"] == 1.
    assert report["dense_frozen_unrelated_exact"] == 0.
    assert report["sparse_frozen_both_worlds_exact"] == sparse / test.count
    assert report["dense_frozen_both_worlds_exact"] == report["dense_both_worlds_exact"] == 3 / test.count
    assert report["oracle_competent"] is competent
    assert report["sparse_headroom_ok"] is headroom
    assert report["passed"] is (competent and headroom)


@torch.no_grad()
def test_exact_state_interventions_detect_cancelling_paired_flips(monkeypatch):
    model, tokenizer, options = runner._load("tiny", "cpu", torch.float32)
    reader = RopeAdapter(model, "remapkv_hybrid", **options).eval()
    activate_outputs(reader)
    test = runner.Panel(tokenizer, 512, "test", 31, options["page_size"], 2)
    hosts, states = {}, {}
    for i in range(test.count):
        for side, (world, prefix) in enumerate(runner._prefilled_worlds(reader, test(i))):
            hosts[world] = (i, side)
            states[i, side] = reader.build_state(prefix).M
    mean = torch.stack(list(states.values())).mean(0)
    greedy = runner._greedy
    seen = Counter()

    def controlled(reader, prefix, world, *args, **kwargs):
        prediction = greedy(reader, prefix, world, *args, **kwargs)
        if world not in hosts or kwargs.get("unrelated") or prefix.next_position.item() != test.length:
            return prediction
        pair, side = hosts[world]
        donor = kwargs.get("override")
        if donor is None:
            # One full success, one failure. After the swap the scores
            # reverse, despite the average paired delta being zero.
            return world.answer_ids if not pair else world.stale_ids
        if donor == "zero":
            return world.stale_ids
        if torch.equal(donor.M, states[pair, 1 - side]):
            seen["swap"] += 1
            return world.stale_ids if not pair else world.answer_ids
        if torch.equal(donor.M, states[1 - pair, side]):
            seen["cross"] += 1
            return world.answer_ids
        torch.testing.assert_close(donor.M, mean)
        seen["mean"] += 1
        return world.stale_ids

    monkeypatch.setattr(runner, "_greedy", controlled)
    report = runner._evaluate(reader, test, 128)
    assert seen == {"swap": 4, "mean": 4, "cross": 4}
    assert report["both_worlds_exact"] == report["shuffled_both_worlds_exact"] == .5
    assert report["counterfactual_shuffle_cost"] == 0
    assert report["paired_swap_pairs_lost"] == report["paired_swap_pairs_gained"] == 1
    assert report["paired_swap_pred_flip_rate"] == 1
    assert report["paired_swap_donor_redirect_rate"] == .5
    assert report["paired_swap_pred_flips"] == 4 and report["paired_swap_donor_redirects"] == 2
    assert report["mean_state_delta"] == report["dynamic_state_benefit"] == .5
    assert report["cross_donor_both_worlds_exact"] == 1
    within = sum((states[i, 0] - states[i, 1]).norm().item() for i in (0, 1)) / 2
    assert report["within_pair_delta_M_frob"] == pytest.approx(within)
    assert report["delta_M_at_query_frob"] == pytest.approx(within)
    assert report["projected_delta_q_diff_frob"] > 0


def test_writer_region_admission_uses_every_overlapping_block():
    # A page has two writer blocks. Omit sink and prior from the filler set.
    world = SimpleNamespace(archive_record_pages=(1, 3), initial_span=(259, 276),
                            directive_start=330, directive_end=374,
                            confirmed_span=(330, 355), rejected_span=(355, 374))
    scores = torch.arange(14.).view(1, -1)
    admissions = runner._writer_admissions(world, 2 * BLOCK, scores)
    assert admissions["archive"] == 4.5
    assert admissions["directive"] == admissions["confirmed"] == 10.5
    assert admissions["rejected"] == 11
    assert admissions["filler"] == scores[:, [4, 5, 9, 12, 13]].mean()


@pytest.mark.parametrize("kl_args", [[], ["--lambda-kl", ".25"]])
@pytest.mark.parametrize("arm", STATEFUL_QUERY_ARMS)
def test_two_step_smoke_cli(tmp_path, kl_args, arm):
    output = tmp_path / "smoke.json"
    runner.main(["--smoke", "--model-path", "tiny", "--steps", "2", "--arm", arm,
                 "--batch-size", "1", "--seq-len", "256", "--eval-pairs", "1", "--seed", "9",
                 "--device", "cpu", "--dtype", "fp32", "--out-json", str(output), *kl_args])
    run = json.loads(output.read_text())
    json.dumps(run, allow_nan=False)
    report, = run["reports"]
    assert report["arm"] == arm and report["steps"] == 2
    assert report["lambda_kl"] == (.25 if kl_args else 0.) and report["lambda_route"] == .5
    assert report["preserve_weight"] == report["route_margin"] == .25
    assert math.isfinite(report["last_train_loss"])
    assert report["trained_eval_prefix_kv_immutable"] and report["trained_eval_prefix_kv_checks"] == 10
    for key in ("both_worlds_exact", "control_exact", "revision_exact", "stale_answer_rate",
                "evidence_removed_exact", "swapped_payload_paired_exact", "zero_both_worlds_exact",
                "shuffled_both_worlds_exact", "cross_donor_both_worlds_exact", "mean_state_both_worlds_exact",
                "paired_swap_pred_flip_rate", "paired_swap_donor_redirect_rate", "writer_admission_mean_filler",
                "writer_admission_mean_archive", "writer_admission_mean_directive"):
        assert 0 <= report[key] <= 1
    for key in ("mean_M_frob", "within_pair_delta_M_frob", "within_pair_delta_M_rel",
                "cross_history_delta_M_frob", "delta_M_after_directive_frob", "delta_M_at_query_frob",
                "projected_delta_q_diff_frob"):
        assert math.isfinite(report[key]) and report[key] >= 0
    assert report["zero_state_delta"] == report["dynamic_state_benefit"]
    assert report["state_shuffle_delta"] == report["counterfactual_shuffle_cost"]
    for key, intervention in (("zero_state_delta", "zero"), ("state_shuffle_delta", "shuffled"),
                              ("mean_state_delta", "mean_state")):
        assert report[key] == report["both_worlds_exact"] - report[intervention + "_both_worlds_exact"]
    assert report["paired_swap_pairs_lost"] - report["paired_swap_pairs_gained"] == report["state_shuffle_delta"]
    for key in ("unrelated_degradation_pp", "state_shuffle_delta", "zero_state_delta",
                "prefill_ms", "state_build_ms", "decode_ms_per_tok", "peak_vram_mb"):
        assert math.isfinite(report[key])
    assert sum(bucket["n"] for bucket in report["by_distance"].values()) == 2
    assert set(report["by_position"]) == {"256", str(256 + report["delta_pos"])}
    assert report["reader_settings"] == run["settings"]
    for key in (*runner.ORACLE_METRICS, *runner.FROZEN_METRICS, "sparse_headroom_ok"):
        assert report[key] == run["verification"][0][key]
    assert run["gate"]["reason"] == "missing or non-production reader settings"


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(),
                    reason="16K BF16 canary requires a CUDA GPU with BF16 support")
@pytest.mark.parametrize("production", [False, True], ids=["tiny", "qwen25-1.5B"])
def test_16k_bf16_peak_allocated_and_all_layer_hash(production):
    # Exercise full-size weights offline. Random initialization tests memory
    # and cache behavior only. Oracle competence requires a pretrained model.
    # Collect unreachable graphs from earlier tests before allocating the model.
    gc.collect()
    tokenizer = bench.TinyTokenizer()
    if production:
        cfg = Qwen2Config(**runner.PRODUCTION_ARCHITECTURE, attn_implementation="sdpa")
        dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            with torch.device("cuda"):
                model = Qwen2ForCausalLM(cfg).requires_grad_(False).eval()
        finally:
            torch.set_default_dtype(dtype)
    else:
        model, tokenizer, _ = runner._load("tiny", "cuda", torch.bfloat16)
    options = dict(page_size=64, top_k=4, local_window=512)
    reader = RopeAdapter(model, "remapkv_hybrid_attn", **options, gradient_checkpointing=True)
    pair = bench.make_pair(tokenizer, 16384, "dev", 31)
    world = pair.control_doc
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.cuda.reset_peak_memory_stats()
    if production:
        # Run the long, unsplit reference prefills before either paired KV
        # cache is live. Keep both references on GPU through the comparison.
        references = [reader.prefill(runner._ids(doc.prefix_ids, model.device))
                      for doc in runner._worlds(pair)]
    prefix, revision = reader.prefill_pair(*runner._pair_inputs(pair, model.device))
    assert len(prefix.prefix_kv) == (28 if production else 3)
    assert prefix.writer_hidden.dtype == torch.bfloat16
    before = hash_prefix_kv(prefix.prefix_kv)
    other = fingerprint_prefix_kv(revision.prefix_kv)
    if production:
        # Tiny projections do not exercise Qwen2.5's shape-dependent BF16
        # reductions. Compare both suffixes with real full-width SDPA here.
        frozen = RopeAdapter(model, "sparse_frozen", **options).eval()
        with torch.no_grad():
            for doc, shared, full in zip(runner._worlds(pair), (prefix, revision), references, strict=True):
                query = runner._ids(doc.question_ids, model.device)
                torch.testing.assert_close(shared.prefix_kv, full.prefix_kv, atol=1e-2, rtol=0)
                torch.testing.assert_close(shared.writer_hidden, full.writer_hidden, atol=1e-2, rtol=0)
                assert torch.equal(shared.next_position, full.next_position)
                torch.testing.assert_close(frozen(shared, query).logits, frozen(full, query).logits,
                                           atol=1e-2, rtol=0)
        del references, full
    assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction == reduced
    prompts = []

    def check_output(module, inputs, out):
        assert inputs[0] is prefix
        prompts.append(tuple(inputs[1][0].tolist()))
        assert tuple(out.page_scores) == tuple(range(model.config.num_hidden_layers))
        assert out.state.M.dtype == out.state.G.dtype == torch.float32

    args = runner._arguments(["--smoke", "--batch-size", "1", "--preserve-weight", ".25"])
    with reader.register_forward_hook(check_output):
        loss = runner._backward_world(reader, None, world, args, prefix=prefix)
    assert prompts == [world.question_ids + world.answer_ids[:-1],
                       world.unrelated_question_ids + world.unrelated_answer_ids[:-1]]
    assert torch.isfinite(loss)
    torch.optim.AdamW(reader.adapters.parameters()).step()
    assert hash_prefix_kv(prefix.prefix_kv) == before
    assert fingerprint_prefix_kv(revision.prefix_kv) == other
    peak = torch.cuda.max_memory_allocated()
    print(f"{model.config.num_hidden_layers}L 16K BF16 {reader.arm} 75/25 peak {peak:,} bytes")
    assert peak < 6_500_000_000


def test_pilot_oracle_panel_and_trained_kv_corruption(monkeypatch, capsys):
    greedy = runner._greedy
    oracle_worlds = []
    mutated = []

    def observe(reader, prefix, world, *args, **kwargs):
        result = greedy(reader, prefix, world, *args, **kwargs)
        if kwargs.get("oracle"):
            oracle_worlds.append(world.prefix_ids)
            # Isolate the trained-cache failure from random oracle accuracy.
            return world.unrelated_answer_ids if kwargs.get("unrelated") else world.answer_ids
        if reader.arm == "remapkv" and not mutated:
            # The final trained checkpoint has nonzero readout weights. The
            # development zero-adapter verification has already passed.
            assert reader.adapters.reads["1"].out.weight.count_nonzero()
            prefix.prefix_kv[-1][1][0, 0, -1, -1] += 1
            mutated.append(True)
        return result

    monkeypatch.setattr(runner, "_greedy", observe)
    runner.main(["--pilot", "--model-path", "tiny", "--steps", "1", "--batch-size", "2",
                 "--arm", "remapkv", "--seq-len", "256", "--eval-pairs", "1", "--seed", "9",
                 "--device", "cpu", "--dtype", "fp32"])
    run = json.loads(capsys.readouterr().out)
    pair = runner.Panel(bench.TinyTokenizer(), 256, "test", 9, 32, 1)(0)
    assert oracle_worlds == [pair.control_doc.prefix_ids] * 4 + [pair.revision_doc.prefix_ids] * 4
    report, = run["reports"]
    assert report["oracle_eval_split"] == report["split"] == "test"
    assert report["unrelated_composition_oracle_exact"] == 1.
    assert run["verification"][0]["passed"]
    assert mutated and report["trained_eval_prefix_kv_checks"] == 10
    assert report["trained_eval_prefix_kv_immutable"] is False
    assert not report["prefix_kv_immutable"] and not run["verified"]


def pilot_rows(seeds=(31, 32, 33), candidate="remapkv"):
    rows = [
        dict(arm=arm, seed=seed, seq_len=length, mode="pilot", split="test", production_model=True,
             model_architecture=runner.PRODUCTION_ARCHITECTURE.copy(), oracle_eval_split="test",
             model_path=runner.MODEL_PATH, dtype="bf16", lr=3e-4, lambda_route=.5, lambda_kl=.25,
             preserve_weight=.25, route_margin=.25,
             steps=1500, batch_size=4, eval_pairs=1024, oracle_both_worlds_exact=.85,
             assisted_oracle_both_worlds_exact=.8, composition_oracle_both_worlds_exact=.7,
             unrelated_composition_oracle_exact=.84,
             sparse_frozen_unrelated_exact=.98, dense_frozen_unrelated_exact=.97,
             prefix_kv_immutable=True, zero_adapter_equivalent=True, resource_parity=True,
             trained_eval_prefix_kv_immutable=True, trained_eval_prefix_kv_checks=10240 if arm == candidate else 4096,
             both_worlds_exact=(.98 if length == 16384 and arm == candidate else .95),
             unrelated_control_exact=.98, unrelated_revision_exact=.96, unrelated_degradation_pp=2.,
             state_shuffle_delta=.05, zero_state_delta=.1, dynamic_state_benefit=.1,
             counterfactual_shuffle_cost=.05, paired_swap_pred_flip_rate=.15,
             swapped_payload_paired_exact=.85 * (.98 if length == 16384 else .95), evidence_removed_exact=.01)
        for seed in seeds for length in (4096, 16384) for arm in (*runner.COMPETITORS, candidate)
    ]
    for row in rows:
        row.update(control_exact=row["both_worlds_exact"], revision_exact=row["both_worlds_exact"])
    return rows


def pilot_verification(row):
    return dict(seq_len=row["seq_len"], seed=row["seed"], oracle_eval_split="test", eval_pairs=1024,
                prefix_kv_immutable=True, zero_adapter_equivalent=True, resource_parity=True,
                evidence_removed=True, oracle_competent=True, sparse_headroom_ok=True, passed=True,
                composition_competent=True, composition_oracle_both_worlds_exact=.7,
                unrelated_composition_oracle_exact=row["unrelated_composition_oracle_exact"],
                assisted_oracle_both_worlds_exact=.8, dense_frozen_both_worlds_exact=.8,
                sparse_frozen_unrelated_exact=.98, dense_frozen_unrelated_exact=.97,
                oracle_both_worlds_exact=row["oracle_both_worlds_exact"], sparse_frozen_both_worlds_exact=.80)


def pilot_shards():
    return [dict(settings=runner.PRODUCTION_SETTINGS.copy(), reports=[row], verified=True,
                 verification=[pilot_verification(row)]) for row in pilot_rows()]


def write_shards(tmp_path, shards):
    paths = []
    for i, shard in enumerate(shards):
        path = tmp_path / f"shard-{i}.json"
        path.write_text(json.dumps(shard))
        paths.append(path)
    return paths


def test_pilot_boundaries_and_incomplete_panels():
    rows = pilot_rows()
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["decision"] == gate["verdict"] == "GO" and all(gate["checks"].values())
    assert runner.evaluate_stage0a_gate(rows[1:])["decision"] == "INCOMPLETE"
    assert runner.evaluate_stage0a_gate(rows + rows)["decision"] == "INVALID"
    rows[0]["steps"] = 1499
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INCOMPLETE"


@pytest.mark.parametrize("arm", TRAINABLE_ARMS)
def test_all_training_arms_support_preservation_and_route_ablations(arm):
    args = runner._arguments(["--smoke", "--arm", arm, "--preserve-weight", "0", "--lambda-route", "0"])
    assert args.arm == [arm] and args.preserve_weight == args.lambda_route == 0


@pytest.mark.parametrize("candidate", ["remapkv", "remapkv_hybrid"])
@pytest.mark.parametrize("change", [
    dict(unrelated_control_exact=.899, unrelated_revision_exact=.899, unrelated_degradation_pp=0.,
         sparse_frozen_unrelated_exact=.89),
    dict(unrelated_control_exact=.96, unrelated_revision_exact=.981, unrelated_degradation_pp=-2.1),
    dict(sparse_frozen_unrelated_exact=.981),
    dict(dynamic_state_benefit=.049, zero_state_delta=.049),
    dict(counterfactual_shuffle_cost=.049, state_shuffle_delta=.049,
         dynamic_state_benefit=.06, zero_state_delta=.06),
    dict(dynamic_state_benefit=.101, zero_state_delta=.101),
    dict(paired_swap_pred_flip_rate=.149),
])
def test_preservation_and_state_use_are_required_even_when_tied_at_4k(candidate, change):
    rows = pilot_rows(candidate=candidate)
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "GO"
    for row in rows:
        if row["seq_len"] != 4096:
            continue
        if "sparse_frozen_unrelated_exact" in change:
            row["sparse_frozen_unrelated_exact"] = change["sparse_frozen_unrelated_exact"]
        if row["arm"] == candidate:
            row.update(change)
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "STOP"


def test_direct_pilot_fails_closed_on_frozen_kv_corruption(monkeypatch):
    rows = pilot_rows()
    rows += [dict(row, arm=arm, steps=0) for row in rows if row["arm"] == "attuner_qlora"
             for arm in ("dense_frozen", "sparse_frozen")]
    by_key = {(r["seq_len"], r["seed"], r["arm"]): r for r in rows}
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=32768))
    pair = SimpleNamespace(control_doc=SimpleNamespace(question_ids=(1,)))
    monkeypatch.setattr(runner, "_load", lambda *args: (model, None, runner.PRODUCTION_SETTINGS))
    monkeypatch.setattr(runner.Panel, "__call__", lambda self, index: pair)

    def verify(model, options, dev, test, seed, **kwargs):
        record = pilot_verification(by_key[test.length, seed, "remapkv"])
        del record["seq_len"], record["seed"]
        return record

    def run_arm(model, options, arm, seed, train, test, checks, args):
        return by_key[test.length, seed, arm]

    monkeypatch.setattr(runner, "_verification", verify)
    monkeypatch.setattr(runner, "_run_arm", run_arm)
    args = runner._arguments(["--pilot", "--device", "cpu"])
    clean = runner._run(args)
    assert len(clean["reports"]) == 36 and clean["verified"] and clean["gate"]["decision"] == "GO"
    by_key[16384, 33, "sparse_frozen"]["prefix_kv_immutable"] = False
    failed = runner._run(args)
    assert not failed["verified"] and failed["gate"]["decision"] == "INVALID"
    assert "prefix_kv_immutable" in failed["gate"]["reason"]
    monkeypatch.setattr(runner, "evaluate_stage0a_gate", lambda *args, **kwargs: dict(decision="GO"))
    assert runner._run(args)["gate"] == runner._gate_failure("unverified pilot metadata")


@pytest.mark.parametrize("arm", ["dense_frozen", "sparse_frozen"])
def test_frozen_arm_identity_and_kv_coverage(arm):
    rows = pilot_rows()
    frozen = dict(rows[0], arm=arm, steps=0, trained_eval_prefix_kv_checks=4096)
    assert runner.evaluate_stage0a_gate(rows + [frozen])["decision"] == "GO"
    assert runner.evaluate_stage0a_gate(rows + [frozen, frozen.copy()])["decision"] == "INVALID"
    for change in (dict(seq_len=4096.), dict(seed=True), dict(prefix_kv_immutable=1),
                   dict(trained_eval_prefix_kv_immutable=False), dict(trained_eval_prefix_kv_checks=4095),
                   dict(trained_eval_prefix_kv_checks=4096.), dict(eval_pairs=0, trained_eval_prefix_kv_checks=0)):
        assert runner.evaluate_stage0a_gate(rows + [dict(frozen, **change)])["decision"] == "INVALID", change
    del frozen["eval_pairs"]
    frozen["trained_eval_prefix_kv_checks"] = 1
    assert runner.evaluate_stage0a_gate(rows + [frozen])["decision"] == "INVALID"


def test_merge_24_single_arm_shards_preserves_gate(tmp_path, monkeypatch):
    def unexpected_load(*args):
        pytest.fail("merging reports should not load a model")

    monkeypatch.setattr(runner, "_load", unexpected_load)
    shards = pilot_shards()
    shards[0]["settings"]["local_window"] = {4096: 512, 16384: 512}
    rows = [s["reports"][0] for s in shards]
    for row in rows:
        row["lambda_kl"] = 0.
    paths = write_shards(tmp_path, shards)
    output = tmp_path / "merged.json"
    runner.main(["--merge-reports", *map(str, paths), "--out-json", str(output)])
    merged = json.loads(output.read_text())
    assert merged["reports"] == rows and len(rows) == 24
    assert merged["verified"] is True and merged["settings"] == runner.PRODUCTION_SETTINGS
    assert merged["verification"] == [s["verification"][0] for s in shards]
    assert merged["gate"] == runner.evaluate_stage0a_gate(rows)
    assert merged["gate"]["decision"] == "GO"
    assert runner._merge_reports(paths[:-1])["gate"]["decision"] == "INCOMPLETE"
    assert runner._merge_reports(paths + paths[:1])["gate"]["decision"] == "INVALID"


@pytest.mark.parametrize("fault,decision", [
    ("headroom", "DIAGNOSTICALLY_INADEQUATE"), ("empty", "INVALID"), ("four_layers", "INVALID"),
    ("unverified", "INVALID"), ("missing_panel", "INVALID"), ("wrong_panel", "INVALID"),
    ("mismatched_settings", "INVALID"), ("prefix", "INVALID"), ("sha256", "INVALID"),
    ("removal", "INVALID"), ("step_zero", "INVALID"), ("trained_prefix", "INVALID"),
])
def test_merge_rejects_invalid_pilot_shards(tmp_path, fault, decision):
    shards = pilot_shards()
    if fault == "headroom":
        for s in shards:
            s["verified"] = False
            s["verification"][0].update(sparse_headroom_ok=False, passed=False)
    elif fault == "empty":
        for s in shards:
            s["verification"] = []
    elif fault == "four_layers":
        for s in shards:
            s["settings"]["adapted_layers"] = [12, 16, 20, 24]
    elif fault == "unverified":
        shards[-1]["verified"] = False
    elif fault == "missing_panel":
        shards[-1]["verification"] = []
    elif fault == "wrong_panel":
        shards[-1]["verification"] = shards[0]["verification"]
    elif fault == "mismatched_settings":
        shards[-1]["settings"]["top_k"] = 3
    elif fault == "prefix":
        shards[-1]["reports"][0]["prefix_kv_immutable"] = False
    elif fault == "trained_prefix":
        shards[-1]["reports"][0]["trained_eval_prefix_kv_checks"] = 1
    elif fault == "sha256":
        shards[-1]["verification"][0].update(prefix_kv_sha256_before="a" * 64, prefix_kv_sha256_after="b" * 64)
    elif fault == "removal":
        shards[-1]["verification"][0].update(stripped_exact=1., removal_limit=.01)
    elif fault == "step_zero":
        shards[-1]["verification"][0].update(tolerance=.01, zero_adapter_max_abs_diff=pilot_diffs(.02))
    merged = runner._merge_reports(write_shards(tmp_path, shards))
    assert merged["gate"]["decision"] == decision and merged["gate"]["reasons"]
    if fault != "four_layers":
        assert merged["verified"] is False
    if fault == "unverified":
        assert merged["gate"]["reason"] == "unverified shard metadata"


@pytest.mark.parametrize("key", ["settings", "reports", "verified", "verification"])
def test_missing_shard_metadata_is_structured_invalid(tmp_path, key):
    shards = pilot_shards()
    del shards[-1][key]
    merged = runner._merge_reports(write_shards(tmp_path, shards))
    assert merged["mode"] == "merge-reports" and merged["verified"] is False
    assert merged["gate"]["decision"] == "INVALID" and key in merged["gate"]["reason"]


@pytest.mark.parametrize("payload", [
    None, [], dict(settings=[]), dict(reports=[]), dict(reports=[None]), dict(reports={}),
    dict(verified=1), dict(verification=[None]), dict(verification={}), dict(extra=float("nan")),
])
def test_malformed_shard_is_structured_invalid(tmp_path, payload):
    if isinstance(payload, dict):
        payload = dict(pilot_shards()[0], **payload)
    merged = runner._merge_reports(write_shards(tmp_path, [payload]))
    assert merged["verified"] is False and merged["gate"]["decision"] == "INVALID"
    json.dumps(merged, allow_nan=False)


def test_merge_without_readable_json_fails_closed(tmp_path):
    path = tmp_path / "broken.json"
    for paths in ([], [path]):
        assert runner._merge_reports(paths)["gate"]["decision"] == "INVALID"
    for raw in ("{", '{"extra": 1e999}'):
        path.write_text(raw)
        assert runner._merge_reports([path])["gate"]["decision"] == "INVALID"


@pytest.mark.parametrize("key", ["verified", "passed"])
def test_merge_rejects_duplicate_json_keys_at_any_depth(tmp_path, key):
    paths = write_shards(tmp_path, pilot_shards())
    field = f'"{key}": true'
    paths[0].write_text(paths[0].read_text().replace(field, f'"{key}": false, {field}', 1))
    merged = runner._merge_reports(paths)
    assert not merged["verified"] and merged["gate"]["decision"] == "INVALID"
    assert f"duplicate JSON key {key!r}" in merged["gate"]["reason"]


@pytest.mark.parametrize("window", [512, {4096: 512, 16384: 512}, {"4096": 512, "16384": 512}])
def test_gate_accepts_full_production_settings_and_one_verification_per_panel(window):
    rows = pilot_rows()
    settings = dict(writer_layer=12, page_size=64, top_k=4, adapted_layers=tuple(range(28)), local_window=window)
    rows[0].update(reader_settings=settings, sparse_headroom_ok=True, sparse_frozen_both_worlds_exact=.80)
    records = tuple(pilot_verification(r) for r in rows if r["arm"] == "remapkv")
    gate = runner.evaluate_stage0a_gate(rows, verification=records, settings=settings)
    assert gate["decision"] == "GO" and gate == runner.evaluate_stage0a_gate(rows)
    assert settings["adapted_layers"] == tuple(range(28)) and settings["local_window"] == window
    missing = runner.evaluate_stage0a_gate(rows, verification=records[:-1])
    assert missing["decision"] == "INVALID" and missing["reason"] == "missing verification coverage for pilot panels"


@pytest.mark.parametrize("change", [
    dict(writer_layer=11), dict(page_size=32), dict(top_k=5), dict(adapted_layers=[12, 16, 20, 24]),
    dict(adapted_layers=[False, *range(1, 28)]), dict(local_window=256), dict(local_window={4096: 512}),
    dict(local_window={"4096": 512, "16384": 256}),
])
def test_gate_rejects_nonproduction_settings_in_metadata_or_row(change):
    rows = pilot_rows()
    bad = dict(runner.PRODUCTION_SETTINGS, **change)
    assert runner.evaluate_stage0a_gate(rows, settings=bad)["decision"] == "INVALID"
    rows[-1]["reader_settings"] = bad
    assert runner.evaluate_stage0a_gate(rows, settings=runner.PRODUCTION_SETTINGS)["decision"] == "INVALID"


@pytest.mark.parametrize("records", [[], (), {}, "invalid", [None]])
def test_gate_rejects_malformed_verification(records):
    gate = runner.evaluate_stage0a_gate(pilot_rows(), verification=records)
    assert gate["decision"] == "INVALID" and gate["reason"] == "missing or empty verification records"


def pilot_diffs(value):
    diffs = {path: dict.fromkeys(TRAINABLE_ARMS, 0.) for path in ("dense", "sparse")}
    diffs["sparse"]["remapkv"] = value
    return diffs


def test_gate_accepts_consistent_verification_at_limits():
    rows = pilot_rows()
    records = [pilot_verification(r) for r in rows]
    records[0].update(prefix_kv_sha256_before="a0" * 32, prefix_kv_sha256_after="a0" * 32,
                      stripped_exact=.01, removal_limit=.01, tolerance=.01, zero_adapter_max_abs_diff=pilot_diffs(.01))
    records[1].update(stripped_exact=.01)
    assert runner.evaluate_stage0a_gate(rows, verification=records)["decision"] == "GO"


@pytest.mark.parametrize("change", [
    dict(seed=True), dict(seq_len=4096.), dict(prefix_kv_immutable=1), dict(zero_adapter_equivalent=False),
    dict(sparse_frozen_unrelated_exact=.97), dict(composition_oracle_both_worlds_exact=.85),
    dict(unrelated_composition_oracle_exact=.85), dict(unrelated_composition_oracle_exact=float("nan")),
    dict(assisted_oracle_both_worlds_exact=1.1), dict(dense_frozen_unrelated_exact=float("nan")),
    dict(resource_parity=False), dict(evidence_removed=False), dict(oracle_eval_split="dev"),
    dict(eval_pairs=512), dict(eval_pairs=1024.), dict(oracle_both_worlds_exact=.851),
    dict(oracle_both_worlds_exact=float("nan")), dict(sparse_frozen_both_worlds_exact=True),
    dict(sparse_frozen_both_worlds_exact=None), dict(sparse_frozen_both_worlds_exact=-.1),
    dict(sparse_frozen_both_worlds_exact=1.1), dict(passed=False),
    dict(prefix_kv_sha256_before="a" * 64), dict(prefix_kv_sha256_after="a" * 64),
    dict(prefix_kv_sha256_before="a" * 64, prefix_kv_sha256_after="b" * 64),
    dict(prefix_kv_sha256_before="A" * 64, prefix_kv_sha256_after="A" * 64),
    dict(prefix_kv_sha256_before="a" * 63, prefix_kv_sha256_after="a" * 63),
    dict(stripped_exact=1., removal_limit=.01), dict(stripped_exact=.01, removal_limit=.005),
    dict(stripped_exact=0., removal_limit=.02), dict(removal_limit=.01), dict(stripped_exact=-.01),
    dict(stripped_exact=float("nan")), dict(stripped_exact=True), dict(stripped_exact=.011),
    dict(tolerance=.01), dict(zero_adapter_max_abs_diff=pilot_diffs(0.)),
    dict(tolerance=.01, zero_adapter_max_abs_diff={}),
    dict(tolerance=.01, zero_adapter_max_abs_diff=dict(pilot_diffs(0.), dense={"remapkv": 0.})),
    dict(tolerance=.01, zero_adapter_max_abs_diff=dict(pilot_diffs(0.), sparse=None)),
    dict(tolerance=.02, zero_adapter_max_abs_diff=pilot_diffs(0.)),
    dict(tolerance=float("inf"), zero_adapter_max_abs_diff=pilot_diffs(0.)),
    dict(tolerance=.01, zero_adapter_max_abs_diff=pilot_diffs(.011)),
    dict(tolerance=.01, zero_adapter_max_abs_diff=pilot_diffs(-.001)),
    dict(tolerance=.01, zero_adapter_max_abs_diff=pilot_diffs(float("nan"))),
])
def test_gate_validates_every_verification_even_for_repeated_panels(change):
    rows = pilot_rows()
    records = [pilot_verification(r) for r in rows]
    records[1].update(change)
    gate = runner.evaluate_stage0a_gate(rows, verification=records)
    assert gate["decision"] == "INVALID"
    if "passed" in change:
        assert gate["reason"] == "verification passed flag is false"


def test_gate_matches_verification_against_every_report_and_prioritizes_protocol_failures():
    rows = pilot_rows()
    records = [pilot_verification(r) for r in rows if r["arm"] == "remapkv"]
    rows[1]["oracle_both_worlds_exact"] = .86
    assert runner.evaluate_stage0a_gate(rows, verification=records)["decision"] == "INVALID"
    rows[1]["oracle_both_worlds_exact"] = .85
    records[0].update(sparse_headroom_ok=False, passed=False)
    records[-1].update(resource_parity=False, passed=False)
    assert runner.evaluate_stage0a_gate(rows, verification=records)["decision"] == "INVALID"


@pytest.mark.parametrize("change", [
    dict(oracle_competent=False), dict(sparse_headroom_ok=False), dict(sparse_frozen_both_worlds_exact=.801),
    dict(sparse_frozen_both_worlds_exact=.96), dict(oracle_both_worlds_exact=.84, sparse_frozen_both_worlds_exact=.7),
])
def test_gate_distinguishes_inadequate_diagnostics_from_invalid_metadata(change):
    rows = pilot_rows()
    if "oracle_both_worlds_exact" in change:
        for r in rows:
            r["oracle_both_worlds_exact"] = change["oracle_both_worlds_exact"]
    records = [pilot_verification(r) for r in rows]
    records[1].update(change, passed=False)
    gate = runner.evaluate_stage0a_gate(rows, verification=records)
    assert gate["decision"] == "DIAGNOSTICALLY_INADEQUATE"


@pytest.mark.parametrize("arm,count", [
    ("remapkv", 1), ("remapkv", 10239), ("remapkv", 10240.0), ("attuner_qlora", 1),
    ("residual_recurrent", 4095), ("gdn_residual", True),
])
def test_gate_requires_full_trained_prefix_check_coverage(arm, count):
    rows = pilot_rows()
    next(r for r in rows if r["arm"] == arm)["trained_eval_prefix_kv_checks"] = count
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["decision"] == "INVALID" and "trained_eval_prefix_kv_checks" in gate["reason"]


@pytest.mark.parametrize("change", [
    dict(paired_swap_pred_flips=0), dict(paired_swap_donor_redirects=1, paired_swap_donor_redirect_rate=.25),
    dict(paired_swap_pairs_lost=32, paired_swap_pairs_gained=32), dict(paired_swap_pairs_gained=0),
])
def test_gate_rejects_contradictory_intervention_counts(change):
    rows = pilot_rows()
    rows[-1].update(change)
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INVALID"


def test_pilot_cannot_ignore_learned_pooling_request_cost():
    rows = pilot_rows(candidate="remapkv_hybrid_attn")
    records = [pilot_verification(row) for row in rows]
    cfg = Qwen2Config(**runner.PRODUCTION_ARCHITECTURE)
    budgets = runner._request_parity(runner._profiles(cfg)[0])
    assert budgets["remapkv_hybrid"] and not budgets["remapkv_hybrid_attn"]
    for v in records:
        v["request_parity_by_arm"] = budgets
    assert runner.evaluate_stage0a_gate(rows, verification=records)["decision"] == "INVALID"


@pytest.mark.parametrize("change", [
    dict(unrelated_revision_exact=.75), dict(unrelated_control_exact=float("nan")),
    dict(unrelated_degradation_pp=True), dict(unrelated_revision_exact=1.1),
    dict(control_exact=.93), dict(revision_exact=True), dict(revision_exact=float("inf")),
    dict(control_exact=.99, revision_exact=.99),
])
@pytest.mark.parametrize("arm", ["remapkv", "attuner_qlora", "sparse_frozen"])
def test_gate_rejects_inconsistent_preservation_and_joint_probabilities(arm, change):
    rows = pilot_rows()
    if arm not in TRAINABLE_ARMS:
        rows.append(dict(rows[0], arm=arm))
    next(r for r in rows if r["arm"] == arm).update(change)
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INVALID"


def test_gate_requires_paired_measurements_and_pilot_preservation():
    rows = pilot_rows()
    for r in rows:
        del r["control_exact"], r["revision_exact"]
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "GO"
    rows[0]["control_exact"] = .95
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INVALID"
    del rows[0]["control_exact"], rows[0]["unrelated_control_exact"]
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INVALID"
    del rows[0]["unrelated_revision_exact"]
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "GO"
    del rows[-1]["unrelated_control_exact"], rows[-1]["unrelated_revision_exact"]
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "INVALID"
    assert runner.evaluate_stage0a_gate(rows, require_pilot_eligibility=False)["decision"] == "GO"


@pytest.mark.parametrize("field,value,decision", [
    ("prefix_kv_immutable", False, "INVALID"),
    ("trained_eval_prefix_kv_immutable", False, "INVALID"),
    ("trained_eval_prefix_kv_checks", 0, "INVALID"),
    ("oracle_eval_split", "dev", "INVALID"),
    ("zero_adapter_equivalent", False, "INVALID"),
    ("resource_parity", False, "INVALID"),
    ("lambda_kl", 0., "INVALID"),
    ("lambda_route", .25, "INVALID"),
    ("lambda_route", float("inf"), "INVALID"),
    ("model_path", "/different/model", "INVALID"),
    ("model_architecture", {"hidden_size": 1536}, "INVALID"),
    ("dtype", "fp32", "INVALID"),
    ("oracle_both_worlds_exact", .84, "DIAGNOSTICALLY_INADEQUATE"),
    ("unrelated_composition_oracle_exact", 1.01, "INVALID"),
    ("sparse_headroom_ok", False, "DIAGNOSTICALLY_INADEQUATE"),
    ("sparse_frozen_both_worlds_exact", .81, "DIAGNOSTICALLY_INADEQUATE"),
    ("sparse_frozen_both_worlds_exact", float("nan"), "INVALID"),
    ("unrelated_degradation_pp", 2.1, "STOP"),
    ("evidence_removed_exact", .011, "STOP"),
    ("state_shuffle_delta", .0149, "STOP"),
    ("zero_state_delta", 0., "STOP"),
    ("zero_state_delta", .0149, "STOP"),
    ("zero_both_worlds_exact", .98, "STOP"),
    ("shuffled_both_worlds_exact", .98, "STOP"),
    ("both_worlds_exact", .979, "STOP"),
])
def test_pilot_kill_switch(field, value, decision):
    rows = pilot_rows()
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 16384:
            r[field] = value
            if field == "unrelated_degradation_pp":
                r["unrelated_revision_exact"] = r["unrelated_control_exact"] - value / 100
    assert runner.evaluate_stage0a_gate(rows)["decision"] == decision


@pytest.mark.parametrize("length", [4096, 16384])
@pytest.mark.parametrize("value", [0., None, float("nan"), float("inf"), .80])
def test_swapped_payload_must_track_evidence_in_each_panel(length, value):
    rows = pilot_rows()
    r = next(r for r in rows if r["arm"] == "remapkv" and r["seq_len"] == length)
    if value is None:
        del r["swapped_payload_paired_exact"]
    else:
        r["swapped_payload_paired_exact"] = value
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["verdict"] in ("INVALID", "STOP") and gate["reasons"]


@pytest.mark.parametrize("field", [
    "arm", "seed", "seq_len", "dtype", "steps", "batch_size", "eval_pairs", "model_path",
    "model_architecture", "production_model", "lr", "lambda_kl", "lambda_route", "mode", "split",
    "oracle_eval_split", "trained_eval_prefix_kv_checks", "trained_eval_prefix_kv_immutable",
    "unrelated_composition_oracle_exact",
    "unrelated_control_exact", "unrelated_revision_exact", "unrelated_degradation_pp",
    "state_shuffle_delta", "zero_state_delta", "evidence_removed_exact", "dynamic_state_benefit",
    "counterfactual_shuffle_cost", "paired_swap_pred_flip_rate", "route_margin", "preserve_weight",
])
def test_missing_pilot_field_fails_closed(field):
    rows = pilot_rows()
    del rows[-1][field]
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["verdict"] == ("STOP" if field == "zero_state_delta" else "INVALID")
    assert gate["reasons"]


@pytest.mark.parametrize("seeds", [(31, 32), (21, 22, 23), (11, 12, 13), (24, 25, 31)])
def test_pilot_seeds_must_be_fresh_and_paired(seeds):
    rows = pilot_rows(seeds)
    assert runner.evaluate_stage0a_gate(rows)["verdict"] == "INVALID"
    assert runner.evaluate_stage0a_gate(rows, require_pilot_eligibility=False)["verdict"] == "GO"


def test_pilot_uses_all_fresh_seeds_for_paired_interval():
    rows = pilot_rows((31, 32, 33, 34))
    for row in rows:
        if row["seed"] == 34 and row["seq_len"] == 16384 and row["arm"] == "remapkv":
            row.update(both_worlds_exact=1., control_exact=1., revision_exact=1., swapped_payload_paired_exact=.85)
    gate = runner.evaluate_stage0a_gate(rows)
    assert gate["verdict"] == "GO"
    comparison = gate["lengths"]["16384"]["comparisons"]["attuner_qlora"]
    assert comparison["advantage_pp"] == pytest.approx(3.5)
    assert comparison["paired_95_lower_pp"] == pytest.approx(3.5 - 3.182446305 * .5)


@pytest.mark.parametrize("metric,failure", [
    ("oracle_both_worlds_exact", .84), ("composition_oracle_both_worlds_exact", .69),
])
def test_oracle_must_pass_on_each_held_out_panel(metric, failure):
    rows = pilot_rows()
    for row in rows:
        row[metric] = failure if row["seed"] == 31 else .96
    assert runner.evaluate_stage0a_gate(rows)["verdict"] == "DIAGNOSTICALLY_INADEQUATE"


@pytest.mark.parametrize("field,value", [
    ("lambda_route", 0.), ("lambda_route", -.1), ("steps", 1499), ("batch_size", 2), ("eval_pairs", 512),
])
def test_uniformly_ineligible_pilot_metadata(field, value):
    rows = pilot_rows()
    for row in rows:
        row[field] = value
    assert runner.evaluate_stage0a_gate(rows)["verdict"] == "INVALID"


def test_insufficient_headroom_short_context_regression_and_paired_uncertainty():
    rows = pilot_rows()
    rows[0].update(both_worlds_exact=.951, control_exact=.951, revision_exact=.951)
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "DIAGNOSTICALLY_INADEQUATE"
    rows[0]["both_worlds_exact"] = .95
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 4096:
            r["both_worlds_exact"] = .949
    assert runner.evaluate_stage0a_gate(rows)["decision"] == "STOP"
    rows = pilot_rows()
    for r in rows:
        if r["arm"] == "remapkv" and r["seq_len"] == 16384:
            exact = {31: 1., 32: 1., 33: .94}[r["seed"]]
            r.update(both_worlds_exact=exact, control_exact=exact, revision_exact=exact)
    result = runner.evaluate_stage0a_gate(rows)
    comparison = result["lengths"]["16384"]["comparisons"]["attuner_qlora"]
    assert comparison["advantage_pp"] == pytest.approx(3.)
    assert comparison["paired_95_lower_pp"] < 0
    assert result["decision"] == "STOP"
