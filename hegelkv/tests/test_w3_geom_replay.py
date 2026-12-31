"""CPU checks against a dense, explicitly masked, half-rotation Qwen2 oracle."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hegelkv.v4.w3.contracts import LAYOUT_NAMES
from hegelkv.v4.w3.layout import (
    build_layout,
    build_packed_b_static_kv,
    build_survivor_indices,
    rephase_keys_fp32,
)
from hegelkv.v4.w3.replay import (
    capture_donor_state,
    compress_remote_to_tail_gap,
    decode_with_cache,
    generate_diag256_scenes,
    permute_internal_gaps,
    reconstruct_prefix_kv,
    reconstruct_tail_only,
    reconstruct_with_initial_reuse,
    score_diag256_scene,
    swap_remote_tail_kv,
)


_PREFIX = tuple(i * 13 % 97 for i in range(240))
_KEPT = (0, 1, 80, 81, 91, 92, 167, 168)
_THETA = 32000.0


@pytest.fixture(scope="module", autouse=True)
def _tiny_cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


class _Rotary(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("inv_freq", _THETA ** (-torch.arange(0, 8, 2) / 8))

    def forward(self, x, position_ids):
        angle = position_ids[..., None] * self.inv_freq
        angle = torch.cat((angle, angle), -1)
        return angle.cos().to(x), angle.sin().to(x)


def _tiny(depth=4):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(401)
        model = nn.Module()
        model.config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2,
                                       hidden_size=32, num_hidden_layers=depth, rope_theta=_THETA)
        net = model.model = nn.Module()
        net.embed_tokens = nn.Embedding(97, 32)
        net.rotary_emb = _Rotary()
        net.layers = nn.ModuleList()
        for _ in range(depth):
            layer = nn.Module()
            layer.input_layernorm = nn.LayerNorm(32)
            attn = layer.self_attn = nn.Module()
            attn.q_proj, attn.k_proj, attn.v_proj = [nn.Linear(32, d) for d in (32, 16, 16)]
            attn.head_dim, attn.scaling = 8, 8 ** -0.5
            attn.o_proj = nn.Linear(32, 32, bias=False)
            layer.post_attention_layernorm = nn.LayerNorm(32)
            layer.mlp = nn.Sequential(nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 32))
            net.layers.append(layer)
        net.norm = nn.LayerNorm(32)
        model.lm_head = nn.Linear(32, 97, bias=False)
        return model.eval().requires_grad_(False)


def _rotate(x, positions):
    # Apply the two-dimensional rotation to each (i, i + head_dim / 2) pair.
    angle = torch.tensor(positions)[:, None] * (_THETA ** (-torch.arange(4) / 4))
    a, b = x.chunk(2, -1)
    return torch.cat((a * angle.cos() - b * angle.sin(),
                      a * angle.sin() + b * angle.cos()), -1)


def _eager(layers, h, write, *, read=None, past=(), visible=None, sdpa=False):
    """Compute attention in write coordinates and return direct read projections."""
    kv = []
    t = h.size(1)
    for i, layer in enumerate(layers):
        x = layer.input_layernorm(h)
        attn = layer.self_attn
        q, raw, v = (proj(x).view(1, t, -1, 8).transpose(1, 2)
                     for proj in (attn.q_proj, attn.k_proj, attn.v_proj))
        q, k = _rotate(q, write), _rotate(raw, write)
        kv.append((_rotate(raw, read) if read is not None else k, v))
        if past:
            k = torch.cat((past[i][0], k), 2)
            v = torch.cat((past[i][1], v), 2)
        allowed = torch.ones(t, k.size(2), dtype=torch.bool).tril(k.size(2) - t)
        if visible is not None:
            allowed[:, :-t] &= visible
        k, v = k.repeat_interleave(2, 1), v.repeat_interleave(2, 1)
        if sdpa:
            out = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            scores = q @ k.transpose(-1, -2) / 8 ** 0.5
            weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
            out = weights @ v
        h = h + attn.o_proj(out.transpose(1, 2).reshape(1, t, 32))
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    return h, tuple(kv)


def _gather(kv, idx):
    return tuple(tuple(x[:, :, list(idx)] for x in pair) for pair in kv)


def _exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _assert_cross_seqlen_kv(actual, expected):
    # Packed and full projections can use different cuBLAS reduction orders.
    tolerance = 1e-6 if actual[0].is_cuda else 0
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("name", LAYOUT_NAMES)
def test_eager_logits_and_greedy_decode(name):
    model = _tiny()
    net = model.model
    question = (11, 32, 47)
    opts = dict(accepted_context_limit=39, n_online=7) if name == "Gsafe" else {}
    layout = build_layout(name, _KEPT, _PREFIX, len(_PREFIX), **opts)
    physical = (_KEPT, 240)
    compact = (tuple(range(8)), 8)
    bounded = ((0, 1, 66, 67, 77, 78, 143, 144), 209)
    safe = ((0, 1, 8, 9, 16, 17, 24, 25), 32)
    write, read = {
        "A": (physical, physical), "B_static": (physical, compact),
        "C": (physical, physical), "D": (compact, compact),
        "X": (physical, compact), "Y": (compact, physical),
        "G64_G64": (bounded, bounded), "P_G64": (physical, bounded), "Gsafe": (safe, safe),
    }[name]
    assert (layout.write_positions, layout.query_start_write_pos) == write
    assert (layout.read_positions, layout.query_start_read_pos) == read
    assert layout.packed_token_ids == tuple(_PREFIX[i] for i in _KEPT)

    donor = capture_donor_state(model, _PREFIX) if name in ("A", "B_static") else None
    bundle = reconstruct_prefix_kv(model, layout, donor_state=donor, pre_rope_capture=name == "Y")
    before = deepcopy(bundle["kv"])
    result = decode_with_cache(model, bundle, question, layout=layout, max_new_tokens=4)
    _exact(bundle["kv"], before)

    visible = None
    if donor:
        # The original path keeps all keys and hides dropped tokens with a mask.
        visible = torch.zeros(len(_PREFIX), dtype=torch.bool)
        visible[list(_KEPT)] = True
        full_read = torch.arange(len(_PREFIX))
        full_read[visible] = torch.tensor(read[0])
        h = net.embed_tokens(torch.tensor([_PREFIX]))
        _, past = _eager(net.layers, h, range(len(_PREFIX)), read=full_read.tolist())
        if name == "A":
            _exact(bundle["kv"], _gather(donor["kv"], _KEPT))
    else:
        h = net.embed_tokens(torch.tensor([layout.packed_token_ids]))
        _, past = _eager(net.layers, h, write[0], read=read[0])

    # Teacher-force the proposed path once, checking each non-tied greedy step.
    online = question + tuple(result["answer_tokens"])[:-1]
    h = net.embed_tokens(torch.tensor([online]))
    h, _ = _eager(net.layers, h, range(read[1], read[1] + len(online)), past=past, visible=visible)
    logits = model.lm_head(net.norm(h))
    expected = logits[:, len(question) - 1:]
    torch.testing.assert_close(result["question_logits"], logits[:, :len(question)], atol=1e-4, rtol=0)
    torch.testing.assert_close(result["logits"], expected, atol=1e-4, rtol=0)
    assert tuple(result["answer_tokens"]) == tuple(expected.argmax(-1)[0].tolist())
    assert expected.size(1) == 4


def test_survivor_union_cut_and_excluded_end_page():
    opts = dict(page_size=4, sink_tokens=3, local_window=7, excluded_pages=(5,))
    survivors = build_survivor_indices(23, [], **opts)
    assert tuple(survivors) == (0, 1, 2, 16, 17, 18, 19)
    ids = build_survivor_indices(23, [5, 2, 4, 2, 0], **opts)
    assert tuple(ids) == (0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19)
    assert build_layout("C", ids, range(23), 23).query_start_read_pos == 23
    assert build_layout("D", ids, range(23), 23).query_start_read_pos == len(ids)
    assert tuple(build_survivor_indices(2, [], **opts)) == (0, 1)


def test_no_gap_identity_and_safe_outer_gaps():
    model = _tiny()
    donor = capture_donor_state(model, range(12))
    for name in LAYOUT_NAMES:
        layout = build_layout(name, range(12), range(12), 12)
        assert layout.read_positions == layout.write_positions == tuple(range(12))
        assert layout.query_start_read_pos == layout.query_start_write_pos == 12
        _exact(reconstruct_prefix_kv(model, layout, donor_state=donor)["kv"], donor["kv"])
    opts = dict(accepted_context_limit=20, n_online=5)
    layout = build_layout("Gsafe", [80, 81, 900], [7, 8, 9], 2000, **opts)
    assert layout.read_positions == layout.write_positions == (4, 5, 10)
    assert layout.query_start_read_pos == 15
    with pytest.raises(ValueError):
        build_layout("Gsafe", range(16), range(16), 16, **opts)
    with pytest.raises(ValueError):
        build_layout("C", [0, 8], [1, 2], 8)


def test_long_archive_safe_cap_and_gap_endpoints():
    phys = tuple(range(1, 262144, 32))
    budget = 128
    safe = build_layout("Gsafe", phys, [3] * len(phys), 262144, n_online=budget)
    assert safe.write_positions == safe.read_positions
    assert safe.read_positions[:3] == (1, 4, 7)
    assert safe.query_start_read_pos + budget <= 32768
    for cap, expected in ((0, "D"), (1000, "C")):
        custom = build_layout("G64_G64", _KEPT, _PREFIX, 240, gap_cap_override=cap)
        ref = build_layout(expected, _KEPT, _PREFIX, 240)
        assert custom.write_layout_hash == ref.write_layout_hash
        assert custom.read_layout_hash == ref.read_layout_hash


def test_scaled_rope_and_packed_static_keys():
    raw = torch.randn((1, 2, 240, 8), generator=torch.Generator().manual_seed(23))
    layout = build_layout("B_static", _KEPT, _PREFIX, len(_PREFIX))
    cos, sin = _Rotary()(raw, torch.arange(240))
    scale = torch.linspace(1.0, 1.5, 240)[:, None]
    tables = (cos * scale, sin * scale)
    donor_k = _rotate(raw, range(240)) * scale
    expected = _rotate(raw[:, :, _KEPT], range(8)) * scale[:8]
    k, v = build_packed_b_static_kv(donor_k, raw, layout, cos_sin_fn=tables)
    torch.testing.assert_close(k, expected, rtol=0, atol=1e-5)
    _exact(v, raw[:, :, _KEPT])
    recovered = rephase_keys_fp32(k, range(8), _KEPT, cos_sin_fn=lambda p: (tables[0][p], tables[1][p]))
    torch.testing.assert_close(recovered, donor_k[:, :, _KEPT], rtol=0, atol=1e-5)
    direct = rephase_keys_fp32(torch.zeros_like(k), _KEPT, range(8), pre_rope_k=v,
                               inv_freq=_Rotary().inv_freq)
    torch.testing.assert_close(direct, _rotate(v, range(8)), rtol=0, atol=1e-6)
    physical = _rotate(v, _KEPT)
    compact = rephase_keys_fp32(physical, _KEPT, range(8), inv_freq=_Rotary().inv_freq)
    back = rephase_keys_fp32(compact, range(8), _KEPT, rope_theta=_THETA)
    torch.testing.assert_close(back, physical, rtol=0, atol=1e-5)


def test_scaled_rope_used_for_crossed_write_and_every_online_step():
    class Scaled(_Rotary):
        def forward(self, x, position_ids):
            scale = 1 + position_ids[..., None] * 0.002
            return tuple(t * scale for t in super().forward(x, position_ids))

    model = _tiny()
    scaled = Scaled()
    tables = scaled(torch.zeros(1), torch.arange(240))
    x = build_layout("X", _KEPT, _PREFIX, 240)
    explicit = reconstruct_prefix_kv(model, x, cos_sin_fn=tables)
    actual = decode_with_cache(model, explicit, [2, 9], layout=x, max_new_tokens=5)
    model.model.rotary_emb = scaled
    direct = reconstruct_prefix_kv(model, x, pre_rope_capture=True)
    expected = decode_with_cache(model, direct, [2, 9], layout=x, max_new_tokens=5)
    torch.testing.assert_close(explicit["kv"], direct["kv"], rtol=0, atol=1e-5)
    torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=1e-4)
    assert actual["answer_tokens"] == expected["answer_tokens"]


@pytest.mark.parametrize("depth,b,name", [(4, 2, "C"), (28, 14, "X"), (28, 21, "Y"),
                                          (36, 18, "C"), (36, 27, "D")])
def test_replay_from_pre_block_residual(depth, b, name):
    model = _tiny(depth)
    net = model.model
    ids = _PREFIX[:24]
    kept = (0, 1, 6, 7, 15, 16, 22, 23)
    layout = build_layout(name, kept, ids, len(ids))
    donor = capture_donor_state(model, ids, capture_boundaries=(b,))
    before = deepcopy((donor["kv"], donor["hidden_states"]))
    actual = reconstruct_prefix_kv(model, layout, donor_state=donor, layer_boundary=b)

    full_read = torch.arange(len(ids))
    full_read[list(kept)] = torch.tensor(layout.read_positions)
    h = net.embed_tokens(torch.tensor([ids]))
    h, lower = _eager(net.layers[:b], h, range(len(ids)), read=full_read.tolist())
    torch.testing.assert_close(donor["hidden_states"][b], h, rtol=0, atol=1e-4)
    _, suffix = _eager(net.layers[b:], h[:, kept], layout.write_positions, read=layout.read_positions)
    torch.testing.assert_close(actual["kv"], _gather(lower, kept) + suffix, rtol=0, atol=1e-4)
    if name == "C":
        packed = _gather(donor["kv"], kept)
        _exact(actual["kv"][:b], packed[:b])
        _assert_cross_seqlen_kv(actual["kv"][b], packed[b])
        assert not torch.equal(actual["kv"][b + 1][1], packed[b + 1][1])
    size = len(kept) * 2 * 2 * 8 * 4
    assert actual["byte_counts"]["lower_kv"] == b * size
    assert actual["byte_counts"]["rebuilt_kv"] == (depth - b) * size
    assert actual["byte_counts"]["gathered_h_b"] == len(kept) * 32 * 4
    assert donor["byte_counts"]["stored_h_b"] == len(ids) * 32 * 4
    assert actual["timings_ms"]["wall_ms"] > 0
    _exact((donor["kv"], donor["hidden_states"]), before)


def test_full_rebuild_discards_hidden_information_and_endpoint_recovers_a():
    model = _tiny()
    layout = build_layout("C", _KEPT, _PREFIX, len(_PREFIX))
    edited = tuple(x if i in _KEPT else (x + 1) % 97 for i, x in enumerate(_PREFIX))
    donors = [capture_donor_state(model, ids, capture_boundaries=(2,)) for ids in (_PREFIX, edited)]
    full, partial = [[reconstruct_prefix_kv(model, layout, donor_state=d, layer_boundary=b)["kv"]
                      for d in donors] for b in (0, 2)]
    _exact(*full)
    assert not torch.equal(*(d["hidden_states"][2][:, _KEPT] for d in donors))
    assert not torch.equal(partial[0][-1][1], partial[1][-1][1])
    donor = donors[0]
    a = build_layout("A", _KEPT, _PREFIX, len(_PREFIX))
    original = reconstruct_prefix_kv(model, a, donor_state=donor)["kv"]
    _assert_cross_seqlen_kv(full[0][0], original[0])
    assert not torch.equal(full[0][1][1], original[1][1])
    endpoint = reconstruct_prefix_kv(model, layout, donor_state=donor, layer_boundary=4)
    _exact(endpoint["kv"], original)


def test_activation_swap_and_conditioned_tail():
    model = _tiny()
    donor = capture_donor_state(model, _PREFIX)
    a, c = (build_layout(name, _KEPT, _PREFIX, len(_PREFIX)) for name in ("A", "C"))
    orig = reconstruct_prefix_kv(model, a, donor_state=donor)
    rebuilt = reconstruct_prefix_kv(model, c)
    before = deepcopy((orig["kv"], rebuilt["kv"], donor["kv"]))
    remote = torch.tensor([False] * 2 + [True] * 4 + [False] * 2)
    tail = torch.arange(8) >= 6
    swaps = swap_remote_tail_kv(orig, rebuilt, remote, tail)
    sources = {"orig": orig["kv"], "C": rebuilt["kv"]}
    assert set(swaps) == {(r, t) for r in sources for t in sources}
    for (r, t), bundle in swaps.items():
        for mask, source in ((remote, r), (tail, t), (~(remote | tail), "orig")):
            idx = mask.nonzero().flatten().tolist()
            _exact(_gather(bundle["kv"], idx), _gather(sources[source], idx))
    with pytest.raises(ValueError):
        swap_remote_tail_kv(orig, rebuilt, remote, remote)

    result = reconstruct_tail_only(model, c, donor_state=donor, tail_mask=tail)
    past = _gather(orig["kv"], range(6))
    h = model.model.embed_tokens(torch.tensor([c.packed_token_ids[6:]]))
    _, expected = _eager(model.model.layers, h, _KEPT[6:], past=past)
    _exact(_gather(result["kv"], range(6)), past)
    torch.testing.assert_close(_gather(result["kv"], (6, 7)), expected, rtol=0, atol=1e-4)
    _exact((orig["kv"], rebuilt["kv"], donor["kv"]), before)


def test_packed_a_bitwise_masked_sdpa():
    model = _tiny()
    prefix, kept, question = _PREFIX[:24], tuple(range(16, 24)), (1, 3, 8)
    donor = capture_donor_state(model, prefix)
    a = build_layout("A", kept, prefix, 24)
    packed = reconstruct_prefix_kv(model, a, donor_state=donor)
    actual = decode_with_cache(model, packed, question, layout=a, max_new_tokens=0)
    h = model.model.embed_tokens(torch.tensor([question]))
    h, _ = _eager(model.model.layers, h, range(24, 27), past=donor["kv"],
                  visible=torch.arange(24) >= 16, sdpa=True)
    _exact(actual["question_logits"], model.lm_head(model.model.norm(h)))
    assert actual["answer_tokens"] == ()


def _hf_tiny():
    hf = pytest.importorskip("transformers")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(401)
        return hf.Qwen2ForCausalLM(hf.Qwen2Config(
            vocab_size=128, hidden_size=32, intermediate_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
            attn_implementation="eager",
        )).eval()


@torch.no_grad()
def test_huggingface_qwen2_explicit_mask():
    model = _hf_tiny()
    question = (11, 32, 47)
    donor = capture_donor_state(model, _PREFIX)
    for name in ("A", "C", "D", "G64_G64"):
        layout = build_layout(name, _KEPT, _PREFIX, len(_PREFIX))
        bundle = reconstruct_prefix_kv(model, layout, donor_state=donor)
        decoded = decode_with_cache(model, bundle, question, layout=layout, max_new_tokens=3)
        online = question + decoded["answer_tokens"][:-1]
        prefix = _PREFIX if name == "A" else layout.packed_token_ids
        positions = tuple(range(len(prefix))) if name == "A" else layout.write_positions
        start = layout.query_start_read_pos
        positions += tuple(range(start, start + len(online)))
        # Explicit chronological mask prevents discontinuous positions being
        # interpreted as sequence boundaries by the HF mask factory.
        mask = torch.full((len(positions), len(positions)), -torch.inf).triu(1)
        if name == "A":
            dropped = sorted(set(range(len(prefix))) - set(_KEPT))
            mask[len(prefix):, dropped] = -torch.inf
        output = model(torch.tensor([prefix + online]), attention_mask=mask[None, None],
                       position_ids=torch.tensor([positions]), use_cache=False)
        torch.testing.assert_close(decoded["logits"], output.logits[:, -3:], rtol=0, atol=1e-4)
        assert decoded["answer_tokens"] == tuple(output.logits[0, -3:].argmax(-1).tolist())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_frozen_wave2_reader_parity(dtype):
    from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
    from hegelkv.v4.track2_recompress import RecompressedSparseQwenEngine

    model = _hf_tiny().to(dtype)
    engine = SparseQwenEngine(model, page_size=4, local_window=8)
    reader = RecompressedSparseQwenEngine(engine)
    state = engine.prefill_prefix(_PREFIX)
    donor = capture_donor_state(model, _PREFIX)
    pages, question = (3, 5, 19, 31), (11, 32, 47)
    kept = build_survivor_indices(len(_PREFIX), pages, page_size=4, sink_tokens=4, local_window=8)
    for name, policy in (("A", "baseline_physical_pos"), ("B_static", "recomp_contiguous_all"),
                         ("C", "recomp_reprefill_physical_pos"), ("D", "recomp_reprefill_selected")):
        layout = build_layout(name, kept, _PREFIX, len(_PREFIX))
        cache = reconstruct_prefix_kv(model, layout, donor_state=donor)
        result = decode_with_cache(model, cache, question, layout=layout, max_new_tokens=4)
        options = dict(policy=policy, prefix_ids=_PREFIX, forced_pages=pages, top_k=len(pages))
        tokens = reader.generate_recompressed(state, question, max_new_tokens=4,
                                              stop_token_ids=[], **options)["token_ids"]
        assert result["answer_tokens"] == tuple(tokens)
        online = question + tuple(tokens[:-1])
        expected = reader.forward_logits_recompressed(state, online, **options)["logits"][:, -4:]
        tolerance = 1e-4 if dtype == torch.float32 else 0.01
        torch.testing.assert_close(result["logits"], expected, rtol=0, atol=tolerance)


def test_empty_survivors_limits_and_invalid_reuse():
    model = _tiny()
    layout = build_layout("Gsafe", (), (), 400, accepted_context_limit=9, n_online=4)
    cache = reconstruct_prefix_kv(model, layout)
    assert layout.query_start_read_pos == 5 and cache["byte_counts"]["rebuilt_kv"] == 0
    result = decode_with_cache(model, cache, [12, 3], layout=layout, max_new_tokens=2)
    assert result["logits"].isfinite().all()
    with pytest.raises(ValueError, match="limit"):
        decode_with_cache(model, cache, [12, 3], layout=layout, max_new_tokens=3)
    with pytest.raises(ValueError, match="read frame"):
        decode_with_cache(model, cache, [1], layout=replace(layout, query_start_read_pos=3))
    donor = capture_donor_state(model, _PREFIX)
    c = build_layout("C", _KEPT, _PREFIX, len(_PREFIX))
    with pytest.raises(ValueError, match="H_1"):
        reconstruct_prefix_kv(model, c, donor_state=donor, layer_boundary=1)
    wrong = build_layout("A", _KEPT, [2] * len(_KEPT), len(_PREFIX))
    with pytest.raises(ValueError, match="token IDs"):
        reconstruct_prefix_kv(model, wrong, donor_state=donor)
    with pytest.raises(ValueError, match="suffix"):
        reconstruct_tail_only(model, c, donor_state=donor, tail_mask=[True, False] * 4)


def test_diag256_disjoint_routes_and_distractors():
    scenes = generate_diag256_scenes()
    assert len(scenes) == 256
    for field in ("scene_id", "question_ids", "prefix_ids"):
        assert len({s[field] for s in scenes}) == 256
    assert Counter((s["complete"], s["similarity"]) for s in scenes) == {
        (complete, sim): 64 for complete in (True, False) for sim in ("low", "high")
    }
    assert {len(s["physical_indices"]) for s in scenes} == {320}
    for scene in scenes:
        ids = scene["prefix_ids"]
        assert len(ids) == 4096
        first, second = scene["evidence_pages"]
        decoy, other = scene["distractor_page"], scene["replacement_page"]
        assert len({first, second, decoy, other}) == 4
        assert set(scene["selected_pages"]) == {first, decoy, second if scene["complete"] else other}
        assert {p // 64 for p in scene["physical_indices"]} == {0, *scene["selected_pages"], 63}
        assert ids[first * 64:first * 64 + 3] == scene["question_ids"][-4:-1]
        link = ids[first * 64 + 4:first * 64 + 7]
        assert link == ids[second * 64:second * 64 + 3]
        foil = ids[decoy * 64:decoy * 64 + 3]
        assert sum(a == b for a, b in zip(link, foil)) == (2 if scene["similarity"] == "high" else 0)
        assert (ids[second * 64 + 4],) == scene["answer_ids"] != scene["foil_ids"]
        assert (ids[decoy * 64 + 4],) == scene["foil_ids"]
    assert generate_diag256_scenes(32, 128, 8) == generate_diag256_scenes(32, 128, 8)


def test_gap_interventions_preserve_run_offsets_and_final_gap():
    phys = (3, 4, 11, 12, 15, 16, 80, 81)
    shuffled, end = permute_internal_gaps(phys, 100)
    assert shuffled != phys and end == 100
    assert (shuffled[0], shuffled[-1]) == (3, 81)
    diffs = [b - a for a, b in zip(shuffled, shuffled[1:])]
    assert sorted(diffs) == [1, 1, 1, 1, 3, 7, 64] and diffs[::2] == [1] * 4
    compressed, end = compress_remote_to_tail_gap(phys, 100, 6, gap_cap=5)
    assert compressed == (*phys[:6], 22, 23) and end == 42


def test_exact_contiguous_initial_reuse():
    model = _tiny()
    donor = capture_donor_state(model, _PREFIX)
    c = build_layout("C", _KEPT, _PREFIX, len(_PREFIX))
    edited = build_layout("C", _KEPT, [1] + list(c.packed_token_ids[1:]), len(_PREFIX))
    for layout, split in ((c, 2), (edited, 0), (replace(c, prefix_version="v2"), 2)):
        optimized = reconstruct_with_initial_reuse(model, layout, donor_state=donor)
        assert optimized["reused_tokens"] == split
        assert optimized["cache_key"] == layout.cache_key(donor["model_revision"])
        if layout.prefix_version == "v2":
            assert optimized["cache_key"] != c.cache_key(donor["model_revision"])
        torch.testing.assert_close(optimized["kv"], reconstruct_prefix_kv(model, layout)["kv"],
                                   rtol=0, atol=1e-5)


def test_diag256_offline_readout():
    scene = generate_diag256_scenes(seq_len=128, page_size=8)[0]
    model = _tiny()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(37)
        model.model.embed_tokens = nn.Embedding(256, 32)
        model.lm_head = nn.Linear(32, 256, bias=False)
    layout = build_layout("C", scene["physical_indices"], scene["prefix_ids"], 128)
    cache = reconstruct_prefix_kv(model, layout)
    result = decode_with_cache(model, cache, scene["question_ids"], layout=layout, max_new_tokens=1)
    scores = score_diag256_scene(model, cache, scene)
    assert scores["exact"] == (result["answer_tokens"] == scene["answer_ids"])
    logits = result["logits"][0, 0]
    assert scores["answer_margin"] == float(logits[scene["answer_ids"][0]] - logits[scene["foil_ids"][0]])
    assert 0 < scores["evidence_mass"] < 1
    changed = score_diag256_scene(model, cache, dict(scene, evidence_indices=()))
    assert changed == dict(scores, evidence_mass=0)
