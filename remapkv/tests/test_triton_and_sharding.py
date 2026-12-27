"""Phase II FP32 parity, dispatch, reproducibility and distributed ledger checks."""

import copy
import json
import os
import shlex

import pytest
import torch
import torch.nn.functional as F

from remapkv import phase2_experiment as experiment
from remapkv import phase2_models as models
from remapkv import stage4b_canary
from remapkv import triton_scans as scans
from remapkv.core import (deadzone_gate, gram_support_cholesky,
                          guarded_directional_innovation, mode_w_chunk_wy, signed_norm)
from remapkv.scripts import build_pilot_manifest as manifest


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
FAMILIES = {"A1": "gdn", "A2": "gdn", "A3": "editable", "A4": "editable", "A7": "slots"}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _compare_vjp(outputs, expected, inputs):
    # Use independent cotangents, including on the outgoing recurrent state.
    cotangents = tuple(torch.randn_like(t) * .1 for t in expected)
    actual_grads = torch.autograd.grad(outputs, inputs, cotangents)
    expected_grads = torch.autograd.grad(expected, inputs, cotangents)
    for got, ref in zip(outputs, expected):
        torch.testing.assert_close(got, ref, atol=4e-6, rtol=2e-5)
    for got, ref in zip(actual_grads, expected_grads):
        torch.testing.assert_close(got, ref, atol=3e-5, rtol=5e-5)


@cuda
@pytest.mark.parametrize("arm", FAMILIES)
@pytest.mark.parametrize("dim,chunk", [(16, 4), (32, 16), (64, 32)])
def test_mixer_outputs_and_all_gradients(monkeypatch, arm, dim, chunk):
    torch.manual_seed(47)
    mixer = models.RecurrentMixer(arm, dim * 2, 2, chunk, use_read_norm=False).cuda()
    x = torch.randn(2, 6 * chunk, 2 * dim, device="cuda", requires_grad=True)

    def run():
        reads, events, _, cache = mixer(x)
        return reads, events, *cache.state

    before = scans.launch_counts()[FAMILIES[arm]]
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    expected = run()
    assert scans.launch_counts()[FAMILIES[arm]] == before
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON")
    outputs = run()
    assert scans.launch_counts()[FAMILIES[arm]] == before + 1
    _compare_vjp(outputs, expected, (x, *mixer.parameters()))


@pytest.fixture(scope="module")
def joint_reader():
    # Share one real C1B initialization across the four trained checkpoints.
    state, report = experiment.standalone_joint_reader_warmup("cuda", 0)
    assert set(report["step0_transfer"]) == set(models.ARMS)
    assert experiment._valid_reader_check(report, True)
    return state


@cuda
@pytest.mark.parametrize("arm", experiment.SERIAL)
def test_trained_checkpoint_triton_parity(monkeypatch, tmp_path, arm, joint_reader):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    args = stage4b_canary._settings("matched_eta1")
    args.seq_len, args.steps = 512, 20
    args.ckpt_dir, args.ckpt_every = str(tmp_path), args.steps
    torch.manual_seed(args.seed)
    model = models.Phase2Model(arm, local_probe=True, use_read_norm=False).cuda()
    models.load_shared_reader_state_dict(model, joint_reader)
    family = FAMILIES[arm]
    before = scans.launch_counts()[family]
    experiment.train(model, args, args.regime, stage4b_canary.TRAIN_SEED)
    assert scans.launch_counts()[family] > before
    checkpoint = torch.load(next(tmp_path.glob("ckpt_*.pt")), map_location="cpu", weights_only=True)
    assert checkpoint["step"] == args.steps
    model.load_state_dict(checkpoint["model_state"])
    batch = experiment.generate_batch(args.batch_size, seq_len=args.seq_len,
                                      seed=stage4b_canary.FINAL_SEED, regime=args.regime, device="cuda")
    optimizer = experiment._train_optimizer(model, args)

    def run():
        # Compare the full Path C objective, including the lexical losses.
        outputs, projections = [], []
        with (model.register_forward_hook(lambda m, inputs, out: outputs.append(out)),
              model.memory.qkv.register_forward_hook(lambda m, inputs, out: projections.append(out))):
            loss, _ = experiment._train_backward(model, args, optimizer, batch, capture=False, soft=False)
        out, = outputs
        values = {k: v.detach() for k, v in out._asdict().items() if v is not None}
        if model.memory.editable:
            _, k, v = projections[0].detach().unflatten(-1, (3, model.heads, -1)).unbind(-3)
            values["alpha"] = deadzone_gate(values["event_logits"], tau=.4,
                                           valid_k=signed_norm(k)[1], valid_v=signed_norm(v)[1])
        else:
            values["alpha"] = values["event_logits"].sigmoid()
        values["loss"] = loss
        grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()}
        return values, grads

    before = scans.launch_counts()[family]
    actual, gradients = run()
    assert scans.launch_counts()[family] == before + 1
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    expected, reference = run()
    assert scans.launch_counts()[family] == before + 1
    assert torch.equal(actual["route_logits"].argmax(-1), expected["route_logits"].argmax(-1))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)
    torch.testing.assert_close(gradients, reference, atol=3e-5, rtol=5e-5)


def _editable_reference(m, g, q, k, v, valid, x, w, out, bias, *, C, max_frob_norm=16.):
    reads, events, boundaries = [], [], []
    for i in range(0, q.size(1), C):
        sl = slice(i, i + C)
        ki, vi = k[:, sl], v[:, sl]
        boundaries.append(m)
        reads.append(q[:, sl] @ m.mT)
        pred = ki @ m.mT
        support = gram_support_cholesky(g, ki.mT)
        stats = torch.stack((support, pred.norm(dim=-1), guarded_directional_innovation(pred, vi)), -1)
        logits = F.linear(F.silu(x[:, sl] + F.linear(stats, w)), out, bias).squeeze(-1)
        events.append(logits)
        alpha = deadzone_gate(logits, tau=.4, valid_k=valid[:, sl])
        m, g = mode_w_chunk_wy(m, g, ki.mT, vi.mT, alpha, max_frob_norm=max_frob_norm)
    return m, g, torch.cat(reads, 1), torch.cat(events, 1), torch.stack(boundaries, 1)


@cuda
def test_editable_eval_refreshes_gram_across_active_chunks(monkeypatch):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    torch.manual_seed(37)
    bh, length, d = 2, 512, 32
    q, k, v = (F.normalize(torch.randn(bh, length, d, device="cuda"), dim=-1) for _ in range(3))
    m = q.new_zeros(bh, d, d)
    g = torch.zeros_like(m)
    g[1].fill_diagonal_(.25)
    valid = torch.ones(bh, length, dtype=torch.bool, device="cuda")
    # Positive bias keeps every chunk active. Each write depends on the previous Gram.
    w, out = q.new_zeros(d, 3), q.new_zeros(1, d)
    w[0, 0] = out[0, 0] = 1.
    args = m, g, q, k.requires_grad_(), v, valid, torch.zeros_like(q), w, out, q.new_ones(1)
    train = scans.editable_chunk_scan(*args, C=16, return_M_history=True)
    assert train is not None and train[0].requires_grad
    with torch.no_grad():
        reference = _editable_reference(*args, C=16)
        for history in (False, True):
            result = scans.editable_chunk_scan(*args, C=16, return_M_history=history)
            assert result is not None and bool(result[4].numel()) == history
            for i in range(5 if history else 4):
                torch.testing.assert_close(result[i], train[i], atol=0, rtol=0)
                torch.testing.assert_close(result[i], reference[i], atol=8e-6, rtol=3e-5)


@cuda
def test_editable_projection_guard_empty_gram_and_sparse_writes(monkeypatch):
    """Stress the projection, invalid tokens, norm guards and repeated clean boundaries."""
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    torch.manual_seed(19)
    bh, length, d, c = 3, 128, 32, 8
    q, k, v, x = [torch.randn(bh, length, d, device="cuda") for _ in range(4)]
    q, k, v = (F.normalize(t, dim=-1) for t in (q, k, v))
    v[0, 1].zero_()
    valid = v.norm(dim=-1) >= 1.e-6
    valid[:, c:6*c] = False
    valid[1] = False
    m = torch.zeros(bh, d, d, device="cuda")
    m[1, 0, 0] = -0.
    m[2].normal_(std=.005)
    g = torch.zeros_like(m)
    g[1, 0, 0] = -0.
    g[2] = m[2] @ m[2].T
    w = torch.randn(d, 3, device="cuda") * .25
    out = torch.randn(1, d, device="cuda") * .1
    bias = torch.ones(1, device="cuda")
    inputs = (m, g, q, k, v, x, w, out, bias)
    for t in inputs:
        t.requires_grad_()
    radius = .9
    args = m, g, q, k, v, valid, x, w, out, bias
    fused = scans.editable_chunk_scan(*args, C=c, max_frob_norm=radius)
    assert torch.equal(fused[0][1].view(torch.int32), m[1].view(torch.int32))
    assert torch.equal(fused[1][1].view(torch.int32), g[1].view(torch.int32))
    expected = _editable_reference(*args, C=c, max_frob_norm=radius)
    assert expected[0][0].norm().item() == pytest.approx(radius)
    _compare_vjp(fused[:4], expected[:4], inputs)


def _unit_chunk(device):
    m = torch.zeros(1, 16, 16, device=device)
    k = m.new_zeros(1, 4, 16)
    k[:, :, 4] = 1.
    valid = torch.ones(1, 4, dtype=torch.bool, device=device)
    out = m.new_zeros(1, 16)
    out[0, 0] = 1.
    return (m, torch.zeros_like(m), k.clone(), k, k.clone(), valid, torch.zeros_like(k),
            m.new_zeros(16, 3), out, m.new_ones(1))


@pytest.mark.parametrize("radius", [0., -1.])
def test_editable_rejects_nonpositive_radius(radius):
    with pytest.raises(ValueError, match="max_frob_norm"):
        scans.editable_chunk_scan(*_unit_chunk("cpu"), C=4, max_frob_norm=radius)


@cuda
@pytest.mark.parametrize("active,outside", [(True, False), (False, False), (False, True)])
def test_editable_radial_gradient_at_and_beyond_radius(monkeypatch, active, outside):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    args = _unit_chunk("cuda")
    m, valid = args[0], args[5]
    if outside:
        m[0, 0, 0] = 32.
    else:
        # Exactly norm 16, with a zero residual on the fifth basis vector.
        m[0].diagonal()[:5] = m.new_tensor([15., 5., 2., 1., 1.])
    valid.fill_(active)
    m.requires_grad_()
    actual = scans.editable_chunk_scan(*args, C=4)[0]
    reference = _editable_reference(*args, C=4)[0]
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    # Add a tangential component to check the scale as well as radial cancellation.
    grad = reference.detach().clone()
    grad[0, 0, 1] = 1.
    expected, = torch.autograd.grad(reference, m, grad)
    got, = torch.autograd.grad(actual, m, grad)
    assert expected[0, 0, 0] == 0.
    torch.testing.assert_close(got, expected)


@cuda
@pytest.mark.parametrize("active,magnitude", [(False, 7.e-7), (True, 3.e-7)])
def test_editable_projection_with_clamped_denominator(monkeypatch, active, magnitude):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    args = _unit_chunk("cuda")
    m, v, valid = args[0], args[4], args[5]
    v.zero_()
    valid.fill_(active)
    m[0, 0, 0] = magnitude
    m.requires_grad_()
    options = dict(C=4, max_frob_norm=5.e-7)
    actual = scans.editable_chunk_scan(*args, **options)[0]
    reference = _editable_reference(*args, **options)[0]
    torch.testing.assert_close(actual, reference, atol=1.e-12, rtol=1.e-6)
    got, = torch.autograd.grad(actual.sum(), m)
    expected, = torch.autograd.grad(reference.sum(), m)
    torch.testing.assert_close(got, expected)


@cuda
def test_editable_gram_upper_bound_tie(monkeypatch):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    args = _unit_chunk("cuda")
    g, k, w = args[1], args[3], args[7]
    g[0].fill_diagonal_(1.e9)
    g.requires_grad_()
    k.requires_grad_()
    w[0, 0] = 1.
    actual = scans.editable_chunk_scan(*args, C=4)[3][0, 0]
    reference = _editable_reference(*args, C=4)[3][0, 0]
    torch.testing.assert_close(actual, reference)
    dg, dk = torch.autograd.grad(actual, (g, k))
    ref_g, ref_k = torch.autograd.grad(reference, (g, k))
    # The raw branch gets half of the gradient, only ~4.64e-19 on G.
    assert ref_g[0, 4, 4] > 0. and ref_k[0, 0, 4] > 1.
    torch.testing.assert_close(dg, ref_g, atol=0., rtol=1e-5)
    torch.testing.assert_close(dk, ref_k)


@cuda
def test_editable_innovation_rounds_to_clamp_boundary(monkeypatch):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    args = _unit_chunk("cuda")
    m, v, w = args[0], args[4], args[7]
    m[0, :2, 4] = m.new_tensor([1.e-6, 5.e-7])
    m.requires_grad_()
    v.zero_()
    v[:, :, :2] = v.new_tensor([-.89429009, -.44748789])
    w[0, 2] = 1.
    actual = scans.editable_chunk_scan(*args, C=4)[3][0, 0]
    reference = _editable_reference(*args, C=4)[3][0, 0]
    torch.testing.assert_close(actual, reference)
    dm, = torch.autograd.grad(actual, m)
    expected, = torch.autograd.grad(reference, m)
    # FP32 rounds (1 - cosine) / 2 to 1 even for cosine one ULP below -1.
    # The two terms in dM are O(1e5) each and nearly cancel.
    assert expected[0, 0, 4] < -50. and expected[0, 1, 4] > 100.
    torch.testing.assert_close(dm, expected, atol=.125, rtol=1e-5)


@cuda
@pytest.mark.parametrize("arm", ["A2", "A3", "A4", "A7"])
@torch.no_grad()
def test_donor_swaps_and_null_pairs(monkeypatch, arm):
    torch.manual_seed(21)
    mixer = models.RecurrentMixer(arm, 128, 4, 16).cuda()
    x = torch.randn(4, 512, 128, device="cuda")
    x[1].copy_(x[0])
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    ref = mixer(x, swap=True)
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON")
    count = scans.launch_counts()[FAMILIES[arm]]
    actual = mixer(x, swap=True)
    assert scans.launch_counts()[FAMILIES[arm]] == count + 1
    for a, b in zip((*actual[:2], *actual[2]), (*ref[:2], *ref[2])):
        torch.testing.assert_close(a, b, atol=8e-6, rtol=3e-5)
    assert torch.count_nonzero(actual[2][1][:2]) == 0
    assert torch.equal(actual[2][0][:2], actual[0][:2])


@cuda
@pytest.mark.parametrize("arm", ["A3", "A4"])
@torch.no_grad()
def test_editable_unit_chunk_eval_parity_and_guards(monkeypatch, arm):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    torch.manual_seed(19)
    mixer = models.RecurrentMixer(arm, 128, 4, 1).cuda().eval()
    x = torch.randn(2, 64, 128, device="cuda")
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    ref = mixer(x)
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON")
    before = scans.launch_counts()["editable"]
    actual = mixer(x)
    assert scans.launch_counts()["editable"] == before + 1
    for a, b in zip(actual[:2], ref[:2]):
        torch.testing.assert_close(a, b, atol=8e-6, rtol=3e-5)
    torch.testing.assert_close(actual[3].state[0], ref[3].state[0], atol=8e-6, rtol=3e-5)
    torch.testing.assert_close(actual[3].state[1], ref[3].state[1], atol=8e-6, rtol=3e-5)
    # Single-token decode (L=1), swap/history=True, and grad-enabled calls (even detached) stay eager.
    mixer(x[:, :1])
    assert scans.launch_counts()["editable"] == before + 1
    mixer(x, swap=True)
    assert scans.launch_counts()["editable"] == before + 1
    with torch.enable_grad():
        mixer(x.detach())
        assert scans.launch_counts()["editable"] == before + 1
        mixer(x.detach().requires_grad_(True))
    assert scans.launch_counts()["editable"] == before + 1


@cuda
@pytest.mark.parametrize("arm", ["A2", "A3", "A4", "A7"])
def test_profile_decode_only_fuses_prefill(arm, monkeypatch):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    model = models.Phase2Model(arm).cuda()
    args = experiment.parse_args(["--smoke", "--device", "cuda"])
    lengths = []
    original = scans._dispatch

    def observe(family, function, inputs, *options):
        lengths.append(inputs[1 if family == "gdn" else 2].shape[1])
        return original(family, function, inputs, *options)

    monkeypatch.setattr(scans, "_dispatch", observe)
    result = experiment.profile_decode(model, args, "standard_revision")
    assert result["ms_per_token"] > 0
    assert lengths == [args.seq_len - result["warmup"]]


@cuda
@pytest.mark.parametrize("arm", ["A2", "A4", "A7"])
def test_full_long_scan_and_decode_do_not_recompute(monkeypatch, arm):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(models, "checkpoint", lambda *a, **kw: pytest.fail("checkpointed fused scan"))
    torch.manual_seed(3)
    mixer = models.RecurrentMixer(arm, 32, 1, 16).cuda()
    family = FAMILIES[arm]
    before = scans.launch_counts()[family]
    x = torch.randn(2, 16384, 32, device="cuda", requires_grad=True)
    read, logits, _, cache = mixer(x)
    (read.square().mean() + logits.mean()).backward()
    assert torch.isfinite(x.grad).all()
    with torch.no_grad():
        for i in range(17):
            _, _, _, cache = mixer(x[:, i:i+1], cache=cache)
        assert scans.launch_counts()[family] == before + 1
        if arm == "A4":
            assert cache.pending[0].size(-2) == 1
            _, _, _, cache = mixer(x[:, :16], cache=cache)
            assert scans.launch_counts()[family] == before + 1
            assert cache.pending[0].size(-2) == 1


@cuda
def test_unavailable_backward_compiler_uses_reference(monkeypatch):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(scans, "_unavailable", set())
    mixer = models.RecurrentMixer("A4", 32, 1, 16).cuda()
    x = torch.randn(2, 64, 32, device="cuda", requires_grad=True)

    def fail(*args, **kwargs):
        raise RuntimeError("compiler unavailable")

    monkeypatch.setattr(scans, "_precompile", fail)
    before = scans.launch_counts()
    args = experiment.parse_args(["--smoke", "--device", "cuda"])
    progress = experiment._TrainingProgress(args, "standard_revision", "A4", 0, 123)
    with pytest.warns(RuntimeWarning, match="compiler unavailable"):
        read = mixer(x)[0]
    read.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.equal(read, mixer(x)[0])  # The failed specialization is cached.
    backend = progress.scan_backend()
    assert backend["fallback_count_delta"] == backend["fallbacks_delta"]["editable"] == 2
    assert len(backend["fallback_keys"]) == progress.identity["triton_fallback_count"] == 1
    assert "editable" in backend["fallback_keys"][0]
    monkeypatch.setenv("REMAPKV_DISABLE_TRITON", "1")
    assert torch.equal(read, mixer(x)[0])
    assert scans.launch_counts() == before


@cuda
def test_jit_fallback_is_persisted_and_cannot_silently_flip_on_resume(monkeypatch, tmp_path):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    monkeypatch.setattr(scans, "_unavailable", set())
    args = experiment.parse_args(["--smoke", "--device", "cuda", "--seq-len", "512",
                                  "--steps", "2", "--ckpt-dir", str(tmp_path)])
    model = models.Phase2Model("A2").cuda()

    def fail(*args, **kwargs):
        raise RuntimeError("test fallback")

    with monkeypatch.context() as patch:
        patch.setattr(scans, "_precompile", fail)
        with pytest.warns(RuntimeWarning, match="test fallback"):
            experiment.train(model, args, "standard_revision", 100_000_000)
    saved = torch.load(next(tmp_path.glob("ckpt_*.pt")), map_location="cpu", weights_only=True)
    assert saved["triton_fallback_count"] == 1
    assert saved["scan_backend"]["fallbacks_delta"]["gdn"] == 2
    assert saved["scan_backend"]["fallback_keys"] == saved["triton_fallback_keys"]
    scans._unavailable.clear()  # Simulate a fresh interpreter that could retry the JIT.
    args.resume_from = str(tmp_path)
    with pytest.raises(ValueError, match="Checkpoint does not match"):
        experiment.train(model, args, "standard_revision", 100_000_000)


def test_reference_dispatch_and_transient_buffers():
    assert not scans.supported(torch.empty(2, 16, 32), 16)
    if torch.cuda.is_available():
        for dim, size, length, dtype in ((32, 1, 32, torch.float), (32, 3, 12, torch.float),
                                        (24, 8, 16, torch.float), (32, 16, 17, torch.float),
                                        (32, 16, 16, torch.float16)):
            assert not scans.supported(torch.empty(2, length, dim, device="cuda", dtype=dtype), size)
    mixer = models.RecurrentMixer("A3", 32, 1, 8)
    assert not {"_eye", "_chunk_eye"} & mixer.state_dict().keys()
    m, g, k, v = [torch.randn(2, n, 32) for n in (32, 32, 8, 8)]
    k = F.normalize(k, dim=-1)
    alpha = torch.rand(2, 8)
    alpha[0].zero_()
    expected = mode_w_chunk_wy(m, g, k.mT, v.mT, alpha, max_frob_norm=16.)
    for actual, ref in zip(mixer._commit(m, g, k, v, alpha), expected):
        assert torch.equal(actual, ref)


def test_eval_cache_is_bounded_private_and_rng_neutral(monkeypatch):
    monkeypatch.delenv("REMAPKV_EVAL_CACHE", raising=False)
    cache = experiment._cached_eval_batch
    cache.cache_clear()
    options = dict(seq_len=512, device="cpu", seed=51, regime="standard_revision")
    expected = experiment.generate_batch(1, **options)
    rng = torch.get_rng_state()
    first = experiment._eval_batch(1, **options)
    first.tokens.zero_()
    second = experiment._eval_batch(1, **options)
    assert cache.cache_info().hits == 1
    for name, value in vars(expected).items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, getattr(second, name))
    for seed in range(33):
        experiment._eval_batch(1, device="cpu", seq_len=512, seed=seed)
    info = cache.cache_info()
    assert info.currsize == info.maxsize == 32
    monkeypatch.setenv("REMAPKV_EVAL_CACHE", "0")
    assert torch.equal(experiment._eval_batch(1, **options).tokens, expected.tokens)
    assert cache.cache_info() == info
    assert torch.equal(rng, torch.get_rng_state())
    cache.cache_clear()


@pytest.mark.parametrize("joint,scale", [(False, 1.), (False, .15), (True, 1.), (True, .15)],
                         ids=["B1", "B2", "B3", "B4"])
def test_local_lr_factorial(joint, scale):
    flags = ["--smoke", "--device", "cpu", "--regime", "residual_contention",
             "--reader-warmup", "--reader-lr-scale", ".15", "--local-loss-weight", "0"]
    if joint:
        flags.append("--calibrate-local")
    args = experiment.parse_args([*flags, "--local-lr-scale", str(scale)])
    model = models.Phase2Model("A3", local_probe=True)
    optimizer = experiment._train_optimizer(model, args)
    rates = {p: group["lr"] for group in optimizer.param_groups for p in group["params"]}
    for name, param in model.named_parameters():
        expected = (scale if name.startswith(("reader.local.", "local_head.")) else
                    .15 if name.startswith(experiment._WARM_READER_PREFIXES) else 1.)
        assert rates[param] == args.lr * expected, name
    assert experiment._protocol(vars(args))["local_lr_scale"] == scale


@torch.no_grad()
def test_isolated_a3_uses_clean_local_qkv_and_original_archive_and_remote_query():
    for arm in set(models.ARMS) - {"A3"}:
        with pytest.raises(ValueError):
            models.Phase2Model(arm, isolate_local_qkv=True)
    torch.manual_seed(13)
    model = models.Phase2Model("A3", isolate_local_qkv=True).eval()
    ordinary = models.Phase2Model("A3").eval()
    ordinary.load_state_dict(model.state_dict())
    batch = experiment.generate_batch(1, seq_len=512, seed=21, regime="residual_contention")
    args = batch.tokens, batch.query_positions

    def perturb(module, inputs, output):
        return (output[0] + 1., *output[1:])

    base = model(*args)
    with model.memory.register_forward_hook(perturb), ordinary.memory.register_forward_hook(perturb):
        changed = model(*args)
        reference = ordinary(*args)
    assert not torch.equal(base.route_logits, changed.route_logits)
    assert torch.equal(base.local_output, changed.local_output)
    assert not torch.equal(reference.local_output, changed.local_output)
    assert torch.equal(reference.addresses, changed.addresses)
    assert torch.equal(reference.route_logits, changed.route_logits)
    with ordinary.memory.register_forward_hook(
            lambda m, inputs, out: (torch.zeros_like(out[0]), *out[1:])):
        clean = ordinary(*args)
    assert torch.equal(clean.local_output, changed.local_output)


@pytest.mark.parametrize("arm", ["A2", "A3", "A7"])
def test_centered_va_uses_detached_observed_context_and_has_finite_gradients(arm):
    torch.manual_seed(24)
    model = models.Phase2Model(arm, local_probe=True, use_read_norm=False)
    batch = experiment.generate_batch(2, seq_len=512, seed=17, regime="residual_contention")
    observed, inputs = [], []
    with (model.memory.qkv.register_forward_hook(lambda m, args, out: observed.append(out)),
          model.first_ffn.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))):
        out = model(batch.tokens, batch.query_positions)
    assert not out.query_context.requires_grad
    assert torch.equal(out.query_context, inputs[0][:, batch.query_positions])
    original = experiment.lexical_alignment_losses(model, batch, out, observed[0])
    contexts = []
    with model.first_ffn.register_forward_pre_hook(lambda m, args: contexts.append(args[0])):
        centered = experiment.lexical_alignment_losses(model, batch, out, observed[0], centered_va=True)
    assert torch.equal(contexts[1], out.query_context.mean(1, keepdim=True))
    assert torch.equal(centered["qk"], original["qk"])
    assert not torch.equal(centered["va"], original["va"])
    centered["va"].backward()
    for module in (model.memory.qkv, model.reader.remote_q, model.memory.out):
        grad = module.weight.grad
        assert torch.isfinite(grad).all() and grad.norm() > 0


@pytest.mark.parametrize("flag", ["--isolate-local-qkv", "--centered-va-loss"])
def test_mechanistic_diagnostics_cannot_confirm(flag):
    options = ["--arms", "A3", "--aux-supervision", "path_c", "--shard-out", "part.json",
               "--regime", "residual_contention", "--reader-warmup", "--calibrate-local", flag]
    name = flag[2:].replace("-", "_")
    assert getattr(experiment.parse_args(["--pilot", *options]), name)
    with pytest.raises(SystemExit):
        experiment.parse_args(["--confirm", *options])
    prior = None
    for length in (4096, 16384):
        shards = list(_contention_shards(length))
        args = {**shards[0]["arguments"], name: True}
        prior = experiment.gate2([s["runs"][0] for s in shards], seq_len=length, eval_pairs=2048,
                                 arguments=args, prior_4k=prior)
        assert not prior["eligible_at_length"] and prior["status"] != "GATE2_CONFIRMED_PASS"


def _reader_fixture(joint):
    state = {"embedding.weight": torch.arange(16.)}
    report = dict(seed=2, shared_reader_sha256=models.shared_reader_sha256(state), passed=True,
                  payload_exact_accuracy=1., held_out_examples=256, perturbation_scale=1.,
                  steps=experiment._JOINT_STEPS if joint else 240, archives_per_batch=16)
    if joint:
        transfer = {arm: dict(remote_copy_exact=.995, shared_reader_sha256=report["shared_reader_sha256"])
                    for arm in ("A0", "A1", "A2", "A3", "A4", "A7")}
        report.update(remote_copy_exact=1., local_control_accuracy=.99, local_revision_accuracy=.99,
                      local_eval_pairs=256, local_eval_seq_len=4096, step0_transfer=transfer)
    return state, report


@pytest.mark.parametrize("joint", [False, True])
def test_reader_cache_verifies_hash_even_on_hit(monkeypatch, tmp_path, joint):
    state, report = _reader_fixture(joint)
    monkeypatch.setattr(experiment, "_checked_reader", lambda *a, **kw: (state, report))
    experiment._cached_reader("cpu", 2, tmp_path, calibrate_local=joint)
    monkeypatch.setattr(experiment, "_checked_reader", lambda *a, **kw: pytest.fail("rewarmed"))
    cached, check = experiment._cached_reader("cpu", 2, tmp_path, calibrate_local=joint)
    assert check == report and models.shared_reader_sha256(cached) == report["shared_reader_sha256"]
    path = tmp_path / f"reader_{'joint' if joint else 'copy'}_seed2.pt"
    cached["embedding.weight"][0] = -1.
    torch.save((cached, check), path)
    with pytest.raises(ValueError, match="SHA-256"):
        experiment._cached_reader("cpu", 2, tmp_path, calibrate_local=joint)


@pytest.mark.parametrize("fault", ["missing", *models.ARMS, "failing", "hash", "remote_mismatch"])
def test_joint_reader_rechecks_step0_transfers(tmp_path, fault):
    state, report = _reader_fixture(True)
    transfer = report["step0_transfer"]
    if fault == "missing":
        del report["step0_transfer"]
    elif fault == "failing":
        transfer["A3"]["remote_copy_exact"] = .9949
    elif fault == "hash":
        transfer["A7"]["shared_reader_sha256"] = "e" * 64
    elif fault == "remote_mismatch":
        report["remote_copy_exact"] = 0.0
    else:
        del transfer[fault]
    torch.save((state, report), tmp_path / "reader_joint_seed2.pt")
    with pytest.raises(ValueError, match="protocol"):
        experiment._cached_reader("cpu", 2, tmp_path, calibrate_local=True)


def test_primary_and_joint_prereq_consistency_guards():
    run = {"eval_pairs": 2, "trained": {"primary": {
        "pair_count": 2, "paired_outcomes": "33", "paired_page_hits": 2, "paired_copy_hits": 2,
        "paired_both_correct": 1.0, "paired_pages_both_correct": 1.0,
        "conditional_copy_given_paired_pages": 1.0,
        "unrelated_control_accuracy": 1.0, "unrelated_revision_accuracy": 0.5,
        "unrelated_degradation_pp": 0.0,
    }}}
    with pytest.raises(ValueError, match="unrelated_degradation_pp"):
        experiment._validate_primary(run, 2, check_marginals=True)
    run["trained"]["primary"]["unrelated_degradation_pp"] = 50.0
    run["trained"]["primary"]["payload_exact_accuracy"] = 0.5
    with pytest.raises(ValueError, match="payload_exact_accuracy"):
        experiment._validate_primary(run, 2, check_marginals=True)
    with pytest.raises(ValueError, match="Stage C1B calibration requires"):
        experiment._reader_hashes({
            "regime": "residual_contention",
            "arguments": {"calibrate_local": True, "reader_warmup": False},
            "reader_warmups": [], "runs": [],
        })


@pytest.mark.parametrize("field", ["hardware", "torch_version", "triton_version", "triton_disabled",
                                   "triton_fallback_count"])
def test_checkpoint_rejects_changed_runtime(tmp_path, field):
    args = experiment.parse_args(["--smoke", "--device", "cpu"])
    identity = experiment._TrainingProgress(args, "standard_revision", "A4", 0, 123).identity
    identity[field] = not identity[field] if field == "triton_disabled" else "different"
    args.resume_from = str(tmp_path / "checkpoint.pt")
    torch.save(identity, args.resume_from)
    with pytest.raises(ValueError, match="Checkpoint does not match"):
        experiment._TrainingProgress(args, "standard_revision", "A4", 0, 123)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_interrupted_resume_is_exact(tmp_path, monkeypatch, capsys, device):
    monkeypatch.setattr(experiment, "TRAIN_MIX", (experiment.PRIMARY,))
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    regime = "standard_revision"
    options = ["--smoke", "--device", device, "--seq-len", "512", "--seeds", "3",
               "--steps", "12", "--aux-supervision", "path_c", "--soft-fraction", "0"]
    args = experiment.parse_args(options)
    torch.manual_seed(3)
    model = models.Phase2Model("A4").to(device)
    other = copy.deepcopy(model)
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        expected = experiment.train(model, args, regime, 400_000_000)
        rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
        options += ["--ckpt-dir", str(tmp_path), "--ckpt-every", "6"]
        args = experiment.parse_args(options)

        def interrupt(step, current):
            if step == 7:
                raise InterruptedError

        with pytest.raises(InterruptedError):
            experiment.train(other, args, regime, 400_000_000, on_step=interrupt)
        path = tmp_path / "ckpt_standard_revision_A4_seed3.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["step"] == 6 and saved["history"] == expected[:6]
        assert saved["hardware"] == (torch.cuda.get_device_name() if device == "cuda" else "cpu")
        assert saved["torch_version"] == str(torch.__version__)
        assert saved["triton_version"] == getattr(scans.triton, "__version__", None)
        assert saved["triton_disabled"] is False
        assert {"optimizer_state", "scheduler_state", "model_state", "elapsed_seconds",
                "initial_metrics", "shared_reader_sha256", "torch_rng_state", "cuda_rng_state"} <= saved.keys()
        torch.manual_seed(42)
        args = experiment.parse_args([*options, "--resume-from", str(tmp_path)])
        resumed = experiment.train(other, args, regime, 400_000_000)
        assert torch.equal(rng, torch.get_rng_state())
        if device == "cuda":
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
        assert expected == resumed
        for a, b in zip(model.parameters(), other.parameters()):
            assert torch.equal(a, b)
        assert not list(tmp_path.glob("*.tmp"))
        lines = capsys.readouterr().out.splitlines()
        prefix = "SCHEDULEURM_PROGRESS "
        row = json.loads(next(line[len(prefix):] for line in reversed(lines) if line.startswith(prefix)))
        assert (row["step"], row["total"], row["fraction"]) == (12, 12, 1.)
        assert row["progress"] == "step 12/12"
        assert (row["arm"], row["seed"], row["loss"]) == ("A4", 3, resumed[-1]["loss"])
        args.resume_from = str(path)
        args.lr *= 2.
        with pytest.raises(ValueError, match="Checkpoint does not match"):
            experiment.train(other, args, regime, 400_000_000)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_run_arm_resumes_dev_panel_and_scan_provenance(tmp_path, monkeypatch, capsys, device):
    monkeypatch.delenv("REMAPKV_DISABLE_TRITON", raising=False)
    options = ["--smoke", "--device", device, "--seq-len", "512", "--seeds", "3", "--arms", "A4",
               "--steps", "4", "--dev-checkpoints", "1,2,4", "--dev-pairs", "3",
               "--eval-batch-size", "2", "--eval-pairs", "3", "--stress-pairs", "1", "--sweep-pairs", "1",
               "--reader-warmup", "--calibrate-local", "--no-cuda-graph"]
    torch.manual_seed(1)
    shared = models.shared_reader_state_dict(models.StandaloneCopyReader(local_probe=True))
    torch.manual_seed(3)
    initial = models.Phase2Model("A4", local_probe=True)
    models.load_shared_reader_state_dict(initial, shared)
    digest = models.shared_reader_sha256(initial.state_dict())

    def run():
        args = experiment.parse_args(options)
        return experiment.run_arm(args, args.regime, "A4", 3, shared)

    def interrupt(step, model):
        if step == 2:
            raise InterruptedError

    expected = run()
    options += ["--ckpt-dir", str(tmp_path), "--ckpt-every", "4"]
    train = experiment.train
    with monkeypatch.context() as patch:
        patch.setattr(experiment, "train", lambda *a, **kw: train(*a, **kw, on_step=interrupt))
        with pytest.raises(InterruptedError):
            run()
    saved = torch.load(next(tmp_path.glob("ckpt_*.pt")), map_location="cpu", weights_only=True)
    assert saved["step"] == 2 and saved["dev_panel"] == expected["dev_panel"][:2]
    assert saved["triton_fallback_count"] == 0
    capsys.readouterr()
    options += ["--resume-from", str(tmp_path)]
    resumed = run()
    lines = [line for line in capsys.readouterr().out.splitlines() if "dev step" in line]
    assert len(lines) == 1 and all(key in lines[0] for key in (
        "dev step 4", "P(H)", "P(Y|H)", "P(Y)", "route_ce", "local"))
    for key in ("training", "dev_panel", "plateau", "nuisance_write_mass_per_seq", "scan_backend"):
        assert resumed[key] == expected[key]
    assert saved["initial_state_sha256"] == resumed["initial_state_sha256"] == digest
    assert resumed["data_seeds"]["dev"] == 415_000_000
    assert [row["step"] for row in resumed["dev_panel"]] == [1, 2, 4]
    assert all(row["route_ce"] > 0 and row["pair_count"] == 3 for row in resumed["dev_panel"])
    assert {"passed", "strict_1pp_passed"} <= resumed["plateau"].keys()
    mass = resumed["nuisance_write_mass_per_seq"]
    assert mass["valid_event"] >= 0
    assert mass["nuisance_total"] == mass["archive_header"] + mass["filler"] + mass["rejected_clause"]
    experiment._validate_primary(resumed, 3, check_marginals=True)
    backend = resumed["scan_backend"]
    assert backend["triton_disabled"] is False
    assert backend["fallback_count_delta"] == 0 and backend["fallback_keys"] == []
    assert (backend["launches_delta"]["editable"] > 0) == (device == "cuda")
    assert backend["launches_delta"]["gdn"] == backend["launches_delta"]["slots"] == 0


@pytest.mark.parametrize("dy,dce,passed,strict", [
    (.009, .049, True, True), (.01, 0., True, False),
    (.02, 0., False, False), (0., .05, False, False),
])
def test_dev_plateau_uses_both_final_intervals(dy, dce, passed, strict):
    for index in (1, 3):
        panel = [dict(step=i, paired_both_correct=0., route_ce=0.) for i in range(4)]
        panel[0].update(paired_both_correct=1., route_ce=5.)  # Outside the last two intervals.
        panel[index].update(paired_both_correct=dy, route_ce=dce)
        result = experiment._plateau(panel)
        assert result["passed"] is passed and result["strict_1pp_passed"] is strict


def test_completed_shard_resume_and_cli_merge(tmp_path, monkeypatch):
    path = tmp_path / "shard.json"
    output = tmp_path / "merged.json"
    command = ["--smoke", "--device", "cpu", "--regime", "standard_revision",
               "--steps", "2", "--arms", "A0", "--seq-len", "512", "--stress-pairs", "1",
               "--eval-pairs", "2", "--eval-batch-size", "1", "--sweep-pairs", "1",
               "--shard-out", str(path), "--ckpt-dir", str(tmp_path)]
    experiment.main(command)
    report = json.loads(path.read_text())
    assert report["complete"] is True
    assert len(report["runs"]) == 1
    run = report["runs"][0]
    assert run["nuisance_write_mass_per_seq"] is None and run["dev_panel"] == []
    assert run["plateau"] is None and "dev" not in run["data_seeds"]
    checkpoint = torch.load(next(tmp_path.glob("ckpt*.pt")), map_location="cpu", weights_only=True)
    assert checkpoint["initial_metrics"] == report["runs"][0]["step0_untrained"]["primary"]
    monkeypatch.setattr(experiment, "run_arm", lambda *a: pytest.fail("retrained a complete shard"))
    experiment.main([*command, "--resume-from", str(tmp_path)])
    report["gate2"]["status"] = "ignore saved status"
    path.write_text(json.dumps(report))
    experiment.main(["--merge-shards", str(path), "--merged-out", str(output)])
    merged = json.loads(output.read_text())
    assert merged["gate2"]["status"] == "HOLD"
    assert merged["runs"] == report["runs"]


def _primary(outcomes):
    digits = torch.tensor(list(map(int, outcomes)))
    metrics = experiment._aggregate([{"paired_pages_both_correct": digits >= 2,
                                      "paired_both_correct": digits % 2 == 1}], retain_pairs=True)
    return {**metrics, "unrelated_degradation_pp": 0., "unrelated_control_accuracy": 1.,
            "unrelated_revision_accuracy": 1.}


def _shard(seed, arm, length, *, pilot=False):
    """Deterministic paired evidence, including copies on a missed page (digit 1)."""
    args = experiment.parse_args(["--pilot" if pilot else "--confirm",
                                  "--seq-len", str(length), "--seeds", str(seed),
                                  "--arms", arm, "--steps", "1", "--reader-warmup", "--device", "cpu",
                                  "--shard-out", "shard.json", "--regime", "standard_revision"])
    digest = f"{seed:064x}"
    reader = dict(seed=seed, shared_reader_sha256=digest, steps=240, payload_exact_accuracy=1.,
                  passed=True, held_out_examples=256, perturbation_scale=1., archives_per_batch=16)
    metrics = _primary(("33333321" if arm == "A4" else "33332210") * (args.eval_pairs // 8))
    profile = dict(remote_bytes_per_decode_token=1, serial_recurrent_stages=1,
                   serial_sparse_stages=1, trainable_params=1, estimated_decode_flops=1)
    run = dict(seed=seed, arm=arm, regime=args.regime, seq_len=length, training=[{"step": 1}],
               eval_pairs=args.eval_pairs, data_seeds=experiment._data_seeds(seed, length, args.confirm),
               shared_reader_sha256=digest, trained={"primary": metrics}, resource_profile=profile,
               decode={"ms_per_token": 1.})
    metadata = experiment._ledger_metadata(length)
    metadata["torch_version"] = f"2.{seed % 2 + 4}"
    return dict(run_type="pilot" if pilot else "confirmation", regime=args.regime, hardware=f"gpu{seed % 2}",
                **metadata, arguments=experiment._ledger_arguments(args), reader_warmups=[reader],
                runs=[run], complete=True, gate2={"status": "ignore saved status"})


def _part_files(directory, length, seeds=range(5), arms=("A2", "A3", "A4", "A7"), *, pilot=False):
    for seed in seeds:
        for arm in arms:
            path = directory / f"part_{length}_{seed}_{arm}.json"
            path.write_text(json.dumps(_shard(seed, arm, length, pilot=pilot)))
    return str(directory / f"part_{length}_*.json")


@pytest.mark.parametrize("marginals", [
    ("control_payload_accuracy", "payload_exact_accuracy"),
    ("control_page_accuracy", "target_page_accuracy"),
])
def test_frechet_bounds_on_primary_pairs(marginals):
    primary = _primary("30" * 5)
    run = {"eval_pairs": 10, "trained": {"primary": primary}}
    for control, revision in ((.9, .9), (.4, .9), (.9, .4)):
        primary.update(zip(marginals, (control, revision)))
        with pytest.raises(ValueError, match="primary"):
            experiment._validate_primary(run, 10, check_marginals=True)
    # Both bounds are inclusive.
    for control, revision in ((.6, .9), (.5, .9)):
        primary.update(zip(marginals, (control, revision)))
        experiment._validate_primary(run, 10, check_marginals=True)


@pytest.mark.parametrize("missing", ["unrelated_control_accuracy", "unrelated_revision_accuracy",
                                    "unrelated_degradation_pp"])
def test_collateral_marginals_are_required_on_merge(tmp_path, missing):
    shard = _shard(0, "A4", 4096)
    del shard["runs"][0]["trained"]["primary"][missing]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="unrelated"):
        experiment.merge_shards(path, tmp_path / "out.json")


def _contention_shards(length, local=.90, eta=1.):
    """Turn-5 counterexample with 1,650 vs 1,450 successes and matched budgets."""
    for seed in range(5):
        for arm in experiment.SERIAL:
            shard = _shard(seed, arm, length)
            shard["regime"] = "residual_contention"
            shard["arguments"].update(regime=shard["regime"], calibrate_local=True,
                                      local_loss_weight=eta)
            _, reader = _reader_fixture(True)
            reader["seed"] = seed
            shard["reader_warmups"] = [reader]
            run = shard["runs"][0]
            run.update(regime=shard["regime"], shared_reader_sha256=reader["shared_reader_sha256"])
            successes = 1650 if arm == "A4" else 1450
            primary = _primary("3" * successes + "0" * (2048 - successes))
            primary.update(local_probe_accuracy=local, local_control_accuracy=local)
            run["trained"]["primary"] = primary
            yield shard


def _assert_invalid_contention(gate, minimum):
    assert gate["status"] == "HOLD_INVALID_CONTENTION" and gate["reason"]
    assert gate["min_serial_local_accuracy"] == minimum
    for key in ("contention_valid", "eligible_at_length", "quality_route", "efficiency_route"):
        assert gate[key] is False


@pytest.mark.parametrize("local,eta", [(1 / 64, 1.), (1., 0.), (.9, 1.)])
def test_contention_counterexample_gate_and_merge(tmp_path, local, eta):
    prior = None
    for length in (4096, 16384):
        shards = list(_contention_shards(length, local, eta))
        runs = [s["runs"][0] for s in shards]
        gate = experiment.gate2(runs, seq_len=length, eval_pairs=2048, prior_4k=prior,
                                arguments=shards[0]["arguments"])
        for i, shard in enumerate(shards):
            (tmp_path / f"part_{length}_{i}.json").write_text(json.dumps(shard))
        path = tmp_path / f"{length}.json"
        prior_path = tmp_path / "4096.json" if prior else None
        pattern = str(tmp_path / f"part_{length}_*.json")
        if local < .9 or eta != 1.:
            _assert_invalid_contention(gate, local)
            merged = experiment.merge_shards(pattern, path)
            _assert_invalid_contention(merged["gate2"], local)
            if prior_path:
                with pytest.raises(ValueError):
                    experiment.merge_shards(pattern, path, prior_4k=prior_path)
        else:
            merged = experiment.merge_shards(pattern, path, prior_4k=prior_path)
            for report in (gate, merged["gate2"]):
                assert report["contention_valid"] and report["eligible_at_length"]
                assert report["quality_route"] and report["min_serial_local_accuracy"] == .9
                if prior:
                    assert report["status"] == "GATE2_CONFIRMED_PASS"
        prior = gate


@pytest.mark.parametrize("field,value", [("local_control_accuracy", .8999),
                                         ("local_probe_accuracy", .8999),
                                         ("local_loss_weight", 0.), ("reader_warmup", False),
                                         ("calibrate_local", False)])
def test_contention_checks_every_seed_and_world(field, value):
    runs = [shard["runs"][0] for shard in _contention_shards(4096)]
    run = runs[-1]  # Last competitor, last seed
    observed = field.endswith("_accuracy")
    (run["trained"]["primary"] if observed else run)[field] = value
    gate = experiment.gate2(runs, eval_pairs=2048)
    _assert_invalid_contention(gate, value if observed else .9)


def test_trial_backed_pilot_requires_control_world_local_evidence():
    runs = [s["runs"][0] for s in _contention_shards(4096) if s["runs"][0]["seed"] < 3]
    del runs[-1]["trained"]["primary"]["local_control_accuracy"]
    _assert_invalid_contention(experiment.gate2(runs, eval_pairs=2048), None)


@pytest.mark.parametrize("fault", ["local_lr_scale", "dev_panel"])
def test_shard_must_match_declared_local_lr_and_dev_schedule(fault):
    shard = _shard(0, "A3", 4096, pilot=True)
    args, run = shard["arguments"], shard["runs"][0]
    if fault == "local_lr_scale":
        run["local_lr_scale"] = .15
    else:
        args["dev_checkpoints"] = [1]
        run["data_seeds"]["dev"] = 115_000_000
        run["dev_panel"] = []
    with pytest.raises(ValueError):
        experiment._validate_shard(shard)


@pytest.mark.parametrize("field", [
    "undercount", "paired_page_hits", "paired_copy_hits", "paired_both_correct",
    "paired_pages_both_correct", "conditional_copy_given_paired_pages",
    "missing", "short", "invalid_digit", "hit_digits", "copy_digits",
])
def test_primary_evidence_must_reconcile_in_gate2_and_merge(tmp_path, field):
    shard = _shard(0, "A4", 4096)
    run = shard["runs"][0]
    primary = run["trained"]["primary"]
    if field == "undercount":
        primary.update(_primary("3"))  # internally consistent, but declared 2,048 pairs
    elif field == "missing":
        del primary["paired_outcomes"]
    elif field in ("short", "invalid_digit", "hit_digits", "copy_digits"):
        replacement = {"short": "", "invalid_digit": "4", "hit_digits": "1", "copy_digits": "2"}
        primary["paired_outcomes"] = replacement[field] + primary["paired_outcomes"][1:]
    else:
        primary[field] = 0
    with pytest.raises(ValueError, match="primary"):
        experiment.gate2([run], eval_pairs=run["eval_pairs"])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(shard))
    with pytest.raises(ValueError, match="primary"):
        experiment.merge_shards(path, tmp_path / "merged.json")


def test_no_hits_require_explicit_null_conditional_accuracy():
    shard = _shard(0, "A2", 4096)
    primary = shard["runs"][0]["trained"]["primary"]
    primary.update(_primary("1" * 2048))
    assert experiment._validate_shard(shard) == {(0, "A2")}
    primary["conditional_copy_given_paired_pages"] = 0.
    with pytest.raises(ValueError, match="conditional_copy"):
        experiment._validate_shard(shard)


def test_gate2_checks_primary_even_for_nonserial_controls():
    control = _shard(0, "A0", 4096)["runs"][0]
    control["trained"]["primary"]["paired_both_correct"] = 1.
    with pytest.raises(ValueError, match="paired_both_correct"):
        experiment.gate2([control], eval_pairs=2048)


def test_merged_confirmation_recomputes_both_lengths_and_checks_prior(tmp_path):
    paths = []
    for length in (4096, 16384):
        pattern = _part_files(tmp_path, length)
        merged = tmp_path / f"{length}.json"
        report = experiment.merge_shards(pattern, merged, prior_4k=paths[0] if paths else None)
        paths.append(merged)
        assert report["complete"] is True
        assert len(report["runs"]) == 20 and len(report["reader_warmups"]) == 5
        assert report["gate2"]["eligible_at_length"] is True
    assert report["gate2"]["status"] == "GATE2_CONFIRMED_PASS"
    prior = json.loads(paths[0].read_text())
    prior["runs"][0]["shared_reader_sha256"] = "wrong"
    paths[0].write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="reader hashes"):
        experiment.merge_shards(pattern, paths[1], prior_4k=paths[0])


@pytest.mark.parametrize("fault", [
    "unmarked", "incomplete", "missing_seed", "extra_seed", "architecture", "num_pages",
    "optimizer", "dtype", "conventions", "torch_version", "hardware", "local_lr_scale",
    "isolate_local_qkv", "centered_va_loss",
])
def test_merge_rejects_incompatible_or_incomplete_prior(tmp_path, fault):
    path = tmp_path / "4k.json"
    prior = experiment.merge_shards(_part_files(tmp_path, 4096), path)
    if fault == "unmarked":
        del prior["complete"]
    elif fault == "incomplete":
        prior["complete"] = False
    elif fault == "missing_seed":
        prior["arguments"]["seeds"].append(5)
    elif fault == "extra_seed":
        prior = experiment.merge_shards(_part_files(tmp_path, 4096, range(6)), path)
    elif fault == "architecture":
        prior["architecture"]["d_model"] = 32
    elif fault == "num_pages":
        prior["architecture"]["num_pages"] = 512
    elif fault == "optimizer":
        prior["optimizer"]["name"] = "SGD"
    elif fault == "dtype":
        prior["dtype"] = "float16"
    elif fault == "conventions":
        prior["conventions"]["accuracy"] = "partial"
    elif fault in ("local_lr_scale", "isolate_local_qkv", "centered_va_loss"):
        prior["arguments"][fault] = .15 if fault == "local_lr_scale" else True
    else:
        prior[fault]["3"] = "different"
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError):
        experiment.merge_shards(_part_files(tmp_path, 16384), tmp_path / "16k.json", prior_4k=path)
    assert not (tmp_path / "16k.json").exists()


def test_legacy_summary_diagnostics_cannot_supply_confirmation_evidence(tmp_path):
    path = tmp_path / "legacy.json"
    prior = experiment.merge_shards(_part_files(tmp_path, 4096), path)
    for key in ("complete", "architecture", "optimizer", "dtype", "conventions", "torch_version"):
        del prior[key]
    for run in prior["runs"]:
        del run["training"], run["seq_len"]
        metrics = run["trained"]["primary"]
        run["trained"]["primary"] = {k: metrics[k] for k in ("paired_both_correct", "unrelated_degradation_pp")}
    path.write_text(json.dumps(prior))
    args = experiment.parse_args(["--confirm", "--seq-len", "16384", "--prior-4k", str(path),
                                  "--steps", "1", "--reader-warmup", "--device", "cpu",
                                  "--regime", "standard_revision"])
    with pytest.raises(ValueError, match="completion marker"):
        experiment.load_prior(args, prior["hardware"])
    del prior["seconds"], prior["gate2"]
    path.write_text(json.dumps(prior))
    diagnostic = experiment.load_prior(args, prior["hardware"])
    assert diagnostic["status"] == "HOLD" and diagnostic["eligible_at_length"] is False
    with pytest.raises(ValueError, match="completion marker"):
        experiment.merge_shards(_part_files(tmp_path, 16384), tmp_path / "16k.json", prior_4k=path)
    prior["runs"] = [run for run in prior["runs"] if run["seed"] != 4]
    path.write_text(json.dumps(prior))
    with pytest.raises(ValueError, match="matching 4K"):
        experiment.load_prior(args, prior["hardware"])


def test_monolithic_completion_marker_and_regime(monkeypatch):
    saved = []

    def run_arm(args, regime, arm, seed, shared):
        return dict(seed=seed, arm=arm, regime=regime, seq_len=args.seq_len,
                    eval_pairs=args.eval_pairs, training=[{"step": 1}],
                    data_seeds=experiment._data_seeds(seed, args.seq_len, False),
                    trained={"primary": _primary("3" * args.eval_pairs)})

    monkeypatch.setattr(experiment, "run_arm", run_arm)
    monkeypatch.setattr(experiment, "_write_report", lambda path, report: saved.append((path, copy.deepcopy(report))))
    experiment.main(["--smoke", "--device", "cpu", "--arms", "A0,A1", "--seeds", "1,2",
                     "--steps", "1", "--local-loss-weight", "1.000001", "--local-lr-scale", ".15"])
    assert [report["complete"] for _, report in saved] == [False, False, False, True]
    assert "_eta1.000001_" in saved[-1][0].name
    assert "_local_lr0.15_" in saved[-1][0].name
    for _, report in saved:
        experiment._validate_shard(report, partial=not report["complete"])


@pytest.mark.parametrize("pilot,seeds,arms,complete", [
    (False, 1, ("A2",), False),
    (False, 4, experiment.SERIAL, False),
    (False, 5, ("A2", "A3", "A4"), False),
    (True, 2, ("A4",), False),
    (True, 3, ("A4",), True),
])
def test_merge_completeness_requires_protocol_minimum(tmp_path, pilot, seeds, arms, complete):
    pattern = _part_files(tmp_path, 4096, range(seeds), arms, pilot=pilot)
    report = experiment.merge_shards(pattern, tmp_path / "merged.json")
    assert report["complete"] is complete
    if not complete:
        assert report["gate2"]["status"] == "HOLD"


def test_merge_cli_checks_expected_seed_and_arm_sets_and_every_cell(tmp_path):
    pattern = _part_files(tmp_path, 4096)
    output = tmp_path / "merged.json"

    def complete(seeds="0,1,2,3,4", arms="A2,A3,A4,A7"):
        experiment.main(["--merge-shards", pattern, "--merged-out", str(output),
                         "--expected-seeds", seeds, "--expected-arms", arms])
        return json.loads(output.read_text())["complete"]

    assert complete() is True
    assert complete(seeds="0,1,2,3,4,5") is False
    assert complete(arms="A0,A2,A3,A4,A7") is False
    (tmp_path / "part_4096_1_A3.json").rename(tmp_path / "omitted.json")
    assert complete() is False


@pytest.mark.parametrize("fault", ["duplicate", "incomplete", "hash", "lr", "hardware", "data"])
def test_merge_rejects_inconsistent_shards(tmp_path, fault):
    a, b = (_shard(1, arm, 4096) for arm in ("A2", "A4"))
    if fault == "duplicate":
        b = copy.deepcopy(a)
    elif fault == "incomplete":
        b["complete"] = False
    elif fault == "hash":
        b["reader_warmups"][0]["shared_reader_sha256"] = b["runs"][0]["shared_reader_sha256"] = "b" * 64
    elif fault == "lr":
        b["arguments"]["lr"] *= 2
    elif fault == "hardware":
        b["hardware"] = "other"
    else:
        b["runs"][0]["data_seeds"]["primary"] += 1
    for i, shard in enumerate((a, b)):
        (tmp_path / f"{i}.json").write_text(json.dumps(shard))
    with pytest.raises(ValueError):
        experiment.merge_shards(tmp_path, tmp_path / "out.json")
    assert not (tmp_path / "out.json").exists()


def test_manifest_jobs_have_unique_outputs_and_pair_hardware(tmp_path, monkeypatch):
    path = tmp_path / "jobs.jsonl"
    manifest.main(["--out", str(path)])
    jobs = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(jobs) == 36
    machines = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cells = set()
    for job in jobs:
        command = shlex.split(job["cmd"])
        assert command[0].endswith("/MEIS/remapkv/scripts/cluster_env.sh")
        assert command[1:3] == ["-m", "remapkv.phase2_experiment"]
        args = experiment.parse_args(command[3:])
        assert job["resume_flag"] == "--resume-from" and job["ckpt_dir"] == args.ckpt_dir
        assert args.shard_out == job["result_dir"] + "/shard.json"
        assert args.reader_cache_dir and args.reader_warmup and len(args.seeds) == len(args.arms) == 1
        assert machines.setdefault(args.seeds[0], job["require_node"]) == job["require_node"]
        assert args.pilot and (args.seq_len, args.steps, args.batch_size) == (4096, 3000, 4)
        assert args.dev_checkpoints == [500, 1000, 1500, 2000, 2500, 2750, 3000]
        assert (args.dev_pairs, args.stress_pairs, args.local_loss_weight) == (1024, 256, 1.)
        assert args.calibrate_local == (args.regime == "residual_contention")
        assert args.local_lr_scale == (.15 if args.calibrate_local else 1.)
        cells.add((args.regime, args.seeds[0], args.arms[0]))
    assert cells == {(r, s, a) for r in manifest.REGIMES for s in (11, 12, 13) for a in models.ARMS}

    flags = ["--regime", "residual_contention", "--local-loss-weight", "0"]
    for joint in (False, True):
        for scale in (1., .15):
            calibration = "--calibrate-local" if joint else "--no-calibrate-local"
            cell = [*flags, "--arms", "A3,A4", calibration, "--local-lr-scale", str(scale)]
            ablations = list(manifest.jobs(manifest.parse_args(cell)))
            assert len(ablations) == 6
            for job in ablations:
                args = experiment.parse_args(shlex.split(job["cmd"])[3:])
                assert (args.calibrate_local, args.local_lr_scale, args.local_loss_weight) == (joint, scale, 0.)
                assert "require_node" not in job
                assert job["allowed_nodes"] == ["jtl110gpu2", "jtl110gpu", "jtl311linux", "local"]
            jobs.extend(ablations)
    flags.extend(["--seeds", "11", "--arms", "A3"])
    for extra in ([], ["--centered-va-loss"], ["--isolate-local-qkv"]):
        job, = manifest.jobs(manifest.parse_args([*flags, *extra]))
        args = experiment.parse_args(shlex.split(job["cmd"])[3:])
        assert args.isolate_local_qkv == ("--isolate-local-qkv" in extra)
        assert args.centered_va_loss == ("--centered-va-loss" in extra)
        assert "require_node" not in job
        assert job["allowed_nodes"] == ["jtl110gpu2", "jtl110gpu", "jtl311linux", "local"]
        jobs.append(job)
    pooled = list(manifest.jobs(manifest.parse_args([
        "--pilot", "--placement", "pool", "--nodes", "jtl110gpu,jtl110gpu2",
        "--regimes", "standard_revision", "--seeds", "11,12", "--arms", "A4",
    ])))
    assert all("require_node" not in j and j["allowed_nodes"] == ["jtl110gpu", "jtl110gpu2"] for j in pooled)
    # Confirmation always enforces per-seed pinning and rejects --placement pool.
    confirmed = list(manifest.jobs(manifest.parse_args([
        "--confirm", "--nodes", "jtl110gpu,jtl110gpu2", "--batch-size", "4",
        "--regimes", "standard_revision", "--seeds", "21,22", "--arms", "A3,A4",
    ])))
    assert all("require_node" in j and "allowed_nodes" not in j for j in confirmed)
    with pytest.raises(SystemExit):
        manifest.parse_args(["--confirm", "--placement", "pool"])
    for field in ("ckpt_dir", "result_dir", "local_result_dir", "signature"):
        assert len({job[field] for job in jobs}) == len(jobs)


def test_manifest_preserves_loss_weights_and_excludes_live_reader_files():
    options = ["--regime", "residual_contention", "--reader-cache-dir",
               str(manifest.PACKAGE / "shared" / "readers")]
    weights = ("1", "1.000001", "1.0000000000000002")
    jobs = [next(manifest.jobs(manifest.parse_args([*options, "--local-loss-weight", w])))
            for w in weights]
    for field in ("ckpt_dir", "result_dir", "local_result_dir", "signature"):
        assert len({job[field] for job in jobs}) == len(weights)
    for weight, job in zip(weights, jobs):
        assert f"/residual_contention_eta{weight}/" in job["result_dir"]
        assert {"runs", "shared/readers/reader_*_seed*", "shared/readers/*.tmp",
                "shared/readers/*.lock"} <= set(job["stage_excludes"])
    assert next(manifest.jobs(manifest.parse_args([])))["stage_excludes"] == ["runs"]


@pytest.mark.parametrize("missing", [None, "cuda", "RMSNorm", "triton", "scipy", "tqdm"])
def test_cluster_probe_selects_first_compatible_python(tmp_path, missing):
    import subprocess
    import sys
    from pathlib import Path

    # Isolate imports from actual site packages and simulate two candidate environments.
    first = tmp_path / "scheduleurm_work/conda_envs/csbapr-gpu-py310/bin"
    second = tmp_path / ".venvs/scheduleurm-torch-bench/bin"
    for directory, absent in ((first, missing), (second, None)):
        directory.mkdir(parents=True)
        python = directory / "python"
        python.write_text('#!/bin/sh\nexport PYTHONPATH="$(dirname "$0")"\n'
                          f'exec {shlex.quote(sys.executable)} -S "$@"\n')
        python.chmod(0o755)
        norm = "pass" if absent == "RMSNorm" else "RMSNorm = object"
        (directory / "torch.py").write_text(
            f"class cuda:\n    def is_available(): return {absent != 'cuda'}\n"
            f"class nn:\n    {norm}\n")
        for module in ("triton", "scipy", "tqdm"):
            if module != absent:
                (directory / f"{module}.py").touch()
    launcher = Path(manifest.__file__).with_name("cluster_env.sh")
    selected = subprocess.check_output([launcher, "-c", "import torch; print(torch.__file__)"],
                                       env={**os.environ, "HOME": str(tmp_path)}, text=True)
    assert Path(selected.strip()).parent == (second if missing else first)
