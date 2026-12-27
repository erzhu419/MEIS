"""Gate 0 numerical contracts. Run pytest with -s to see errors and long-run drift."""

import math

import pytest
import torch
from torch.nn.functional import normalize

from remapkv.core import (
    ExactResidualSimulator,
    NoPESparseArchiveRouter,
    compute_single_write_margin_delta,
    contrastive_address_loss,
    deadzone_gate,
    diagonal_support,
    gram_support_cholesky,
    guarded_directional_innovation,
    mode_s_forward,
    mode_s_step,
    mode_w_chunk_sequential_ref,
    mode_w_chunk_wy,
    signed_norm,
    single_write_margin_bound,
)

FP64 = torch.float64


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    # Threadpool overhead dominates the tiny reference matrices.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def deterministic_inputs():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(20261227)
        yield


def _chunk(batch, length, dtype):
    keys = normalize(torch.randn(batch, 32, length, dtype=dtype), dim=-2)
    values = normalize(torch.randn(batch, 24, length, dtype=dtype), dim=-2)
    alpha = torch.rand(batch, length, dtype=dtype)
    alpha[::8] = 0
    alpha[1::8, ::2] = 0
    alpha[2::8] = 1
    if length > 1:
        keys[::2, :, 1:] = keys[::2, :, :1].clone()
    return keys, values, alpha


def _equivalence_error(dtype):
    worst = 0.
    for length in (1, 4, 16, 32):
        M = torch.randn(64, 24, 32, dtype=dtype) / math.sqrt(32)
        G = M.mT @ M
        chunk = _chunk(64, length, dtype)
        expected = mode_w_chunk_sequential_ref(M, G, *chunk, lambda_decay=.37, rho=.91)
        actual = mode_w_chunk_wy(M, G, *chunk, lambda_decay=.37, rho=.91)
        for a, b in zip(actual, expected):
            error = (a - b).abs().max().item()
            assert math.isfinite(error)
            worst = max(worst, error)
    print(f"Mode W {dtype} 256 trials, peak absolute error {worst:.8e}")
    return worst


def test_mode_w_fp64_equivalence():
    assert _equivalence_error(FP64) < 1e-10


def test_mode_w_fp32_equivalence():
    assert _equivalence_error(torch.float32) < 1e-5
    state = torch.zeros(3, 24, 32), torch.zeros(3, 32, 32)
    reference = tuple(t.double() for t in state)
    peak = torch.zeros(2, dtype=FP64)
    for _ in range(128):
        chunk = _chunk(3, 32, torch.float32)
        state = mode_w_chunk_wy(*state, *chunk, lambda_decay=.03)
        reference = mode_w_chunk_sequential_ref(
            *reference, *(t.double() for t in chunk), lambda_decay=.03
        )
        drift = torch.stack([(a - b).abs().max() for a, b in zip(state, reference)])
        peak = torch.maximum(peak, drift)
    assert torch.isfinite(peak).all()
    print(f"4096 writes FP32 WY vs FP64 loop, peak drift M={peak[0]:.8e}, G={peak[1]:.8e}")


def test_wy_chronological_overwrite_sign():
    K = torch.tensor([[1., 1.], [0., 0.]])
    V = torch.tensor([[1., -1.]])
    for update in (mode_w_chunk_wy, mode_w_chunk_sequential_ref):
        M, G = update(torch.zeros(1, 2), torch.zeros(2, 2), K, V, torch.ones(2))
        assert torch.equal(M, torch.tensor([[-1., 0.]]))
        assert torch.equal(G, torch.diag(torch.tensor([2., 0.])))


def _admission(x, support, response, innovation):
    return x[..., 0] + support + response + innovation


def _check_gradient(function, *inputs):
    # Compare every component and also report normwise relative error per input.
    args = tuple(x.requires_grad_() for x in inputs)
    assert torch.autograd.gradcheck(function, args, rtol=1e-4, atol=1e-7)
    gradients = torch.autograd.grad(function(*args), args)
    eps = 1e-6
    errors = []
    with torch.no_grad():
        for i, (arg, grad) in enumerate(zip(args, gradients)):
            numeric = torch.empty_like(arg)
            for j in range(arg.numel()):
                step = torch.zeros_like(arg)
                step.view(-1)[j] = eps
                plus = function(*args[:i], arg + step, *args[i+1:])
                minus = function(*args[:i], arg - step, *args[i+1:])
                numeric.view(-1)[j] = (plus - minus) / (2 * eps)
            assert grad.norm() > 0
            errors.append(((grad - numeric).norm() / grad.norm()).item())
    print(f"{function.__name__} peak relative gradient error {max(errors):.8e}")
    assert all(e < 1e-4 for e in errors)


def test_analytical_backward_finite_diff():
    def support(H, K):
        # Preserve symmetry under independent finite differences of H.
        return gram_support_cholesky(H @ H.T, K, .7).sum()

    def mode_w(M, K, V, alpha):
        m, g = mode_w_chunk_wy(M, M.T @ M, K, V, alpha, lambda_decay=.26, rho=.9)
        return m.square().sum() + g.square().sum()

    def mode_s(M, H, k, v, x, P):
        out = mode_s_forward(
            M, H @ H.T, q, probes, k, v, x, P, _admission, lambda_decay=.17, rho=.9
        )
        return out.q_tilde.square().sum() + out.M.square().sum() + out.G.square().sum()

    M = torch.randn(3, 2, dtype=FP64)
    H = torch.randn(2, 2, dtype=FP64)
    K = normalize(torch.randn(2, 4, dtype=FP64), dim=0)
    V = normalize(torch.randn(3, 4, dtype=FP64), dim=0)
    q = torch.randn(4, 2, dtype=FP64)
    probes = normalize(torch.randn(4, 2, dtype=FP64), dim=-1)
    _check_gradient(support, H, K)
    _check_gradient(mode_w, M, K, V, torch.linspace(.2, .7, 4, dtype=FP64))
    _check_gradient(mode_s, M, H, K.T.contiguous(), V.T.contiguous(),
                    torch.ones(4, 1, dtype=FP64), torch.randn(2, 3, dtype=FP64))


def test_zero_write_bitwise_noop():
    M = torch.randn(2, 24, 32, dtype=FP64)
    M[:, 0, 0] = -0.
    G = torch.diag_embed(torch.rand(2, 32, dtype=FP64))
    G[:, 0, 1] = G[:, 1, 0] = -0.
    before = M.clone(), G.clone()
    K, V, alpha = _chunk(2, 4, FP64)
    alpha.zero_()
    s = mode_s_forward(M, G, V.mT, K.mT, K.mT, V.mT, V.new_full((2, 4, 1), -100.),
                       torch.eye(24, dtype=FP64), _admission, lambda_decay=.4)
    assert not s.alpha.any()
    states = [(s.M, s.G), mode_w_chunk_wy(M, G, K, V, alpha, lambda_decay=.4),
              mode_w_chunk_sequential_ref(M, G, K, V, alpha, lambda_decay=.4)]
    for state in states:
        for actual, original in zip(state, before):
            assert torch.equal(actual, original)
            assert torch.equal(actual.view(torch.uint8), original.view(torch.uint8))
    assert states[1][0].data_ptr() != M.data_ptr()
    assert states[1][1].data_ptr() != G.data_ptr()
    _, decayed = mode_w_chunk_wy(M, G, K, V, alpha, rho=.7)
    assert torch.equal(decayed, .7 * G)


def _scalar_updates(update, M, G, alpha, radius=None):
    kwargs = dict(lambda_decay=.4, max_frob_norm=radius)
    if update is mode_s_step:
        vector = torch.ones_like(M[..., 0])
        out = update(M, G, vector, vector, vector, vector, 100 * vector,
                     M.new_ones(1, 1), _admission, eta=alpha, **kwargs)
        return out.M, out.G
    # The active chunk opens only on its second token.
    gates = torch.stack((torch.zeros_like(alpha), alpha), dim=-1)
    columns = torch.ones_like(gates).unsqueeze(-2)
    return update(M, G, columns, columns, gates, **kwargs)


@pytest.mark.parametrize("update", [mode_s_step, mode_w_chunk_wy, mode_w_chunk_sequential_ref])
@pytest.mark.parametrize("dtype", [torch.float32, FP64])
def test_mixed_batch_preserves_inactive_signed_zero(update, dtype):
    M = torch.tensor([-0., 0.], dtype=dtype).view(2, 1, 1)
    G = M.clone()
    original = M.clone(), G.clone()
    state = _scalar_updates(update, M, G, M.new_tensor([0., 1.]))
    for actual, before in zip(state, original):
        assert torch.equal(actual[0].view(torch.uint8), before[0].view(torch.uint8))
        assert actual[1].item() == 1.


@pytest.mark.parametrize("update", [mode_s_step, mode_w_chunk_wy, mode_w_chunk_sequential_ref])
def test_zero_write_still_projects_alone_and_in_mixed_batch(update):
    M = torch.tensor([2., 0.], dtype=FP64).view(2, 1, 1)
    G = torch.zeros_like(M)
    alpha = M.new_tensor([0., 1.])
    alone = _scalar_updates(update, M[:1], G[:1], alpha[:1], radius=1.)
    mixed = _scalar_updates(update, M, G, alpha, radius=1.)
    assert alone[0].item() == mixed[0][0].item() == 1.
    assert alone[1].item() == mixed[1][0].item() == 0.
    assert mixed[1][1].item() == 1.


def test_deadzone_threshold_uses_closed_gate_subgradient():
    logits = torch.tensor([-.1, 0., .1], dtype=FP64, requires_grad=True)
    gate = deadzone_gate(logits, tau=.5)
    grad, = torch.autograd.grad(gate.sum(), logits)
    assert gate[:2].eq(0).all() and grad[:2].eq(0).all()
    assert gate[2] > 0 and grad[2] > 0


def test_causal_future_token_invariance():
    M = torch.randn(3, 5, 4, dtype=FP64)
    P = torch.randn(6, 5, dtype=FP64)
    inputs = [torch.randn(3, 12, d, dtype=FP64) for d in (6, 4, 4, 5, 1)]
    inputs[1] = normalize(inputs[1], dim=-1)
    original = mode_s_forward(M, M.mT @ M, *inputs, P, _admission)
    assert original.alpha[:, :6].any()
    for x in inputs:
        x[:, 6:] *= -1
    perturbed = mode_s_forward(M, M.mT @ M, *inputs, P, _admission)
    for name in ("r", "q_tilde", "delta_q", "alpha", "f_sup", "s_resp", "delta"):
        a, b = getattr(original, name), getattr(perturbed, name)
        assert torch.equal(a[:, :6], b[:, :6])
    assert not torch.equal(original.q_tilde[:, 6:], perturbed.q_tilde[:, 6:])


def test_frobenius_stability_bound():
    decay = .43
    for length in (1, 4, 16, 32):
        M = torch.randn(16, 24, 32, dtype=FP64) / 20
        M[1::2] *= 10
        G = torch.zeros(16, 32, 32, dtype=FP64)
        norm2 = M.square().sum((-2, -1))
        cap = norm2.clamp_min(length / decay)
        for _ in range(12):  # 768 randomized chunks across four lengths
            K, V, alpha = _chunk(16, length, FP64)
            mean = alpha.mean(-1)
            bound = (1 - decay * mean).square() * norm2 + length * mean
            M, G = mode_w_chunk_wy(M, G, K, V, alpha, lambda_decay=decay)
            norm2 = M.square().sum((-2, -1))
            assert (norm2 <= bound + 1e-12).all()
            assert (norm2 <= cap + 1e-12).all()


def test_gram_support_zero_and_orthogonality():
    K = torch.tensor([[1., 1.], [1., -1.]], dtype=FP64) / math.sqrt(2)
    G = K[:, :1] @ K[:, :1].T
    full = gram_support_cholesky(G, K, 1.)
    diag = diagonal_support(G.diagonal(), K, 1.)
    torch.testing.assert_close(full, K.new_tensor([.5, 0.]), atol=1e-15, rtol=0)
    torch.testing.assert_close(diag, K.new_full((2,), 1 / 3), atol=1e-15, rtol=0)
    for estimator, expected in (("full", full), ("diagonal", diag)):
        out = mode_s_forward(G, G, K.T, K.T, K.T, K.T, K.T, G, _admission,
                             eta=0., support=estimator)
        torch.testing.assert_close(out.f_sup, expected, atol=1e-15, rtol=0)
    with pytest.raises(ValueError):
        gram_support_cholesky(G, K, 0.)
    queries = torch.cat((K[:, :1] * 0, K * .25), dim=-1)
    for gram in (G, torch.zeros_like(G)):
        f = gram_support_cholesky(gram, queries, .25)
        assert f[0] == 0. and (f >= 0).all() and (f <= queries.square().sum(0)).all()
        expected = gram.trace() * .25**2 / 1.25
        torch.testing.assert_close(f[1], expected, atol=1e-15, rtol=0)
    low = gram_support_cholesky(G.half(), K.half(), 1.)
    assert low.dtype == torch.float32
    assert torch.equal(low, gram_support_cholesky(G.half().float(), K.half().float(), 1.))
    for empty in (K * 0, K * 1e-8):
        assert not guarded_directional_innovation(empty, K).any()
        assert not guarded_directional_innovation(K, empty).any()
    torch.testing.assert_close(guarded_directional_innovation(K, -K), torch.ones_like(full))


def test_mode_s_double_flip_restoration_and_margin():
    A, B = torch.eye(2, dtype=FP64)
    P = torch.eye(2, dtype=FP64)
    keys = A.expand(3, -1)
    values = torch.stack([A, B, A])
    zero = torch.zeros_like(P)

    def novel_only(x, support, response, innovation):
        return torch.where((response == 0) | (innovation > .25), 100., -100.).to(x)

    out = mode_s_forward(zero, zero, values * 0, keys, keys, values, values, P, novel_only)
    assert torch.equal(out.alpha, A.new_ones(3))
    assert torch.equal(out.q_tilde, torch.stack([A * 0, A, B]))
    assert torch.equal(out.delta, A.new_tensor([0., .5, .5]))
    torch.testing.assert_close(out.f_sup, A.new_tensor([0., .5, 2 / 3]))
    assert torch.equal(out.M @ A, A)
    assert torch.equal(out.G, 3 * torch.outer(A, A))
    # With partial overwrites, success means restoring the positive margin.
    partial = mode_s_forward(zero, zero, values * 0, keys, keys, values, values + 100,
                             P, _admission, eta=A.new_tensor([1., .51, .51]))
    assert partial.r[-1] @ (B - A) > 0
    assert (partial.M @ A) @ (A - B) > 0
    for alpha in (.49, .5, .51):
        step = mode_s_step(torch.outer(A, A), zero, A, A, A, B, B, P, novel_only, eta=alpha)
        margin = (step.M @ A) @ (B - A)
        assert margin.item() == pytest.approx(2 * alpha - 1, abs=1e-15)
        assert (margin.item() > 0) == (alpha > .5)


def test_exact_linear_residual_simulator():
    W = torch.randn(6, 11, dtype=FP64)
    P = torch.randn(6, 4, dtype=FP64)
    x = torch.randn(3, 7, 11, dtype=FP64)
    r = torch.randn(3, 7, 4, dtype=FP64)
    gamma = torch.randn(3, 7, dtype=FP64)
    actual = ExactResidualSimulator(W, P)(x, r, gamma)
    expected = x @ W.T + gamma[..., None] * (r @ P.T)
    error = (actual - expected).abs().max().item()
    print(f"FP64 residual simulator peak error {error:.8e}")
    assert error < 1e-12


def test_nope_router_score_consistency_and_leverage_identity():
    q = torch.randn(2, 5, 6, dtype=FP64)
    keys = torch.randn(2, 7, 3, 6, dtype=FP64)
    values = torch.randn(2, 7, 3, 4, dtype=FP64)
    addresses = keys[:, :, 0]
    reference = torch.einsum("btd,bpsd->btps", q, keys) / math.sqrt(6)
    for count in (1, 2):
        router = NoPESparseArchiveRouter(top_k=count, temperature=.7)
        result = router(q, addresses, keys, values)
        torch.testing.assert_close(result.scores, reference[..., 0], atol=1e-12, rtol=0)
        torch.testing.assert_close(result.probs, (reference[..., 0] / .7).softmax(-1))
        assert torch.equal(result.indices, reference[..., 0].topk(count).indices)
        heads = router(q, addresses, torch.stack([keys, -keys], 1), torch.stack([values, values], 1))
        assert torch.equal(heads.indices, result.indices)
        torch.testing.assert_close(heads.output[:, 0], result.output)
        for b in range(2):
            for t in range(5):
                pages = result.indices[b, t]
                weights = reference[b, t, pages].flatten().softmax(0)
                expected = weights @ values[b, pages].flatten(0, 1)
                torch.testing.assert_close(result.output[b, t], expected, atol=1e-12, rtol=0)
                weights2 = (-reference[b, t, pages]).flatten().softmax(0)
                expected2 = weights2 @ values[b, pages].flatten(0, 1)
                torch.testing.assert_close(heads.output[b, 1, t], expected2, atol=1e-12, rtol=0)

    M = torch.randn(4, 3, dtype=FP64)
    k = normalize(torch.randn(3, dtype=FP64), dim=0)
    v = normalize(torch.randn(4, dtype=FP64), dim=0)
    probes = normalize(torch.randn(5, 3, dtype=FP64), dim=-1)
    P = torch.randn(6, 4, dtype=FP64)
    alpha, gamma = .7, torch.randn(5, dtype=FP64)
    residual = v - M @ k
    updated = M + alpha * torch.outer(residual, k)

    def scores(state):
        query = q[0] + gamma[:, None] * (probes @ state.T @ P.T)
        return query @ addresses[0].T / math.sqrt(6)

    shift = scores(updated) - scores(M)
    assert torch.linalg.matrix_rank(shift, atol=1e-12, rtol=0) == 1
    plus, minus = addresses[0, :5], addresses[0, 1:6]
    theory = compute_single_write_margin_delta(M, k, v, probes, plus, minus, P, alpha, gamma)
    actual = shift.diagonal() - shift.diagonal(offset=1)
    error = (actual - theory).abs().max().item()
    print(f"FP64 margin identity peak error {error:.8e}")
    assert error < 1e-12
    bound = (gamma.abs() * alpha * (probes @ k).abs() * (plus - minus).norm(dim=-1)
             * torch.linalg.matrix_norm(P, ord=2) * residual.norm() / math.sqrt(6))
    reported = single_write_margin_bound(M, k, v, probes, plus, minus, P, alpha, gamma)
    torch.testing.assert_close(reported, bound, atol=1e-12, rtol=0)
    assert (actual.abs() <= bound + 1e-12).all()


def test_infonce_excludes_restored_target():
    A, B = torch.eye(2, dtype=FP64)
    prediction = torch.tensor([[[.8, .6]]], dtype=FP64)
    candidates = torch.stack([A, B, A])[None].requires_grad_()
    mask = torch.tensor([[[True, False, True]]])
    loss = contrastive_address_loss(prediction, A[None, None], candidates, mask, temperature=.25)
    assert loss.item() == pytest.approx(math.log1p(math.exp((.6 - .8) / .25)), abs=1e-12)
    gradient, = torch.autograd.grad(loss, (candidates,))
    assert not gradient[0, [0, 2]].any()
    assert gradient[0, 1].any()


def test_signed_normalization_and_invalid_deadzone_writes():
    z = torch.tensor([[0., 0.], [-5e-7, 0.], [0., 1e-6], [3., -4.]], dtype=FP64)
    direction, valid = signed_norm(z)
    assert valid.tolist() == [False, False, True, True]
    torch.testing.assert_close(direction, z.new_tensor([[0., 0.], [-.5, 0.], [0., 1.], [.6, -.8]]))
    logits = z.new_tensor([100., 100., 0., math.log(3)])
    gate = deadzone_gate(logits, .5, .8, valid, valid)
    torch.testing.assert_close(gate, z.new_tensor([0., 0., 0., .4]))
    for tau, eta in ((-.1, 1.), (1., 1.), (.5, -.1), (.5, 1.1)):
        with pytest.raises(ValueError):
            deadzone_gate(logits, tau, eta)
    M = z.new_zeros(2, 2)
    out = mode_s_forward(M, M, z, direction, z, z.flip(0), z + 100., torch.eye(2, dtype=FP64),
                         _admission)
    assert not out.alpha.any() and not out.M.any() and not out.G.any()


def test_damping_and_frobenius_projection():
    M = torch.eye(2, dtype=FP64)
    k, v = M
    alpha = .6
    out = mode_s_step(M, M, k, k, k, v, k + 100., M, _admission,
                      eta=alpha, lambda_decay=.4, rho=.75, max_frob_norm=.5)
    damped = (1 - .4 * alpha) * M
    before_projection = damped + alpha * torch.outer(v - damped @ k, k)
    expected = .5 * before_projection / before_projection.norm()
    torch.testing.assert_close(out.M, expected, atol=1e-15, rtol=0)
    torch.testing.assert_close(out.G, .75 * M + alpha * torch.outer(k, k))
    assert torch.equal(out.q_tilde, 2 * k)
    for update in (mode_w_chunk_wy, mode_w_chunk_sequential_ref):
        m, g = update(M, M, k[:, None], v[:, None], M.new_tensor([alpha]),
                      lambda_decay=.4, rho=.75, max_frob_norm=.5)
        torch.testing.assert_close(m, expected, atol=1e-15, rtol=0)
        torch.testing.assert_close(g, out.G, atol=1e-15, rtol=0)
