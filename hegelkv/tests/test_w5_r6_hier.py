"""Causality, WY equivalence, and all-arm routing tests for R6 KVBindHierEngine."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from hegelkv import r6_qwen_adapter as r6
from hegelkv.interface import Config
from hegelkv.r6_kvbind_hier import KVBindHierEngine, mode_w_chunk_wy, signed_norm
from hegelkv.train_eval import build_arm


def _sequential_delta_rule(M: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
                           alpha: torch.Tensor, max_frob_norm: float = 16.0) -> torch.Tensor:
    state = M.double().clone()
    K, V, A = keys.double(), values.double(), alpha.double()
    for t in range(K.size(-1)):
        k = K[..., t]
        v = V[..., t]
        a = A[..., t].unsqueeze(-1)
        pred = (state @ k.unsqueeze(-1)).squeeze(-1)
        state = state + (a * (v - pred)).unsqueeze(-1) * k.unsqueeze(-2)
    norm = torch.linalg.matrix_norm(state, ord="fro", keepdim=True)
    return (state * (max_frob_norm / norm.clamp_min(1e-6)).clamp_max(1.0)).float()


def test_wy_matches_sequential_delta_rule():
    torch.manual_seed(7)
    B, D, C = 3, 16, 20
    M = torch.randn(B, D, D) * 0.2
    K, _ = signed_norm(torch.randn(B, C, D))
    V, _ = signed_norm(torch.randn(B, C, D))
    alpha = torch.rand(B, C) * 0.8
    wy = mode_w_chunk_wy(M, K.mT, V.mT, alpha, max_frob_norm=16.0)
    seq = _sequential_delta_rule(M, K.mT, V.mT, alpha, max_frob_norm=16.0)
    assert torch.allclose(wy, seq, atol=1e-5, rtol=1e-5)


def test_no_remapkv_import_in_r6_kvbind_hier():
    path = Path(__file__).resolve().parent.parent / "r6_kvbind_hier.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("remapkv")
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("remapkv")


def test_strict_causality_and_private_redaction():
    cfg = Config(width=64, state_dim=64, page=64, local_window=512, top_pages=1)
    pair = r6.make_synthetic_r6_pair(seq_len=512, cfg=cfg, seed=13)
    public, meta = r6.build_r6_public_batch([pair], cfg, device="cpu")
    engine = KVBindHierEngine(r6._SYNTHETIC_DIM, d_state=64, page=64, seed=1, grad_checkpoint=False).eval()
    model = build_arm("m2_hegel", cfg).eval()
    model.prepare_direct_frozen_space()

    with torch.no_grad():
        r0, p0, _ = engine(public)
        res0 = model.forward_preencoded(public, r0, p0, return_trace=True)

        # Mutate writer tokens strictly after query 0's cut.
        cut0 = int(public.cut[0, 0])
        writer_mut = public.frozen.writer.clone()
        writer_mut[:, cut0:] += 5.0
        pub_mut = type(public)(
            tokens=public.tokens,
            frozen=type(public.frozen)(
                writer=writer_mut,
                neutral_address=public.frozen.neutral_address,
                questions=public.frozen.questions,
                question_valid=public.frozen.question_valid,
                excluded=public.frozen.excluded,
            ),
            cut=public.cut, valid=public.valid, goal_id=public.goal_id,
            preference=public.preference, group_id=public.group_id,
            budget=public.budget, archive_end=public.archive_end,
        )
        r1, p1, _ = engine(pub_mut)
        res1 = model.forward_preencoded(pub_mut, r1, p1, return_trace=True)

    assert torch.equal(r0[:, 0], r1[:, 0])
    assert torch.equal(p0, p1)
    assert torch.equal(res0.route.scores[:, 0], res1.route.scores[:, 0])

    # Mutating private fresh payloads must leave redacted public batch untouched.
    pair_mut = type(pair)(
        prefix_ids=pair.prefix_ids.clone(),
        payload_positions=pair.payload_positions,
        initial_end=pair.initial_end,
        directive_start=pair.directive_start,
        directives=pair.directives,
        questions=pair.questions,
        neutral_page=pair.neutral_page,
        context_mask=pair.context_mask,
        lexical_mask=pair.lexical_mask,
        gold_pages=pair.gold_pages,
        fresh_payloads=pair.fresh_payloads ^ 1,
        fresh_answers=pair.fresh_answers,
    )
    slots = pair_mut.payload_positions[:, None] + torch.arange(4)
    pair_mut.prefix_ids[slots] = (pair_mut.prefix_ids[slots] + 1).clamp_max(319)
    public_priv, _ = r6.build_r6_public_batch([pair_mut], cfg, device="cpu")
    with torch.no_grad():
        rp, pp, _ = engine(public_priv)
    assert torch.equal(r0, rp)
    assert torch.equal(p0, pp)


@pytest.mark.parametrize("arm", ["b0_flat", "b1_symtree", "m2_hegel", "m4_vanilla", "m4_hegel", "m4_hegel_eucl"])
def test_all_six_arms_learn_synthetic_r6(arm, tmp_path, monkeypatch):
    # Give the offline mock realistic contextual role-bigram h12 features
    # (real Qwen layer 12 encodes local syntactic context; the default mock's
    # global cumsum average erases token-type boundaries). Strictly public:
    # depends only on coarse syntactic role class (0..10), never on identity/gold.
    d = 128
    monkeypatch.setattr(r6, "_SYNTHETIC_DIM", d)
    bigrams = torch.randn(11, 11, d, generator=torch.Generator().manual_seed(625))

    def bigram_enc(context, lexical, backbone, table):
        tok = context.clamp_max(8) + (context >= 32).long() + (context >= 64).long()
        prev = torch.nn.functional.pad(tok[:, :-1], (1, 0))
        h12 = bigrams.to(context.device)[prev, tok]
        h0 = table[lexical].masked_fill((lexical == 0)[..., None], 0)
        return torch.cat([h12, h0], -1)

    monkeypatch.setattr(r6, "_encode", bigram_enc)
    base_cfg = r6.Config
    monkeypatch.setattr(r6, "Config", lambda **kw: base_cfg(**kw, fanout=2, beam=1, degree=1))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = tmp_path / f"{arm}.json"
    r6.main([
        "--arm", arm, "--synthetic", "--frozen-frontend", "kvbind_hier",
        "--steps", "100", "--warmup-steps", "15", "--batch-pairs", "2",
        "--train-len", "512", "--eval-lens", "512", "--eval-pairs", "8",
        "--width", "64", "--state-dim", "64", "--page", "64", "--local-window", "512",
        "--lr", "3e-3", "--lambda-final-ce", "1.0", "--lambda-pair", "0.5",
        "--lambda-qdiv", "0.2", "--lambda-sparse", "0.05",
        "--seed", "401", "--device", device, "--no-grad-checkpoint",
        "--output-json", str(out),
    ])
    report = json.loads(out.read_text(encoding="utf-8"))
    metrics = report["eval_results"]["512"]
    assert metrics["paired_route_acc"] >= 0.75, f"{arm}: {metrics}"
    assert metrics["paired_switch_rate"] >= 0.75, f"{arm}: {metrics}"
    assert torch.isfinite(torch.tensor(report["last_loss"]))
    assert report["grad_norm"] == report["grad_norm"]
    assert "mean_alpha_live" in report and "last_aux_ce" in report
    if arm in ("b1_symtree", "m2_hegel"):
        assert metrics["joint_route_peak"] < 6
    else:
        assert metrics["joint_route_peak"] > 0


def test_r6_4k_cuda_shape_and_memory(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for 4K memory smoke test")
    out = tmp_path / "b1_4k.json"
    r6.main([
        "--arm", "b1_symtree", "--synthetic", "--frozen-frontend", "kvbind_hier",
        "--steps", "2", "--warmup-steps", "1", "--batch-pairs", "1",
        "--train-len", "4096", "--eval-lens", "4096", "--eval-pairs", "1",
        "--width", "64", "--state-dim", "64", "--page", "64", "--local-window", "512",
        "--lr", "1e-3", "--lambda-final-ce", "1.0", "--lambda-pair", "0.5",
        "--lambda-qdiv", "0.2", "--lambda-sparse", "0.05",
        "--seed", "1", "--device", "cuda", "--grad-checkpoint",
        "--output-json", str(out),
    ])
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["peak_vram_bytes"] < 4 * 1024**3
    assert torch.isfinite(torch.tensor(report["last_loss"]))
