"""Track 1 controls, causal public summaries, physical portals and end-to-end routing."""
from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

# The standalone pytest entry point adds the tests directory to sys.path.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegelkv import bench_suite as syntax, r6_qwen_adapter as r6, train_eval
from hegelkv.interface import Config, Kind
from hegelkv.modules.m2_hegel import HegelWormholeTree, _Level
from hegelkv.modules.m4_vanilla import PoincareHierarchy
from hegelkv.testing import make_dummy_public_batch, make_tiny_config
from hegelkv.v4 import run_track1
from hegelkv.v4.track1_asym_portal import AsymPortalTree, build_track1_model


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):
            yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request: pytest.FixtureRequest) -> str:
    torch.manual_seed(23)
    return request.param


def _config(**kwargs) -> Config:
    return make_tiny_config(width=16, n_classes=256, vocab_size=512, beam=1, **kwargs)


def _batch(cfg: Config, device: str):
    return syntax.sample_batch("r1", variant="early_stop", cfg=cfg, batch_pairs=2,
                               seq_len=512, seed=7, device=device)


@torch.no_grad()
def test_rc5_norm_invariance_and_bounds(device):
    cfg = _config(fanout=2)
    fixed = AsymPortalTree(cfg).to(device)
    control = AsymPortalTree(cfg, fix_rc5=False).to(device)
    frozen = HegelWormholeTree(cfg, edges_off=True).to(device)
    fixed.split_bias.fill_(100)
    control.load_state_dict(fixed.state_dict())
    frozen.load_state_dict(fixed.state_dict(), strict=False)
    idx = torch.arange(64, device=device).expand(2, -1)
    x = torch.randn(*idx.shape, cfg.state_dim, device=device)
    level = _Level(idx, torch.stack((idx, idx + 1), -1), torch.ones_like(idx),
                   F.normalize(x, dim=-1), x, x, x.new_zeros(*idx.shape, 2))
    original = level
    offset = idx.size(1)
    # One semantic merge followed by five directory levels.
    for depth in range(6):
        semantic = depth == 0
        expected = frozen._merge(original, offset, semantic=semantic)
        actual = control._merge(original, offset, semantic=semantic)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        original = actual[0]
        parent, _, keep, _ = fixed._merge(level, offset, semantic=semantic)
        assert keep.all() and torch.equal(parent.route, parent.key)
        norm = parent.route.norm(dim=-1)
        torch.testing.assert_close(norm, torch.ones_like(norm), rtol=0, atol=1e-3)
        for axis, field in enumerate(("key", "summary")):
            delta = getattr(level, field) - getattr(parent, field).repeat_interleave(2, 1)
            bound = (delta.norm(dim=-1) + level.radius[..., axis]).unflatten(1, (-1, 2)).amax(-1)
            torch.testing.assert_close(parent.radius[..., axis], bound)
        offset += parent.index.size(1)
        level = parent
    assert (original.route.norm(dim=-1) - 1).abs().max() > 1e-3


@torch.no_grad()
def test_paired_controls_and_rng(device):
    cfg = _config()
    batch = _batch(cfg, device)
    frozen = train_eval.build_arm("m2_hegel", cfg, {"edges_off": True}).to(device).eval()
    torch.manual_seed(23)
    model = build_track1_model("t1_norc5_control", cfg).to(device).eval()
    ref, out = (m(batch.public, return_trace=True) for m in (frozen, model))
    torch.testing.assert_close((ref.logits, ref.aux_loss, vars(ref.route)),
                               (out.logits, out.aux_loss, vars(out.route)), atol=0, rtol=0)

    torch.manual_seed(23)
    vanilla = train_eval.build_arm("m4_vanilla", cfg)
    expected_rng = torch.get_rng_state()
    vanilla.address.weight.copy_(vanilla.context.weight)
    for arm in ("t1_rc5_oinner", "t1_full_asym_portal", "t1_sham", "t1_sham_wkeep"):
        torch.manual_seed(23)
        paired = build_track1_model(arm, cfg, geometry="poincare")
        assert isinstance(paired.geometry, PoincareHierarchy)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        state = paired.state_dict()
        for key, value in vanilla.state_dict().items():
            if not key.startswith("topology."):
                assert torch.equal(state[key], value), key


@torch.no_grad()
def test_zero_future_token_leakage(device):
    cfg = _config()
    model = build_track1_model("t1_full_asym_portal", cfg).to(device).eval()
    public = _batch(cfg, device).public
    # Each cut excludes a partial page and several complete future siblings.
    cut = (8 + torch.arange(len(public.cut), device=device)) * cfg.page + 5
    tokens = public.tokens.clone()
    tokens[:, cfg.page:3 * cfg.page] = 35
    public = replace(public, tokens=tokens, cut=cut[:, None].expand_as(public.cut))
    future = torch.arange(tokens.size(1), device=device) >= cut[:, None]
    changed = replace(public, tokens=torch.where(future, (tokens + 17) % cfg.vocab_size, tokens))

    def observe(batch):
        host = model._prefill(batch)
        result = model(batch, return_trace=True)
        assert host.state.edges.live.any()
        return (vars(host.archive.bank), vars(host.state.edges), result.logits, result.aux_loss,
                result.event_logits, result.event_pos, vars(result.route), vars(result.telemetry))

    torch.testing.assert_close(observe(public), observe(changed), rtol=0, atol=0)


@torch.no_grad()
def test_macro_val_redacted_from_private_bytes(device):
    cfg = _config()
    model = build_track1_model("t1_full_asym_portal", cfg).to(device).eval()
    public = _batch(cfg, device).public
    tokens = public.tokens.clone()
    archive = torch.arange(tokens.size(1), device=device) < public.archive_end[:, None]
    private = archive & (tokens >= syntax.NIBBLE)
    assert private.any()
    tokens[private] ^= 1
    before = model._prefill(public).archive.bank
    after = model._prefill(replace(public, tokens=tokens)).archive.bank
    assert before.macro_val.abs().sum() > 0
    for field in ("key", "summary", "macro_val"):
        assert torch.equal(getattr(before, field), getattr(after, field))
    # Every complete span carries the page-weighted mean, even on an uneven tree.
    row, node = (before.postable & (before.children[..., 0] >= 0)).nonzero(as_tuple=True)
    lo, hi = (before.span[row, node] // cfg.page).unbind(-1)
    leaves = model.topology.macro_summary_proj(before.summary[:, :int(hi.max())])
    prefix = F.pad(leaves.cumsum(1), (0, 0, 1, 0))
    expected = (prefix[row, hi] - prefix[row, lo]) / (hi - lo)[:, None]
    torch.testing.assert_close(before.macro_val[row, node], expected, atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_pure_portals_zero_ovr_and_sham_diff(device):
    cfg = _config()
    model = build_track1_model("t1_full_asym_portal_warm", cfg, portal_warmup_steps=2).to(device)
    tree = model.topology
    forbidden = {"input_gauge", "output_gauge", "edge_bias", "scope_guard", "error_head", "toll"}
    assert not any(name.split(".")[0] in forbidden for name, _ in tree.named_parameters())
    pages = torch.eye(cfg.state_dim, device=device)[:4].repeat_interleave(4, 0).expand(4, -1, -1)
    complete = torch.arange(16, device=device) < pages.new_tensor([16, 11, 1, 0])[:, None]
    complete[1, 3] = False
    for step in (0, 1):
        model.set_training_step(step)
        assert tree.partitioner.quotient_off
    model.set_training_step(2)
    assert not tree.partitioner.quotient_off
    bank, edges, _ = tree.index(pages, complete)
    assert tree.quotient_active_rate() > 0 and not edges.live[2:].any()
    row, node, slot = edges.live.nonzero(as_tuple=True)
    donor, recipient = edges.endpoints[row, node, slot].unbind(-1)
    assert torch.equal(recipient, node) and (donor != node).all()
    assert bank.postable[row, node].all() and bank.postable[row, donor].all()
    bucket = (bank.span.diff(dim=-1).squeeze(-1) // cfg.page).clamp_min(1).log2().floor().clamp_max(6)
    assert torch.equal(bucket[row, node], bucket[row, donor])
    frontier = torch.stack((row[:1], node[:1]), -1)
    q = pages.new_zeros(1, cfg.state_dim)
    slate = tree.propose(bank, edges, frontier, q)
    slate.check_shapes()
    hops = slate.valid & (slate.kinds == Kind.EDGE)
    params = slate.edge_params
    assert hops.any() and torch.equal(params["is_edge"], hops)
    assert not params["err_eps"][hops].any() and (params["lip_L"][hops] == 1).all()
    assert "quotient_peer_valid" not in params or not params["quotient_peer_valid"].any()
    model.geometry.score(q, slate)
    assert tree.quotient_override_stats()["quotient_override_rate"] == 0.0
    dropped = replace(edges, live=torch.zeros_like(edges.live))
    assert not tree.propose(bank, dropped, frontier, q).edge_params["is_edge"].any()
    tree.set_sham_quotient(True)
    _, sham, _ = tree.index(pages, complete)
    assert torch.equal(sham.live.sum(-1), edges.live.sum(-1))
    assert not torch.equal(sham.endpoints[..., 0], edges.endpoints[..., 0])
    tree.set_quotient_off(True)
    assert not tree.propose(bank, edges, frontier, q).edge_params["is_edge"].any()
    tree.reset_quotient_stats()
    assert tree.quotient_active_rate() == 0


def test_sham_wkeep_matches_pure_slot_weights_and_sham_donors(device):
    cfg = _config()
    # Slightly different members of each triangle give the two slots unequal weights.
    pages = torch.eye(cfg.state_dim, device=device)[:4].repeat_interleave(3, 0)
    pages[:, 4] = torch.linspace(0., .5, len(pages), device=device)
    complete = torch.ones(1, len(pages), dtype=torch.bool, device=device)
    tree = build_track1_model("t1_full_asym_portal", cfg).topology.to(device)
    _, pure, _ = tree.index(pages[None], complete)

    def sham_edges(arm):
        control = build_track1_model(arm, cfg).topology.to(device)
        control.load_state_dict(tree.state_dict())
        return control.index(pages[None], complete)[1]

    sham = sham_edges("t1_sham")
    kept = sham_edges("t1_sham_wkeep")
    assert torch.equal(kept.live, pure.live)
    assert torch.equal(kept.endpoints, sham.endpoints)
    assert not torch.equal(kept.endpoints[..., 0], pure.endpoints[..., 0])
    weights = pure.params["peer_weight"]
    assert (pure.live.all(-1) & (weights[..., 0] != weights[..., 1])).any()
    assert not torch.equal(sham.params["peer_weight"], weights)
    assert torch.equal(kept.params["peer_weight"], weights)
    assert kept.params["peer_weight"].requires_grad


def test_physical_hop_changes_purchase_and_trains_partition(device):
    cfg = _config()
    model = build_track1_model("t1_full_asym_portal", cfg).to(device)
    model.prepare_direct_frozen_space()
    tree = model.topology
    with torch.no_grad():
        tree.split_bias.fill_(100.)
        tree.residual.weight.zero_()
        tree.stop_guard.weight.zero_()
        tree.stop_guard.bias.fill_(-100.)
    public = make_dummy_public_batch(cfg, batch_size=1, n_queries=1, seq_len=256, device=device)
    public = replace(public, cut=public.archive_end[:, None])
    # The first pair wins vertically, but its children disagree. The next
    # pair offers a close summary with two consistent leaves.
    query, offset, noise = torch.eye(cfg.state_dim, device=device)[:3]
    peer = query + .25 * offset
    pages = torch.stack((query + 2 * noise, query - 2 * noise, peer, peer, -query, -query, -peer, -peer))
    args = public, query[None, None], pages[None]
    trace = model.forward_preencoded(*args, return_trace=True).route
    hop = trace.chosen & (trace.kind == Kind.EDGE)
    assert hop.sum() == 1 and not trace.cost[hop].any()
    assert trace.ids[trace.chosen & (trace.kind == Kind.LEAF)].tolist() == [2]
    trace.scores[hop].sum().backward()
    for param in tree.partitioner.parameters():
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.norm() > 0
    tree.set_quotient_off(True)
    off = model.forward_preencoded(*args, return_trace=True).route
    assert off.ids[off.chosen & (off.kind == Kind.LEAF)].tolist() == [0]


def test_o_inner_grad_flow_and_eval_zero_dropout(device):
    cfg = _config()
    batch = _batch(cfg, device)
    model = build_track1_model("t1_rc5_oinner", cfg, stop_cost=.15,
                               use_address_sketch=True, outer_dropout_p=1.).to(device)
    tree = model.topology
    with torch.no_grad():
        # Only identical public records merge. Descend to a leaf for distillation.
        tree.boundary[-1].weight.zero_()
        tree.boundary[-1].bias.fill_(100)
        tree.split_bias.fill_(1.000001)
        tree.stop_guard.weight.zero_()
        tree.stop_guard.bias.fill_(-100)
        model.geometry.q_proj.weight.zero_()
    result = model(batch.public, return_trace=True)
    calm = batch.targets.slice_id == 0
    assert model._last_inner_valid[calm].all() and model._last_leaf_valid[calm].all()
    assert not (result.route.chosen & (result.route.kind == Kind.STOP)).any()
    loss = run_track1.sufficiency_loss(model, result, batch.targets, lambda_suff=0.)
    expected = F.cross_entropy(model._last_inner_logits[calm], batch.targets.answers[..., 0][calm])
    torch.testing.assert_close(loss, expected)
    private = replace(batch.targets, is_public=torch.zeros_like(calm))
    split = batch.targets.accept_spans.clone()
    split[..., 1] -= 1
    for targets in (private, replace(batch.targets, accept_spans=split)):
        assert run_track1.sufficiency_loss(model, result, targets, lambda_suff=0.).item() == 0
    model.outer_dropout_p = 0.
    distill = run_track1.sufficiency_loss(model, result, batch.targets)
    teacher = result.logits[..., 0, :][calm].detach().softmax(-1)
    expected = .25 * F.kl_div(model._last_inner_logits[calm].log_softmax(-1), teacher, reduction="batchmean")
    torch.testing.assert_close(distill, expected)
    assert distill.item() > 0 and torch.autograd.grad(distill, result.logits, allow_unused=True)[0] is None
    loss.backward()
    for module in (model.macro_head, tree.macro_summary_proj):
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
                   for p in module.parameters())

    with torch.no_grad():
        model.eval()
        model.outer_dropout_p = 1.
        tree.stop_guard.bias.fill_(1.)
        seen = []
        with model.macro_head.register_forward_pre_hook(lambda _, args: seen.append(args[0])):
            out = model(batch.public, return_trace=True)
        trace = out.route
        chosen = trace.valid & trace.chosen & (trace.kind == Kind.STOP)
        assert torch.equal(chosen.any((-1, -2)), calm)
        assert (out.telemetry.extra["paid_pages"][calm] == -1).all()
        assert torch.equal(out.logits[..., 0, :][calm], model._last_inner_logits[calm])
        rows = calm.flatten().nonzero().flatten()
        node = model._last_stop_node[calm]
        bank = model._prefill(batch.public).archive.bank
        assert (node >= 0).all() and torch.equal(bank.ids[rows, node], trace.ids[chosen])
        spans = train_eval._candidate_spans(trace, cfg, batch.public, "m2_hegel",
                                            allow_public_stop=True, targets=batch.targets)
        assert torch.equal(spans[chosen], bank.span[rows, node])
        scores = trace.scores.masked_fill(~trace.valid, -torch.inf)[chosen.any(-1)]
        prob = scores.softmax(-1)
        entropy = -torch.special.xlogy(prob, prob).sum(-1)
        inputs = seen[0][rows]
        expected = torch.cat((bank.summary[rows, node], bank.macro_val[rows, node],
                              bank.radius[rows, node], entropy[:, None]), -1)
        torch.testing.assert_close(inputs[:, cfg.state_dim:], expected)
        torch.testing.assert_close(model._last_route_entropy[calm], entropy)
        model.outer_dropout_p = 0.
        repeat = model(batch.public, return_trace=True)
        torch.testing.assert_close((out.logits, vars(trace), out.aux_loss),
                                   (repeat.logits, vars(repeat.route), repeat.aux_loss), atol=0, rtol=0)
        assert torch.equal(model(batch.public).logits, out.logits)
        stopped = model(replace(batch.public, valid=calm), return_trace=True)
        assert stopped.telemetry.totals["stops"] == calm.sum()
        assert stopped.telemetry.extra["fetched_pages"] == 0
        assert stopped.telemetry.totals["token_reads"] == cfg.local_window * calm.sum()


def test_warm_portal_schedule_and_eval_only_opt_in(capsys):
    arm = "t1_full_asym_portal_warm"
    args = ["--regime", "r6_v4", "--synthetic", "--arm", arm]
    assert build_track1_model(arm, _config()).portal_warmup_steps == 1
    assert run_track1._parse_args(args).portal_warmup_steps == 1
    assert run_track1._parse_args(args + ["--phases", "2:512,3:1024"]).portal_warmup_steps == 2
    assert run_track1._parse_args(args + ["--portal-warmup-steps", "0"]).portal_warmup_steps == 0
    for override in (["--steps", "1"], ["--portal-warmup-steps", "2"], ["--portal-warmup-steps", "3"]):
        with pytest.raises(SystemExit) as error:
            run_track1._parse_args(args + override)
        assert error.value.code == 2 and "--allow-eval-only-portal" in capsys.readouterr().err
        allowed = run_track1._parse_args(args + override + ["--allow-eval-only-portal"])
        assert allowed.portal_warmup_steps >= allowed.steps


def test_amp_skip_does_not_advance_portal_warmup(capsys):
    torch.manual_seed(23)
    args = run_track1._parse_args(["--regime", "r1_early_stop", "--arm", "t1_full_asym_portal_warm",
                                   "--phases", "1:512,1:512", "--batch-pairs", "1"])
    args.native, args.variant, args.weight_decay = "r1", "early_stop", .01
    model = build_track1_model(args.arm, _config(), portal_warmup_steps=args.portal_warmup_steps)
    portal_off = []

    def overflow_once(grad):
        portal_off.append(model.topology.partitioner.quotient_off)
        return torch.full_like(grad, torch.inf) if len(portal_off) == 1 else grad

    with model.topology.split_bias.register_hook(overflow_once):
        stats = run_track1._train(model, None, args, torch.device("cpu"), "fp16")
    assert portal_off == [True, True, False]
    assert stats["optimizer_steps"] == 2 and stats["skipped_amp_steps"] == 1
    assert "skipped_amp_steps=1" in capsys.readouterr().out
    assert math.isfinite(stats["grad_norm"])


def test_r6_rejects_ood_before_training(capsys):
    with pytest.raises(SystemExit) as error:
        run_track1._parse_args(["--regime", "r6_v4", "--synthetic", "--arm", "t1_full_asym_portal",
                                "--eval-split", "ood"])
    assert error.value.code == 2 and "does not support --eval-split ood" in capsys.readouterr().err


def test_r3_without_physical_replay_has_null_flips():
    args = run_track1._parse_args(["--regime", "r3_compact", "--arm", "t1_rc5_only", "--device", "cpu",
                                   "--steps", "0", "--eval-lens", "512", "--eval-pairs", "1",
                                   "--width", "16", "--state-dim", "16"])
    cell = run_track1._run(args)["eval_results"]["512"]["r3"]
    assert cell["df_flips"] is None
    for field in ("pred_flips", "no_hop_flips", "df_flips", "all_off_flips"):
        assert cell["physical_edge_drop"][field] is None


@pytest.mark.parametrize("regime", ["r1_early_stop", "r3_compact", "r6_v4"])
def test_r1_es_and_r3_and_r6_synthetic_smoke(device, tmp_path, regime):
    path = tmp_path / "result.json"
    arm = "t1_full_asym_portal"
    builder = r6.build_arm
    lengths = ["512", "1024"] if regime == "r6_v4" else ["512"]
    args = ["--arm", arm, "--regime", regime, "--device", device, "--amp", "none",
            "--phases", "1:512", "--eval-lens", *lengths, "--batch-pairs", "1", "--eval-pairs", "1",
            "--width", "16", "--state-dim", "16", "--seed", "7", "--save-every", "0",
            "--ckpt-dir", str(tmp_path), "--output-json", str(path)]
    if regime == "r6_v4":
        args.extend(["--synthetic", "--route-warmup-steps", "0"])
    run_track1.main(args)
    assert r6.build_arm is builder
    report = json.loads(path.read_text(), parse_constant=pytest.fail)
    json.dumps(report, allow_nan=False)
    assert (report["track"], report["regime"], report["arm"], report["seed"]) == ("track1", regime, arm, 7)
    assert report["fix_rc5"] and report["use_o_inner"] and report["portal_mode"] == "pure"
    assert "commit_sha" in report and report["steps"] == 1
    assert report["optimizer_steps"] == 1 and report["skipped_amp_steps"] == 0
    assert math.isfinite(report["last_loss"]) and 0 < report["grad_norm"] < math.inf
    cell = report["eval_results"]["512"]
    if regime == "r1_early_stop":
        cell = cell["r1"]
        assert {"sl0_acc", "sl1_acc", "sl2_acc", "sl3_acc", "priv_acc", "early_stop_selectivity",
                "stop0", "stop1", "stop2", "stop3", "depth_mean", "depth_std"} <= cell.keys()
    elif regime == "r3_compact":
        cell = cell["r3"]
        assert report["geometry"] == "poincare"
        assert {"accuracy", "branch_B", "branch_E", "branch_D", "branch_F", "df_flips", "q_drop",
                "depth_std", "interchange", "physical_edge_drop"} <= cell.keys()
        assert cell["physical_edge_drop"]["no_hop_flips"] == 0
        assert cell["q_drop"] == pytest.approx(cell["accuracy"] - cell["quotient_off_accuracy"])
    else:
        assert report["frozen_frontend"] == "kvbind_hier"
        assert {"paired_route_acc", "paired_switch_rate", "unrelated_ctrl_acc", "route_exact_acc"} <= cell.keys()
        assert report["effective_use_o_inner"] is False and report["effective_outer_dropout_p"] == 0.
        assert report["mode_scope"] == "route_only"
        assert math.isfinite(report["train_diagnostics"]["last_aux_ce"])
        for record in (report, *report["eval_results"].values()):
            assert "last_aux_ce" not in record and "aux_ce" not in record
    assert cell["ovr"] == 0. and 0 <= cell["quotient_active_rate"] <= 1
    assert cell["j_rt"] > 0 and cell["hop_rate"] >= 0


def test_protected_files_zero_diff():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("Git checkout unavailable")
    if subprocess.run(["git", "cat-file", "-e", "744ff24^{commit}"], cwd=ROOT,
                      stderr=subprocess.DEVNULL).returncode:
        pytest.skip("Git baseline 744ff24 unavailable")
    allowed = ("v4/track1_asym_portal.py", "v4/run_track1.py", "tests/test_v4_track1.py")
    paths = [".", *(f":(exclude)hegelkv/{path}" for path in allowed)]
    # The branch also contains the two v4 bootstrap files from e8afb37.
    bootstrap = [":(exclude)hegelkv/v4/__init__.py",
                 ":(exclude)workflow/03_meis_v4/00_master_ranked_program.md"]
    subprocess.run(["git", "diff", "--exit-code", "744ff24..HEAD", "--", *paths, *bootstrap],
                   cwd=ROOT, check=True)
    for flags in ([], ["--cached"]):
        subprocess.run(["git", "diff", "--exit-code", *flags, "HEAD", "--", *paths],
                       cwd=ROOT, check=True)
