"""CPU acceptance tests for MEIS v4 Wave 3 Track 8B."""
from dataclasses import replace
from itertools import combinations
import json

import pytest
import torch

from hegelkv import bench_suite as syntax
from hegelkv.interface import Config, Kind
from hegelkv.metrics import pareto_hypervolume_3d
from hegelkv.testing import make_dummy_slate
from hegelkv.v4.run_track3b import compute_hv2_falsifier
from hegelkv.v4.w3 import joint_bloom as jb
from hegelkv.v4.w3.contracts import assert_finite_json
from hegelkv.v4.w3.run_t8b_joint import main


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(original)


@pytest.fixture
def cfg():
    torch.manual_seed(401)
    return Config(width=16, state_dim=8, top_pages=2)


def _batch(cfg, pairs=2):
    return syntax.sample_batch("r5", variant="packed", cfg=cfg, batch_pairs=pairs,
                               seq_len=256, seed=11, split="train")


def _pages(cfg, keys):
    pages = torch.full((len(keys), cfg.page), syntax.CALM)
    for row, (e, r) in zip(pages, keys):
        row[:5] = torch.tensor([syntax.EXCEP_OPEN, syntax.ENTITY + e, syntax.REL + r,
                                syntax.VALUE + 1, syntax.EXCEP_CLOSE])
    return pages.flatten()[None]


@pytest.mark.parametrize("arm", ["T256", "H256", "U", "J", "Exact1024"])
def test_crossed_address_and_actual_packed_bytes(cfg, arm):
    sketch = jb.JointBloomSketch(cfg, arm).eval()
    keys = [(2, 5), (6, 3)]
    tokens = _pages(cfg, keys)
    visible = torch.ones(1, 3, dtype=torch.bool)
    nodes = sketch.directory(tokens, visible[:, :2], visible)
    expected = 128 if arm == "Exact1024" else 32
    assert nodes.dtype == torch.uint8 and nodes.is_contiguous()
    assert nodes.numel() * nodes.element_size() == 3 * expected
    assert sketch.node_bytes == expected
    query = jb.pack_bits(sketch.encode(torch.tensor([*keys, (2, 3), (6, 5)])))
    found = ((query & nodes[0, -1]) == query).all(1)
    assert found[:2].all()
    assert found[2:].tolist() == [arm == "T256"] * 2
    assert torch.equal(nodes[0, -1], nodes[0, 0] | nodes[0, 1])
    if arm == "Exact1024":
        indices = jb.unpack_bits(nodes[0, -1]).nonzero().flatten()
        assert indices.tolist() == [16 * 2 + 5, 16 * 6 + 3]
        assert not list(sketch.parameters())


@pytest.mark.parametrize("vocab", [256, 512])
def test_invariance_to_payload_values_preference_and_future_edits(cfg, vocab):
    cfg = replace(cfg, vocab_size=vocab)
    public = _batch(cfg).public
    cut = public.cut.clone()
    cut[:, 0] = cfg.page + 7
    public = replace(public, cut=cut)
    tokens = public.tokens.clone()
    hidden = tokens >= syntax.NIBBLE
    values = (tokens >= syntax.VALUE) & ~hidden
    assert hidden.any() and values.any()
    tokens[hidden] = syntax.REC_OPEN  # even forged structural tokens in payloads
    tokens[values] = syntax.ENTITY
    for row, end in enumerate(public.archive_end):
        tokens[row, end + 4:] = syntax.PAD
    changed = replace(public, tokens=tokens, preference=public.preference.flip(-1))
    with torch.inference_mode():
        for arm in jb.ARMS:
            model = jb.build_t8b_arm(arm, cfg).eval()
            before = model._prefill(public).archive
            after = model._prefill(changed).archive
            assert torch.equal(before.address_sketch, after.address_sketch)
            assert before.address_sketch[before.visible].any()
            assert not before.address_sketch[~before.visible].any()
            assert torch.equal(before.address_sketch[0, -1], before.address_sketch[0, 0])
            if arm == "original_soft128":
                assert before.address_sketch.element_size() * before.address_sketch.size(2) == 512


def test_header_framing_interior_mask_and_deletion(cfg):
    tokens = _pages(cfg, [(0, 0), (1, 2), (1, 2), (1, 3), (2, 2)])
    tokens[0, 4] = syntax.PAD  # unclosed record
    complete = torch.tensor([[True, True, True, False, True]])
    visible = torch.ones(1, 8, dtype=torch.bool)
    visible[0, 6] = False  # hidden second parent, even with a visible leaf
    pairs = jb.parse_public_headers(tokens, cfg, complete, visible)
    assert pairs.tolist() == [[[-1, -1], [1, 2], [1, 2], [-1, -1], [2, 2]]]
    mutated = tokens.clone()
    mutated[0, 3 * cfg.page:4 * cfg.page] = 0
    for arm in jb.ARMS:
        sketch = jb.JointBloomSketch(cfg, arm).eval()
        nodes = sketch.directory(tokens, complete, visible)
        assert torch.equal(nodes, sketch.directory(mutated, complete, visible))
        assert torch.equal(nodes[0, -1], nodes[0, 1])
        deleted = torch.zeros_like(complete)
        deleted[:, 1] = True
        assert torch.equal(sketch.delete(nodes, complete, visible, deleted)[0, -1], nodes[0, 2])
        deleted[:, 2] = True
        updated = sketch.delete(nodes, complete, visible, deleted)
        assert torch.equal(updated, sketch.directory(tokens, complete & ~deleted, visible))
        assert not updated[0, -1].any()


def test_public_membership_negatives_sparsity_and_gradients(cfg):
    present = torch.zeros(3, 1024, dtype=torch.bool)
    present[0, [2 * 16 + 5, 6 * 16 + 3]] = True
    present[1, 2 * 16 + 5] = True
    rows, triples = jb.membership_examples(present)
    assert rows.tolist() == [0, 1]
    assert triples[0, 1] in (2 * 16 + 3, 6 * 16 + 5)
    assert (triples[:, 2] // 16 == 2).all()
    assert (triples[:, 1] != triples[:, 2]).all()
    assert present[rows[:, None], triples].tolist() == [[True, False, False]] * 2
    tokens = _pages(cfg, [(2, 5), (6, 3), (2, 5), (6, 3)])
    visible = torch.ones(1, 5, dtype=torch.bool)
    headers = jb.parse_public_headers(tokens, cfg, visible[:, :4], visible)
    u, j = [jb.JointBloomSketch(cfg, arm) for arm in ("U", "J")]
    assert sum(p.numel() for p in u.parameters()) == sum(p.numel() for p in j.parameters())
    codes = [model.encode(headers) for model in (u, j)]
    assert torch.equal(codes[0][..., :128], codes[1][..., :128])
    assert (codes[0][..., 128:].unflatten(-1, (2, 64)).sum(-1) == 2).all()
    for model, code in zip((u, j), codes):
        assert ((code == 0) | (code == 1)).all() and (code.sum(-1) == 8).all()
        nodes = model.directory(tokens, visible[:, :4], visible)
        loss = model.membership_loss(headers, nodes, visible)
        loss.backward()
        for param in (model.entity.weight, model.relation.weight, model.residual[-1].weight):
            assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
        assert torch.equal(nodes, jb.unpack_bits(model.eval().directory(tokens, visible[:, :4], visible)))


def test_backbone_and_rng_alignment(cfg):
    states = []
    for arm in jb.ARMS:
        torch.manual_seed(42)
        model = jb.build_t8b_arm(arm, cfg)
        assert torch.equal(model.address.weight, model.context.weight)
        assert torch.equal(model.topology.key.weight, torch.eye(cfg.state_dim))
        states.append((model.embedding.weight, model.views.center_cond_U, torch.get_rng_state()))
    for other in states[1:]:
        for x, y in zip(states[0], other):
            assert torch.equal(x, y)


def test_dh15_checks_every_pair_and_legacy_seven(monkeypatch):
    points = [(1., .5, .25)] * 12 + [(.5, 1., .75), (.5, .75, 1.), (0., 0., 0.)]
    seen = []

    def observe(values):
        if len(values) == 2:
            seen.append(tuple(values))
        return pareto_hypervolume_3d(values)

    monkeypatch.setattr(jb, "pareto_hypervolume_3d", observe)
    result = jb.reduce_dh15([{"accuracy": point} for point in points])
    assert seen == list(combinations(points, 2))
    assert result["pairs_checked"] == 105 and result["best_pair_indices"] == [12, 13]
    assert result["delta_H"] == compute_hv2_falsifier(points[:7])["delta_H"] == 0
    assert result["dH15"] == result["HV15"] - result["best_pair_HV15"] == .0625
    with pytest.raises(ValueError):
        jb.reduce_dh15(points[:7])


def test_bootstrap_refits_best_pair_and_preserves_scenes():
    generator = torch.Generator().manual_seed(827)
    hits = torch.randint(2, (8, 2, 2, 15, 3), generator=generator)
    first = jb.bootstrap_dh15(hits, reps=32, seed=271)
    assert first == jb.bootstrap_dh15(hits, reps=32, seed=271)
    generator.manual_seed(271)
    draws = [torch.randint(8, (8,), generator=generator) for _ in range(32)]
    recomputed = [jb.reduce_dh15(hits[idx].double().mean((0, 1, 2))) for idx in draws]
    assert len({tuple(result["best_pair_indices"]) for result in recomputed}) > 1
    samples = torch.tensor([result["dH15"] for result in recomputed])
    assert first["ci95"] == pytest.approx(torch.quantile(samples, torch.tensor([.025, .975])).tolist())
    with pytest.raises(ValueError):
        jb.bootstrap_dh15(hits[:, 0])


@torch.inference_mode()
def test_paid_pages_before_remap_and_isolated_replay(cfg):
    batch = _batch(cfg, pairs=4)
    model = jb.build_t8b_arm("Exact1024", cfg).eval()
    public, roles = batch.public, batch.targets.meta["r5_page_roles"]
    host = model._prefill(public)
    original = model._read(public, host, host.archive, host.state, return_trace=True)
    audit = jb.audit_pages(original, roles)
    assert audit["newly_paid_pages"].sum() == original.telemetry.extra["fetched_pages"]
    assert (audit["newly_paid_pages"] <= 2).all()
    assert not audit["carried_pages"][:, 0].any()
    # Quoted edits reuse every prior view. The remapped reader still reports
    # their pages even though there is no new physical charge at this cut.
    quoted = public.tokens[torch.arange(len(roles)), batch.targets.meta["fork_pos"]] == syntax.MOD_B
    assert quoted.any() and not audit["newly_paid_pages"][quoted, 1].any()
    assert audit["carried_pages"][quoted, 1].sum() > 0
    assert audit["actions"][quoted, 1, jb.ACTIONS.index("STOP")].all()
    assert (audit["actions"].sum(-1) == 1).all()
    assert all(not pair[0] for pair in jb.subtree_counts(model.bloom, public, host.archive).values())
    other = replace(public, preference=torch.roll(public.preference, 1, -1))
    model._read(other, host, host.archive, host.state, return_trace=True)
    replay = model._read(public, host, host.archive, host.state, return_trace=True)
    assert torch.equal(original.logits, replay.logits)
    assert torch.equal(original.telemetry.extra["sketch_read_bytes"], replay.telemetry.extra["sketch_read_bytes"])
    assert torch.equal(original.route.cost, replay.route.cost)


def test_conditional_set_rewards_and_training_boundary(cfg):
    # Counterfactual DO cannot satisfy either B-dependent output on a cold cut.
    pages = torch.tensor([[[[10, 30]] * 3, [[20, 30]] * 3, [[10, 20]] * 3]])
    roles = torch.tensor([[10, 20, 30]])
    yes, no = torch.tensor([True]), torch.tensor([False])
    rewards = jb.counterfactual_rewards(pages, roles, no, no)
    assert rewards.tolist() == [[[1, 0, 0], [0, 1, 1], [1, 1, 0]]]
    assert jb.counterfactual_rewards(pages, roles, yes, no)[0, 0].tolist() == [1, 0, 1]
    assert jb.counterfactual_rewards(pages, roles, yes, yes)[0, 0].tolist() == [1, 0, 0]
    model = jb.build_t8b_arm("J_A", cfg)
    views = model.views
    assert not views.decouple_budget
    assert (views.options < 4).sum(1).bincount().tolist() == [1, 4, 6]
    batch = _batch(cfg)
    result = model(batch.public, return_trace=True)
    assert views.last_alloc_cols == 11
    assert views.trials and views.trials[0].feasible.all()
    # The utility head is trained only on counterfactual feasible sets.
    assert torch.autograd.grad(result.logits.sum(), views.utility[-1].weight, allow_unused=True)[0] is None
    loss = views.counterfactual_loss(batch.targets.meta["r5_page_roles"])
    loss.backward()
    assert views.utility[-1].weight.grad.abs().sum() > 0
    assert model.embedding.weight.grad is None
    model.eval()
    with pytest.raises(RuntimeError):
        views.counterfactual_loss(batch.targets.meta["r5_page_roles"])


@torch.inference_mode()
def test_preference_can_displace_detail_and_smaller_sets_fit(cfg):
    views = jb.ConditionalAllocator(cfg).eval()
    slate = make_dummy_slate(cfg, 3, 5)
    slate.kinds.fill_(Kind.LEAF)
    slate.provenance.valid.zero_()
    slate.features.zero_()
    slate.features[:, :3, :3] = torch.eye(3)
    # The fifth candidate would dominate if allowed through the shortlist.
    slate.features[:, 4, :3] = 100
    scores = torch.arange(5, 0, -1).float().expand(3, -1)
    head = torch.nn.Linear(views.utility[0].in_features, 3, bias=False)
    head.weight.zero_()
    head.weight[:, :3] = torch.eye(3)
    views.utility = head

    def select(pref, pages=2, tokens=32):
        chosen, mask, _, _ = views.allocate(
            slate, scores, torch.arange(3), torch.tensor(pref).expand(3, -1),
            torch.zeros(3, dtype=torch.long), torch.tensor([pages, tokens]).expand(3, -1),
        )
        return set(slate.ids.gather(1, chosen)[mask].tolist())

    assert select([.1, .5, .4]) == {1, 2}
    assert select([.6, .1, .3]) == {0, 2}
    assert select([.1, .5, .4], pages=1) == {1}
    assert select([.1, .5, .4], tokens=31) == {1}
    assert select([.1, .5, .4], tokens=15) == set()


@torch.inference_mode()
def test_reused_g1_base_does_not_ground_fresh_exact1024_g2(cfg):
    cfg = replace(cfg, width=64, state_dim=32)
    model = jb.build_t8b_arm("Exact1024", cfg).eval()
    batch = syntax.sample_batch("r5", variant="packed", cfg=cfg, batch_pairs=4, seq_len=4096,
                                seed=(401 << 32) + 1_000_002, split="dev")
    pref = batch.public.preference
    public = replace(batch.public, preference=pref.new_tensor([1., 0., 0.]).expand_as(pref))
    result = model(public, return_trace=True)
    roles = batch.targets.meta["r5_page_roles"]
    audit = jb.audit_pages(result, roles)

    row = 1
    detail, base, override = roles[row].tolist()
    pages = result.telemetry.extra["paid_pages"][row]
    assert not result.route.valid[row, 4].any() and base in pages[4]
    assert result.route.valid[row, 5].any() and set(pages[5].tolist()) == {detail, override}
    assert audit["carried_hits"][row, 1, 1]
    assert audit["do_without_cached_base"][row, 1]
    available = result.telemetry.extra["base_available_to_g2"]
    assert available[row, 2] and not available[row, 5]


@torch.inference_mode()
def test_cached_base_can_ground_an_exception_edit_without_an_extra_read(cfg):
    model = jb.build_t8b_arm("H256_A", cfg).eval()
    # Prefer two pages when any fresh goal can gain. Cached B + a local
    # override should force all marginal gains to zero, winning on the tie.
    head = torch.nn.Linear(model.views.utility[0].in_features, 3, bias=False)
    head.weight.zero_()
    head.weight[:, cfg.state_dim + 3] = 1
    model.views.utility = head
    model.observation_gain.fill_(50)
    batch = _batch(cfg, pairs=4)
    result = model(batch.public, return_trace=True)
    audit = jb.audit_pages(result, batch.targets.meta["r5_page_roles"])
    fork = batch.targets.meta["fork_pos"]
    active = batch.public.tokens[torch.arange(len(fork)), fork] == syntax.MOD_A
    base_edit = batch.targets.slice_id[:, 0] == 1
    assert not audit["carried_hits"][active & base_edit, 1, 1].any()
    warm = active & ~base_edit & audit["carried_hits"][:, 1, 1]
    assert warm.any() and not audit["newly_paid_pages"][warm, 1].any()
    assert result.telemetry.extra["base_available_to_g2"][warm, 5].all()
    assert (result.logits[warm, 5, 0].argmax(-1) == batch.targets.answers[warm, 5, 0]).all()
    assert model._base is None and model.views.context is None


@pytest.mark.parametrize("arm", jb.ARMS)
def test_two_step_cpu_cli(tmp_path, arm):
    path = tmp_path / f"{arm}.json"
    main(["--arm", arm, "--train-len", "256", "--eval-lens", "256", "--steps", "2",
          "--batch-pairs", "1", "--eval-pairs", "1", "--device", "cpu", "--train-seed", "402",
          "--eval-seed", "413", "--bootstrap-reps", "3", "--output-json", str(path)])
    report = json.loads(path.read_text())
    assert_finite_json(report)
    assert report["successful_updates"] == 2
    assert report["train_seed"] == 402 and report["eval_seed"] == 413
    cell = report["eval_results"]["256"]["r5"]
    assert len(cell["by_preference_15"]) == 15
    assert cell["pairs_checked"] == 105
    assert cell["dH15"] == jb.reduce_dh15(cell["by_preference_15"])["dH15"]
    assert cell["bootstrap_ci"] == [cell["dH15"]] * 2
    assert cell["cut_metrics"]["cold"]["carried_pages"] == 0
    assert sum(cell["action_counts"].values()) == 60
    assert cell["world_cuts"] == 60
    assert cell["newly_paid_pages"] <= 120
    assert cell["by_preference_15"][0]["post_edit"]["world_cuts"] == 2
    counts = cell["byte_counts"]
    assert counts["persistent"] == counts["build"] == 12 * (14 + 4 + 1) * counts["node_bytes"]
    assert counts["sketch_read"] % counts["node_bytes"] == 0
    assert counts["read"] == counts["sketch_read"] + counts["shortlist"] > 0
    assert bool(counts["shortlist"]) == arm.endswith("_A")
    assert bool(cell["shortlist_pages"]) == arm.endswith("_A")
    if arm == "Exact1024":
        depths = cell["subtree_counts_by_depth"]
        assert depths["0"]["absent"] == 0
        assert any(row["absent"] > 0 for row in depths.values())
        for depth, row in depths.items():
            assert row["false_positives"] == 0
            rate = cell["subtree_fpr_by_depth"][depth]
            if row["absent"]:
                assert rate == 0.0
            else:
                assert rate is None
