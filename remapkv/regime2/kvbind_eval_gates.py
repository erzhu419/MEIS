"""Read back CausalKVBind ledgers independently of model and training code.

Malformed evidence raises AssertionError. A valid but incomplete run (e.g. a
one-seed offline canary) yields FAIL, with missing estimates left as JSON null.
Only fixed-step final predictions contribute to seed statistics and gates.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import statistics
from statistics import fmean
import struct
import zlib


_ROOT = Path(__file__).resolve().parents[2]
_FROZEN = {
    "remapkv/core.py": "11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76",
    "remapkv/phase2_benchmark.py": "c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98",
    "remapkv/regime2/rope_adapter.py": "a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215",
    "remapkv/regime2/stage0a_benchmark.py": "c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18",
    "remapkv/regime2/stage0a_runner.py": "56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6",
}
_PANELS = {"eval_4k": "eval_pairs", "crossed_4k": "crossed_pairs",
           "eval_16k": "eval_16k_pairs", "crossed_16k": "crossed_16k_pairs"}
_RECURRENT = ("a2_gdn", "a3_residual", "slot_memory")
_COMPARISONS = (*_RECURRENT, "a4_innov")
_PRIMARY = ("a4_wy", "a4_innov", *_RECURRENT, "query_blind", "c0_static")
_SEEDS = {"stageC": (82, 83, 84), "stageD": (91, 92, 93, 94, 95)}
_SHARED_DIGESTS = ("train_manifest_sha256", "shared_init_sha256", "shared_init_file_sha256",
                   "copy_reader_sha256", "copy_reader_file_sha256")
# Independent of the runner's defaults. A change to the experiment requires
# an explicit corresponding change to the certification protocol.
_LOCKED_TRAINING = dict(
    window=16, d_bind=32, d_state=64, n_slots=8, chunk_size=128, init_bias=-3.5,
    gdn_decay_bias=9.5, slot_init_scale=8., score_mode="lse",
    lr=.001, lr_warmup_steps=50, lambda_sparse=.12, sparse_warmup_steps=150,
    sparse_ramp_steps=450, anti_extinct=.5, target_alpha_min=.002,
    anti_flood=1., target_alpha_max=.08, lambda_qdiv=1.,
    seq_len=4096, n_cache=800, train_mix="mixed", steps=1200, batch_size=2,
    val_pairs=16, val_crossed=8, copy_steps=60, arms=list(_PRIMARY))
_CLAMPS = {"a2_gdn_clamp_one", "a2_gdn_clamp_init"}
_MARGINS = ("digit4_margin_vs_eos", "digit4_margin_vs_punct", "digit4_margin_vs_top_other_digit")
_LENGTHS = ("4k", "16k")
_RETAIN = "copy_gen_rerouted_rebind_retain"
# Mean minimum, every-seed minimum, strict Stage D1 lower bound.
_FLOORS = {
    "route_paired": (.95, .90, .85),
    "route_unrelated_ctrl": (.90, .85, .80),
    "route_unrelated_rev": (.90, .85, .80),
    "route_joint4": (.90, .80, .80),
    "crossed_both_targets_quartet": (.90, .80, .80),
    "crossed_all3_quartet": (.85, .70, .75),
    "route_genuine_donor_redirect": (.90, .80, .80),
    _RETAIN: (.85, .75, None),
}


def _check(ok, detail):
    if not ok:
        raise AssertionError(detail)


def _match(actual, expected, where):
    """Compare a required subset, including exact null and boolean semantics."""
    if isinstance(expected, dict):
        _check(isinstance(actual, dict), f"{where} expected an object")
        for key, value in expected.items():
            _check(key in actual, f"{where} missing {key}")
            _match(actual[key], value, f"{where}.{key}")
        return
    if isinstance(expected, list):
        _check(isinstance(actual, list) and len(actual) == len(expected), f"{where} list mismatch")
        for i, value in enumerate(expected):
            _match(actual[i], value, f"{where}[{i}]")
        return
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        ok = type(actual) in (int, float) and abs(actual - expected) <= 1e-12
    else:
        ok = type(actual) is type(expected) and actual == expected
    _check(ok, f"{where} reported {actual!r}, recomputed {expected!r}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _json_sha(data):
    return _sha(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())


def _implementation_sha256():
    return {name: _sha(Path(__file__).with_name(name).read_bytes()) for name in (
        "nope_router.py", "nope_router_runner.py", "kvbind_router.py", "kvbind_runner.py", "kvbind_eval_gates.py")}


def _locked_training(stage, seed, model_path):
    expected = dict(_LOCKED_TRAINING, seed=seed, model_path=model_path,
                    phase="stageC_dev" if stage == "stageC" else "stageD_test",
                    preset="stageC" if stage == "stageC" else "stageD_train")
    if stage == "stageD":
        expected.update(dict.fromkeys(_PANELS.values(), 0), mode="train", split="dev",
                        eval_checkpoints="final", gdn_decay_clamps=False,
                        reader_diagnostics=False, calibrate_length_reader=False)
    return expected


@lru_cache(maxsize=1)
def _feature_builder_sha256(source):
    """Reconstruct the runner's source fingerprint without importing training code."""
    lines = source.splitlines(keepends=True)
    nodes = {node.name: node for node in ast.parse(source).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    inputs = next(node for node in nodes["Item"].body
                  if isinstance(node, ast.FunctionDef) and node.name == "inputs")
    parts = ["v1/0000/XXXX"]
    for fn in (nodes["_writer_ids"], nodes["_archive_ids"], nodes["_prefill"], inputs, nodes["_inputs"]):
        start = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
        parts.extend(lines[start - 1:fn.end_lineno])
    return _sha("".join(parts).encode())


def _cache_matches(report, settings):
    key = report.get("cache_key")
    fields = ("model_path", "phase", "seed", "seq_len", "n_cache", "train_mix", "val_pairs", "val_crossed")
    hashes = ("model_revision_sha256", "model_weight_sha256", "tokenizer_sha256",
              "generator_sha256", "feature_builder_sha256")
    return (isinstance(key, dict) and set(key) == {*fields, *hashes}
            and all(_valid_sha(key[k]) for k in hashes)
            and key["model_weight_sha256"] == report.get("model_weight_sha256")
            and key["generator_sha256"] == _sha(Path(__file__).with_name("stage0a_benchmark.py").read_bytes()
                                                + Path(__file__).with_name("nope_router_runner.py").read_bytes())
            and key["feature_builder_sha256"] == _feature_builder_sha256(
                Path(__file__).with_name("kvbind_runner.py").read_text(encoding="utf-8"))
            and all(key[k] == settings.get(k) and type(key[k]) is type(settings.get(k)) for k in fields)
            and report.get("cache_key_sha256") == _json_sha(key))


def _settings_match(actual, expected):
    # Python treats True as equal to 1. Locked flags and counts must retain their types.
    return isinstance(actual, dict) and all(
        k in actual and type(actual[k]) is type(v) and actual[k] == v for k, v in expected.items())


def _protocol_matches(report, stage, seed):
    s = report["settings"]
    dev = stage == "stageC"
    training = _locked_training(stage, seed, s.get("model_path"))
    expected = dict(training, preset="stageC" if dev else "stageD_eval", split="dev" if dev else "test",
                    eval_checkpoints="final,best" if dev else "final", gdn_decay_clamps=True,
                    reader_diagnostics=True, calibrate_length_reader=False)
    expected.update(zip(_PANELS.values(), (128, 64, 64, 32) if dev else (256, 128, 128, 64)))
    if not dev:
        expected.update(mode="eval", unlock_sealed_test=True)
    stored = report.get("training_settings")
    return (s.get("mode") in ("train_and_eval", "eval") and _settings_match(s, expected)
            and _settings_match(stored, training) and stored.keys() == training.keys())


def phase_namespace_seed(phase, seed, namespace):
    raw = hashlib.sha256(f"kvbind_v1/{phase}/{seed}/{namespace}".encode()).digest()
    return int.from_bytes(raw[:8], "big") >> 1


def _panel_seeds(report, counts):
    s = report["settings"]
    names = ("cache", "validation", "train_order", "copy_reader", "length_calibrated_copy_reader",
             *_PANELS, "backbone", "master_init", f"rebind/{s['seq_len']}", "rebind/16384",
             *("init/" + a for a in s["arms"]))
    seeds = {ns: phase_namespace_seed(s["phase"], s["seed"], ns) for ns in names}
    _check(type(s["seed"]) is int and report["namespace_seeds"] == seeds
           and all(type(v) is int for v in report["namespace_seeds"].values()), "namespace seed mismatch")
    panels = {name: random.Random(seeds[name]).getrandbits(63) for name in _PANELS}
    rebind = {}
    for name, length in (("eval_4k", s["seq_len"]), ("eval_16k", 16384)):
        rng = random.Random(seeds[f"rebind/{length}"])
        rebind[name] = [rng.getrandbits(63) for _ in range(counts[name])]
    return panels, rebind


def _authorization(stageC_summary, audit_authorization, *, allow_missing_audit=False):
    """Reopen both independent decisions and the exact audit they reference."""
    summary_path, auth_path = Path(stageC_summary).resolve(), Path(audit_authorization).resolve()
    summary_bytes, auth_bytes = summary_path.read_bytes(), auth_path.read_bytes()
    summary, auth = json.loads(summary_bytes), json.loads(auth_bytes)
    gate = summary["gates"]["stageC"]
    _check(summary["stage"] == "stageC" and summary["seeds"] == list(_SEEDS["stageC"])
           and summary["verification"]["passed"] is True and gate["passed"] is True
           and gate.get("status", "PASS") == "PASS"
           and all(result is True for result in gate.get("checks", {}).values()), "Stage C gate did not pass")
    audit_path = (auth_path.parent / auth["audit_report_path"]).resolve()
    _check(auth["audit_verdict"] == "PASS_P0_ZERO" and _valid_sha(auth["audit_report_sha256"]),
           "invalid independent audit authorization")
    if not allow_missing_audit or audit_path.exists():
        audit = audit_path.read_bytes()
        _check(auth["audit_report_sha256"] == _sha(audit), "independent audit report SHA-256 mismatch")
        text = audit.decode("utf-8")
        _check(re.search(r"\bPASS_P0_ZERO\b", text) and "FAIL_P0_FOUND" not in text,
               "independent audit report does not confirm PASS_P0_ZERO")
    return dict(stageC_summary_path=str(summary_path), stageC_summary_sha256=_sha(summary_bytes),
                stageC_gate_passed=True, audit_authorization_path=str(auth_path),
                audit_authorization_sha256=_sha(auth_bytes), audit_report_path=str(audit_path),
                audit_report_sha256=auth["audit_report_sha256"], audit_verdict=auth["audit_verdict"])


def _seed_digests(report):
    """The same inventory is extracted from training and from final evaluation."""
    digests = {k: report[k] for k in _SHARED_DIGESTS}
    for name in ("shared_init", "copy_reader"):
        entry = report["artifacts"][name]
        _check(entry["file"] == name + ".pt" and all(
            entry[k] == digests[name + "_" + k] for k in ("sha256", "file_sha256")),
            f"inconsistent {name} confirmation metadata")
    digests["final"] = {arm: {k: report["arms"][arm]["final"][k] for k in ("sha256", "file_sha256")}
                        for arm in _PRIMARY}
    return digests


def _check_distinct_inventories(seeds):
    for field in ("train_manifest_sha256", "shared_init_sha256", "copy_reader_sha256"):
        _check(len({s[field] for s in seeds.values()}) == len(seeds), f"duplicate Stage D {field}")
    for arm in _PRIMARY:
        for field in ("sha256", "file_sha256"):
            _check(len({s["final"][arm][field] for s in seeds.values()}) == len(seeds),
                   f"duplicate Stage D {arm} final {field}")


def _validate_confirmation(manifest):
    _check(manifest["frozen_files_sha256"] == _FROZEN
           and manifest["implementation_sha256"] == _implementation_sha256()
           and _valid_sha(manifest["model_weight_sha256"]), "confirmation code or model mismatch")
    for name, digest in _FROZEN.items():
        _check(_sha((_ROOT / name).read_bytes()) == digest, f"frozen file changed: {name}")
    _check(manifest.get("audit_verdict_verified_in_report") is True, "unverified independent audit verdict")
    auth = _authorization(manifest["stageC_summary_path"], manifest["audit_authorization_path"],
                          allow_missing_audit=True)
    _match(manifest, auth, "confirmation")
    seeds = manifest["seeds"]
    _check(set(seeds) == set(map(str, _SEEDS["stageD"])), "expected all five Stage D seeds")
    for seed, entry in seeds.items():
        _check(all(_valid_sha(entry.get(k)) for k in _SHARED_DIGESTS), f"invalid shared digests at seed {seed}")
        final = entry["final"]
        _check(set(final) == set(_PRIMARY) and all(
            _valid_sha(v.get(k)) for v in final.values() for k in ("sha256", "file_sha256")),
            f"incomplete or invalid final checkpoints at seed {seed}")
    _check_distinct_inventories(seeds)
    _check(_json_sha(seeds) == manifest["inventory_sha256"], "confirmation inventory digest mismatch")


def _load_confirmation(path):
    data = Path(path).read_bytes()
    manifest = json.loads(data)
    _validate_confirmation(manifest)
    # A shard may only mount its own checkpoints. Reconcile every available
    # inventory, including final tensor and file hashes, against the frozen bytes.
    for seed, entry in manifest["seeds"].items():
        if "ckpt_dir" not in entry:
            continue
        _check(isinstance(entry["ckpt_dir"], str) and entry["ckpt_dir"], "invalid checkpoint directory")
        directory = Path(entry["ckpt_dir"])
        if not directory.exists():
            continue
        local = directory / "train_manifest.json"
        _check(local.is_file(), f"missing training manifest for seed {seed}")
        raw = local.read_bytes()
        digest = _sha(raw)
        _check(digest == entry["train_manifest_sha256"], f"training manifest SHA-256 mismatch at seed {seed}")
        report = json.loads(raw)
        _check(report["training_settings"]["seed"] == int(seed), f"wrong training seed for {seed}")
        _match_confirmation(manifest, int(seed), dict(report, train_manifest_sha256=digest))
    return manifest, _sha(data)


def _match_confirmation(manifest, seed, report):
    _check(str(seed) in manifest["seeds"] and report["model_weight_sha256"] == manifest["model_weight_sha256"]
           and report["implementation_sha256"] == manifest["implementation_sha256"]
           and report["frozen_files_sha256"] == manifest["frozen_files_sha256"],
           f"seed {seed} differs from frozen Stage D confirmation")
    _match(manifest["seeds"][str(seed)], _seed_digests(report), f"confirmation.seeds.{seed}")


def _verify_artifact(directory, name, entry):
    # Only the freeze builder needs torch. Gate readback imports no training code.
    import torch

    _check(entry["file"] == name + ".pt", f"unexpected checkpoint filename for {name}")
    path = directory / entry["file"]
    data = path.read_bytes()
    _check(_sha(data) == entry["file_sha256"], f"file SHA-256 mismatch: {path}")
    tensors = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    _check(isinstance(tensors, dict) and tensors, f"empty checkpoint: {path}")
    digest = hashlib.sha256()
    for key, tensor in sorted(tensors.items()):
        digest.update(key.encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())
    _check(digest.hexdigest() == entry["sha256"], f"tensor SHA-256 mismatch: {path}")


def build_confirmation_manifest(checkpoint_dirs, stageC_summary, audit_authorization, out_json):
    """Freeze five completed training directories without opening any test panel.

    The independent authorization JSON supplies audit_report_path (relative to
    itself or absolute), audit_report_sha256 and audit_verdict (PASS_P0_ZERO).
    Keep both decisions available for readback. Mounted audit and training
    files are rechecked when the confirmation is loaded.
    """
    manifest = _authorization(stageC_summary, audit_authorization)
    manifest["audit_verdict_verified_in_report"] = True
    seeds = {}
    implementation = _implementation_sha256()
    for directory in map(Path, checkpoint_dirs):
        raw = (directory / "train_manifest.json").read_bytes()
        report = json.loads(raw)
        training = report["training_settings"]
        seed = training["seed"]
        _check(type(seed) is int and seed in _SEEDS["stageD"] and str(seed) not in seeds,
               f"unexpected or duplicate Stage D training seed {seed}")
        expected = _locked_training("stageD", seed, training["model_path"])
        _check(isinstance(training["model_path"], str) and training["model_path"] not in ("", "tiny")
               and _settings_match(training, expected) and training.keys() == expected.keys()
               and _cache_matches(report, training) and report["copy_reader_lengths"] == [4096] * 60,
               f"invalid stageD_train settings or cache at seed {seed}")
        _check(report["frozen_files_sha256"] == _FROZEN and report["implementation_sha256"] == implementation
               and manifest.setdefault("model_weight_sha256", report["model_weight_sha256"])
               == report["model_weight_sha256"], f"code or model identity mismatch at seed {seed}")
        _check(set(report["arms"]) == set(_PRIMARY) and set(report["artifacts"]) == {"shared_init", "copy_reader"},
               f"incomplete Stage D training at seed {seed}")
        report["train_manifest_sha256"] = _sha(raw)
        seeds[str(seed)] = dict(_seed_digests(report), ckpt_dir=str(directory.resolve()))
        _check_distinct_inventories(seeds)
        for name, entry in report["artifacts"].items():
            _verify_artifact(directory, name, entry)
        for arm, run in report["arms"].items():
            _check_steps(arm, run, training)
            _check(run["shared_init_sha256"] == report["shared_init_sha256"]
                   and run["presentation_order_sha256"] == report["presentation_order_sha256"]
                   and run["gradients_finite"] is True and run["frozen_projections_immutable"] is True,
                   f"inconsistent {arm} training metadata at seed {seed}")
            _verify_artifact(directory, f"arm_{arm}_final", run["final"])
    manifest.update(seeds=seeds, inventory_sha256=_json_sha(seeds),
                    frozen_files_sha256=_FROZEN, implementation_sha256=implementation)
    _validate_confirmation(manifest)
    path = Path(out_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    return manifest


def _pair_scores(nat, zero, swap, unrel, gold, unrelated):
    _check(all(len(v) == 2 for v in (nat, zero, swap, unrel, gold)), "expected two worlds")
    _check(zero[0] == zero[1], "zero state differs by world")
    t = [p == g for p, g in zip(nat, gold)]
    u = [p == unrelated for p in unrel]
    flipped = nat[0] != nat[1]
    exchanged = fmean(swap[i] == nat[1-i] for i in range(2))
    donor = fmean(swap[i] != nat[i] and swap[i] == gold[1-i] for i in range(2))
    return dict(ctrl=int(t[0]), rev=int(t[1]), paired=int(all(t)),
                unrelated_ctrl=int(u[0]), unrelated_rev=int(u[1]), unrelated=fmean(u),
                joint4=int(all(t + u)), zero=int(zero == gold), swap=int(swap == gold),
                pred_flips=int(flipped), informative_pairs=int(flipped),
                pred_exchange_rate=exchanged, pred_exchange_rate_informative=exchanged if flipped else None,
                genuine_donor_redirect=donor)


def _tokens(ids):
    return (isinstance(ids, (list, tuple)) and len(ids) == 4
            and all(type(i) is int and i >= 0 for i in ids))


def _remote_pages(seq_len, reader_settings):
    size, window = reader_settings["page_size"], reader_settings["local_window"]
    _check(type(size) is int and size > 0 and type(seq_len) is int
           and type(window) is int and 0 <= window < seq_len, "invalid reader geometry")
    return (seq_len - window + size - 1) // size


def _valid_page(page, n_remote, excluded=()):
    return type(page) is int and 0 < page < n_remote and page not in excluded


def _pair(row, n_remote):
    nat, unrel = row["p_nat"], row["p_unrel"]
    cut = row["p_U_cuts"]
    _check(cut["M_F"] == unrel, "final cut does not match unrelated prediction")
    gold, other = row["gold_pages"], row["unrelated_gold_page"]
    excluded = row["excluded_pages"]
    _check(len(excluded) == 1 and _valid_page(excluded[0], n_remote)
           and len(gold) == 2 and len({*gold, other}) == 3
           and all(_valid_page(p, n_remote, excluded) for p in (*gold, other)), "invalid pair gold or excluded pages")
    predictions = (nat, row["p_zero"], row["p_swap"], unrel, row["p_fresh_rerouted"], *cut.values())
    _check(all(len(pages) == 2 and all(_valid_page(p, n_remote, excluded) for p in pages)
               for pages in predictions), "invalid pair prediction pages")
    answers, fresh, unrelated = row["answer_ids"], row["fresh_answer_ids"], row["unrelated_answer_ids"]
    _check(len(answers) == len(fresh) == 2 and all(map(_tokens, (*answers, *fresh, unrelated))),
           "expected four-token pair answers")
    originals = {tuple(answers[0]), tuple(answers[1]), tuple(unrelated)}
    replacements = {tuple(ids) for ids in fresh}
    _check(len(originals) == 3 and len(replacements) == 2 and replacements.isdisjoint(originals),
           "invalid pair or fresh answer intervention")
    scores = _pair_scores(nat, row["p_zero"], row["p_swap"], unrel, gold, other)
    result = {"route_" + k: v for k, v in scores.items()}
    same = [a == b for a, b in zip(nat, unrel)]
    first, second = (gold[0], other) if row["init_target_first"] else (other, gold[0])
    result.update(M_I_A_first=int(cut["M_I"][0] == first), M_I_A_second=int(cut["M_I"][0] == second),
                  p_nat_eq_p_unrel_w0=int(same[0]), p_nat_eq_p_unrel_w1=int(same[1]),
                  p_nat_eq_p_unrel_rate=fmean(same))
    rerouted = row["p_fresh_rerouted"]
    _check(_valid_sha(row["fresh_prefix_sha256"])
           and row["fresh_prefix_sha256"] != row["prefix_sha256"],
           "invalid fresh payload intervention")
    result["route_rerouted_rebind_paired"] = int(rerouted == gold)
    result["route_rebind_page_change_rate"] = fmean(p != q for p, q in zip(nat, rerouted))
    for endpoint in ("copy", "frozen"):
        pred = row["gen_token_ids"][endpoint]
        _check(all(len(worlds) == 2 and all(map(_tokens, worlds)) for worlds in pred.values()),
               "expected two four-token generations per pair intervention")
        scores = _pair_scores(pred["gen_nat"], pred["gen_zero"], pred["gen_swap"],
                              pred["gen_unrel"], answers, unrelated)
        for mode, key in (("fixed_page", "gen_fresh_fixed"), ("rerouted", "gen_fresh_rerouted")):
            _check(len(pred[key]) == 2, "missing rebind world")
            scores[mode + "_rebind_paired"] = int(pred[key] == row["fresh_answer_ids"])
        for i, page in enumerate(row["p_fresh_rerouted"]):
            if page == nat[i]:
                _check(pred["gen_fresh_rerouted"][i] == pred["gen_fresh_fixed"][i],
                       "same fresh decoder request produced different answers")
        result.update({endpoint + "_gen_" + k: v for k, v in scores.items()})
    return result


def _quartet(pred, gold):
    _check(len(pred) == len(gold) == 4 and all(len(v) == 3 for v in pred + gold),
           "expected four worlds with three questions")
    # World index is b0 + 2*b1. Pair each project over its own intervention.
    h = [[x == y for x, y in zip(a, b)] for a, b in zip(pred, gold)]
    return dict(crossed_p0_paired=fmean(h[i][0] and h[i+1][0] for i in (0, 2)),
                crossed_p1_paired=fmean(h[i][1] and h[i+2][1] for i in (0, 1)),
                crossed_p2_unchanged=fmean(z for _, _, z in h),
                crossed_p2_quartet=int(all(z for _, _, z in h)),
                crossed_both_targets_quartet=int(all(x and y for x, y, _ in h)),
                crossed_all3_quartet=int(all(all(world) for world in h)))


def _check_topology(worlds, label):
    _check(len(worlds) == 4 and all(len(w) == 3 for w in worlds), f"invalid crossed {label} shape")
    w0, w1, w2, w3 = worlds
    _check(all(a != b and b != c and a != c for a, b, c in worlds)
           and w0[0] != w1[0] and w0[1] == w1[1]
           and w0[0] == w2[0] and w0[1] != w2[1]
           and w3[0] == w1[0] and w3[1] == w2[1]
           and w0[2] == w1[2] == w2[2] == w3[2], f"invalid crossed {label} intervention")


def _crossed(row, n_remote):
    excluded = row["excluded_pages"]
    _check(len(excluded) == 2 and excluded[0] != excluded[1]
           and all(_valid_page(e, n_remote) for e in excluded)
           and all(_valid_page(p, n_remote, excluded) for worlds in (row["gold_pages"], row["p_nat"])
                   for w in worlds for p in w), "invalid crossed gold, predicted or excluded pages")
    _check_topology(row["gold_pages"], "page")
    _check_topology(row["answer_ids"], "answer")
    _check(all(_tokens(ids) for worlds in (row["answer_ids"], *row["gen_token_ids"].values())
               for world in worlds for ids in world), "expected four-token crossed answers")
    pages = row["p_nat"]
    result = {}
    for prefix, pred, gold in (
        ("", pages, row["gold_pages"]),
        ("copy_gen_", row["gen_token_ids"]["copy"], row["answer_ids"]),
        ("frozen_gen_", row["gen_token_ids"]["frozen"], row["answer_ids"]),
    ):
        result.update({prefix + k: value for k, value in _quartet(pred, gold).items()})
    result.update(p0_eq_p1_rate=fmean(x == y for x, y, _ in pages),
                  p0_eq_p1_eq_p2_rate=fmean(x == y == z for x, y, z in pages))
    return result


def _check_calibrated(rows, panel):
    observed = []
    for row in rows:
        diagnostic = row["length_calibrated_copy_gen"]
        pred = diagnostic["gen_token_ids"]
        if row["kind"] == "pair":
            _check(all(len(worlds) == 2 and all(map(_tokens, worlds)) for worlds in pred.values()),
                   "invalid calibrated pair generation")
            paired = pred["gen_nat"] == row["answer_ids"]
            unrelated = [ids == row["unrelated_answer_ids"] for ids in pred["gen_unrel"]]
            _check(len(unrelated) == 2, "missing calibrated unrelated answer")
            scores = dict(paired=int(paired), unrelated=fmean(unrelated), joint4=int(paired and all(unrelated)))
        else:
            _check(all(_tokens(ids) for world in pred for ids in world), "invalid calibrated generation")
            scores = _quartet(pred, row["answer_ids"])
        _match(diagnostic["metrics"], scores, "calibrated row")
        observed.append(scores)
    summary = {k: fmean(o[k] for o in observed) for k in observed[0]}
    summary.update(checkpoint="final", checkpoint_sha256=rows[0]["checkpoint_sha256"])
    _match(panel, summary, "calibrated panel")


def _cuts(rows):
    result = {}
    for name in ("M_I", "M_B", "M_D", "M_F"):
        margins = sorted(m for r in rows for m in r["m_U_cuts"][name])
        hits = [p == r["unrelated_gold_page"] for r in rows for p in r["p_U_cuts"][name]]
        _check(len(margins) == len(hits) == 2 * len(rows), "missing cut measurement")
        x = .1 * (len(margins) - 1)
        q10 = margins[int(x)] + (x % 1) * (margins[math.ceil(x)] - margins[int(x)])
        result[name] = dict(accuracy=fmean(hits), mean=fmean(margins), median=statistics.median(margins),
                            q10=q10, negative_rate=fmean(m < 0 for m in margins))
    return result


def _crossed_order(rows, observed):
    cells = defaultdict(list)
    counts = dict(n_world_queries=4 * len(rows))
    for r, o in zip(rows, observed, strict=True):
        a, b = r["excluded_pages"]
        _check(a != b, "crossed interventions share a page")
        for j, position in enumerate(("first", "last") if a < b else ("last", "first")):
            cells[j, position].append(o[f"crossed_p{j}_paired"])
    for position in ("first", "last"):
        for j in (0, 1):
            values = cells[j, position]
            counts[f"p{j}_{position}_n_quartets"] = len(values)
            counts[f"p{j}_paired_when_{position}"] = fmean(values) if values else None
        counts[f"combined_paired_when_{position}"] = fmean(cells[0, position] + cells[1, position])
    worlds = [p for r in rows for p in r["p_nat"]]
    counts["p0_eq_p1_count"] = sum(a == b for a, b, _ in worlds)
    counts["p0_eq_p1_eq_p2_count"] = sum(a == b == c for a, b, c in worlds)
    return counts


def _aggregate(rows, panel, label, n_remote):
    """Reconstruct each row before aggregating, never treating recorded rates as gold."""
    pair = rows[0]["kind"] == "pair"
    observed = []
    for r in rows:
        scores = _pair(r, n_remote) if pair else _crossed(r, n_remote)
        if pair:
            # The router averages the two read norms in FP32 before logging.
            _check(len(r["read_norm"]) == 2, "expected both world read norms")
            scores["mean_read_norm"] = struct.unpack("f", struct.pack("f", fmean(r["read_norm"])))[0]
        _match(r["metrics"], scores, f"{label}[{r['index']}]")
        observed.append(scores)
    result = {}
    for key in observed[0]:
        values = [m[key] for m in observed if m[key] is not None]
        result[key] = sum(values) if key.endswith("_informative_pairs") else fmean(values) if values else None
    if pair:
        for endpoint in ("route", "copy_gen", "frozen_gen"):
            successes = [s for s in observed if s[endpoint + "_paired"]]
            result[endpoint + "_retain_denominator"] = len(successes)
            for mode in (("rerouted",) if endpoint == "route" else ("fixed_page", "rerouted")):
                key = f"{endpoint}_{mode}_rebind"
                result[key + "_retain"] = fmean(s[key + "_paired"] for s in successes) if successes else None
        t = sum(s["route_ctrl"] + s["route_rev"] for s in observed)
        u = sum(s["route_unrelated_ctrl"] + s["route_unrelated_rev"] for s in observed)
        balanced = dict(target_hits=t, unrelated_hits=u, total_hits=t+u, denominator=4*len(rows),
                        accuracy=(t+u)/(4*len(rows)), checkpoint=rows[0]["checkpoint"],
                        checkpoint_sha256=rows[0]["checkpoint_sha256"])
        _match(panel, dict(balanced_routing=balanced, cuts=_cuts(rows)), label)
    else:
        result.update(_crossed_order(rows, observed))
    _match(panel, result, label)
    alpha = fmean(r["metrics"]["mean_alpha"] for r in rows)
    _match(panel, {"mean_alpha": alpha}, label)
    result["pair_mean_alpha" if pair else "crossed_mean_alpha"] = alpha
    if pair:
        result["balanced_routing"] = balanced["accuracy"]
    return result, observed


@dataclass
class _Verified:
    report: dict
    docs: set
    metrics: dict
    outcomes: dict
    panel_count: int
    gold_requests: dict | None = None


def _gold_requests(rows):
    """Reconstruct the three pair or five quartet requests, deduplicated across worlds."""
    for row in rows:
        prefix, entities = row["prefix_sha256"], row["entities"]
        if row["kind"] == "pair":
            target, other = entities
            for page, answer in zip(row["gold_pages"], row["answer_ids"], strict=True):
                yield prefix, target, page, tuple(answer)
            yield prefix, other, row["unrelated_gold_page"], tuple(row["unrelated_answer_ids"])
        else:
            for pages, answers in zip(row["gold_pages"], row["answer_ids"], strict=True):
                for entity, page, answer in zip(entities, pages, answers, strict=True):
                    yield prefix, entity, page, tuple(answer)


def _check_steps(arm, run, settings):
    steps = settings["steps"]
    _check(type(steps) is int and steps >= 0 and run["final"]["step"] == steps,
           f"{arm} final step mismatch")
    if arm in _CLAMPS:
        return
    best = run["best"]
    _check(best["diagnostic_only"] is True and type(best["step"]) is int
           and (1 if steps else 0) <= best["step"] <= steps, f"{arm} invalid best step")
    checks = run["validation"]
    _check(checks and [v["step"] for v in checks] == sorted({v["step"] for v in checks}),
           f"{arm} validation steps missing or out of order")

    def score(v):
        x = v["val_crossed_all3"]
        _check((x is None) == (settings["val_crossed"] == 0), "crossed validation mismatch")
        return v["val_joint4"] + (x or 0.), -v["val_ce"]

    _match(run["final"], checks[-1], f"{arm}.final")
    _match(best, max(checks, key=score), f"{arm}.best")


def _read(path, stage):
    report = json.loads(path.read_bytes())
    s = report["settings"]
    split = {"stageC": "dev", "stageD": "test"}[stage]
    _check(s["split"] == split, f"{path} expected split {split}")
    _check(report["frozen_files_sha256"] == _FROZEN, "wrong frozen file manifest")
    for file, sha in _FROZEN.items():
        _check(_sha((_ROOT / file).read_bytes()) == sha, f"frozen file changed: {file}")
    sibling = path.with_name(path.stem + "_examples.jsonl.gz")
    _check(report["examples"] == sibling.name, "wrong ledger filename")
    compressed = sibling.read_bytes()
    _check(_sha(compressed) == report["examples_gz_sha256"], "examples_gz_sha256 mismatch")
    raw = gzip.decompress(compressed)
    _check(_sha(raw) == report["examples_sha256"], "examples_sha256 mismatch")
    lines = raw.splitlines()
    _check(len(lines) == report["example_count"] > 0, "empty or incomplete ledger")
    counts = {name: s[key] for name, key in _PANELS.items()}
    _check(all(type(n) is int and 0 <= n <= len(lines) for n in counts.values()), "invalid panel counts")
    panel_seeds, rebind = _panel_seeds(report, counts)
    labels = {(kind, length): prefix + suffix
              for kind, prefix in (("pair", "eval_"), ("crossed", "crossed_"))
              for length, suffix in ((s["seq_len"], "4k"), (16384, "16k"))}
    groups, documents = defaultdict(list), defaultdict(dict)
    for line in lines:
        r = json.loads(line)
        _check(r["split"] == split and _valid_sha(r["prefix_sha256"]), "invalid row split or prefix")
        name = labels[r["kind"], r["seq_len"]]
        index = r["index"]
        _check(type(index) is int and 0 <= index < counts[name], f"{name} invalid row index")
        _check(type(r["seed"]) is int and r["seed"] == panel_seeds[name], f"{name} row seed mismatch")
        if r["kind"] == "pair":
            _check(type(r["rebind_seed"]) is int and r["rebind_seed"] == rebind[name][index],
                   f"{name} rebind_seed mismatch at index {index}")
        identity = tuple(r.get(k) for k in (
            "prefix_sha256", "seed", "entities", "gold_pages", "answer_ids", "excluded_pages",
            "unrelated_gold_page", "unrelated_answer_ids", "fresh_prefix_sha256", "fresh_answer_ids",
            "rebind_seed", "init_target_first"))
        _check(documents[name].setdefault(r["index"], identity) == identity,
               f"{name} documents differ between arms or checkpoints")
        groups[r["arm"], r["checkpoint"], name].append(r)
    docs = set()
    for name, n in counts.items():
        hashes = sorted(d[0] for d in documents[name].values())
        _check(len(hashes) == n and hashes == report["doc_hashes"].get(name, []),
               f"{name} doc_hashes mismatch")
        _check(len(set(hashes)) == n and docs.isdisjoint(hashes), f"duplicate document in {name}")
        docs.update(hashes)
    arms = set(s["arms"])
    if s["gdn_decay_clamps"] and "a2_gdn" in arms:
        arms.update(_CLAMPS)
    _check(set(report["arms"]) == arms, "missing or unexpected arms")
    requested = s["eval_checkpoints"]
    checkpoints = set(requested.split(",") if isinstance(requested, str) else requested)
    _check("final" in checkpoints and checkpoints <= {"best", "final"}, "expected final checkpoint")
    _check(stage != "stageD" or checkpoints == {"final"}, "Stage D allows only final checkpoints")
    calibrated = s.get("calibrate_length_reader", False)
    _check(calibrated == ("length_calibrated_copy_gen" in report), "calibrated reader metadata mismatch")
    if calibrated:
        _check(stage == "stageC" and "a4_wy" in arms, "length calibration outside the development protocol")
        _match(report["length_calibrated_copy_gen"], dict(
            diagnostic_only=True, reader_sha256=report["length_calibrated_copy_reader_sha256"]), "calibrated reader")
    metrics, outcomes, gold_requests = {}, {}, defaultdict(set)
    panel_count = len(groups)
    for arm, run in report["arms"].items():
        _check_steps(arm, run, s)
        if arm in _CLAMPS:
            _check(run["final"]["sha256"] == report["arms"]["a2_gdn"]["final"]["sha256"],
                   "clamp used different GDN weights")
        metrics[arm], outcomes[arm] = {}, {}
        for ck in ("final", "best"):
            requested_ck = ck in checkpoints and (ck == "final" or arm not in _CLAMPS)
            for name, n in counts.items():
                key = ("best_" if ck == "best" else "") + name
                if not n or not requested_ck:
                    _check(key not in run, f"{arm} unexpected panel {key}")
                    continue
                panel = run[key]
                label = f"{path.name}/{arm}/{key}"
                digest = run[ck]["sha256"]
                _check(_valid_sha(digest), f"{label} invalid checkpoint hash")
                rows = groups.pop((arm, ck, name), [])
                rows.sort(key=lambda r: r["index"])
                _check([r["index"] for r in rows] == list(range(n)), f"{label} wrong row indices")
                _check(all(r["checkpoint_sha256"] == digest for r in rows), f"{label} row hash mismatch")
                _match(panel, {"checkpoint": ck, "checkpoint_sha256": digest, "seq_len": rows[0]["seq_len"],
                               "n_pairs" if name.startswith("eval") else "n_quartets": n}, label)
                _check(panel.get("diagnostic_only", False) is (ck == "best"), f"{label} wrong checkpoint role")
                n_remote = _remote_pages(rows[0]["seq_len"], report["reader_settings"])
                values, observations = _aggregate(rows, panel, label, n_remote)
                if calibrated and (arm, ck) == ("a4_wy", "final"):
                    _check_calibrated(rows, report["length_calibrated_copy_gen"][key])
                if ck == "final":
                    length = name.split("_")[-1]
                    if arm == "a4_wy" and s["reader_diagnostics"]:
                        gold_requests[length].update(_gold_requests(rows))
                    metrics[arm].setdefault(length, {}).update(values)
                    outcomes[arm].setdefault(length, {}).update({
                        k: [r[k] for r in observations] for k in (
                            "route_paired", "route_unrelated_ctrl", "route_unrelated_rev", "route_joint4",
                            "crossed_both_targets_quartet", "crossed_all3_quartet",
                            "copy_gen_joint4", "copy_gen_crossed_all3_quartet",
                            "frozen_gen_joint4", "frozen_gen_crossed_all3_quartet") if k in observations[0]})
    _check(not groups, f"unexpected ledger groups: {list(groups)}")
    return _Verified(report, docs, metrics, outcomes, panel_count, gold_requests)


def _verify(path, stage):
    try:
        return _read(Path(path), stage)
    except (OSError, EOFError, KeyError, IndexError, TypeError, ValueError, zlib.error) as exc:
        raise AssertionError(f"{path} invalid report or ledger: {exc}") from exc


def verify_report(path, stage="stageC"):
    """Return the seed report after validating all primary and diagnostic panels."""
    return _verify(path, stage).report


def _reference_docs(directory):
    docs = set()
    for path in Path(directory).rglob("*.jsonl*"):
        if path.name.endswith(".jsonl.gz"):
            data = gzip.decompress(path.read_bytes())
        elif path.name.endswith(".jsonl"):
            data = path.read_bytes()
        else:
            continue
        for line in data.splitlines():
            docs.add(json.loads(line)["prefix_sha256"])
    _check(docs and all(map(_valid_sha, docs)), "no valid s81 reference ledgers")
    return docs


@lru_cache(maxsize=None)
def _critical(n):
    if n == 5:
        return 2.776445
    if n == 3:
        return 4.302652729696142
    from scipy.stats import t
    return float(t.ppf(.975, n - 1))


def _stats(values):
    # A missing conditional denominator must never silently drop a seed.
    if None in values:
        return dict(n=len(values), mean=None, std=None, min=None, max=None, ci95=[None, None])
    n, mean = len(values), fmean(values)
    std = statistics.stdev(values) if n > 1 else None
    ci = [None, None]
    if std is not None:
        radius = _critical(n) * std / math.sqrt(n)
        ci = [mean - radius, mean + radius]
    return dict(n=n, mean=mean, std=std, min=min(values), max=max(values), ci95=ci)


def _summaries(verified):
    """Use independent seeds for uncertainty, whole documents for discordances."""
    stats, differences, discordances = {}, {}, {}
    arms = sorted(set().union(*(v.metrics for v in verified.values())))
    for arm in arms:
        stats[arm] = {}
        for length in _LENGTHS:
            cells = [v.metrics.get(arm, {}).get(length, {}) for v in verified.values()]
            stats[arm][length] = {k: _stats([c.get(k) for c in cells])
                                  for k in sorted(set().union(*cells))}
    for arm in _COMPARISONS:
        if arm not in arms or "a4_wy" not in arms:
            continue
        differences[arm], discordances[arm] = {}, {}
        for length in _LENGTHS:
            differences[arm][length], discordances[arm][length] = {}, {}
            for k in stats["a4_wy"][length]:
                if k not in stats[arm][length]:
                    continue
                delta, counts = {}, {}
                for seed, v in verified.items():
                    a, b = [v.metrics.get(x, {}).get(length, {}).get(k) for x in ("a4_wy", arm)]
                    delta[seed] = a-b if a is not None and b is not None else None
                    x, y = [v.outcomes.get(x, {}).get(length, {}).get(k) for x in ("a4_wy", arm)]
                    if x is not None and y is not None:
                        both = sum(i and j for i, j in zip(x, y, strict=True))
                        counts[seed] = dict(n_both_pass=both, n_a4_only=sum(x)-both,
                                            n_other_only=sum(y)-both, n_both_fail=len(x)-sum(x)-sum(y)+both)
                differences[arm][length][k] = dict(_stats(list(delta.values())), per_seed=delta)
                if counts:
                    totals = {key: sum(c[key] for c in counts.values()) for key in next(iter(counts.values()))}
                    discordances[arm][length][k] = dict(totals, per_seed=counts)
    return stats, differences, discordances


def _finite(value, lo=-math.inf, hi=math.inf):
    return type(value) in (float, int) and math.isfinite(value) and lo <= value <= hi


def _valid_training_history(history, steps):
    if not isinstance(history, list) or len(history) != steps:
        return False
    # LambdaLR applies index zero before the first update. Sparsity uses
    # the one-based optimizer step and has its own warmup and linear ramp.
    recipe = _LOCKED_TRAINING
    warm = recipe["lr_warmup_steps"]
    for step, row in enumerate(history, 1):
        if not (isinstance(row, dict) and type(row.get("step")) is int and row["step"] == step
                and all(_finite(row.get(k)) for k in ("grad_norm", "loss", "ce", "lr", "lambda_sparse"))):
            return False
        if step <= warm:
            factor = step / warm
        else:
            progress = (step - 1 - warm) / max(1, steps - warm)
            factor = .1 + .45 * (1 + math.cos(math.pi * progress))
        ramp = (step - recipe["sparse_warmup_steps"]) / recipe["sparse_ramp_steps"]
        sparse = recipe["lambda_sparse"] * min(1., max(0., ramp))
        if abs(row["lr"] - factor * recipe["lr"]) > 1e-9 or abs(row["lambda_sparse"] - sparse) > 1e-9:
            return False
    return True


def _valid_gamma(gamma):
    if not isinstance(gamma, dict):
        return False
    ordered = [gamma.get(k) for k in ("min", "q05", "q25", "q50", "q75", "q95", "max")]
    return (all(_finite(x, 0, 1) for x in ordered) and ordered == sorted(ordered)
            and _finite(gamma.get("mean"), gamma["min"], gamma["max"])
            and _finite(gamma.get("sat_one_frac"), 0, 1))


def _valid_decay_history(history):
    return (isinstance(history, list) and all(_valid_gamma(row) for row in history)
            and [row.get("step") for row in history] == [50, 250, 500, 750, 1000, 1200])


def _valid_distribution(stats, samples, bound):
    if not (isinstance(stats, dict) and type(stats.get("n")) is int and stats["n"] == samples):
        return False
    ordered = [stats.get(k) for k in ("min", "q10", "median", "q90", "max")]
    if not (all(_finite(x, 0, bound) for x in ordered) and ordered == sorted(ordered)
            and _finite(stats.get("mean"), 0, bound)):
        return False
    # A floating-point mean of identical samples can round just outside their range.
    tolerance = 1e-12 * max(1, stats["max"])
    return stats["min"] - tolerance <= stats["mean"] <= stats["max"] + tolerance


def _valid_decay_panel(arm, name, panel):
    telemetry = panel.get("gdn_decay_telemetry")
    if not (isinstance(telemetry, dict) and _valid_gamma(telemetry.get("gamma"))
            and isinstance(telemetry.get("intervals"), dict)):
        return False
    gamma = telemetry["gamma"]
    if arm == "a2_gdn_clamp_one" and gamma["min"] < 1 - 1e-6:
        return False
    if arm == "a2_gdn_clamp_init":
        sig95 = 1.0 / (1.0 + math.exp(-9.5))
        if not (abs(gamma["mean"] - sig95) < 1e-5 and gamma["max"] < 1.0 - 1e-5
                and gamma["max"] - gamma["min"] < 1e-5):
            return False
    required = ["init_to_query", "directive_to_query", "filler_post_dir"]
    if name.removeprefix("best_").startswith("crossed"):
        required.append("upd1_to_upd2")
        samples = 4 * panel["n_quartets"]
    else:
        samples = 2 * panel["n_pairs"]
    for interval in required:
        data = telemetry["intervals"].get(interval)
        if not isinstance(data, dict):
            return False
        d, r = data.get("D"), data.get("R")
        if not (_valid_distribution(d, samples, math.inf) and _valid_distribution(r, samples, 1)
                and abs(r["min"] - math.exp(-d["max"])) <= 1e-9
                and abs(r["max"] - math.exp(-d["min"])) <= 1e-9
                and r["median"] >= math.exp(-d["median"]) - 1e-12
                and r["mean"] >= math.exp(-d["mean"]) - 1e-12):
            return False
    return True


def _reader_totals(rows):
    n = len(rows)
    wrong = Counter(r["first_wrong_digit"] for r in rows if not r["forced_gold_exact"])
    errors = sum(wrong.values())
    totals = dict(n=n, errors=errors, forced_gold_accuracy=1 - errors / n if n else None,
                  first_wrong_digit={str(j): wrong[j] for j in range(1, 5)},
                  mean_digit_probs=[fmean(r["digit_probs"][i] for r in rows) if n else None for i in range(4)])
    for field in _MARGINS:
        totals["mean_" + field] = fmean(r[field] for r in rows) if n else None
    return totals


def _valid_reader(summary, expected, length, n_remote):
    if not isinstance(summary, dict) or summary.get("seq_len") != length:
        return False
    requests = summary.get("requests")
    if not isinstance(requests, list) or not requests or len(requests) != len(expected):
        return False
    observed = set()
    for r in requests:
        if not (isinstance(r, dict) and _tokens(r.get("answer_ids")) and _tokens(r.get("generated_ids"))
                and _valid_sha(r.get("prefix_sha256")) and isinstance(r.get("entity"), str)
                and _valid_page(r.get("gold_page"), n_remote)
                and isinstance(r.get("digit_probs"), list) and len(r["digit_probs"]) == 4
                and all(_finite(p, 0, 1) for p in r["digit_probs"])
                and all(_finite(r.get(k)) for k in _MARGINS)):
            return False
        wrong = next((i for i, (a, b) in enumerate(zip(r["answer_ids"], r["generated_ids"]), 1) if a != b), None)
        if not _settings_match(r, {"forced_gold_exact": wrong is None, "first_wrong_digit": wrong}):
            return False
        observed.add((r["prefix_sha256"], r["entity"], r["gold_page"], tuple(r["answer_ids"])))
    if observed != expected:
        return False
    totals = _reader_totals(requests)
    if length == 16384:
        totals["page_108"] = {"<108": _reader_totals([r for r in requests if r["gold_page"] < 108]),
                              ">=108": _reader_totals([r for r in requests if r["gold_page"] >= 108])}
    try:
        _match(summary, totals, "reader_diagnostics")
    except AssertionError:
        return False
    return True


def _diagnostics(seed, verified):
    report = verified.report
    arms, settings = report["arms"], report["settings"]
    wy = arms.get("a4_wy", {})
    checks = {
        f"s{seed}.training_history": _valid_training_history(wy.get("train"), settings["steps"]),
        f"s{seed}.writes_active": all(_finite(wy.get(k, {}).get("mean_alpha"), .0005, 1)
                                      for k in ("final", "eval_4k", "eval_16k")),
        f"s{seed}.decay_history": _valid_decay_history(arms.get("a2_gdn", {}).get("decay_history", [])),
    }
    for arm, override in (("a2_gdn_clamp_one", "one"), ("a2_gdn_clamp_init", "init_bias")):
        checks[f"s{seed}.{arm}.decay_override"] = arms.get(arm, {}).get("decay_override") == override
    for arm in ("a2_gdn", *sorted(_CLAMPS)):
        run = arms.get(arm, {})
        panels = list(_PANELS)
        if arm == "a2_gdn" and "best" in settings["eval_checkpoints"]:
            panels.extend("best_" + name for name in _PANELS)
        for name in panels:
            checks[f"s{seed}.{arm}.{name}.decay"] = _valid_decay_panel(arm, name, run.get(name, {}))
    readers = report.get("reader_diagnostics")
    for label, length in zip(_LENGTHS, (settings["seq_len"], 16384)):
        checks[f"s{seed}.{label}.reader"] = isinstance(readers, dict) and _valid_reader(
            readers.get(label), (verified.gold_requests or {}).get(label, set()), length,
            _remote_pages(length, report["reader_settings"]))
    return checks


def _integrity(stage, verified, confirmation_manifest=None):
    checks = dict(expected_seeds=set(verified) == set(_SEEDS[stage]))
    implementation = _implementation_sha256()
    common = ["model_weight_sha256"]
    if stage == "stageD":
        common.append("confirmation_manifest_sha256")
        checks["confirmation_manifest_verified"] = False
        if confirmation_manifest is not None:
            frozen, digest = _load_confirmation(confirmation_manifest)
            for seed, v in verified.items():
                _check(v.report.get("confirmation_manifest_sha256") == digest,
                       f"seed {seed} confirmation manifest SHA-256 mismatch")
                _match_confirmation(frozen, seed, v.report)
            checks["confirmation_manifest_verified"] = True
    for field in common:
        values = [v.report.get(field) for v in verified.values()]
        checks[field] = all(map(_valid_sha, values)) and len(set(values)) == 1
    for seed, v in verified.items():
        report = v.report
        s, arms = report["settings"], report["arms"]
        checks[f"s{seed}.protocol"] = _protocol_matches(report, stage, seed)
        checks[f"s{seed}.cache_key"] = _cache_matches(report, s)
        ns = report["namespace_seeds"]
        for field, namespace in (("cache", "cache"), ("validation_cache", "validation")):
            expected = random.Random(ns[namespace]).getrandbits(63)
            checks[f"s{seed}.{field}.seed"] = _settings_match(report.get(field), {"seed": expected})
        checks[f"s{seed}.reader_settings"] = _settings_match(
            report.get("reader_settings"), {"page_size": 64, "local_window": 512})
        checks[f"s{seed}.manifest"] = all(_valid_sha(report.get(k)) for k in (
            "train_manifest_sha256", "shared_init_sha256", "copy_reader_sha256"))
        checks[f"s{seed}.production_model"] = (
            isinstance(s.get("model_path"), str) and s["model_path"] not in ("", "tiny")
            and report.get("production_model") is True
            and report.get("backbone_frozen") is True)
        checks[f"s{seed}.implementation"] = report.get("implementation_sha256") == implementation
        checks[f"s{seed}.copy_reader"] = (
            report.get("copy_reader_lengths") == [4096] * 60 and
            report["copy_reader_sha256"] == report["copy_reader_sha256_before_eval"]
            == report["copy_reader_sha256_after_eval"])
        checks[f"s{seed}.frozen_projections_immutable"] = all(
            arms[a].get("frozen_projections_immutable") is True for a in s["arms"])
        checks[f"s{seed}.prefix_kv_immutable"] = (
            report["prefix_kv_immutable"] is True and
            all(p["prefix_kv_immutable"] is True for run in arms.values() for name, p in run.items()
                if name.removeprefix("best_") in _PANELS))
        checks[f"s{seed}.gradients_finite"] = all(
            run.get("gradients_finite") is True for run in arms.values())
        checks.update(_diagnostics(seed, v))
        for length in _LENGTHS:
            for arm, metric, expected in (("c0_static", "route_paired", 0),
                                          ("query_blind", "route_joint4", 0),
                                          ("query_blind", "crossed_all3_quartet", 0),
                                          ("a4_wy", "route_zero", 0),
                                          ("a4_wy", "route_pred_exchange_rate", 1)):
                checks[f"s{seed}.{length}.{arm}.{metric}"] = (
                    v.metrics.get(arm, {}).get(length, {}).get(metric) == expected)
    return checks


def _verdict(checks):
    passed = all(checks.values())
    return dict(passed=passed, status="PASS" if passed else "FAIL", checks=checks)


def _decision(stage, stats, diffs, integrity):
    def cell(table, length, key, arm="a4_wy"):
        return table.get(arm, {}).get(length, {}).get(key, {})

    def lower(entry):
        return entry.get("ci95", [None])[0]

    def meets(x, bound, *, strict=False):
        return x is not None and (x > bound if strict else x >= bound)

    routing, generation, superiority, noninferiority = {}, {}, {}, {}
    strongest = {}
    for length in _LENGTHS:
        for key, (mean, minimum, lcb) in _FLOORS.items():
            entry = cell(stats, length, key)
            tag = length + "." + key
            routing[tag + ".every_seed"] = meets(entry.get("min"), minimum)
            if stage == "stageC" or lcb is not None:
                routing[tag + ".mean"] = meets(entry.get("mean"), mean)
            if stage == "stageD" and lcb is not None:
                routing[tag + ".lcb95"] = meets(lower(entry), lcb, strict=True)
        if stage == "stageC":
            continue

        for key, floor in zip(("copy_gen_joint4", "copy_gen_crossed_all3_quartet", _RETAIN),
                              (.85, .80, .85) if length == "4k" else (.70, .65, .85)):
            generation[length + "." + key] = meets(cell(stats, length, key).get("mean"), floor)

        # Select by mean target paired routing at this length, never per seed.
        # Require the paired lower bound against every tied leader.
        means = {arm: cell(stats, length, "route_paired", arm).get("mean") for arm in _RECURRENT}
        leaders = [] if None in means.values() else [a for a, x in means.items() if x == max(means.values())]
        strongest[length] = leaders
        superiority[length + ".matched_recurrent"] = bool(leaders)
        preserved = bool(leaders) and all(
            v for k, v in routing.items() if k.startswith(length + ".route_unrelated_"))
        for arm in leaders:
            difference = cell(diffs, length, "route_paired", arm)
            superiority[f"{length}.{arm}.mean"] = meets(difference.get("mean"), .05)
            superiority[f"{length}.{arm}.lcb95"] = meets(lower(difference), 0, strict=True)
            for metric in ("route_unrelated_ctrl", "route_unrelated_rev"):
                ok = meets(lower(cell(diffs, length, metric, arm)), -.02, strict=True)
                superiority[f"{length}.{arm}.{metric}.lcb95"] = ok
                preserved = preserved and ok
        superiority[length + ".unrelated_preserved"] = preserved
        for metric in ("route_joint4", "crossed_all3_quartet"):
            entry = cell(diffs, length, metric, "a2_gdn")
            noninferiority[length + "." + metric] = meets(lower(entry), -.03, strict=True)
    if stage == "stageC":
        return {"stageC": _verdict({**integrity, **routing})}
    return {
        "D1": _verdict({**integrity, **routing}),
        "D2": _verdict({**integrity, **generation}),
        "D3": dict(_verdict({**integrity, **superiority, **noninferiority}),
                   best_recurrent=strongest, superiority=_verdict(superiority),
                   noninferiority=_verdict(noninferiority)),
    }


def evaluate(stage, jsons, reference_s81_dir=None, confirmation_manifest=None):
    """Verify reports, enforce disjoint documents and apply the prospective gates."""
    if confirmation_manifest is not None:
        _check(stage == "stageD", "a confirmation manifest applies only to Stage D")
    reference = _reference_docs(reference_s81_dir) if reference_s81_dir is not None else set()
    verified, seen = {}, set()
    for path in jsons:
        v = _verify(path, stage)
        seed = v.report["settings"]["seed"]
        _check(type(seed) is int and seed not in verified, f"invalid or duplicate seed {seed}")
        _check(seen.isdisjoint(v.docs), f"document overlap across seeds at seed {seed}")
        _check(reference.isdisjoint(v.docs), f"document overlap with s81 at seed {seed}")
        seen.update(v.docs)
        verified[seed] = v
    _check(verified, "no seed reports")
    verified = dict(sorted(verified.items()))
    integrity = _integrity(stage, verified, confirmation_manifest)
    stats, diffs, discordances = _summaries(verified)
    gates = _decision(stage, stats, diffs, integrity)
    verification = dict(passed=True, unique_documents=len(seen), document_overlap=0,
                        s81_reference_documents=len(reference) if reference_s81_dir is not None else None,
                        panels=sum(v.panel_count for v in verified.values()),
                        examples=sum(v.report["example_count"] for v in verified.values()))
    return dict(stage=stage, seeds=list(verified), verification=verification,
                per_seed={seed: v.metrics for seed, v in verified.items()}, statistics=stats,
                paired_difference_direction="a4_wy minus comparator",
                paired_differences=diffs, discordances=discordances, gates=gates)


def _markdown(summary):
    def pct(x):
        return "—" if x is None else f"{x:.2%}"

    verify = summary["verification"]
    print(f"## {summary['stage']} · final checkpoints")
    print(f"Verified {verify['examples']} rows across {verify['panels']} panels "
          f"and {verify['unique_documents']} distinct documents.\n")
    print("| Length | A4-WY endpoint | " + " | ".join(map(str, summary["seeds"])) + " | Mean | SD | 95% CI |")
    print("|---" * (5 + len(summary["seeds"])) + "|")
    for length, entries in summary["statistics"].get("a4_wy", {}).items():
        for key in (*_FLOORS, "copy_gen_joint4", "copy_gen_crossed_all3_quartet",
                    "frozen_gen_joint4", "frozen_gen_crossed_all3_quartet"):
            if key in entries:
                e = entries[key]
                values = [pct(row.get("a4_wy", {}).get(length, {}).get(key))
                          for row in summary["per_seed"].values()]
                print("| " + " | ".join([length, key, *values, pct(e["mean"]), pct(e["std"]),
                                          " to ".join(map(pct, e["ci95"]))]) + " |")
    print("\n| Gate | Decision | Failed checks |\n|---|---|---|")
    for name, gate in summary["gates"].items():
        failed = sum(not passed for passed in gate["checks"].values())
        print(f"| {name} | {gate['status']} | {failed} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("stageC", "stageD"))
    mode.add_argument("--freeze-stageD", action="store_true", help="verify and freeze five checkpoint directories")
    ap.add_argument("--ckpt-dirs", type=Path, nargs=5)
    ap.add_argument("--stageC-summary", type=Path)
    ap.add_argument("--audit-authorization", type=Path, help="independent JSON record with audit path, hash and verdict")
    ap.add_argument("--confirmation-manifest", type=Path)
    ap.add_argument("--strict-exit", action="store_true", help="exit 2 after reporting any failed gate")
    ap.add_argument("--jsons", type=Path, nargs="+")
    ap.add_argument("--reference-s81-dir", type=Path)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args(argv)
    if args.freeze_stageD:
        if not (args.ckpt_dirs and args.stageC_summary and args.audit_authorization):
            ap.error("--freeze-stageD requires --ckpt-dirs, --stageC-summary and --audit-authorization")
        if args.jsons or args.confirmation_manifest or args.reference_s81_dir:
            ap.error("report evaluation arguments cannot be used when freezing")
        return build_confirmation_manifest(args.ckpt_dirs, args.stageC_summary, args.audit_authorization,
                                           args.out_json or Path("stageD_confirmation_manifest.json"))
    if not args.jsons or args.ckpt_dirs or args.stageC_summary or args.audit_authorization:
        ap.error("--stage requires --jsons and cannot take freeze inputs")
    if args.confirmation_manifest is not None and (args.stage != "stageD" or
            (args.out_json and args.out_json.resolve() == args.confirmation_manifest.resolve())):
        ap.error("--confirmation-manifest requires Stage D and a separate output path")
    if args.out_json is not None and args.out_json.resolve() in (
        p.resolve() for src in args.jsons for p in (src, src.with_name(src.stem + "_examples.jsonl.gz"))
    ):
        ap.error("--out-json cannot overwrite an input report or ledger")
    summary = evaluate(args.stage, args.jsons, args.reference_s81_dir, args.confirmation_manifest)
    _markdown(summary)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if args.strict_exit and not all(gate["passed"] for gate in summary["gates"].values()):
        raise SystemExit(2)
    return summary


if __name__ == "__main__":
    main()
