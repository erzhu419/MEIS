"""Read-only MEIS Stage D training inventory check for commit 891c20794863a668f4d4aaaaadee9a11427fe74b.

Python 3.10+, standard library. Run from the MEIS root or specify --repo.
With only the repository, checks five pinned training reports and prints the
expected five train_manifest.json digests. To verify local checkpoint bytes,
add --ckpt-dirs DIR91 DIR92 DIR93 DIR94 DIR95, in that order. All five
directories must be available together. No weights are deserialized.
No test examples, network access, model calls, writes, or unlock mechanism.
This check supplements the independent audit and tensor verification.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import fmean

PINS = {
    91: "956f6d43a3ee22b17bf1b819446235917093e029afc20e6596d686e3e626ab1a",
    92: "9333a2c92d115cfb3b0320e0e0a31b0e1f2d25605ebcda300fd9c3ae189154f5",
    93: "a4696fc9c1729876734321bc08e8703225a871d4d2b76b49a2297f0be3aa50a4",
    94: "2b1c27fc25a8975efc0ad30fdc4b6a23b4087603bb39fb1eef4ac09b948bac83",
    95: "3d3fc40437601fc87604a8ca6562d9b7c50d9f6b75bd27d876e6a6c1956e2cd5",
}
C_SHA = "c413abb36684b5fc9d3214010216bf4e180ad408565693611e18a1f60e7e9cc4"
ARMS = ["a4_wy", "a4_innov", "a2_gdn", "a3_residual", "slot_memory", "query_blind", "c0_static"]


def check(condition, label):
    if not condition:
        raise ValueError(str(label))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def verify_steps(arm, a, draws):
    h = a["train"]
    check(len(h) == 1200 and a["gradients_finite"] and a["frozen_projections_immutable"], arm)
    check(a["final"]["step"] == 1200 and a["final"]["sha256"] == a["validation"][-1]["sha256"], arm)
    for t, x in enumerate(h, 1):
        label = (arm, t)
        check(x["step"] == t and all(math.isfinite(v) for v in x.values()), label)
        factor = t/50 if t <= 50 else .1 + .45*(1 + math.cos(math.pi*(t-51)/1150))
        sw = 0. if arm == "c0_static" else .12*min(1., max(0., (t-150)/450))
        check(abs(x["lr"] - .001*factor) < 1e-10 and abs(x["lambda_sparse"]-sw) < 1e-10, label)
        check(abs(x["loss"]-x["ce"]-x["qdiv"]-x["sp_loss"]) < 2e-6, label)
        check(abs(x["ma100_ce"]-fmean(r["ce"] for r in h[max(0,t-100):t])) < 1e-10, label)
        check(x["n_crossed"] == sum(i >= 400 for i in draws[2*t-2:2*t]), label)


def verify_report(repo, seed, physical):
    raw = (repo / f"remapkv/runs/regime2_stageD/s{seed}/stageD_train_s{seed}.json").read_bytes()
    check(sha(raw) == PINS[seed], (seed, "wrong pinned report"))
    d = json.loads(raw)
    t = d["training_settings"]
    check(t["seed"] == seed and t["preset"] == "stageD_train" and t["mode"] == "train"
          and t["split"] == "dev" and t["steps"] == 1200 and t["arms"] == ARMS
          and t["phase"] == "stageD_test" and t["eval_checkpoints"] == "final", seed)
    check(all(t[k] == d["settings"][k] for k in t), "configuration disagreement")
    check(d["example_count"] == 0 and not d["doc_hashes"] and d["examples_sha256"] == sha(b"")
          and d["settings"]["unlock_sealed_test"] is False and d["settings"]["confirmation_manifest"] is None
          and all(t[k] == 0 for k in ("eval_pairs", "crossed_pairs", "eval_16k_pairs", "crossed_16k_pairs")),
          "expected training only")
    for folder, hashes in (("", d["frozen_files_sha256"]), ("remapkv/regime2", d["implementation_sha256"])):
        check(len(hashes) == 5, "source inventory")
        for name, value in hashes.items():
            check(sha((repo / folder / name).read_bytes()) == value, (seed, name))
    for name, value in d["namespace_seeds"].items():
        key = f"kvbind_v1/stageD_test/{seed}/{name}".encode()
        check(value == (int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1), name)
    for name, ns, split, sizes in (("cache", "cache", "train", (400,400)),
                                    ("validation_cache", "validation", "dev", (16,8))):
        expected = random.Random(d["namespace_seeds"][ns]).getrandbits(63)
        check(d[name] == dict(split=split, seed=expected, exchangeable=sizes[0], crossed=sizes[1]), name)
    check(digest(d["cache_key"]) == d["cache_key_sha256"], "cache key")
    check(d["copy_reader_lengths"] == [4096]*60, "reader length")
    rng = random.Random(d["namespace_seeds"]["train_order"])
    draws = []
    for _ in range(3):
        ids = list(range(800))
        rng.shuffle(ids)
        draws.extend(ids)
    check(digest([(i//2+1,j) for i,j in enumerate(draws)]) == d["presentation_order_sha256"], "order")
    inventory = {}
    for name in ("shared_init", "copy_reader"):
        entry = d["artifacts"][name]
        check(entry["file"] == name+".pt" and entry["sha256"] == d[name+"_sha256"]
              and entry["file_sha256"] == d[name+"_file_sha256"], name)
        inventory[entry["file"]] = entry["file_sha256"]
    for name in ARMS:
        a = d["arms"][name]
        verify_steps(name, a, draws)
        check(a["shared_init_sha256"] == d["shared_init_sha256"]
              and a["presentation_order_sha256"] == d["presentation_order_sha256"], name)
        entry = a["final"]
        check(entry["file"] == f"arm_{name}_final.pt", name)
        inventory[entry["file"]] = entry["file_sha256"]
    # The train-only runner adds doc_hashes and subsequent fields after saving
    # the last training manifest. The exact prefix therefore predicts its bytes.
    head, marker, _ = raw.partition(b',\n  "doc_hashes":')
    check(marker and len(inventory) == 9, "unexpected serialization")
    expected_manifest = head+b"\n}\n"
    if physical is not None:
        check((physical/"train_manifest.json").read_bytes() == expected_manifest, (seed, "training provenance"))
        for name, value in inventory.items():
            check(sha((physical/name).read_bytes()) == value, (seed, name))
    wy = d["arms"]["a4_wy"]
    peak = max(x["mean_alpha"] for x in wy["train"][49:400])
    first = next((x["step"] for x in wy["train"] if x["ma100_ce"] < 2), None)
    print(f"s{seed} expected training manifest SHA-256 {sha(expected_manifest)}")
    print(f"  WY validation J4 {wy['final']['val_joint4']:.2%}, X3 {wy['final']['val_crossed_all3']:.2%}, "
          f"first moving CE below 2 {first}, peak minibatch admission over steps 50-400 {peak:.5f}")
    return inventory, d["model_weight_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--ckpt-dirs", type=Path, nargs=5, help="physical directories for seeds 91 through 95")
    args = parser.parse_args()
    check(sha((args.repo/"remapkv/runs/regime2_stageC/stageC_gates_summary.json").read_bytes()) == C_SHA,
          "expected the committed Stage C summary")
    inventories, models = [], set()
    for seed in PINS:
        fs, m = verify_report(args.repo, seed, args.ckpt_dirs[seed-91] if args.ckpt_dirs else None)
        inventories.append(fs)
        models.add(m)
    check(len(models) == 1, "model identity")
    check(all(len({inv[k] for inv in inventories}) == 5 for k in inventories[0]), "duplicate checkpoint")
    print("Checked all 42,000 training steps across 35 runs.")
    print("All five physical manifests and 45 file hashes match." if args.ckpt_dirs
          else "Physical manifests and checkpoints were not checked.")
    print("No tensor-level audit or test authorization is issued by this script.")


if __name__ == "__main__":
    main()
