PASS_P0_ZERO

# Independent Tier-L Pre-Stage-D Freeze Audit

**Option A — Strict unmodified freeze of seeds 91–95**

| Audit field | Result |
|---|---|
| Audit date | 2026-12-29 |
| Repository HEAD | `891c20794863a668f4d4aaaaadee9a11427fe74b` |
| P0 blockers | **0** |
| Unresolved P1 findings affecting validity, fairness or isolation | **0** |
| Stage C continuation | **PASS — 169/169** |
| Stage D Phase-1 inventory | **PASS — 45/45 artifacts** |
| Sealed test exposure identified | **ZERO** |
| Regression tests | **PASS — 32/32** |
| Workspace modifications | **NONE** |

The audited inventory satisfies the Turn-13 §6.4 pre-unlock requirements within the requested scope. Option A preserves all five preregistered seeds, including the genuine `s91` optimization failure.

**The sealed test remains locked.** No confirmation manifest was created, no checkpoint was modified, and no sealed evaluation was performed during this audit.

---

## 1. Verification Matrix

### 1.1 Frozen assets and code integrity

| Verification | Expected | Observed | Result |
|---|---:|---:|---|
| `remapkv/core.py` | Exact SHA-256 | Exact match | PASS |
| `remapkv/phase2_benchmark.py` | Exact SHA-256 | Exact match | PASS |
| `remapkv/regime2/rope_adapter.py` | Exact SHA-256 | Exact match | PASS |
| `remapkv/regime2/stage0a_benchmark.py` | Exact SHA-256 | Exact match | PASS |
| `remapkv/regime2/stage0a_runner.py` | Exact SHA-256 | Exact match | PASS |
| `git diff --name-only -- remapkv` | Empty | Empty | PASS |
| Staged changes under `remapkv` | Empty | Empty | PASS |
| Production implementation against `d64ed1c` | Unchanged | Unchanged | PASS |
| Five implementation hashes against five Stage D manifests | 25/25 | 25/25 | PASS |

The checkpoint directories and some generated ledgers are untracked Git artifacts. Their integrity was independently established through physical hashing and reconciliation with the committed training reports.

### 1.2 Stage C continuation gate

The requested gate command completed successfully with exit code `0`.

| Verification | Observed | Result |
|---|---:|---|
| Gate status | `PASS` | PASS |
| Checks passed | 169/169 | PASS |
| Failed checks | 0 | PASS |
| Primary seeds | 82, 83, 84 | PASS |
| Primary ledger rows | 13,824 | PASS |
| Primary panels | 192 | PASS |
| Distinct primary documents | 864 | PASS |
| Distinct s81 reference documents | 288 | PASS |
| Cross-seed document overlap | 0 | PASS |
| Document overlap against s81 | 0 | PASS |
| Regenerated summary equality | Byte-for-byte identical | PASS |

The recomputed `stageC_gates_summary.json` matched the archived file exactly, including its serialized representation.

### 1.3 All ten Stage C ledgers

I independently invoked `verify_report(path, "stageC")` on every report, including all seven Mechanism Pack reports.

| Report | Rows | Unique documents | Verification |
|---|---:|---:|---|
| `primary/s82` | 4,608 | 288 | PASS |
| `primary/s83` | 4,608 | 288 | PASS |
| `primary/s84` | 4,608 | 288 | PASS |
| `mech_additive/s82` | 576 | 288 | PASS |
| `mech_additive/s83` | 576 | 288 | PASS |
| `mech_additive/s84` | 576 | 288 | PASS |
| `mech_exch_only/s82` | 288 | 288 | PASS |
| `mech_exch_only/s83` | 288 | 288 | PASS |
| `mech_exch_only/s84` | 288 | 288 | PASS |
| `mech_length_reader/s82` | 288 | 288 | PASS |
| **Total** | **16,704** | **2,880** | **PASS** |

Additional independent checks established the following.

- All 16,704 ledger rows belong to `dev`.
- All compressed and decompressed ledger hashes match their reports.
- All ten physical training manifest hashes match their reports.
- All 2,880 document hashes are distinct across the ten ledgers.
- All ten ledgers are disjoint from the 288 s81 reference documents.
- Independent recalculation of the primary routing endpoints agrees with the archived results.

The Stage C continuation decision is reproducible.

### 1.4 Stage D Phase-1 inventory

Each requested artifact was physically loaded on CPU using `torch.load(..., weights_only=True, map_location="cpu")`. I independently recomputed the serialized file digest and canonical tensor digest.

I subsequently replayed the production gate's `_verify_artifact` implementation. Both verification methods returned identical results for all 45 artifacts.

| Seed | Final checkpoints | Copy reader | Shared initialization | Manifest | Locked settings | Result |
|---|---:|---:|---:|---|---|---|
| s91 | 7/7 | 1/1 | 1/1 | PASS | PASS | PASS |
| s92 | 7/7 | 1/1 | 1/1 | PASS | PASS | PASS |
| s93 | 7/7 | 1/1 | 1/1 | PASS | PASS | PASS |
| s94 | 7/7 | 1/1 | 1/1 | PASS | PASS | PASS |
| s95 | 7/7 | 1/1 | 1/1 | PASS | PASS | PASS |
| **Total** | **35/35** | **5/5** | **5/5** | **5/5** | **5/5** | **PASS** |

All seven preregistered arms were present in every seed.

| Primary arm | Final step | File hashes | Tensor hashes | Frozen projections |
|---|---:|---:|---:|---:|
| `a4_wy` | 1,200 | 5/5 | 5/5 | 5/5 |
| `a4_innov` | 1,200 | 5/5 | 5/5 | 5/5 |
| `a2_gdn` | 1,200 | 5/5 | 5/5 | 5/5 |
| `a3_residual` | 1,200 | 5/5 | 5/5 | 5/5 |
| `slot_memory` | 1,200 | 5/5 | 5/5 | 5/5 |
| `query_blind` | 1,200 | 5/5 | 5/5 | 5/5 |
| `c0_static` | 1,200 | 5/5 | 5/5 | 5/5 |

Every loaded checkpoint tensor was finite. The physical `W_ent.weight` and `W_addr.weight` tensors matched their corresponding shared initialization exactly.

As an additional integrity check, I loaded and verified the 26 separately stored diagnostic-best checkpoint files. All passed. These diagnostic files remain excluded from the primary inventory.

### 1.5 Training contract and comparator fairness

| Property | Required | Observed | Result |
|---|---|---|---|
| Preset | `stageD_train` | 5/5 | PASS |
| Locked training settings | Exact keys, types and values | 42/42 fields per seed | PASS |
| Primary arms | Seven prescribed arms | 35/35 | PASS |
| Training length | 4,096 | 5/5 | PASS |
| Training steps | 1,200 | 35/35 | PASS |
| Training cache | 800 documents | 5/5 | PASS |
| Training mixture | 400 exchangeable + 400 crossed | 5/5 | PASS |
| Validation mixture | 16 pairs + 8 crossed | 5/5 | PASS |
| Batch size | 2 | 5/5 | PASS |
| Copy-reader calibration | `[4096] * 60` | 5/5 | PASS |
| Evaluation checkpoint policy | `final` | 5/5 | PASS |
| `gradients_finite` | `True` | 35/35 | PASS |
| `frozen_projections_immutable` | `True` | 35/35 | PASS |
| Shared initialization within seed | Identical across all arms | 35/35 | PASS |
| Presentation order within seed | Identical across all arms | 35/35 | PASS |
| Cache utilization | Three complete passes | 35/35 | PASS |
| Recorded production backbone hash | Identical | 5/5 | PASS |
| Production backbone frozen | `True` | 5/5 | PASS |

I independently reconstructed the three shuffled cache permutations for each seed from its training-order namespace. All five reconstructed presentation hashes matched the manifests.

All **42,000 optimizer-step records** were checked for finite numerical values, step ordering, sparsity schedule and crossed-document counts. The static control's prescribed zero sparsity weight was preserved.

Each local `train_manifest.json` also reproduced byte-for-byte from the corresponding training report committed at HEAD. This provides an independent historical reference for the otherwise untracked checkpoint inventories.

### 1.6 Cross-seed uniqueness

| Digest family | Expected distinct | Observed distinct | Result |
|---|---:|---:|---|
| Training manifest SHA-256 | 5 | 5 | PASS |
| Shared initialization file SHA-256 | 5 | 5 | PASS |
| Shared initialization tensor SHA-256 | 5 | 5 | PASS |
| Copy-reader file SHA-256 | 5 | 5 | PASS |
| Copy-reader tensor SHA-256 | 5 | 5 | PASS |
| Final primary checkpoint file SHA-256 | 35 | 35 | PASS |
| Final primary checkpoint tensor SHA-256 | 35 | 35 | PASS |
| All requested artifact file SHA-256 | 45 | 45 | PASS |
| All requested artifact tensor SHA-256 | 45 | 45 | PASS |
| Presentation-order SHA-256 | 5 | 5 | PASS |
| Recorded backbone SHA-256 | 1 | 1 | PASS |

There is no evidence of duplicated seed inventories, substituted primary checkpoints or reused readers.

### 1.7 Sealed split isolation

| Seed | Mode | Split | Unlock flag | Examples | `doc_hashes` | Decompressed ledger |
|---|---|---|---|---:|---|---:|
| s91 | `train` | `dev` | `false` | 0 | `{}` | 0 bytes |
| s92 | `train` | `dev` | `false` | 0 | `{}` | 0 bytes |
| s93 | `train` | `dev` | `false` | 0 | `{}` | 0 bytes |
| s94 | `train` | `dev` | `false` | 0 | `{}` | 0 bytes |
| s95 | `train` | `dev` | `false` | 0 | `{}` | 0 bytes |

All four evaluation-panel counts were zero for every seed. Each report recorded `confirmation_manifest == null`.

The complete recursive Stage D inventory contained exactly:

| Artifact class | Count |
|---|---:|
| Training reports | 5 |
| Training manifests | 5 |
| Empty compressed ledgers | 5 |
| Final primary checkpoints | 35 |
| Copy readers | 5 |
| Shared initializations | 5 |
| Separately stored diagnostic-best checkpoints | 26 |
| **Total files** | **86** |
| Unexpected files | **0** |
| Symbolic links | **0** |
| Sealed evaluation rows | **0** |

The `phase="stageD_test"` value appearing in training metadata is the prescribed shared RNG namespace. The runner explicitly assigns `stageD_train` to `split="dev"`, generates training and validation caches from `train` and `dev`, and bypasses evaluation in training-only mode.

Relevant implementation references:

- [Preset and namespace definitions](remapkv/regime2/kvbind_runner.py#L92-L117)
- [Training and validation split construction](remapkv/regime2/kvbind_runner.py#L419-L446)
- [Sealed confirmation checks](remapkv/regime2/kvbind_runner.py#L1246-L1278)
- [Training-only dispatch](remapkv/regime2/kvbind_runner.py#L1331-L1364)

**Finding: zero sealed test exposure identified in the retained artifacts and inspected execution path.** A filesystem audit cannot establish the absence of hypothetical unrecorded historical activity outside its scope.

### 1.8 Regression tests

```text
................................                                         [100%]
32 passed in 31.83s
```

Exit code `0`.

The test suite ran with a read-only host filesystem and private, temporary memory-backed storage for pytest fixtures and caches. No persistent workspace changes were made.

---

## 2. Disclosed Pre-Freeze Observations

### 2.1 Genuine s91 optimization saddle

The archived development observations agree with the physical training manifests and committed training reports.

| Seed | WY val CE | WY J4 | Innov val CE | Innov J4 | GDN J4 |
|---|---:|---:|---:|---:|---:|
| **s91** | **2.582572** | **0.00%** | **2.582534** | **0.00%** | **93.75%** |
| s92 | 0.045974 | 100.00% | 0.057687 | 100.00% | 93.75% |
| s93 | 0.054067 | 100.00% | 0.047819 | 100.00% | 93.75% |
| s94 | 0.107497 | 100.00% | 0.090843 | 100.00% | 100.00% |
| s95 | 0.065772 | 100.00% | 0.105456 | 100.00% | 100.00% |
| **Mean** | | **80.00%** | | **80.00%** | **96.25%** |

Both `s91` A4 arms recorded zero J4 at every validation checkpoint.

| Validation step | WY val CE | WY J4 | Innov val CE | Innov J4 |
|---:|---:|---:|---:|---:|
| 250 | 2.561809 | 0% | 2.561442 | 0% |
| 500 | 2.567507 | 0% | 2.569365 | 0% |
| 750 | 2.583118 | 0% | 2.564575 | 0% |
| 1,000 | 2.579811 | 0% | 2.572908 | 0% |
| 1,200 | 2.582572 | 0% | 2.582534 | 0% |

Both arms also recorded zero crossed-all3 at their final step.

The logs establish persistent optimization nonconvergence. They are consistent with the documented sparsity-ramp explanation, although observational training traces alone cannot establish its precise causal mechanism.

The issue was transparently recorded before sealed evaluation in the [Stage C completion and Stage D pre-freeze dossier](workflow/03_diagnosis/batch_006_r03_code/35_stageC_complete_and_stageD_prefreeze_s91_turn14.md#L79-L104).

### 2.2 Option A compliance

| Governance requirement | Finding |
|---|---|
| Retain all preregistered seeds 91–95 | Satisfied |
| Retain s91 despite development failure | Satisfied |
| Preserve all seven comparator arms | Satisfied |
| Preserve fixed-step 1,200 checkpoints | Satisfied |
| Preserve original sparsity schedule | Satisfied |
| Prohibit diagnostic-best substitution | Satisfied |
| Prevent post-development primary-arm switching | Satisfied |
| Preserve sealed test isolation | Satisfied |

The diagnostic-best checkpoints for both `s91` A4 arms occur at step 250. Their primary checkpoint files correctly contain the step-1,200 tensors.

**The s91 saddle is a material scientific observation and carries no P0 evaluation-validity finding under Option A.** Retaining it preserves the prespecified experimental population.

If comparable behavior persists during sealed evaluation, the five-seed confirmation thresholds may fail. The actual Stage D outcome remains unknown.

### 2.3 Audit boundaries

Two qualifications apply.

1. The recorded backbone digest is identical across all five seeds and their cache keys. The original backbone directory `/home/erzhu419/models/Qwen2.5-1.5B-Instruct` is unavailable in this audit environment, so the underlying backbone files were not independently rehashed. The production runner requires renewed live identity verification before evaluation.
2. This audit verifies the completed Phase-1 inventory. The independent authorization record and final confirmation manifest remain separate pre-unlock requirements under the [freeze builder](remapkv/regime2/kvbind_eval_gates.py#L315-L363).

Neither qualification constitutes a defect in the requested Phase-1 inventory.

---

## 3. Exact Commands & SHA-256 Digests Verified

### 3.1 Repository and source integrity

```bash
git rev-parse HEAD
git diff --name-only -- remapkv
git diff --cached --name-only -- remapkv
git diff --name-only d64ed1c -- remapkv/regime2 remapkv/tests/test_kvbind.py remapkv/core.py remapkv/phase2_benchmark.py

sha256sum remapkv/core.py remapkv/phase2_benchmark.py remapkv/regime2/{rope_adapter,stage0a_benchmark,stage0a_runner,nope_router,nope_router_runner,kvbind_router,kvbind_runner,kvbind_eval_gates}.py

sha256sum remapkv/runs/regime2_stageC/stageC_gates_summary.json remapkv/runs/regime2_stageD/s*/ckpt/train_manifest.json
```

### 3.2 Exact Stage C gate command

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m remapkv.regime2.kvbind_eval_gates --stage stageC --jsons remapkv/runs/regime2_stageC/primary/s82/stageC_s82.json remapkv/runs/regime2_stageC/primary/s83/stageC_s83.json remapkv/runs/regime2_stageC/primary/s84/stageC_s84.json --reference-s81-dir remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/kvbind_stageBplus_s81_v4
```

No output-file argument was supplied.

### 3.3 Exact independent gate and checkpoint verification replay

The following read-only command was executed successfully as a second verification pass, following the independent physical tensor audit.

```bash
bwrap --ro-bind / / --dev /dev --tmpfs /tmp --unshare-net --die-with-parent -- env PYTHONDONTWRITEBYTECODE=1 python3 -c 'import json
from pathlib import Path
from remapkv.regime2 import kvbind_eval_gates as g
c=Path("remapkv/runs/regime2_stageC")
b=Path("remapkv/runs/regime2_stage0a/option2b_dualstream_pilots/kvbind_stageBplus_s81_v4")
s=g.evaluate("stageC",sorted(c.glob("primary/s*/stageC_s*.json")),b)
assert (json.dumps(s,allow_nan=False,indent=2)+"\n").encode()==(c/"stageC_gates_summary.json").read_bytes()
checks=s["gates"]["stageC"]["checks"]
assert len(checks)==169 and all(v is True for v in checks.values())
pack=[g.verify_report(p,"stageC") for p in sorted(c.glob("mech_*/s*/stageC*.json"))]
assert len(pack)==7 and sum(r["example_count"] for r in pack)==2880
inv={}
for i in range(91,96):
    d=Path(f"remapkv/runs/regime2_stageD/s{i}/ckpt")
    raw=(d/"train_manifest.json").read_bytes()
    m=json.loads(raw)
    inv[str(i)]=dict(g._seed_digests(dict(m,train_manifest_sha256=g._sha(raw))),ckpt_dir=str(d.resolve()))
    for name,e in {**m["artifacts"],**{f"arm_{a}_final":v["final"] for a,v in m["arms"].items()}}.items():
        g._verify_artifact(d,name,e)
        print(i,name,e["file_sha256"],e["sha256"])
g._check_distinct_inventories(inv)
print(g._json_sha(inv))'
```

### 3.4 Exact pytest command

```bash
bwrap --ro-bind / / --dev /dev --tmpfs /tmp --unshare-net --die-with-parent -- env PYTHONDONTWRITEBYTECODE=1 pytest -q remapkv/tests/test_kvbind.py -o cache_dir=/tmp/pytest_pre_stageD
```

### 3.5 Frozen file SHA-256 digests

All five expected and observed values are identical.

```text
11373479b67647baf5dd66e9df61fb89da8685125703c4def9e31afe3605ae76  remapkv/core.py
c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98  remapkv/phase2_benchmark.py
a806360fac1b2e386d20c93296e8a0383fc29210950eff8ec9a44d87c3a70215  remapkv/regime2/rope_adapter.py
c2ac3348fbaa227cf96cbc0c90f7dd5aa570af3969a4404589d0f08d45658c18  remapkv/regime2/stage0a_benchmark.py
56e7a96fce7ac452b26a1acb6b677aad6ac1649b5eabf0d0d6e3bcc24a5704f6  remapkv/regime2/stage0a_runner.py
```

### 3.6 Production implementation SHA-256 digests

```text
a146e623fcba1e959b53112f9c9c0e93138d7312c5ea79cfd675ee10efd9f722  nope_router.py
7655ab18f15ab68bf12beb019ac08915f80e442205215cdb76224379e3848342  nope_router_runner.py
e7d9f16737c3fa27018b279dba1425ccfd35d9739bc322497d82bf6fecd5474b  kvbind_router.py
252ae0151f6c707e6cf668383e01ba032f24605230dee90374d050eaf6e87206  kvbind_runner.py
ac3c58ab1af6fadac8b2c7fe1ec7ab6e3bc39cc1d8a4dc89f0eb7479eddf3bae  kvbind_eval_gates.py
```

### 3.7 Stage C summary, backbone and empty-ledger digests

```text
Stage C regenerated and archived summary
c413abb36684b5fc9d3214010216bf4e180ad408565693611e18a1f60e7e9cc4

Recorded model_weight_sha256 across all five seeds
cc3026b04e5cbfab81fcc936a1be6c8b8ac7e4cbd16893bc5574926347ebff0a

Stage D empty decompressed ledger
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855

Stage D empty compressed ledger
9ceffb7310338057cfe71a4ae1e2c98d2c485d81cdef906532a801f457a38d64
```

### 3.8 Stage D training manifest SHA-256 digests

```text
s91 111ec35719d4daa5e6943d31a327369d29c7b00a0f15e88d04fefa874ed5994e
s92 6789cf7e4a13bd60a9c233fd1d8162fa32a99e01f79e965ded3a5b8a44528407
s93 9cfb1f7817f2de9357eac0d899488f69fd3f5547ab632fdc1fbe82fc371a2510
s94 ce89ded84c7c4a032049f179c9001e3e25b5656733817c213aae7e96fa13263c
s95 b6cbc1354c4639c945e3152bb3410fd02cb72b7cb3f4120b7c034a004e7c4e13
```

### 3.9 Independently reconstructed presentation-order SHA-256 digests

```text
s91 cd5b287bc33385699663fc1ea4f1cc4c899163416d068f56346382f2a6702c0a
s92 0e044a046fc944e0cbeccabae6156a52cf3aac9dff4ac0505a684ec5ad622d4d
s93 1b9e49bad171edc46c43b1000474ecd38c2d96769157ed3bbe8a29d1ac356b3e
s94 a466627c91244c0bba29b2553ad3c5de0c79b15a8b9197d8db12e2214b3b13bf
s95 8415fe5c85989166ab8e387804b2ce6bf17e0dab3aa5cad6a7432f332bd69328
```

### 3.10 Complete Stage D physical artifact digests

Each row contains the artifact identifier, serialized-file SHA-256 and canonical tensor SHA-256, in that order. Arm identifiers refer exclusively to `arm_<arm>_final.pt`.

The tensor digest was independently calculated over sorted UTF-8 tensor names followed by contiguous flattened tensor bytes, matching the production verifier.

#### Seed 91

```text
artifact      file_sha256                                                       tensor_sha256
shared_init   fd50d02dc89434c4d9af73d1e1654d47d7c20dce0b2718290b121a68b3271ed8 b77ea58fc08781096acb7c313fa4fa17f4adca1ef3d115b0e15fc9d3c5e5c9ba
copy_reader   cc1b4419623ee49e32a524c8028c2232ad9d7c27b05ad5079507d9b42561b94a 88544552fcb161d7e6ebc4e02b5fa490ae2e868c58fb0d53c49616bd35df842f
a4_wy         9e5736591c35d1c541d45fcf7382f5e00ff918e6bedaba3e8e68f4584c4f9b1a 047114ce04cc92b5ffdd3d87a29c6330f73cc1136a33a0daa08bd4a487ae457f
a4_innov      47e52be35c4301ea9c44af433db09322957da283909ef05453f9c89906a56bdc 57d1c0e2dc7e4417bed3497723c575b8560b34de5b45b6d96e3d73b1055462ce
a2_gdn        528b39c2df3f40b752ecdcca00fdf05fcca737ee43b102fd13edcf388308c0b0 cf7f3197404b0bd0fdd0ac050a72bef2f4a694a6fc934c12d1094b0e2730336e
a3_residual   c75b4e869c2aa0e4198258fff61aa1e2fe87b95ac27767fed8585a521d8e8ee6 c796294426f7dce9675de53d96c09bbb149721d47358569a038d6973ef30e3dc
slot_memory   1fa5c1a9d8395a0f0adc2861d5237edbb7ac5d65b845866e62aa4850806719eb 5a9466ba1da400fd41aa961b3877a5d1add05e986711a694c07575c565d28a86
query_blind   f1243f3a50db142f0a4c75d30b2b3f60af28b70309dfe99bb9a2d3d4e54b2bf3 45c721dc39b42cd0c1bc90bf116b159ef6b01a1ee26fc9a46b1dd44e492a6f06
c0_static     e61bad9aa17ac1c4ce93bc9f67f78525ec91505baa5c64600932ecccd8d04b0b 55e7b1442cef24ba3c91cb155172092d624186d7b3aa3ed64f4e3df782f1de00
```

#### Seed 92

```text
artifact      file_sha256                                                       tensor_sha256
shared_init   77f1e4eef4a9239e48ea3eca61a77921c5a80e25df09000b2e8bd9d47e9e8373 7e4ffa385f0027031046c93719cc51aa8a4056c3e2aac0ce2e29855bb2d689ed
copy_reader   6ab393b92d33994b39e853d8b4214d3c1b3fd5d8f492d6f29a07403f2506d7b6 f40aede57c87419399be43b7072ffe5d08c1ad4e44af19da80431d0cda5f521f
a4_wy         950916835d4b6e41be83e379c99f144499aba357508c56cfdf35b8669870bdbf 10073eddeae7b408eecfb7b5d329752dd94264720d4c83d60b0da6e805d52c85
a4_innov      41b8499b249f4bc810df9537aa1c4f9e7862aa677240749267cb56cc6a8c8d43 bb04b1ca328aaa36c18abb0c788f22b1955d2fac9ec2ab32360fb725933d5a6f
a2_gdn        9b40123da3efc857cd1eaedfd539d9066c51bba52839209b1b9085a7957f144e 30e799656a4d9c81be99bf850b91b2249735ee6d33e546c8c8262b8c7940407d
a3_residual   6dcd1d80e4e106028f5490dfa87b897ac01c8b40e80965c1f5475f5936523800 7f056785065c7d07cf4647f28a40e073eeebd0c60032e84a9694c9cd76769a2f
slot_memory   792cef3c0b6201102ae9ad5901e7bcd7f7d0b10abf7bbf0d7b8b1b7e1e1e40a0 07ca828d940b59f44dd92d0febfee521f109ba4d81936a77183be017e476c603
query_blind   2ba497435c3e960fd51bae1e2d6dfcaa2e58d50ba8268604fd4010facc1e9639 bb909269de26c2de64633f405ed97f027afe408270830a0df7c797eac16f1995
c0_static     ec9e2ab802b4b7bdeab77f8305a1030e6812bd2ade4ffe95e78f6593375cdbc2 93576a3b27afb797424038aaa55a7e9888e2e828a7510200f852996e2c87dcea
```

#### Seed 93

```text
artifact      file_sha256                                                       tensor_sha256
shared_init   c48d407f2858f99784a628c760cfa4405c2abd473c5a15f1464fe534eadcefa7 6742a54a8932b8ab2f8c84722feb1cab1a3c600771dbf79bc196bad67cde27ce
copy_reader   db8b41092c9226680c9442cb2bb879724b3db1f81085aa437ce01a90518bfd25 0ec593cc73f4feb1d5a18d0a2bf9f22983c1df255a5fa8aacad9a559d58f6943
a4_wy         34082617cd8daee7c6d6dccc6eeb902f6ef6af86e42dae07a29069d5a75fc271 caa37068332689918a244b1b42dd2eeff21fd3affd1d6c4d514fdb79e7e264f1
a4_innov      565fb42d6f16e0c7d41fd137acb51b7481b4a5d2d4e2bb0c90f2730670537c48 80444267ec4c64009198a23faa0fcd7694c1c6dff76622afdcb65f8393bc3ff6
a2_gdn        0cc8352492631bbf378f28b708e4daf9e826062be00bea45c292dceb54f96308 5e8385cf55d30d830181b56b2c56f7cecec65f4070162bc1e3f95ac6bd6501b5
a3_residual   f91c79aaf014edad3f3bab13743e0a06fdfaeacfcbef1a5813ab5bdf8e597c1f 413a8a4982bb04f7b6e9437ac96d95c529fab53e4a6bebb4720655ce04c686b8
slot_memory   94098a611035732f016f35a0260ecffb8f6db7899d00ac1739d369fb1b999162 d901225e7a7f3522956b81b2c33d4723f6c9c79b6aa3c6379bb209450470d405
query_blind   cb30795354b7f0e436d590822bc5e0bbf223d822e0c59ae94b970ec96e4124c8 f670be34cc3d21d4c6ebcf9353869e282acc3120bb4ef563d50e412a46c22c1a
c0_static     86e26be64e251b1958c3835196a3b3437328bf0c5786bb68008246b7810b439c b77f2ff396ffa3e9ec27c6470fb857ea9d4f6498ea21231bb8eec580966ed093
```

#### Seed 94

```text
artifact      file_sha256                                                       tensor_sha256
shared_init   57cd531a5cd864aa6e31855b1428b184193ac356136158cdd596e00a82245f0a 918459d590cd128f9e2782bd6b2b2e1f6a078575a06dae1029e8ca43eed7791a
copy_reader   308f80fcf96527d3cbae453403231c5fa25c1520f113ae2b57b6f6e49e981c8d e849ee8f5d7e8bc23ab83ff00c362234b473c698ad263e804ac3d9b76a717b5d
a4_wy         67d6aab946d51541b2115818a84d6603272937467c3ad9281a46ef883c419dc4 c72ed0cf73feb24450b7fc96355d7092601bcd03e0aad2b9bbff52823bf7a4b9
a4_innov      35b7dc16faae3ab4881bf237827f8f9f92e6afb514c4204162cdd2364a27d177 888a08acc0169a6a4ab471eae7d48cb58ee1e4d5cf5104f3f5a335a1217c6192
a2_gdn        00fbde6cccae3b363d5be0e6a79f915d6f918b466395a78fa75a8fcc3631d9fa e696c04246ef06ef7539af43bd8b691a2353171942773ae4d4873614132b1bc6
a3_residual   345e2660a74b44a6356f27787cf47553faea14243cce80cd97b82dc6e32263e2 256303140630aa198bbe52063397d4e0854b35579fa3abb95df80629ceeba034
slot_memory   b5fd0947a2c90b9b7c3b71988c33e4bf138318e2923f898bc18751b77aa5a55d c5c73fcfb533eef5e0f53d644e1db29564279919489478d22a2bc3ad6a99cbc9
query_blind   4c851b55cd9a1dd7d7b791492ec63d23dccdec3a92b12216657762058d36394b 5310fa862fdcba61ea5ad1f9c278e700f638efde097da2f8c16035cfae787a7a
c0_static     0d2fcd82f30012a7af6994233940d22e239eea99c16f21073c76c910808531d6 6a19e00dbf38ddee40b8038f1b85e2a5b5538dfee83f39ecac89123d07246671
```

#### Seed 95

```text
artifact      file_sha256                                                       tensor_sha256
shared_init   05974fd7cc16bbc0b86ae47b88bfd44a8142b1dd1b5bf4d6365cd3920e459c8f 722369be9fcf964aaf5655621f62d058d62cbe22aeba93e7ea5ee7582c17c852
copy_reader   151bef51e95ba45611df94f2216006bac6d7c28329e54284b4a70abd71d2508d 293bed59e73581408c5e3e2d1b2dbc3bca4dfb83b01e0b4b07739ff6bb83bf00
a4_wy         4861c2b3b1cc6fc9de97c5de26d05a16596b8cc4a81355249edf9e34ae0b190b 99996bfca379dbd9a9ab9ae7bde65ecac882c044f71ff13a3c7261ef5afab097
a4_innov      300355a15cd8254aa04b66e654f1158518b5f3e239ab9625c0592de0cc8dd083 51299d3b0562c466d4d63e058595dd7c16f2344493267c2ca19d1e970fc4a010
a2_gdn        6c2055ad3c161a34bd44853f63f82a224e54e52829170ded33deef1903e5b018 ccfc57cfac524c0250e19dc2c7159c422a018670abeab0b38eb9906ddf0da6d2
a3_residual   858dca6ca934af02a88bbd0d57035a5520d0a2b73617186890ecf5b4413ba183 a338f39703ebc9d5a2e0b12e73639f8794b8fd130491b866f3d8d5fe1b7d7f9d
slot_memory   5db5a33f6d98cbbe54a279c21ecadb6098d50f5109165b51c4c0ddc8211129aa 8d654d0ebd4295ecea5d75b4d4cf6bcffb0ae191a7b576ed3334846ebf6a4338
query_blind   6dd6696a91811dab1532c00180a3217a50046b17583a167796800d51895c2f04 fda75f2f15cb127eb41093938bf8d01dfd1c344cc3fe6bdcc094c1e56d68ba13
c0_static     1f151309cc80935efdc7cecc3883be6f43222833f42c266ec275487584540191 b6d80b2f2300bdb0ab683f2f35b11f017b5e26cb7387c9bd3877281fc5efbd9d
```

### 3.11 Complete inventory SHA-256

The independently reconstructed five-seed inventory, using the production gate's canonical JSON serialization and current absolute checkpoint directories, produces the following digest.

```text
994c74f7512b587a85ee4520b87d12ae2a5b5c07126212cbeb56202545cad95b
```

The corresponding inventory excluding the location-dependent `ckpt_dir` fields produces:

```text
cf6a69443f380829a9a9a4c22829d99518e4367714715e8791ac801e5c594f0e
```

These are in-memory inventory digests. No confirmation manifest was written.

---

## 4. Final Independent Sign-Off

The completed Stage C evidence and the unmodified Stage D Phase-1 inventory satisfy the audited evaluation-validity, comparator-fairness and split-isolation requirements of [Turn-13 §6.4](workflow/03_diagnosis/batch_006_r03_code/33_web_turn13_diagnosis.md#L531-L560).

**Option A receives independent Tier-L clearance for the audited inventory.** Preserve all 35 fixed-step primary checkpoints, all five copy readers, all five shared initializations and the original seeds 91–95 exactly as verified.

The `s91` failure remains disclosed and included. No seed replacement, checkpoint substitution, retraining or metric amendment is warranted by this audit.

The formal confirmation-manifest procedure remains the required boundary before the single-shot sealed evaluation.

**Final verdict — `PASS_P0_ZERO`**