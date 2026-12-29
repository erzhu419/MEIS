Implemented **CausalKVBind-W16 production promotion** across exactly four new files. All 119 tests passed.

### Files created

| File | Lines |
|---|---:|
| `remapkv/regime2/kvbind_router.py` | 373 |
| `remapkv/regime2/kvbind_runner.py` | 1,311 |
| `remapkv/regime2/kvbind_eval_gates.py` | 638 |
| `remapkv/tests/test_kvbind.py` | 749 |
| **Total** | **3,071** |

### Verification

`pytest -v remapkv/tests/test_kvbind.py`

```text
============================= 17 passed in 10.48s ==============================
```

`pytest -q remapkv/tests/test_gate0_math.py remapkv/tests/test_nope_router.py`

```text
........................................................................ [ 70%]
..............................                                           [100%]
102 passed in 8.64s
```

### Integrity and edge cases

- **5/5 frozen SHA-256 hashes match exactly.**
- `git status --short` confirms only the four whitelisted files were added relative to the initial working tree. All 53 pre-existing status entries remain unchanged.
- Exact pilot replay and eight-arm suffix causality passed.
- Both P1-01 and P1-02 are resolved.
- Verified checkpoint corruption rejection, partial resume, cache integrity, GDN clamps, reader diagnostics, and distinct best/final checkpoint reporting.
- Independent readback found zero overlap with 288 archived seed-81 documents.

### Execution boundary

The 4,096-token CPU smoke run passed. The 16K diagnostic tests used controlled fixtures. Full pretrained GPU experiments remain unexecuted.

**Stage C was not launched. Stage D remains sealed.** No test documents were generated or evaluated.