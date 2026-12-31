Implemented and committed MEIS v4 Track 1 on `v4/track1-asym-portal`.

**Commit:** `18058d48f454bbba7290599810a1394db90c589a`

Created exactly three files:

- `hegelkv/v4/track1_asym_portal.py`
- `hegelkv/v4/run_track1.py`
- `hegelkv/tests/test_v4_track1.py`

**Verification**

- All 11 CPU tests passed. CUDA was unavailable.
- All three two-step CLI smokes passed with finite JSON output. Temporary reports were removed.
- R3 4K and 16K OOD replay passed with `ovr == 0.0`.
- Synthetic R6 verified the 150-step route warmup.
- All protected files remained unchanged.

The commit contains only the three whitelisted files. Five pre-existing untracked files under `workflow/` remain untouched.