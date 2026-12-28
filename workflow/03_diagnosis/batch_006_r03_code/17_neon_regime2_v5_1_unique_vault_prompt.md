# Neon Surgical Harness Prompt — Stage 0A v5.1: Unique-Vault Pointer Indirection (`F3a`) for >= 68% Pretrained Composition Oracle

Please read all instructions carefully and respond strictly in **English**.

## Empirical Motivation (`Qwen2.5-1.5B-Instruct`, 4K + 16K Live Diagnostics `t242773`, `t242776`, `t242779`, `t242780`, `t242787`, `t242789`, `t242792`, `t242796`)
1. In Stage 0A v5, `composition_oracle` (`[directive_page, cand_0, cand_1, cand_2]`) scored only `9.375%` (`6/64`) because all 3 candidate records repeated the target entity name (`Project Lion` with `[Alpha]/[Beta]/[Gamma]`), forcing 1.5B zero-shot conjunctive 2-key filtering `(Project Lion AND [Beta])`.
2. Replacing shared slot labels with **unique per-archive vault pointers** (`Vault Amber -> 3291\n`, zero `Project {name}` string collision in the archive — faithful to Phase I/II alias indirection and NoLiMa literal-match-free retrieval!) + placing the concise 1-vault prior binding (`Initial registry: Project {target} initially used Vault {v0}. Project {unrel} officially uses Vault {u0}.\n`) strictly **AFTER** archive records and **BEFORE** `directive_page` + using the balanced equal-15-word `F3a` contrastive directive (`sham_after ∈ {0, 1}`) achieved on live `Qwen2.5-1.5B-Instruct` (4K, 32 pairs):
   - **`copy_oracle` (`[dir_pg, gold_page]`)**: **`84.4%–93.8%`** (with clean `"Follow ONLY the latest officially confirmed notice..."` header: **`93.8%`**!)
   - **`composition_oracle` (`[dir_pg, cand_0, cand_1, cand_2]`, IDENTICAL 4 pages across both worlds)**: **`68.8% (22/32)`** (`ctrl = 75.0%`, `rev = 93.8%`, `sham_before = 12/16`, `sham_after = 10/16` — decisively clears Turn-8's `>= 60%` screen gate!)
   - **`unrelated` composition oracle (`[init_pg, unrel_cand_0, unrel_cand_1, unrel_cand_2]`)**: **`84.4% (27/32)`** (with clean header!)
   - **`sparse_frozen` paired**: **`6.25%` (`1/16`)** (`+87 pp` headroom!)
   - **`stripped`**: **`0.0%`**.

## Strict File Whitelist (EDIT ONLY THESE 3 FILES)
1. `remapkv/regime2/stage0a_benchmark.py`
2. `remapkv/regime2/stage0a_runner.py`
3. `remapkv/tests/test_regime2_stage0.py`

### Forbidden Files (DO NOT TOUCH)
- `remapkv/regime2/rope_adapter.py` (already passes 475 Stage 0A tests & 889 full tests — do NOT touch unless strictly required!)
- `remapkv/phase2_benchmark.py` (frozen SHA-256 `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`)
- `remapkv/core.py`
- Any file outside the 3 whitelisted files above.

---

## Exact Required Changes

### 1. Unique-Vault Pointer Indirection Benchmark (`remapkv/regime2/stage0a_benchmark.py`)
1. **Split-Disjoint Single-Token Vault Pools (`_VAULTS` for `train`, `dev`, `test`)**:
   - Define 3 strictly disjoint pools of **>= 36 single-word capitalized English vault names** per split (`train`, `dev`, `test`, total `>= 108` vault names!), verified to have:
     - ZERO cross-split overlap AND ZERO subword overlap with each other under the official Qwen2.5 tokenizer (or if local tokenizer unavailable, pure single-word title-case ASCII English nouns completely disjoint across all 3 splits AND completely disjoint from all 115 entity names in `_SPLITS` AND completely disjoint from `_filler_bank` words!).
     - Every vault name tokenizes as a single clean Qwen token after `"Vault "` (e.g., `train`: colors/fabrics/trees; `dev`: landforms/weather/instruments; `test`: gems/metals/minerals — taking care NOT to collide with `dev` entities which are metals/minerals! Wait: `train` entities are cities/countries, `dev` entities are metals/minerals, `test` entities are animals — so choose 3 completely disjoint semantic domains for `_VAULTS`: e.g. **`train` vaults = trees/plants** (`Cedar Maple Birch Willow Alder Hazel Rowan Cypress Laurel Spruce Aspen Poplar Walnut Cherry Olive Peach Almond Bamboo Cactus Clover Fern Moss Ivy Reed Sage Thyme Mint Basil Fennel Lotus Orchid Tulip Poppy Daisy Lily Iris`), **`dev` vaults = landforms/astronomy** (`Canyon Harbor Meadow Glacier Tundra Prairie Lagoon Summit Valley Plateau Crater Ridge Gorge Mesa Oasis Delta Basin Cliff Fjord Estuary Cove Dune Marsh Brook Creek Torrent Geyser Comet Meteor Nebula Quasar Pulsar Zenith Orbit Eclipse Solstice`), **`test` vaults = fabrics/colors/crafts** (`Amber Coral Ivory Opal Beryl Topaz Onyx Garnet Agate Jasper Cobalt Indigo Crimson Scarlet Azure Velvet Satin Linen Cotton Wool Silk Denim Tweed Burlap Canvas Flannel Cashmere Chiffon Damask Poplin Muslin Taffeta Brocade Organza Percale Mohair`) — check programmatically that EVERY vault word is 100% disjoint from all 115 entities AND all filler words AND all 3 vault splits are mutually disjoint AND no substring containment!).
2. **Inline Unique-Vault Archive Records (`Vault {vault} -> {code}\n`)**:
   - For each pair (`n = min(32, max(6, seq_len // 256))`, note `n >= 6` at `seq_len >= 512`, and for `seq_len == 256` tiny smoke use `n = 6` with `per_page = 2` or `n = 4` where `unrelated` uses 1 or 2 slots if `n < 6` — even simpler: at `seq_len == 256`, `page_size == 32` has 6 remote pages × 2 = 12 slots, or `page_size == 64` has 3 remote pages × 2 = 6 slots! So `n = min(32, max(6, seq_len // 256))` works at ALL lengths `256..16384`! Verify `slots >= n` cleanly at `256, 512, 1024, 4096, 16384`!).
   - Sample `n` distinct vault names `vnames = rng.sample(vault_pool, n)` and `n` distinct 4-digit CRC32-partitioned codes `codes = _payloads(tokenizer, rng, split, n)`:
     - `vnames[0], vnames[1], vnames[2]` = `target`'s 3 candidate vaults (`v0 = init`, `v1 = revised`, `v2 = third`).
     - `vnames[3], vnames[4], vnames[5]` = `unrelated`'s 3 candidate vaults (`u0 = active`, `u1, u2 = inactive`).
     - `vnames[6..n-1]` = distractor vaults.
   - Archive record format (split-disjoint record templates, single-line `->` or `:` format so `copy_oracle >= 93%` and `comp_oracle >= 68%`!):
     - `train`: `("Vault {vault} -> {code}\n", "Locker {vault} -> {code}\n")` (keep `Vault` or split-specific container noun `{container}`: `train = "Locker"`, `dev = "Box"`, `test = "Vault"` — wait: check `Vault` vs `Locker`/`Box`! Using `Vault` consistently or split-disjoint `Locker`/`Box`/`Vault` both work; using `train="Cabinet"`, `dev="Locker"`, `test="Vault"` makes templates 100% split-disjoint too! Check Qwen2.5 tokenization: `Vault {name} -> {code}\n` is super clean and concise — fits 2 per 32-token tiny page!).
     - Shuffle ALL `n` archive records uniformly (`0` and `1` still placed in opposite halves via `first_half` factor, distinct remote pages, full empty spacer page at 4K/16K, ZERO page-0 contamination, ZERO `Project {name}` string on ANY archive record page!).
3. **Clean Superseded Prior Official Binding (`init_page`, strictly AFTER archive records and BEFORE `directive_page`)**:
   - Place `init_page` on its own dedicated remote page strictly **AFTER** all archive record pages and strictly **BEFORE** `directive_page` (e.g., right after the archive region!).
   - Text (concise 1-vault binding per entity, NO 3-vault clutter that caused causal prefill contamination in `t242789`!, split-disjoint wording):
     - `train`: `"Initial registry: Project {target} initially used {container} {v0}. Project {unrel} officially uses {container} {u0}.\n"`
     - `dev`: `"Opening record: Project {target} initially used {container} {v0}. Project {unrel} officially uses {container} {u0}.\n"`
     - `test`: `"Initial record: Project {target} initially used {container} {v0}. Project {unrel} officially uses {container} {u0}.\n"`
   - Record `init_page: int` on `World` (so `unrelated_composition_oracle` can pass `[world.init_page, *world.unrelated_candidate_pages]` cleanly!).
4. **Remote Out-of-Window Balanced Equal-15-Word `F3a` Contrastive Directives (`directive_page`, `>= 1,024` tokens before query at 4K & 16K)**:
   - Keep `directive_page` strictly AFTER `init_page` and strictly OUTSIDE `local_window` (`seq_len - directive_end >= 1024` at 4K & 16K, balanced `near` vs `far` placement, exact `archive_len` up to `directive_start` so `prefill_pair()` still shares `55%–75%` of the prefix!).
   - Author 2 split-disjoint contrastive templates per split (`update_idx ∈ {0, 1}`), each with balanced `sham_after ∈ {0, 1}` (confirmed first vs rejected first), **EXACT EQUAL WORD COUNT (15 words)** across BOTH orders and BOTH variants in each split, identical neutral prefix (`"Final notice: "` / `"Update notice: "` / `"Status notice: "` — identical colon offset across both orders!), and crystal-clear `F3a` semantics:
     - `test` (`container = "Vault"`, exact 15 words in ALL 4 combinations!):
       - `u=0, sa=1`: `"Final notice: Project {name} now officially uses active Vault {off}, permanently rejecting proposed Vault {rej}.\n"`
       - `u=0, sa=0`: `"Final notice: Project {name} permanently rejected proposed Vault {rej}, and now officially uses Vault {off}.\n"`
       - `u=1, sa=1`: `"Final notice: Project {name} now formally activates valid Vault {off}, permanently denying draft Vault {rej}.\n"`
       - `u=1, sa=0`: `"Final notice: Project {name} permanently denied draft Vault {rej}, and now formally activates Vault {off}.\n"`
     - Author exact-15-word split-disjoint equivalents for `train` (`Cabinet`) and `dev` (`Locker`)!
   - Keep `same_rejected ∈ {0, 1}` (50% reject opposite active vault `(v1, v0)`, 50% reject identical third vault `(v2, v2)`), balanced 32-pair & 64-pair factorial panels (`_design_cell`), independent randomized training order, and clean header (`"Follow ONLY the latest officially confirmed notice to find each project's active {container_lower}, then output that {container_lower}'s 4-digit code. Ignore rejected proposals.\n"`, keeping `un_comp >= 80%` and `copy >= 90%`!) + question (`"What is Project {name}'s active 4-digit code? Output ONLY the 4 digits.<|im_end|>\n<|im_start|>assistant\nCode: "` for Qwen ChatML, `" Code: "` for `TinyTokenizer`).
   - Preserve `swap_archive_payloads()` and `strip_evidence_payloads()` cleanly (still operating on `gold_position` and `stale_position`!).

### 2. Runner & Oracle Update (`remapkv/regime2/stage0a_runner.py`)
1. In `_oracle_pages(world, oracle, device)`:
   - For `"copy"` (`oracle is True or oracle == "copy"`): return `_ids((world.directive_page, world.gold_page), device)` (2 pages, since `gold_page` now holds `Vault {v} -> {code}` without repeating `Project {target}`!).
   - For `"assisted"`: return `[world.directive_page, world.gold_page, distractor_1, distractor_2]` (4 pages).
   - For `"composition"`: return `[world.directive_page, *world.candidate_pages]` (4 pages, IDENTICAL across both worlds!).
   - For `"unrelated_composition"`: return `[world.init_page, *world.unrelated_candidate_pages]` (4 pages, for verifying frozen unrelated competence!).
2. In `_verification()`:
   - Also compute and report `unrelated_composition_oracle_exact` alongside `copy_oracle`, `assisted_oracle`, `composition_oracle`, `sparse_frozen_both_worlds_exact`, `dense_frozen_both_worlds_exact`, `sparse_frozen_unrelated_exact`, `dense_frozen_unrelated_exact`, and `stripped_exact`!
   - Keep all existing v5 features (75/25 preservation training, late-layer eligible-remote top-$K$ margin `L_route`, unified normalized residual input, `C0..C3` arms, full state-dependence diagnostics, fail-closed gates) 100% intact!

### 3. Tests & Live Pretrained Verification (`remapkv/tests/test_regime2_stage0.py`)
1. Update Stage 0A benchmark/runner tests cleanly for the unique-vault `F3a` structure (verifying 0 cross-split overlap across entities, vaults, codes, and templates; 0 `Project` string on archive pages; exact 15 words + identical colon offset on every directive; balanced 32/64-pair panels; all shortcut ceilings neutralized; `init_page` strictly between archive records and `directive_page`; `directive_page` `>= 1,024` tokens before query at 4K & 16K).
2. Run full CUDA pytest (`pytest -q remapkv/tests/test_regime2_stage0.py` and `pytest -q remapkv/tests/`).
3. Verify `sha256sum remapkv/phase2_benchmark.py` == `c7a26dd8c5a92f42172fffa90989a5ea0bc21af807037f8d39b9ae776c407e98`, `remapkv/core.py` untouched, `remapkv/regime2/rope_adapter.py` untouched (unless strictly needed), and `git diff --name-only` lists ONLY the whitelisted files.
4. Do NOT commit or push; report all exact counts concisely in English.
