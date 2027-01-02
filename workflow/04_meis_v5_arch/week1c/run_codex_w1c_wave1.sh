#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/erzhu419/.local/bin:/home/erzhu419/.nvm/versions/node/v22.17.1/bin:$PATH"
cd /home/erzhu419/mine_code/MEIS/.meis_v5_wt
mkdir -p workflow/04_meis_v5_arch/week1c/reports
echo "Week-1c Wave 1 Codex build starting on $(which codex) in $(pwd)"
codex exec --sandbox workspace-write -m gpt-6.3-astra -c 'model_reasoning_effort="ultra"' \
  -o workflow/04_meis_v5_arch/week1c/reports/codex_w1c_wave1_core.md \
  - < workflow/04_meis_v5_arch/week1c/prompts/codex_w1c_wave1_core.md
