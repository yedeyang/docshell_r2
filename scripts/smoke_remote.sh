#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

python -m pytest -q
python -m docshell_r1.cli --help >/tmp/docshell_r1_help.txt

PDF="${1:-}"
if [[ -n "$PDF" && -f "$PDF" ]]; then
  rm -rf runs/smoke_workspace
  rm -rf runs/smoke_episode
  python -m docshell_r1.cli build --pdf "$PDF" --out runs/smoke_workspace >/tmp/docshell_r1_build.json
  python -m docshell_r1.cli ask --workspace runs/smoke_workspace --episode runs/smoke_episode --question "What is the paper title?" >/tmp/docshell_r1_ask.json
  python -m docshell_r1.cli tool --workspace runs/smoke_workspace --episode runs/smoke_episode --call "SEARCH_TEXT('reinforcement learning', 3)" >/tmp/docshell_r1_tool.json
  python -m docshell_r1.cli tool --workspace runs/smoke_workspace --episode runs/smoke_episode --call "READ_FILE('overview.md', 1, 20)" >/tmp/docshell_r1_overview.json
  python -m docshell_r1.cli tool --workspace runs/smoke_workspace --episode runs/smoke_episode --call "GREP('reward', 'pages', max_results=5)" >/tmp/docshell_r1_grep.json
  python -m docshell_r1.cli tool --workspace runs/smoke_workspace --episode runs/smoke_episode --call "WRITE_FILE('scratch/check.py', 'print(2 + 3)')" >/tmp/docshell_r1_write.json
  python -m docshell_r1.cli tool --workspace runs/smoke_workspace --episode runs/smoke_episode --call "RUN_PYTHON_FILE('scratch/check.py')" >/tmp/docshell_r1_runpy.json
fi

echo "DocShell-R1 smoke test completed."
