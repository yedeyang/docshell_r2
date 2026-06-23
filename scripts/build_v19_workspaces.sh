#!/bin/bash
# Build v19 workspaces (MinerU-first) for 99 docs used in 200-q subset
set -e
cd /workspace/ydy/docshell_r2

# Build doc-id args from samples_200.json
DOC_ARGS=$(python3 -c "
import json
samples = json.load(open('runs/mmlong_opus48_200/samples_200.json'))
docs = sorted({s['doc_id'] for s in samples})
print(' '.join(f'--doc-id {d}' for d in docs))
")

# Use colqwen env (has docshell_r1 installed via pip -e)
PYTHONPATH=src /workspace/ydy/miniconda3/envs/colqwen/bin/python -m docshell_r1.cli \
    build-mmlong-workspaces \
    --data-root /workspace/ydy/MMLongBench-Doc \
    --mineru-root /workspace/ydy/MMLongBench-Doc/mineru_raw \
    --runs-root runs/mmlong_v19_workspace \
    --build-visual-index \
    --visual-dpi 300 \
    $DOC_ARGS 2>&1 | tail -200
