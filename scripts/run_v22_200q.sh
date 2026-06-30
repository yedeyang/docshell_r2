#!/bin/bash
# Run docshell_r2 v22 (R1/R2/R3 soft heuristics, no R4/R5) on 200-q subset
# Uses v19 (MinerU-first) workspaces — only prompt changed.
set -e
cd /workspace/ydy/docshell_r2

export ANTHROPIC_API_KEY="sk-op1riRBXK6DKzf21Ec7odgO8nazJ09D7"

OUT_RUN=runs/mmlong_opus48_v22
mkdir -p "$OUT_RUN"

PYTHONPATH=src /workspace/ydy/miniconda3/envs/colqwen/bin/python -m docshell_r1.cli \
    batch-mmlong \
    --samples-path runs/mmlong_opus48_200/samples_200.json \
    --workspaces-root runs/mmlong_v19_workspace/workspaces \
    --runs-root "$OUT_RUN/run" \
    --out "$OUT_RUN/predictions.jsonl" \
    --concurrency 12 \
    --skip-existing \
    --agent llm \
    --provider anthropic \
    --model claude-opus-4-8-cc \
    --api-base https://api-gateway.glm.ai \
    --api-key-env ANTHROPIC_API_KEY \
    --max-steps 24 \
    --temperature 0.0 \
    --max-tokens 2048 \
    --vision \
    --image-max-dim 1568 \
    --max-images-per-obs 2 \
    --max-images-per-episode 40
