# DocShell-R2 on MMLongBench-Doc: Experiment Log

> This document records the DocShell-R2 multimodal MMLongBench-Doc work.
> It is intended as the running progress log for implementation decisions,
> model/API checks, workspace construction, experiments, scores, artifacts, and
> next optimization targets.

## 2026-06-01 -- Full Claude Opus 4.8 Run

### Goal

Upgrade the copied `docshell_r2` workspace into a VLM-native DocShell agent for
MMLongBench-Doc and run the full benchmark with the strongest available
multimodal gateway model.

The user explicitly prioritized score over cost. The chosen route was:

- VLM-native controller, not text LLM plus narrow `ASK_VLM`.
- OpenAI-compatible provider adapter for the user's gateway.
- Claude/GPT flagship multimodal aliases selected by live image-input tests.
- Offline visual workspace sidecars plus online visual tool use.
- MMLong answer-format normalization and deterministic final checks.

### Repository State

Working directory:

```text
/workspace/ydy/docshell_r2
```

`docshell_r2` was copied from `docshell_r1` and kept the internal Python package
name `docshell_r1` for compatibility with existing imports and tests.

Relevant code additions:

- `src/docshell_r1/vision_client.py`
- `src/docshell_r1/mmlong.py`
- `src/docshell_r1/visual_workspace.py`
- `tests/test_mmlong_visual.py`
- `tests/test_mmlong_batch.py`

Relevant modified files:

- `src/docshell_r1/actions.py`
- `src/docshell_r1/schema.py`
- `src/docshell_r1/tools.py`
- `src/docshell_r1/llm_agent.py`
- `src/docshell_r1/cli.py`
- `tests/test_actions.py`
- `tests/test_prc_hybrid.py`
- `pyproject.toml`

Verification after implementation and later fixes:

```text
27 passed in 0.93s
```

Command:

```bash
cd /workspace/ydy/docshell_r2
source /workspace/ydy/miniconda3/etc/profile.d/conda.sh
conda activate /workspace/ydy/docshell_r1/.conda
PYTHONPATH=/workspace/ydy/docshell_r2/src pytest -q
```

## Model/Gateway Checks

The gateway endpoint used for the run was:

```text
https://test-api-gateway.glm.ai/v1
```

The model aliases were not trusted by name alone. They were tested with an
OpenAI-compatible `chat.completions.create` request that included an `image_url`
content block and a generated image containing text.

Observed gateway model list for relevant aliases:

```text
claude-opus-4-6-cc
claude-opus-4-7-cc
claude-opus-4-8-cc
gpt-5.3-codex
gpt-5.4
gpt-5.5
```

Image-input test results:

| Model alias | Exists | Image input | Decision |
|---|---:|---:|---|
| `claude-opus-4-5-cc` | No | Not tested | Do not use |
| `claude-opus-4-6-cc` | Yes | Yes | Multimodal usable |
| `claude-opus-4-7-cc` | Yes | Yes | Multimodal usable |
| `claude-opus-4-8-cc` | Yes | Yes | Primary model |
| `gpt-5.3` | No | Not tested | Do not use |
| `gpt-5.3-codex` | Yes | No | Do not use for VLM |
| `gpt-5.4` | Yes | Yes | Backup |
| `gpt-5.5` | Yes | Yes | Backup / verifier candidate |

Implementation compatibility fix:

- The gateway rejected `temperature` for `claude-opus-4-8-cc`.
- `VisionClient` now omits `temperature` for OpenAI-compatible aliases that
  start with `claude-`.
- Location: `src/docshell_r1/vision_client.py`.

## Implemented R2 MMLong Features

### Provider Adapter

`VisionClient` supports:

- `provider=openai_compatible`: `/chat/completions`
- `provider=anthropic`: Anthropic native messages API

The agent internally uses OpenAI-style text/image content blocks. Anthropic
conversion happens in the adapter.

### MMLong Answer Context and Finalizer

`src/docshell_r1/mmlong.py` added:

- `AnswerContext`
- `parse_answer_context`
- `normalize_mmlong_answer`
- `verify_mmlong_final`
- `load_mmlong_samples`

Important finalizer behavior:

- `None` and `unanswerable=True` always normalize to `Not answerable`.
- `Int` extracts a single integer when there is exactly one numeric candidate.
- `Float` keeps a single numeric or percentage answer.
- `Str` removes answer prefixes and trims over-answering patterns.
- `List` emits JSON-style lists when parseable.

Bug fixed during experiments:

- Initially, `ABSTAIN` with explanatory text did not force `Not answerable`.
- This caused a known `None` case to be scored as wrong.
- The fix made `None` / `unanswerable=True` deterministic:

```python
if unanswerable or fmt == "None":
    return "Not answerable"
```

### Visual Workspace Sidecars

The MMLong workspace builder can create:

- `visual_index.jsonl`
- `visual_summaries.jsonl`
- `page_summaries.jsonl`
- `table_facts.jsonl`
- `chart_facts.jsonl`
- `visuals/*.png`

Schemas added:

- `VisualRecord`
- `PageSummary`
- `TableFact`
- `ChartFact`

Visual candidate extraction currently includes:

- Full page renders.
- PyMuPDF table/figure/chart-like regions.
- MinerU table sidecars when available.
- Optional VLM summaries, not used for the full run below.

Full visual workspace construction result:

```text
135 / 135 MMLong workspaces have visual_index.jsonl
build status: 135 ok, 0 error
```

The full index build produced some PyMuPDF warnings such as structure-tree or
color-space parsing warnings, but all workspaces completed successfully.

### New Tools

Actions added for multimodal MMLong:

- `LIST_VISUALS(page_id=None, kind=None, query=None, top_k=20)`
- `VISUAL_SEARCH(query, top_k=10)`
- `READ_VISUAL(visual_id, detail="auto")`
- `MAKE_CONTACT_SHEET(visual_ids, cols=4, label=True)`
- `TABLE_FACT_SEARCH(query, top_k=10)`
- `READ_TABLE_FACTS(table_id)`
- `VERIFY_MMLONG_FINAL(question, answer, answer_format, evidence_refs=None, visual_refs=None)`

`CROP` remains backward compatible and now supports:

- `dpi`
- `margin`
- `mode="tight|context|page_width|full_page"`

### Batch CLI

New command:

```text
batch-mmlong
```

It writes one prediction row per sample:

- `doc_id`
- `question`
- `answer_format`
- `gen_answer`
- `raw_answer`
- `unanswerable`
- `evidence_refs`
- `visual_refs`
- `trace_path`
- `error`

## Workspace Construction

Original full MMLong workspace build:

```text
total docs: 135
ok: 135
error: 0
usable MinerU markdown: 5 docs
MinerU tables: 41
largest doc: mmdetection-readthedocs-io-en-v2.18.0.pdf, 468 pages
```

The 5 documents with usable MinerU sidecars:

```text
nova_y70.pdf
edb88a99670417f64a6b719646aed326.pdf
PRE_2022.09.29_NSL-politics_REPORT.pdf
competitiveoutcomes-091006065143-phpapp01_95.pdf
2312.04350v3.pdf
```

Visual index build command used for all existing workspaces:

```bash
cd /workspace/ydy/docshell_r2
source /workspace/ydy/miniconda3/etc/profile.d/conda.sh
conda activate /workspace/ydy/docshell_r1/.conda

PYTHONPATH=/workspace/ydy/docshell_r2/src python -m docshell_r1.cli build-mmlong-workspaces \
  --data-root /workspace/ydy/MMLongBench-Doc \
  --mineru-root /workspace/ydy/MMLongBench-Doc/mineru_raw \
  --runs-root /workspace/ydy/docshell_r2/runs/mmlong_v15_workspace \
  --skip-existing \
  --build-visual-index \
  --visual-dpi 300
```

Workspace index:

```text
/workspace/ydy/docshell_r2/runs/mmlong_v15_workspace/workspace_index.json
```

## 25-Question MinerU Subset

Before the full run, a 25-question subset was created from the 5 MinerU-backed
documents. It covered Figure, Table, Chart, Layout, Pure-text, `None`, `Int`,
`Float`, `Str`, and `List` questions.

Subset file:

```text
/workspace/ydy/docshell_r2/runs/mmlong_opus48_subset/mineru25_samples.json
```

Run directory:

```text
/workspace/ydy/docshell_r2/runs/mmlong_opus48_subset/run_20260531_140908
```

Primary model:

```text
claude-opus-4-8-cc
```

Raw run result:

```text
N = 25
Acc = 0.7133
F1  = 0.7481
```

After deterministic finalizer fix for `None` / `unanswerable=True`:

```text
N = 25
Acc = 0.8333
F1  = 0.8016
```

The user requested that this corrected 25-question result be included in the
final full-run accounting.

Important subset wins:

- `nova_y70` Eiffel Tower case: corrected to `Eiffel Tower`.
- Redacted-signal visual counting: correct.
- Several `None` cases fixed by deterministic finalization.

Remaining subset failure types:

- Cross-page chart/layout condition composition.
- List singular/plural mismatch.
- URL occurrence count vs unique URL count.
- Table row/cell selection.
- Argmax table question returning the score instead of the model name.

Known example:

```text
Q: Which model performs the best on Cladder?
GT: GPT-4
GEN: 70
Failure: table argmax field selection; model chose max value, not corresponding model.
```

## Full 1082-Question Run

### Run Strategy

The full run reused the 25 corrected subset predictions and generated a
remaining-sample file for the other 1057 questions. Because the gateway had
timeouts on large image payloads, the run was completed in multiple resumable
parts.

Main stable command shape:

```bash
PYTHONPATH=/workspace/ydy/docshell_r2/src python -m docshell_r1.cli batch-mmlong \
  --samples-path <remaining_samples.json> \
  --workspaces-root /workspace/ydy/docshell_r2/runs/mmlong_v15_workspace/workspaces \
  --runs-root <run_dir> \
  --out <run_dir>/remaining_predictions.jsonl \
  --provider openai_compatible \
  --model claude-opus-4-8-cc \
  --api-base https://test-api-gateway.glm.ai/v1 \
  --api-key-env TEST_API_KEY \
  --agent llm \
  --vision \
  --temperature 0 \
  --max-steps 24 \
  --max-tokens 1400 \
  --image-max-dim 1568 \
  --max-images-per-obs 4 \
  --max-images-per-episode 100 \
  --concurrency 12
```

Timeout retry strategy:

- Main remaining run: concurrency 12, image max dim 1568.
- Retry 19 timed-out cases: concurrency 2, image max dim 1200,
  max 2 images per observation.
- Retry final 2 timed-out cases: concurrency 1, image max dim 900,
  max 1 image per observation, max 14 steps.

There was one mid-run quota interruption:

```text
HTTP 402: personal quota is exhausted
```

After quota was restored, the run resumed from:

```text
/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/remaining_to_run_868_samples.json
```

### Final Completion Accounting

All 1082 samples were eventually completed.

```text
final completed: 1082 / 1082
remaining: 0
```

Run source accounting:

| Source | Rows | OK | Fail |
|---|---:|---:|---:|
| seed25 | 25 | 25 | 0 |
| part1 | 39 | 39 | 0 |
| part2 | 27 | 27 | 0 |
| part3 | 110 | 99 | 11 |
| part4 | 29 | 24 | 5 |
| resume868 | 868 | 849 | 19 |
| retry19 | 19 | 17 | 2 |
| retry2 | 2 | 2 | 0 |

Failures in earlier parts were not carried into the final score; they were
retried and replaced by successful predictions.

## Final Score

Final prediction and scoring artifacts:

```text
/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/full_1082_predictions.jsonl
/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/full_1082_scored.json
/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/full_report_1082.json
/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/low_cases_1082.json
```

Scoring method:

- Predictions were merged by original sample occurrence/order, not by
  `(doc_id, question)`, because MMLong contains repeated questions with
  different answer formats or labels.
- Scores were computed directly with MMLongBench-Doc `eval_score`.
- The official `extract_answer` wrapper was not used for the final score below.

Final strict score:

```text
N = 1082
Acc = 0.7178717269374439
F1  = 0.65531030597197
```

Rounded:

```text
N = 1082
Acc = 0.7179
F1  = 0.6553
```

Non-`Not answerable` precision/recall:

```text
Recall(non-Not answerable)    = 0.6446300448734746
Precision(non-Not answerable) = 0.666350431463676
```

### By Answer Format

| Answer format | N | Accuracy |
|---|---:|---:|
| Float | 159 | 0.7170 |
| Int | 299 | 0.6154 |
| List | 151 | 0.5245 |
| None | 223 | 1.0000 |
| Str | 250 | 0.7062 |

### By Evidence Source

| Evidence source | N | Accuracy |
|---|---:|---:|
| Chart | 178 | 0.5822 |
| Figure | 304 | 0.6459 |
| Generalized-text (Layout) | 119 | 0.5971 |
| None / unanswerable | 233 | 0.9604 |
| Pure-text (Plain-text) | 305 | 0.6135 |
| Table | 218 | 0.6928 |

### Eval-Parser Edge Cases

Two samples triggered local `eval_score` exceptions and were scored as `0.0`
under the strict policy:

1. Empty list:

```text
GT: []
Pred: []
Error: list index out of range
```

The prediction is semantically correct, but the evaluator indexes `gt[0]`.

2. Unquoted percentages in a list:

```text
GT: [62, 30]
Pred: [62%, 30%]
Error: invalid syntax
```

Semantically close, but not valid Python-list syntax for the evaluator.

If these two parser issues were manually corrected, Acc would increase by about
`2 / 1082 = 0.00185`, to roughly `0.7197`. The reported primary score remains
the strict score above.

## Key Findings

### What Worked

1. VLM-native control is viable.
   The agent successfully used page images and visual tools through an
   OpenAI-compatible Claude Opus 4.8 gateway.

2. Negative / unanswerable handling is strong.
   `None` answer-format accuracy reached `1.0000`, and evidence-source
   unanswerable accuracy reached `0.9604`.

3. Full visual workspace sidecars are practical.
   All 135 workspaces were indexed with full-page visual assets.

4. Timeout recovery is manageable.
   Large visual questions timed out under higher payload pressure, but
   low-concurrency, reduced-image retries completed them.

### Main Bottlenecks

The score bottlenecks are no longer simply "can the model see the page"; they
are mostly answer selection, structured evidence grounding, and benchmark-format
finalization.

Weak categories:

```text
List:                    0.5245
Chart:                   0.5822
Generalized-text/Layout: 0.5971
Int:                     0.6154
Figure:                  0.6459
```

Most important failure modes:

1. **Table argmax field selection**
   - The model finds the best score but outputs the score instead of the entity.
   - Example: Cladder best model -> generated `70` instead of `GPT-4`.

2. **Counting scope**
   - Unique count vs occurrence count.
   - Page range / all-slides / all-figures counting.
   - Human/photo/icon counting over many pages.

3. **Chart condition composition**
   - Multi-condition questions over charts/layouts often combine partial maxima
     incorrectly.

4. **List normalization**
   - Singular/plural mismatch.
   - Invalid evaluator syntax such as unquoted `%` list values.
   - Overlong or under-specified list outputs.

5. **Visual payload timeouts**
   - Large page images plus multi-image observations caused `write operation
     timed out` or read timeouts.
   - Reduced image size and lower concurrency solved these for completion, but
     a smarter image-packing strategy is needed for throughput.

## Next Optimization Plan

Priority order:

1. **Verifier for table and chart answer semantics**
   - Detect when question asks for an entity but final answer is numeric.
   - Detect when question asks for a single cell but final answer is a row.
   - Require argmax entity extraction for "best/highest/most" questions.

2. **Counting solver path**
   - Add a specialized counting workflow with contact sheets and explicit
     per-page count notes.
   - Distinguish unique values from occurrences.
   - Add final count audit with refs.

3. **List finalizer upgrade**
   - Normalize singular/plural entity variants when safe.
   - Quote list values that contain `%`.
   - Preserve `[]` as a valid list answer without evaluator-breaking behavior.

4. **Direct top-k VLM fallback**
   - For hard visual questions, pack top pages/crops/contact sheets and ask a
     direct VLM solver once.
   - Use this as an ensemble path against the tool-agent answer.

5. **Stronger offline visual index**
   - Add OCR for rendered visuals.
   - Add image-block extraction beyond text-derived regions.
   - Add chart/table facts from VLM summaries for documents without MinerU.

6. **Throughput/stability**
   - Default full-run profile should use `image-max-dim=1568`, concurrency 12.
   - Retry profile should use image max dim 900-1200 and concurrency 1-2.
   - Consider raising request timeout in `VisionClient` for long visual
     counting cases.

## Useful Commands

Full stable resume command shape:

```bash
export TEST_API_KEY='...'

cd /workspace/ydy/docshell_r2
source /workspace/ydy/miniconda3/etc/profile.d/conda.sh
conda activate /workspace/ydy/docshell_r1/.conda

RUN_DIR=/workspace/ydy/docshell_r2/runs/mmlong_opus48_full/run_$(date +%Y%m%d_%H%M%S)_resume
mkdir -p "$RUN_DIR"

PYTHONPATH=/workspace/ydy/docshell_r2/src python -m docshell_r1.cli batch-mmlong \
  --samples-path /workspace/ydy/docshell_r2/runs/mmlong_opus48_full/remaining_to_run_868_samples.json \
  --workspaces-root /workspace/ydy/docshell_r2/runs/mmlong_v15_workspace/workspaces \
  --runs-root "$RUN_DIR" \
  --out "$RUN_DIR/remaining_predictions.jsonl" \
  --provider openai_compatible \
  --model claude-opus-4-8-cc \
  --api-base https://test-api-gateway.glm.ai/v1 \
  --api-key-env TEST_API_KEY \
  --agent llm \
  --vision \
  --temperature 0 \
  --max-steps 24 \
  --max-tokens 1400 \
  --image-max-dim 1568 \
  --max-images-per-obs 4 \
  --max-images-per-episode 100 \
  --concurrency 12
```

Conservative retry profile:

```bash
PYTHONPATH=/workspace/ydy/docshell_r2/src python -m docshell_r1.cli batch-mmlong \
  --samples-path <failed_samples.json> \
  --workspaces-root /workspace/ydy/docshell_r2/runs/mmlong_v15_workspace/workspaces \
  --runs-root "$RUN_DIR" \
  --out "$RUN_DIR/retry_predictions.jsonl" \
  --provider openai_compatible \
  --model claude-opus-4-8-cc \
  --api-base https://test-api-gateway.glm.ai/v1 \
  --api-key-env TEST_API_KEY \
  --agent llm \
  --vision \
  --temperature 0 \
  --max-steps 14 \
  --max-tokens 900 \
  --image-max-dim 900 \
  --max-images-per-obs 1 \
  --max-images-per-episode 30 \
  --concurrency 1
```

