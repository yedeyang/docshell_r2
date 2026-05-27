# DocShell-R1 Method Specification

## 1. Positioning

DocShell-R1 is a multimodal long-document understanding framework that converts
a PDF into a repository-like executable workspace rather than a passive long
context. A single policy agent answers questions by issuing typed actions over
files, OCR text, page images, cropped regions, table-like text, evidence notes,
and scratch Python scripts. Every final answer must expose the evidence path
used to produce it.

The method intentionally avoids relying on any prior VRJ/HiPaC experiment
documents, numbers, or claims. Existing parsers and retrievers are used only as
infrastructure. The contribution is the agentic, executable document interaction
loop and the dense action-level training interface.

## 2. Research Claim

Long multimodal document QA improves when evidence acquisition is externalized
as executable tool use, with auditable intermediate actions and dense action
feedback, rather than handled by one-shot retrieval or prompt-only multi-agent
chains.

The method is motivated by four public research lines:

- Coding agents as long-context processors: externalizing long-context handling
  into file/workspace operations.
- UniDoc-RL / VRAG-RL: coarse-to-fine visual RAG with hierarchical actions and
  dense rewards.
- MM-Doc-R1: multi-turn document QA agents and SPO-style trajectory baselines.
- MemReread: decomposing long-context reasoning into read, inspect, reread, and
  memory update behavior.

DocShell-R1 combines these ideas in a document-workspace setting: instead of
forcing the VLM to consume all pages, the policy learns to operate on the
document with tools.

## 3. System Architecture

The system has five layers:

1. **Document Workspace Builder**
   - Input: PDF.
   - Output: a workspace directory containing page images, thumbnails, OCR text,
     layout-like text regions, crops, and `manifest.json`.

2. **Executable Document Workspace**
   - Pages, regions, text lines, notes, and scratch scripts are materialized as
     files.
   - The agent can navigate and manipulate the workspace with native
     coding-agent-like file operations.

3. **Typed Action Language**
   - A strict, parseable function-call interface.
   - Actions are validated before execution.
   - Observations are JSON-serializable for SFT/RL trace collection.

4. **Tool Executor**
   - Executes actions against the workspace.
   - Returns structured observations.
   - Keeps tool behavior deterministic where possible.

5. **Single Policy Agent**
   - Plans evidence needs.
   - Calls tools.
   - Reads observations.
   - Refines search and evidence selection.
   - Verifies the answer.
   - Emits `FINAL(...)`.

6. **Training and Evaluation Layer**
   - Exports traces as SFT JSONL records.
   - Computes dense rewards.
   - Provides SPO-style advantage computation for later RL.
   - Reports answer and evidence metrics.

The v1 implementation includes a heuristic policy agent to validate the loop.
The intended research system replaces this policy with a learned VLM/LLM policy.

## 4. Document Workspace

For each PDF, DocShell-R1 creates:

```text
workspace/
  manifest.json
  overview.md
  pages/
    p0001/
      page.png
      text.md
      lines.jsonl
      regions.json
      regions/
        p1_r0.md
        ...
    ...
  thumbs/
    page_0001.png
    page_0002.png
    ...
  crops/
    ...
  notes/
    blackboard.json
    evidence_notes.jsonl
    rejected_pages.jsonl
  scratch/
    ...
```

### 4.1 Manifest Fields

`manifest.json` stores:

- `pdf_path`: original PDF path.
- `workspace_dir`: workspace root.
- `page_count`: number of pages.
- `pages`: list of page records.

Each page record contains:

- `page_id`: 1-indexed page id.
- `width`, `height`: PDF page dimensions.
- `text`: extracted OCR/text layer content from PyMuPDF.
- `image_path`: rendered full-page image.
- `thumbnail_path`: rendered thumbnail image.
- `regions`: extracted text blocks treated as lightweight regions.

Each region contains:

- `region_id`: stable id, e.g. `p1_r3`.
- `page_id`: page id.
- `kind`: one of `text`, `table`, `figure`, `chart`, `unknown`.
- `bbox`: PDF-coordinate bounding box.
- `text`: region text.
- `score`: optional parser/retriever score.

### 4.2 Parser Assumptions

The v1 parser uses PyMuPDF. It does not claim parser novelty.

Region type inference is heuristic:

- lines with table cues or tabular spacing become `table`;
- figure/chart cue words become `figure` or `chart`;
- all other text blocks default to `text`.

Future versions can replace this with MinerU, Docling, PaddleOCR-VL, layout
detectors, or a stronger table/chart parser without changing the agent interface.

## 5. Typed Action Space

All actions use strict Python-call syntax. Only terminal actions are mandatory.
All evidence-acquisition actions are optional and costed. This is important:
DocShell-R1 is an agentic decision process, not a fixed pipeline.

### 5.0 Native Workspace Actions

These actions are directly inspired by the coding-agent view of long-context
processing as filesystem navigation.

#### `LIST_DIR(path)`

List files/directories in a workspace path.

#### `READ_FILE(path, start_line=None, end_line=None)`

Read a text file or a line range. This is the document analogue of `sed` /
line-based source inspection.

#### `GREP(pattern, path=".", file_glob=None)`

Search workspace files. This is a native discovery action independent of any
retriever.

#### `WRITE_FILE(path, content)`

Write only under `scratch/` or `notes/`.

#### `RUN_PYTHON_FILE(path)`

Run a Python script under `scratch/` and store output in `scratch/*.out`.

#### `PATCH_FILE(path, old, new)`

Patch a scratch or notes file. This enables iterative script refinement.

### 5.1 `SEARCH_TEXT(query, top_k)`

Search OCR text and return page-ranked snippets.

Input:

- `query`: natural-language query.
- `top_k`: number of results.

Output:

- `results`: list of `{page_id, score, snippet}`.

Current implementation uses lexical scoring as infrastructure. It is not a
research contribution.

### 5.2 `RETRIEVE_PAGE(query, top_k)`

Return coarse candidate pages. In v1 this calls the same lexical backend as
`SEARCH_TEXT`.

In the full research system, this can be replaced by ColPali, ColQwen, BM25,
BGE-M3, hybrid RRF, or any other off-the-shelf retriever.

### 5.3 `READ_PAGE(page_id)`

Return page image path, OCR text, snippet, and regions.

This is the main bridge from retrieval into visual/textual evidence inspection.

### 5.4 `CROP(page_id, bbox_or_region_id)`

Create a focused crop from a page.

Input:

- `page_id`: page id.
- `bbox_or_region_id`: either `[x0, y0, x1, y1]` or a region id.

Output:

- `crop_path`.
- resolved `bbox`.

This action supports UniDoc-RL-style active visual perception while remaining
workspace-native.

### 5.4.1 `LIST_REGIONS(page_id, region_type=None)`

List page regions, optionally filtered by type.

### 5.4.2 `READ_REGION(region_id)`

Read a region's text and coordinates.

### 5.4.3 `READ_CROP(crop_path)`

Inspect metadata for an existing crop. A future model-backed implementation can
replace this with VLM crop reading.

### 5.5 `EXTRACT_TABLE(page_id_or_region_id)`

Extract table-like text as markdown when available.

Input:

- page id or region id.

Output:

- `markdown`.
- `raw_text`.
- `page_id`.
- `region_id`.

The v1 implementation uses text-block heuristics, not a full table parser.
Future versions can connect Camelot, PaddleOCR-VL, MinerU, or chart-to-data
models.

### 5.6 `PYTHON(code)`

Run deterministic calculation code over extracted values.

The v1 execution environment exposes a small built-in set:

- `abs`, `min`, `max`, `sum`, `len`, `round`, `sorted`, `range`
- `float`, `int`, `str`
- `math`
- `print`

This is intended for simple arithmetic, comparisons, percentages, and table
post-processing. It is not intended for arbitrary system operations.

For coding-agent-style experiments, prefer the scratch lifecycle:

```text
WRITE_FILE("scratch/solve.py", code)
RUN_PYTHON_FILE("scratch/solve.py")
PATCH_FILE("scratch/solve.py", old, new)
RUN_PYTHON_FILE("scratch/solve.py")
```

### 5.7 `VERIFY(answer, evidence_refs)`

Check whether cited evidence supports an answer.

Input:

- `answer`: final candidate answer.
- `evidence_refs`: refs such as `p1`, `p3:p3_r4`, or JSON refs.

Output:

- `supported`: boolean.
- `support_score`: lexical support score in v1.
- `evidence_preview`.

The v1 verifier is lexical and lightweight. The research version should replace
or augment it with an LLM/VLM verifier.

### 5.8 `FINAL(answer, evidence_refs, confidence, unanswerable)`

Terminate the trajectory.

Fields:

- `answer`: final answer string.
- `evidence_refs`: cited pages or regions.
- `confidence`: numeric confidence.
- `unanswerable`: boolean abstention flag.

Every final answer should be grounded in minimal evidence refs.

### 5.9 Evidence and Termination Actions

#### `MAKE_NOTE(content, evidence_refs, note_type="evidence", confidence=0.5)`

Append a compact evidence note to `notes/evidence_notes.jsonl` and update
`notes/blackboard.json`.

#### `VERIFY_CLAIM(claim, evidence_refs)`

Check whether cited evidence supports an intermediate claim and store the claim
verification result in the blackboard.

#### `VERIFY_COMPLETENESS(question, evidence_refs, notes=None)`

Check whether current notes/evidence appear sufficient for finalization.

#### `ABSTAIN(reason, checked_refs)`

Terminate as unanswerable after sufficient attempted evidence acquisition.

## 6. Agent Loop

The intended policy is not a fixed workflow. Each episode is a typed-action
decision process. The policy may skip overview, crop, table extraction, Python,
and verification when unnecessary.

Typical behavior:

1. Read the question.
2. Decide initial evidence needs.
3. Search text and/or retrieve pages.
4. Read candidate pages.
5. Crop or extract table/chart regions when page-level evidence is too noisy.
6. Use Python for deterministic numerical reasoning when needed.
7. Verify whether the answer is supported.
8. If evidence is insufficient, continue searching or reading.
9. Emit `FINAL(...)` or `ABSTAIN(...)`.

The policy is single-agent. This is a deliberate design choice:

- avoids prompt-only role decomposition;
- keeps the trace compact;
- makes SFT/RL credit assignment easier;
- allows direct comparison against multi-agent prompt chains.

## 7. Current v1 Policy

The implemented `HeuristicDocShellAgent` is a training-free pilot, not the final
research policy.

It performs:

1. `SEARCH_TEXT(question, max_pages)`.
2. For front-page questions such as title/author queries, insert page 1.
3. `READ_PAGE` for selected pages.
4. `EXTRACT_TABLE` if table/chart/math cues are detected.
5. Extract a simple answer snippet or title.
6. `VERIFY`.
7. `FINAL`.

This pilot validates the tool interface and trace format. It is intentionally
not presented as the final method.

## 8. Training Setup

The final method should use **SFT -> SPO/RL**.

### 8.1 SFT Cold Start

SFT teaches the policy valid tool syntax and basic evidence-acquisition behavior.

Training records contain:

- system prompt;
- user question;
- assistant typed action;
- tool observation;
- repeated action/observation turns;
- final answer;
- full trace metadata.

Sources of SFT trajectories:

- heuristic traces from the v1 agent;
- teacher-generated traces from strong LLM/VLM policies;
- oracle-assisted traces using known evidence pages;
- self-consistency filtered traces.

The implementation provides:

```bash
python -m docshell_r1.cli export-sft \
  --workspace runs/my_workspace \
  --question "..." \
  --answer "..." \
  --out runs/sft.jsonl
```

### 8.2 RL Stage

After SFT, optimize the policy with dense rewards. The RL stage should not train
from scratch.

Recommended algorithm: SPO-style trajectory baseline, following the motivation
of MM-Doc-R1.

For trajectory `i`:

```text
baseline_i = sum_j softmax(sim(traj_i, traj_j)) * reward_j
advantage_i = reward_i - baseline_i
```

`docshell_r1.spo.spo_advantages` implements this reusable part. The caller can
plug the advantages into a PPO/GRPO-style policy loss.

Trajectory embeddings can come from:

- BGE-M3 over the serialized action trace;
- an LLM embedding model;
- a learned trajectory encoder;
- simple bag-of-action features for early experiments.

## 9. Dense Reward Design

The current reward interface computes:

- `R_answer`: token F1 or judged answer correctness.
- `R_page`: evidence page precision/recall blend.
- `R_tool`: fraction of valid tool calls.
- `R_verify`: support score from verifier.
- `R_cost`: penalty for number of turns/tool calls.
- `R_unanswerable`: correct abstention reward when labels exist.

Recommended additions for the next training iteration:

- `R_note_grounding`: whether notes are supported by their refs.
- `R_completeness`: whether evidence covers all required subgoals/gold pages.
- `R_redundancy`: penalty for repeatedly reading irrelevant pages.
- `R_script_success`: whether scratch scripts run successfully and produce
  referenced outputs.

Full target reward:

```text
R_total =
  w_answer       * R_answer
+ w_page         * R_page
+ w_region       * R_region
+ w_tool         * R_tool
+ w_verify       * R_verify
+ w_unanswerable * R_unanswerable
- w_cost         * cost
```

`R_region` is reserved for future crop/region pseudo labels. It can be computed
from teacher-selected regions, layout detector regions, or benchmark-provided
bounding boxes when available.

## 10. Evaluation Protocol

Primary benchmark: MMLongBench-Doc.

Report both answer and process metrics.

### 10.1 Answer Metrics

- accuracy / generalized accuracy under benchmark protocol;
- token F1 when applicable;
- unanswerable detection accuracy;
- per-category breakdown.

### 10.2 Evidence Metrics

- evidence page recall;
- evidence page precision;
- all-evidence-hit;
- number of pages read;
- number of crops;
- number of table extractions;
- number of tool calls;
- latency and token/tool budget.

### 10.3 Required Comparisons

Baselines should include:

- direct long-context VLM;
- standard visual RAG + VLM answerer;
- prompt-only multi-agent document QA;
- SimpleDoc-style pipeline if reproducible;
- MM-Doc-R1 and UniDoc-RL reported numbers where settings are comparable.

### 10.4 Ablations

At minimum:

- remove `CROP`;
- remove `EXTRACT_TABLE`;
- remove `PYTHON`;
- remove `VERIFY`;
- heuristic/prompt policy vs SFT policy;
- SFT-only vs SFT -> SPO/RL;
- answer-only sparse reward vs dense action reward;
- fixed top-k page reading vs agentic tool selection.

## 11. Distinctions From Related Methods

### 11.1 Versus UniDoc-RL

UniDoc-RL learns coarse-to-fine visual RAG actions such as search, select, crop,
and reason.

DocShell-R1 adds coding-agent style executable operations:

- OCR search;
- workspace state;
- explicit page reading;
- table extraction;
- deterministic Python calculation;
- final evidence verification.

### 11.2 Versus MM-Doc-R1

MM-Doc-R1 uses planner/seeker/answer agents with search/read tools.

DocShell-R1 uses:

- a single typed-action policy;
- richer executable workspace tools;
- table/crop/calculation/verification actions;
- direct trace export for SFT/RL.

### 11.3 Versus Prompt Multi-Agent Systems

DocShell-R1 avoids role-only decomposition. Tool observations are executable,
typed, and auditable. This makes failure analysis and training credit assignment
more concrete.

### 11.4 Versus Static Hierarchical / Graph Retrieval

DocShell-R1 does not rely on static document graphs, typed edges, or handcrafted
hierarchical propagation. Structure can be used as parser metadata, but the main
behavior is dynamic evidence acquisition.

## 12. Implementation Map

Current files:

```text
src/docshell_r1/
  actions.py      # strict action parser and formatter
  agent.py        # heuristic training-free pilot agent
  cli.py          # command-line interface
  episode.py      # per-question writable episode workspace
  metrics.py      # answer/evidence metrics
  rewards.py      # dense reward computation
  schema.py       # workspace, evidence, trace dataclasses
  sft.py          # SFT JSONL export
  spo.py          # SPO-style advantage computation
  text.py         # tokenization and lexical utilities
  tools.py        # tool executor and tool implementations
  workspace.py    # PDF workspace builder/loader
```

Tests:

```text
tests/
  test_actions.py
  test_metrics_rewards.py
  test_spo.py
  test_tools.py
```

Smoke script:

```text
scripts/smoke_remote.sh
```

## 13. Known Limitations of v1

- The current policy is heuristic and should be replaced by a learned policy.
- The current retriever is lexical and should be replaced by a strong external
  retriever for serious experiments.
- The current verifier is lexical and should be replaced by a VLM/LLM verifier.
- Table extraction is heuristic and not robust enough for final benchmark claims.
- Chart-to-data extraction is not implemented.
- Region labels are weak text-block regions, not full visual layout parsing.
- No actual SFT or RL training loop is implemented yet; only data/reward/SPO
  scaffolding is present.

## 14. Recommended Next Milestones

1. Add an LLM/VLM typed-action policy wrapper.
2. Run a small MMLongBench-Doc pilot with full trace logging.
3. Generate SFT trajectories from known evidence pages.
4. Train an SFT policy and measure invalid-action rate.
5. Add a stronger verifier.
6. Add a stronger table/chart extraction backend.
7. Run SFT-only vs heuristic vs fixed retrieval.
8. Add SPO/RL once SFT behavior is stable.

## 15. Minimal Repro Commands

```bash
cd /workspace/ydy/docshell_r1
source /workspace/ydy/miniconda3/etc/profile.d/conda.sh
conda activate /workspace/ydy/docshell_r1/.conda

python -m pytest -q

python -m docshell_r1.cli build \
  --pdf fixtures_vrag.pdf \
  --out runs/smoke_workspace

python -m docshell_r1.cli ask \
  --workspace runs/smoke_workspace \
  --episode runs/smoke_episode \
  --question "What is the paper title?"

python -m docshell_r1.cli export-sft \
  --workspace runs/smoke_workspace \
  --episode runs/smoke_episode_sft \
  --question "What is the paper title?" \
  --answer "VRAG-RL: Empower Vision-Perception-Based RAG for Visually Rich Information Understanding via Iterative Reasoning with Reinforcement Learning" \
  --out runs/sample_sft.jsonl
```
