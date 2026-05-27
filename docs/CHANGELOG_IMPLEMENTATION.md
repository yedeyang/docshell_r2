# DocShell-R1 Implementation Change Log

This file records code-level changes made to the DocShell-R1 project. Keep it
updated whenever the implementation changes.

## 2026-05-26 — Separate Document Workspace and Episode Workspace

### Why

The previous prototype stored document files, evidence notes, scratch scripts,
and blackboard state in the same workspace directory. That was acceptable for a
single smoke-test question but unsafe for MMLongBench-style evaluation because
multiple questions can share the same PDF. Query-specific notes from one
question must not leak into another question.

### What Changed

- Added an `EpisodeWorkspace` abstraction for per-question state.
- Kept `DocumentWorkspace` as the question-agnostic, reusable document
  workspace.
- Updated tool execution so document-reading tools read from the document
  workspace, while state-writing tools write to the episode workspace.
- Added episode-local files:
  - `blackboard.json`
  - `evidence_notes.jsonl`
  - `rejected_pages.jsonl`
  - `trace.json`
  - `scratch/`
- Updated CLI commands to accept `--episode` for query-time commands.
- Updated tests and docs to cover the split.

### Affected Files

- `src/docshell_r1/schema.py`
- `src/docshell_r1/episode.py`
- `src/docshell_r1/tools.py`
- `src/docshell_r1/agent.py`
- `src/docshell_r1/cli.py`
- `tests/test_workspace_tools.py`
- `README.md`
- `docs/METHOD.md`

## 2026-05-26 — Repository-Like Executable Document Workspace

### Why

The first implementation exposed typed document tools but did not fully embody
the "coding agents as long-context processors" idea. The workspace needed to
look and behave more like a repository: files, line-based text, searchable
directories, notes, and scratch scripts.

### What Changed

- Added repo-like workspace output:
  - `overview.md`
  - `pages/pXXXX/text.md`
  - `pages/pXXXX/lines.jsonl`
  - `pages/pXXXX/regions.json`
  - `pages/pXXXX/regions/*`
  - `notes/`
  - `scratch/`
- Added native workspace actions:
  - `LIST_DIR`
  - `READ_FILE`
  - `GREP`
  - `WRITE_FILE`
  - `RUN_PYTHON_FILE`
  - `PATCH_FILE`
- Added document/evidence actions:
  - `LIST_REGIONS`
  - `READ_REGION`
  - `READ_CROP`
  - `EXTRACT_CHART`
  - `MAKE_NOTE`
  - `VERIFY_CLAIM`
  - `VERIFY_COMPLETENESS`
  - `ABSTAIN`
- Updated the heuristic pilot to write evidence notes and check evidence
  completeness.

### Affected Files

- `src/docshell_r1/actions.py`
- `src/docshell_r1/schema.py`
- `src/docshell_r1/workspace.py`
- `src/docshell_r1/tools.py`
- `src/docshell_r1/agent.py`
- `tests/`
- `README.md`
- `docs/METHOD.md`

## 2026-05-25 — Initial Minimal Tool-Use Prototype

### Why

Create a clean remote-only implementation of the DocShell-R1 plan under
`/workspace/ydy/docshell_r1`, without relying on VRJ/HiPaC experiment documents.

### What Changed

- Added Python package scaffold.
- Added PDF workspace builder with page rendering, OCR text extraction, and
  region extraction.
- Added typed action parser.
- Added initial tools:
  - `SEARCH_TEXT`
  - `RETRIEVE_PAGE`
  - `READ_PAGE`
  - `CROP`
  - `EXTRACT_TABLE`
  - `PYTHON`
  - `VERIFY`
  - `FINAL`
- Added heuristic training-free pilot agent.
- Added SFT export, reward scaffolding, SPO advantage computation, CLI, tests,
  and remote smoke script.

### Affected Files

- `pyproject.toml`
- `README.md`
- `src/docshell_r1/*`
- `tests/*`
- `scripts/smoke_remote.sh`
