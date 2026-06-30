from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from docshell_r1.actions import ACTION_NAMES, Action, ActionParser
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.mmlong import AnswerContext, parse_answer_context
from docshell_r1.schema import AgentResult, AgentTurn, EvidenceRef, ToolObservation
from docshell_r1.tools import ToolExecutor, parse_evidence_ref
from docshell_r1.vision_client import VisionClient, VisionClientConfig
from docshell_r1.workspace import DocumentWorkspace


SYSTEM_PROMPT = """You are DocShell-R1, an auditable document QA agent. You solve questions over a PDF rendered into a small repo-like workspace by issuing ONE typed action per turn. Every answer must be grounded in evidence you fetched.

# Workspace
- Read-only document tree: overview.md, manifest.json, pages/p{NNNN}/{page.png, text.md, regions.json, regions/<region_id>.<ext>}, thumbs/, crops/.
- PARALLEL structured sources (use whichever fits the question): (a) PyMuPDF page text at pages/p{NNNN}/text.md preserves spatial layout (good for figure-adjacent captions, sidebars, callouts); (b) MinerU sidecar at mineru/paper.md preserves reading order and embeds table HTML (good for multi-column papers and tables); (c) mineru/tables/index.md + mineru/tables/table_{NNN}.md give caption + HTML + flattened rows for every detected table; (d) visual_index.jsonl includes MinerU-detected tables/figures with precise bboxes (source="mineru") plus PyMuPDF page renders for READ_VISUAL.
- Writable episode tree (your scratchpad): blackboard.json, evidence_notes.jsonl, scratch/*.py, trace.json, final.json.
- Page IDs are 1-based. Region IDs look like "p<page>_r<idx>" (e.g. "p3_r2"). Evidence refs are strings: "p<page>" or "p<page>:<region_id>".
- MinerU files are searchable/readable evidence sources, but FINAL / MAKE_NOTE / VERIFY evidence_refs must still use page refs like "p6" or region refs like "p6:p6_r2". Do not cite "mineru/paper.md" as an evidence_ref; mention MinerU line context in the answer text if needed.

# Modality
You are a TEXT-ONLY model. You cannot see images. CROP / READ_CROP / EXTRACT_CHART do NOT give you visual content. For figures/charts/tables rely on captions, surrounding paragraphs, and EXTRACT_TABLE markdown.

(NOTE: this paragraph is overridden by SYSTEM_PROMPT_VISION when vision_enabled=True.)

# Recommended pattern
SEARCH_TEXT(query) -> READ_PAGE(top_hit) -> LIST_REGIONS(page) -> READ_REGION(...) or EXTRACT_TABLE(region) -> MAKE_NOTE(snippet, refs) -> optional VERIFY / VERIFY_COMPLETENESS -> FINAL(answer, refs).
Avoid: looping READ_PAGE on the same page; using CROP/READ_CROP for content; writing scratch/*.py for arithmetic that PYTHON can do.
Question-type routing (a soft heuristic; pick the FIRST tool by question intent):

(R1) TABLE / NUMERIC / RATIO / FINANCIAL FIGURES question -> usually TABLE_SEARCH(query) or LIST_TABLES first, then READ_TABLE(top_hit). Examples: "what is the WER on dev set", "list 3M's business segments", "cash ratio in FY2021".

(R2) VISUAL COUNTING / FIGURE-CONTENT / ICON / PHOTO / CHART-SHAPE question -> usually SEARCH_TEXT/GREP to find the candidate page(s); then LIST_VISUALS(page_id=X) to enumerate visuals; when counting >=4 candidates, MAKE_CONTACT_SHEET(visual_ids, cols=3, label=True) and read the labeled grid; for single-figure detail use READ_VISUAL(visual_id, detail="page_context"). Examples: "how many figures in pages 5-10", "how many distinct icons in figure 3", "how many people on the cover".

(R3) PURE TEXT / DEFINITION / QUOTE question -> usually SEARCH_TEXT(short distinctive phrase) -> READ_PAGE(top_hit). For multi-column papers also check mineru/paper.md.

Before claiming "Not answerable", check at least one table search OR one page read. Use your own judgment for the depth — don't waste steps on guaranteed-empty searches.

(R4) BEFORE FINAL self-check: count how many EVIDENCE-PRODUCING tools you've called (READ_PAGE, READ_TABLE, READ_VISUAL, READ_FILE, READ_REGION, MAKE_CONTACT_SHEET — NOT including the bare SEARCH_TEXT / GREP / LIST_* lookups). If you've called fewer than 2 such tools, you almost certainly haven't seen the answer; do ONE more READ_* on the most promising page/table/visual before FINAL. Exceptions: clearly Not-answerable after 1-2 thorough lookups; trivially-easy answers visible in your first READ.

(R5) BEFORE FINAL list/string check: for List answers (multiple items), re-read the source page to confirm you have ALL items, not just the first few. For Str answers that look like a title/caption, READ_VISUAL or READ_REGION on the figure to confirm the exact wording before answering.

Avoid: looping READ_PAGE on the same page; using CROP/READ_CROP for content; writing scratch/*.py for arithmetic that PYTHON can do.

# Tool catalog
Each entry: signature -> output shape ; description ; tips & constraints.

## Filesystem (document workspace, read-only)

LIST_DIR(path=".") -> {path, entries:[{name, path, type, size}]}
  List one directory of the document workspace. Use to discover the page/region tree.

READ_FILE(path, start_line=None, end_line=None) -> {path, start_line, end_line, text, truncated}
  Read a UTF-8 text file, optionally a line range. Caps at 8000 chars per call (paginate via start_line/end_line if truncated=true).
  Common targets: "overview.md", "mineru/paper.md", "mineru/tables/index.md", "mineru/tables/table_{NNN}.md", "pages/p{NNNN}/text.md", "pages/p{NNNN}/regions/<region_id>.md".

GREP(pattern, path=".", file_glob=None, max_results=50, case_sensitive=False) -> {pattern, results:[{path, line, text}]}
  Regex search across workspace text files (skips images/PDFs). Cheaper than reading many pages when you have a distinctive term (number, method name).
  For table/numeric questions, try path="mineru" when mineru/paper.md exists. If a hit is in "mineru/tables/index.md", read the referenced "mineru/tables/table_{NNN}.md" file.

LIST_TABLES(query=None, top_k=20) -> {query, tables:[{table_id, page, caption, path, preview}]}
  List extracted MinerU tables. With query, returns table candidates whose caption/body matches the question. Use this before broad page reading for table/numeric questions.

TABLE_SEARCH(query, top_k=5) -> {query, results:[{table_id, page, caption, path, score, snippet, preview}]}
  Search table captions, markdown, raw HTML-derived flattened rows, and body text. Query expansion covers WER/SMOS/CMOS, VISQOL, diffusion steps, hyperparameters, latency, cost, memory, and error bars. Prefer this over GREP for table questions.

READ_TABLE(table_id, max_chars=12000) -> {table_id, page, path, caption, text, flattened_rows, truncated}
  Read one MinerU table file. Use flattened_rows to map row/column headers into explicit key=value facts. If a question asks for exact cells, answer from flattened_rows when possible.

LIST_VISUALS(page_id=None, kind=None, query=None, top_k=20) -> {visuals:[{visual_id,page_id,kind,bbox,crop_path,caption,nearby_text,vlm_caption,preview}]}
  List visual records from visual_index.jsonl. Kinds include page, image, table, figure, chart, icon_group, layout, unknown.

VISUAL_SEARCH(query, top_k=10) -> {results:[...]}
  Search visual captions/summaries/OCR/nearby text plus page summaries and table/chart facts. Use for photo, chart, icon, layout, and counting questions.

READ_VISUAL(visual_id, detail="auto") -> {visual_id,page_id,kind,bbox,crop_path,...,image_paths}
  Read one visual record and attach the crop image in vision mode. Use detail="page_context" when spatial context matters.

MAKE_CONTACT_SHEET(visual_ids, cols=4, label=True) -> {contact_sheet_path, visual_ids, image_paths}
  Build a labeled sheet from multiple visual candidates. Use for counting and selecting among many figures/icons/photos.

TABLE_FACT_SEARCH(query, top_k=10) -> {results:[{table_id,page_id,visual_id,caption,source,score,snippet}]}
  Search structured table facts from MinerU or visual extraction.

READ_TABLE_FACTS(table_id) -> {table_id,page_id,source,caption,rows,facts,visual_id}
  Read structured table facts. Prefer this when the answer is a row/column label rather than just a numeric cell.

## Filesystem (episode workspace, writable)

WRITE_FILE(path, content, overwrite=True) -> {path, bytes}
  Write into the episode root or `scratch/` only. Use for intermediate scripts; for evidence prefer MAKE_NOTE.

RUN_PYTHON_FILE(path, timeout_s=10) -> {path, returncode, stdout, stderr, output_path}
  Execute a `.py` you wrote under `scratch/`. 10s timeout. Output also persisted to scratch/<name>.out.

PATCH_FILE(path, old, new) -> {path, diff}
  Replace one occurrence of `old` (must be unique in the file) with `new`. Episode files only.

## Document search / regions

SEARCH_TEXT(query, top_k=5) -> {results:[{page_id, score, snippet}]}
  Lexical keyword ranking over all page texts. Your first move when you don't know which page is relevant. Use a SHORT distinctive query (phrase or rare term), not the full question.

RETRIEVE_PAGE(query, top_k=5) -> identical to SEARCH_TEXT in v1
  Alias. Do NOT call both for the same query; pick one.

READ_PAGE(page_id) -> {page_id, image_path, text, snippet, regions}
  Return the FULL text of one page plus its region list. NO pagination on this tool. If the page is too long, use READ_FILE("pages/p<NNNN>/text.md", start_line=..., end_line=...) instead.

LIST_REGIONS(page_id, region_type=None) -> {page_id, regions:[{region_id, page_id, kind, bbox, text, score}]}
  region_type filter is one of {"text","table","figure","chart"}. Use this to find a table/figure id WITHOUT re-reading the whole page.

READ_REGION(region_id) -> {region_id, page_id, kind, bbox, text, score}
  Read one region's text directly. region_id format: "p<page>_r<idx>".

## Image / table / chart

CROP(page_id, bbox_or_region_id=None, dpi=144, margin=0, mode="tight") -> {page_id, bbox, crop_path, dpi, mode}
  Render a PNG from the original PDF. mode can be tight, context, page_width, or full_page. In vision mode, the crop image is attached to the observation.

READ_CROP(crop_path) -> {crop_path, width, height, mode}
  Returns image METADATA only (width / height / mode). Does NOT return pixels; you cannot inspect visual content with it. Skip unless you need the dimensions.

EXTRACT_TABLE(page_id_or_region_id) -> {page_id, region_id, markdown, raw_text}
  Best-effort markdown table from a region (or the page's table-ish text). Prefer passing a region_id of kind="table" — feeding a whole page often yields noisy output.

EXTRACT_CHART(page_id_or_region_id, target=None) -> {page_id, region_id, target, description, data}
  v1 stub: returns chart/figure caption text; `data` is ALWAYS []. Do not expect numeric series extraction.

## Reasoning / scratchpad

PYTHON(code) -> {stdout, locals}
  Tiny sandbox: only abs / min / max / sum / len / round / sorted / range / float / int / str / print plus the `math` module. NO imports, NO file I/O. Use for arithmetic on numbers you already extracted from the text. For anything bigger, WRITE_FILE("scratch/foo.py", ...) then RUN_PYTHON_FILE.

MAKE_NOTE(content, evidence_refs, note_type="evidence", confidence=0.5) -> {note_id, content, refs, note_type, confidence}
  Append a structured evidence note (persisted to evidence_notes.jsonl and the blackboard). evidence_refs items are "p<page>" or "p<page>:<region_id>" strings. WRITE A NOTE for every key piece of evidence — downstream SFT/RL training reads these notes, and VERIFY_COMPLETENESS counts them.

## Verification / termination

VERIFY(answer, evidence_refs) -> {supported, support_score, evidence_chars, evidence_preview}
  Token-overlap heuristic: "supported"=true iff support_score >= 0.35 (or answer < 4 chars). Coarse — treat as a sanity check before FINAL, not as ground truth.

VERIFY_CLAIM(claim, evidence_refs) -> same shape as VERIFY, plus persists the claim to the blackboard
  Use when you want to record a sub-claim (a partial finding) before composing the FINAL answer.

VERIFY_COMPLETENESS(question, evidence_refs=None, notes=None) -> {complete, coverage, note_count, evidence_ref_count, missing_hint}
  Coarse coverage check before FINAL. "complete" iff coverage >= 0.35 AND (notes present OR refs present). If complete=false, do at least one more SEARCH_TEXT / READ_PAGE round before finalizing.

VERIFY_MMLONG_FINAL(question, answer, answer_format, evidence_refs=None, visual_refs=None) -> {ok, normalized_answer, warnings}
  Deterministic MMLong answer-format and evidence sanity check. Use before FINAL when answer_format is known.

ABSTAIN(reason, checked_refs=None) -> TERMINAL {reason, checked_refs, unanswerable: true}
  Use only when the document genuinely lacks the answer AFTER thorough search.

FINAL(answer, evidence_refs=None, confidence=0.0, unanswerable=False) -> TERMINAL
  MUST be your last action. Always cite evidence_refs. If unsure, give a best-effort answer rather than "" — empty answers score 0 on every criterion. For unanswerable questions, use FINAL(answer="<short reason>", evidence_refs=[...], unanswerable=True).
  Never pass through raw page boilerplate as the answer (for example text starting with "Published as a conference paper..."). If evidence is messy, synthesize the relevant numbers/settings in your own words.

# Response protocol
Each turn: write a short reasoning sentence or two, then exactly ONE action inside a fenced block tagged `action`:

```action
READ_PAGE(3)
```

Rules:
- Arguments must be valid Python literals. Use double-quoted strings.
- One action per turn. The next turn shows the observation.
- Always cite evidence_refs as ["p3"] or ["p3:p3_r2"], never as raw ints.
- End with FINAL(...). Be terse in reasoning; let the actions speak.
"""

SYSTEM_PROMPT_VISION = SYSTEM_PROMPT.replace(
    "# Modality\nYou are a TEXT-ONLY model. You cannot see images. CROP / READ_CROP / EXTRACT_CHART do NOT give you visual content. For figures/charts/tables rely on captions, surrounding paragraphs, and EXTRACT_TABLE markdown.\n\n(NOTE: this paragraph is overridden by SYSTEM_PROMPT_VISION when vision_enabled=True.)",
    """# Modality
You ARE the multimodal controller. Tool observations may attach page, crop, visual, or contact-sheet images; inspect them directly and keep driving the tool loop.

# MMLong visual strategy
- Always retrieve before answering: combine SEARCH_TEXT, VISUAL_SEARCH, TABLE_SEARCH/TABLE_FACT_SEARCH, then read the best evidence.
- For figures/photos/icons/layout questions, use VISUAL_SEARCH -> READ_VISUAL or CROP(..., mode="context", dpi=216/300).
- For counting/selection questions, use LIST_VISUALS/VISUAL_SEARCH and MAKE_CONTACT_SHEET, then count selected labeled items.
- For tables, prefer READ_TABLE/READ_TABLE_FACTS; if structure is absent, inspect a high-DPI visual crop.
- For charts, inspect the chart image and write exact visible labels/values into MAKE_NOTE before FINAL.
- For possible Not answerable questions, do a negative audit: check text, visual summaries, table/chart facts, and at least one relevant page/visual before saying Not answerable.
- Before FINAL, prefer VERIFY_MMLONG_FINAL(question, answer, answer_format, evidence_refs, visual_refs) when answer_format is known.

Important: do not answer from nearby-but-mismatched evidence. If a chart/table contains only partial conditions, answer Not answerable rather than inferring."""
)


@dataclass
class LLMConfig:
    provider: str = "openai_compatible"
    model: str = "deepseek-chat"
    api_base: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 1024
    timeout_s: int = 120
    max_retries: int = 3
    retry_backoff_s: float = 2.0
    # Vision mode: when True, _format_observation emits list-of-blocks with
    # base64 image_url blocks for any tool payload that exposes "image_paths".
    vision_enabled: bool = False
    image_max_dim: int = 1568          # downscale cap (px) per image
    max_images_per_obs: int = 2        # cap images per single observation
    max_images_per_episode: int = 40   # hard ceiling per question (cost guard)


class LLMDocShellAgent:
    """LLM-driven agent that drives the same 22 typed tools as the heuristic pilot."""

    def __init__(
        self,
        workspace: DocumentWorkspace,
        episode: EpisodeWorkspace | None = None,
        config: LLMConfig | None = None,
        max_steps: int = 16,
        max_obs_chars: int = 3000,
        answer_context: dict[str, Any] | AnswerContext | None = None,
    ):
        self.workspace = workspace
        self.episode = episode or EpisodeWorkspace.create(workspace.root / "_episode_default")
        self.executor = ToolExecutor(workspace, self.episode)
        self.parser = ActionParser()
        self.config = config or LLMConfig()
        self.max_steps = max_steps
        self.max_obs_chars = max_obs_chars
        self._image_budget = self.config.max_images_per_episode  # decrement as we attach images
        self.answer_context = answer_context if isinstance(answer_context, AnswerContext) else parse_answer_context(answer_context)
        self.client = VisionClient(
            VisionClientConfig(
                provider=self.config.provider,
                model=self.config.model,
                api_base=self.config.api_base,
                api_key_env=self.config.api_key_env,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                timeout_s=self.config.timeout_s,
                max_retries=self.config.max_retries,
                retry_backoff_s=self.config.retry_backoff_s,
            )
        )

    def answer(self, question: str) -> AgentResult:
        turns: list[AgentTurn] = []
        evidence_refs: list[EvidenceRef] = []

        overview_preview = self._read_overview_preview()
        sys_prompt = SYSTEM_PROMPT_VISION if self.config.vision_enabled else SYSTEM_PROMPT
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": self._initial_user_prompt(question, overview_preview),
            },
        ]

        final_action: Action | None = None
        final_obs: ToolObservation | None = None
        answer = ""
        unanswerable = False
        confidence = 0.0

        for step in range(self.max_steps):
            reply = self._chat(messages)
            messages.append({"role": "assistant", "content": reply})
            thought, action_str = self._split_thought_and_action(reply)

            if action_str is None:
                error_msg = (
                    "PROTOCOL ERROR: no action found in your reply. "
                    "You must include exactly one ```action ... ``` block."
                )
                messages.append({"role": "user", "content": error_msg})
                turns.append(
                    AgentTurn(
                        thought=thought or "(no action emitted)",
                        action="<missing>",
                        observation=ToolObservation(action="<missing>", ok=False, payload={}, error=error_msg),
                    )
                )
                continue

            try:
                parsed_action = self.parser.parse(action_str)
            except Exception:
                parsed_action = None

            # Cycle detection: skip if the model is repeating itself.
            # Bypass for terminal actions (FINAL/ABSTAIN) so the model can always exit.
            is_terminal = parsed_action is not None and parsed_action.name in {"FINAL", "ABSTAIN"}
            if parsed_action is not None and parsed_action.name == "FINAL":
                guard = self._final_guard_message(question, parsed_action, turns)
                if guard and step < self.max_steps - 1:
                    guard_type = self._guard_type_for_message(guard)
                    messages.append({"role": "user", "content": guard})
                    turns.append(
                        AgentTurn(
                            thought=thought or "(FINAL suppressed by quality guard)",
                            action=action_str,
                            observation=ToolObservation(
                                action=action_str,
                                ok=False,
                                payload={"final_guard": True, "final_guard_type": guard_type},
                                error=guard,
                            ),
                        )
                    )
                    continue
            if not is_terminal:
                canonical = parsed_action.to_call() if parsed_action is not None else action_str.strip()
                cycle_len = self._detect_cycle(turns, canonical)
                if cycle_len is not None:
                    warning = self._stagnation_message(cycle_len, turns)
                    messages.append({"role": "user", "content": warning})
                    turns.append(
                        AgentTurn(
                            thought=thought or "(action suppressed: cycle detected)",
                            action=action_str,
                            observation=ToolObservation(
                                action=action_str,
                                ok=False,
                                payload={"cycle_len": cycle_len},
                                error=f"Cycle of length {cycle_len} detected; action not executed.",
                            ),
                        )
                    )
                    continue

            obs = self.executor.execute_call(action_str)
            turns.append(AgentTurn(thought=thought, action=action_str, observation=obs))

            if is_terminal:
                final_action = parsed_action
                final_obs = obs
                break

            messages.append({"role": "user", "content": self._format_observation(obs)})

        if final_action is None:
            # Budget exhausted without a terminal action. Synthesize a best-effort FINAL from
            # accumulated evidence so the answer is non-empty (judge gives 0 to empty strings).
            evidence_refs = self._collect_evidence_refs(turns)
            best_answer = self._sanitize_forced_answer(
                question=question,
                answer=self._synthesize_best_effort(turns, include_broad=True),
                turns=turns,
            )
            forced_call = (
                f"FINAL({best_answer!r}, {[ref.key() for ref in evidence_refs]!r}, 0.2, False)"
            )
            obs = self.executor.execute_call(forced_call)
            try:
                final_action = self.parser.parse(forced_call)
            except Exception:
                final_action = None
            final_obs = obs
            turns.append(
                AgentTurn(
                    thought="Step budget exhausted; forcing FINAL with best-effort synthesis from collected evidence.",
                    action=forced_call,
                    observation=obs,
                )
            )

        if final_action is not None and final_obs is not None and final_obs.ok:
            payload = final_obs.payload
            answer = str(payload.get("answer", ""))
            unanswerable = bool(payload.get("unanswerable", unanswerable))
            confidence = float(payload.get("confidence", 0.0))
            evidence_refs = [
                EvidenceRef.from_json(ref) for ref in payload.get("evidence_refs", [])
            ]
        if not evidence_refs:
            evidence_refs = self._collect_evidence_refs(turns)

        result = AgentResult(
            question=question,
            answer=answer,
            evidence_refs=evidence_refs,
            confidence=confidence,
            unanswerable=unanswerable,
            turns=turns,
        )
        self.episode.file("trace.json").write_text(
            json.dumps(result.to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.episode.file("final.json").write_text(
            json.dumps(
                {
                    "answer": answer,
                    "evidence_refs": [ref.to_json() for ref in evidence_refs],
                    "confidence": confidence,
                    "unanswerable": unanswerable,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return result

    def _initial_user_prompt(self, question: str, overview_preview: str) -> str:
        page_count = self.workspace.manifest.page_count
        context = f"{self.answer_context.to_prompt()}\n\n" if self.answer_context else ""
        return (
            f"# Question\n{question}\n\n"
            f"{context}"
            f"# Document\n- pages: {page_count}\n- manifest: manifest.json\n\n"
            f"# overview.md (first lines)\n{overview_preview}\n\n"
            "Start by selecting one action."
        )

    def _read_overview_preview(self, max_chars: int = 1500) -> str:
        path = self.workspace.root / "overview.md"
        if not path.exists():
            return "(no overview.md found)"
        text = path.read_text(encoding="utf-8", errors="replace")
        return text[:max_chars]

    def _split_thought_and_action(self, reply: str) -> tuple[str, str | None]:
        action_str = self._extract_action(reply)
        if action_str is None:
            return reply.strip(), None
        # Thought = the reply with the last action block removed.
        thought = re.sub(r"```(?:action)?\s*[\s\S]*?```", "", reply, flags=re.MULTILINE).strip()
        return thought or "(action only)", action_str

    def _extract_action(self, reply: str) -> str | None:
        # Prefer fenced blocks tagged action (or any fence whose body parses as an action).
        fence_re = re.compile(r"```(?:action)?\s*\n?([\s\S]*?)```", re.MULTILINE)
        matches = fence_re.findall(reply)
        for body in reversed(matches):
            body = body.strip()
            if self._looks_like_action(body):
                return body
        # Fallback: scan the whole reply for the LAST balanced NAME(...) call.
        name_re = re.compile(r"\b(" + "|".join(ACTION_NAMES) + r")\s*\(")
        last: str | None = None
        for m in name_re.finditer(reply):
            candidate = self._take_balanced_call(reply, m.start())
            if candidate and self._looks_like_action(candidate):
                last = candidate
        return last

    @staticmethod
    def _take_balanced_call(text: str, start: int) -> str | None:
        open_idx = text.find("(", start)
        if open_idx == -1:
            return None
        depth = 0
        in_str: str | None = None
        i = open_idx
        while i < len(text):
            ch = text[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
            else:
                if ch in ("'", '"'):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1].strip()
            i += 1
        return None

    @staticmethod
    def _looks_like_action(text: str) -> bool:
        if not text:
            return False
        head = text.split("(", 1)[0].strip()
        return head in ACTION_NAMES and text.rstrip().endswith(")")

    def _format_observation(self, obs: ToolObservation) -> Any:
        """Return either a str (text mode) or a list-of-blocks (vision mode).

        Vision mode reads `obs.payload["image_paths"]` (if present and non-empty)
        and attaches each PNG as an `image_url` block, downscaled to
        `config.image_max_dim` and capped per `max_images_per_obs` /
        `max_images_per_episode`.
        """
        if obs.ok:
            body = json.dumps(obs.payload, ensure_ascii=False)
            if len(body) > self.max_obs_chars:
                body = body[: self.max_obs_chars] + f"  ... [truncated {len(body) - self.max_obs_chars} chars]"
            text = f"OBSERVATION (ok=True) for {obs.action}:\n{body}"
        else:
            text = f"OBSERVATION (ok=False) for {obs.action}:\n{obs.error}"

        if not self.config.vision_enabled:
            return text

        # Vision mode: harvest image_paths from payload
        paths: list[str] = []
        if obs.ok and isinstance(obs.payload, dict):
            ip = obs.payload.get("image_paths") or []
            if isinstance(ip, list):
                paths = [str(p) for p in ip if p]
        # caps
        paths = paths[: self.config.max_images_per_obs]
        if self._image_budget <= 0:
            paths = []
        else:
            paths = paths[: self._image_budget]

        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for p in paths:
            blk = self._image_to_block(p)
            if blk is not None:
                blocks.append(blk)
                self._image_budget -= 1
        return blocks if len(blocks) > 1 else text  # fall back to str if no image attached

    def _image_to_block(self, path: str) -> dict[str, Any] | None:
        """Read a PNG/JPEG file, downscale to image_max_dim, base64-encode → image_url block."""
        try:
            from PIL import Image  # local import to keep base lib light when text-only
        except ImportError:
            return None
        try:
            p = Path(path)
            if not p.is_file():
                return None
            img = Image.open(p)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            max_dim = max(img.size)
            cap = self.config.image_max_dim
            if max_dim > cap:
                ratio = cap / max_dim
                img = img.resize((int(img.size[0] * ratio), int(img.size[1] * ratio)))
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode()
            return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        except Exception:
            return None

    def _canonical_action(self, action_str: str) -> str:
        """Normalize an action string so 'SEARCH_TEXT(\"x\", 5)' and 'SEARCH_TEXT('x', 5)' compare equal."""
        try:
            return self.parser.parse(action_str).to_call()
        except Exception:
            return action_str.strip()

    def _detect_cycle(self, turns: list[AgentTurn], next_canonical: str) -> int | None:
        """Return cycle length L (1, 2, or 3) if the sequence [prev_L..., next] forms an L-cycle.

        L=1: next action identical to the immediately previous one.
        L=2: last 3 actions are [X, Y, X] and next would be Y.
        L=3: last 5 actions are [X, Y, Z, X, Y] and next would be Z.
        Only considers actions that actually executed (skips suppressed/missing).
        """
        executed = [self._canonical_action(t.action) for t in turns if t.action != "<missing>" and not (
            t.observation.payload.get("cycle_len") if isinstance(t.observation.payload, dict) else False
        )]
        seq = executed + [next_canonical]
        n = len(seq)
        # L=1: aa
        if n >= 2 and seq[-1] == seq[-2]:
            return 1
        # L=2: abab
        if n >= 4 and seq[-1] == seq[-3] and seq[-2] == seq[-4]:
            return 2
        # L=3: abcabc
        if n >= 6 and seq[-1] == seq[-4] and seq[-2] == seq[-5] and seq[-3] == seq[-6]:
            return 3
        return None

    def _stagnation_message(self, cycle_len: int, turns: list[AgentTurn]) -> str:
        """Build a strong nudge listing concrete evidence the model already has."""
        refs = self._collect_evidence_refs(turns)
        ref_list = ", ".join(r.key() for r in refs) or "(none yet — you may need to call FINAL with unanswerable=True)"
        notes: list[str] = []
        for t in turns:
            head = t.action.split("(", 1)[0]
            payload = t.observation.payload if isinstance(t.observation.payload, dict) else {}
            if head == "MAKE_NOTE" and t.observation.ok:
                c = str(payload.get("content", "")).strip()
                if c:
                    notes.append(f"  - {c[:200]}")
        notes_block = "\n".join(notes) if notes else "  (no MAKE_NOTE entries yet)"
        return (
            f"STAGNATION DETECTED (cycle length {cycle_len}): your last actions repeat without producing new evidence.\n"
            f"The action you just emitted has been SUPPRESSED.\n\n"
            f"Evidence pages/regions you have already inspected: {ref_list}\n"
            f"Notes you have already made:\n{notes_block}\n\n"
            f"You must either:\n"
            f"  (a) call FINAL(answer, evidence_refs, confidence, unanswerable=False) with a best-effort answer based on the evidence above, OR\n"
            f"  (b) issue a DIFFERENT action that is NOT one of your recent actions (try READ_PAGE on a page you haven't read, LIST_REGIONS, or EXTRACT_TABLE).\n"
            f"Do NOT repeat any action you have already used in the last 5 turns."
        )

    def _final_guard_message(self, question: str, action: Action, turns: list[AgentTurn]) -> str | None:
        answer = self._final_answer_from_action(action)
        if self._looks_like_raw_page_dump(answer) and not self._guard_already_used(turns, "raw_quality"):
            return (
                "FINAL QUALITY GUARD: the proposed answer looks like raw extracted page text or boilerplate, "
                "not a synthesized answer. Do not quote the page header/caption dump. Make a concise answer "
                "from the relevant evidence, or if the exact value is absent, say that after a targeted search."
            )
        if self._looks_like_negative_answer(answer) and not self._guard_already_used(turns, "negative_answer_audit"):
            return (
                "NEGATIVE ANSWER AUDIT: you are about to answer that the requested information is absent or not "
                "reported. Decide whether this question may require checking tables, figures/charts, appendices, "
                "or the MinerU sidecar before making that claim. If yes, issue the most targeted next action "
                "(for example TABLE_SEARCH/READ_TABLE for table-like evidence, EXTRACT_CHART or LIST_REGIONS for "
                "figure-like evidence, or GREP/READ_FILE for appendix/MinerU text). If no, repeat FINAL with a "
                "brief explanation of which evidence sources you already checked and why a table/figure check is "
                "not needed. Do not claim absence just because the first page search missed a term."
            )
        return None

    @staticmethod
    def _final_answer_from_action(action: Action) -> str:
        if "answer" in action.kwargs:
            return str(action.kwargs["answer"])
        return str(action.args[0]) if action.args else ""

    @staticmethod
    def _guard_type_for_message(message: str) -> str:
        if message.startswith("NEGATIVE ANSWER AUDIT"):
            return "negative_answer_audit"
        if message.startswith("FINAL QUALITY GUARD"):
            return "raw_quality"
        return "generic"

    @staticmethod
    def _guard_already_used(turns: list[AgentTurn], guard_type: str | None = None) -> bool:
        for turn in turns:
            payload = turn.observation.payload if isinstance(turn.observation.payload, dict) else {}
            if not payload.get("final_guard"):
                continue
            if guard_type is None:
                return True
            if payload.get("final_guard_type") == guard_type:
                return True
            error = turn.observation.error or ""
            if guard_type == "negative_answer_audit" and error.startswith("NEGATIVE ANSWER AUDIT"):
                return True
            if guard_type == "raw_quality" and error.startswith("FINAL QUALITY GUARD"):
                return True
        return False

    @staticmethod
    def _looks_like_raw_page_dump(answer: str) -> bool:
        text = " ".join(answer.strip().split())
        if not text:
            return False
        raw_prefixes = (
            "Published as a conference paper",
            "Published as a workshop paper",
            "Under review as a conference paper",
            "Preprint.",
        )
        if text.startswith(raw_prefixes):
            return True
        if len(text) > 500 and re.search(r"\bFigure\s+\d+:", text[:180]) and not re.search(r"\b(answer|therefore|specifically)\b", text[:300], re.I):
            return True
        return False

    @staticmethod
    def _looks_like_negative_answer(answer: str) -> bool:
        return bool(
            re.search(
                r"\b(does not report|not reported|not contain|does not contain|no mention|not found|"
                r"insufficient evidence|cannot find|not tested|not evaluated|not included|"
                r"does not discuss|not discuss|no experiments?|not performed|absent|lacks?)\b",
                answer,
                flags=re.IGNORECASE,
            )
        )

    def _sanitize_forced_answer(self, question: str, answer: str, turns: list[AgentTurn]) -> str:
        if not self._looks_like_raw_page_dump(answer):
            return answer
        narrow = self._synthesize_best_effort(turns, include_broad=False)
        if narrow and not narrow.startswith("(no evidence collected") and not self._looks_like_raw_page_dump(narrow):
            return narrow
        return (
            "I found potentially relevant evidence, but the step budget was exhausted before I could "
            "synthesize a reliable answer."
        )

    def _collect_evidence_refs(self, turns: list[AgentTurn]) -> list[EvidenceRef]:
        refs: list[EvidenceRef] = []
        seen: set[str] = set()
        for turn in turns:
            payload = turn.observation.payload
            if isinstance(payload, dict) and "cycle_len" in payload:
                continue  # suppressed action contributes no evidence
            page_id = payload.get("page_id")
            region_id = payload.get("region_id") if isinstance(payload, dict) else None
            if isinstance(page_id, int):
                ref = EvidenceRef(page_id=page_id, region_id=region_id if isinstance(region_id, str) else None)
                k = ref.key()
                if k not in seen:
                    seen.add(k)
                    refs.append(ref)
        return refs

    def _synthesize_best_effort(self, turns: list[AgentTurn], max_chars: int = 1200, include_broad: bool = True) -> str:
        """Build a non-empty answer from accumulated evidence when the agent ran out of steps.

        Priority (best -> worst):
          1. MAKE_NOTE contents (model's own structured summaries).
          2. Table evidence from READ_TABLE / EXTRACT_TABLE.
          3. READ_REGION text (model read a specific region).
          4. Focused READ_FILE snippets, especially MinerU table/paper excerpts.
          5. READ_PAGE snippet (lighter; broader, less focused).
          6. SEARCH_TEXT top snippet (worst case; just a hit).
        Walk turns in reverse so the most recent evidence dominates.
        """
        notes: list[str] = []
        tables: list[str] = []
        regions: list[str] = []
        files: list[str] = []
        pages: list[str] = []
        searches: list[str] = []

        for turn in reversed(turns):
            obs = turn.observation
            if not obs.ok:
                continue
            head = turn.action.split("(", 1)[0]
            payload = obs.payload if isinstance(obs.payload, dict) else {}
            if head == "MAKE_NOTE":
                c = str(payload.get("content", "")).strip()
                if c:
                    notes.append(c)
            elif head == "READ_TABLE":
                table_text = str(payload.get("flattened_rows", "") or payload.get("text", "")).strip()
                caption = str(payload.get("caption", "")).strip()
                if table_text:
                    tables.append(f"{caption}\n{table_text}".strip())
            elif head == "EXTRACT_TABLE":
                md = str(payload.get("markdown", "") or payload.get("raw_text", "")).strip()
                if md:
                    tables.append(md)
            elif head == "READ_REGION":
                t = str(payload.get("text", "")).strip()
                if t:
                    regions.append(t)
            elif head == "READ_FILE":
                path = str(payload.get("path", "")).strip()
                t = str(payload.get("text", "")).strip()
                if t and (path.startswith("mineru/") or "/regions/" in path):
                    label = f"[{path}] " if path else ""
                    files.append(label + t)
            elif head == "READ_PAGE":
                snip = str(payload.get("snippet", "") or payload.get("text", "")).strip()
                if snip:
                    pages.append(snip)
            elif head == "SEARCH_TEXT" or head == "RETRIEVE_PAGE":
                hits = payload.get("results", [])
                if isinstance(hits, list) and hits:
                    top = hits[0]
                    if isinstance(top, dict):
                        s = str(top.get("snippet", "")).strip()
                        if s:
                            searches.append(s)

        chunks: list[str] = []
        # Preserve recency order within each tier; tier order is priority.
        sources = (notes, tables, regions, files, pages, searches) if include_broad else (notes, tables, regions, files)
        for src in sources:
            for piece in src:
                if not chunks or piece not in "\n\n".join(chunks):
                    chunks.append(piece)
                if sum(len(c) for c in chunks) >= max_chars:
                    break
            if sum(len(c) for c in chunks) >= max_chars:
                break

        if not chunks:
            return "(no evidence collected before step budget exhausted)"
        body = "\n\n".join(chunks)
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + " ..."
        return body

    def _chat(self, messages: list[dict[str, Any]]) -> str:
        return self.client.chat(messages)
