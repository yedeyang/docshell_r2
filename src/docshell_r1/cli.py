from __future__ import annotations

import argparse
from html import unescape
from html.parser import HTMLParser
import json
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from docshell_r1.agent import HeuristicDocShellAgent
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.hybrid_selector import Candidate, HybridSelector, candidate_from_agent
from docshell_r1.llm_agent import LLMConfig, LLMDocShellAgent
from docshell_r1.metrics import exact_match, token_f1
from docshell_r1.mineru_answerer import (
    MinerUMarkdownAnswerer,
    extract_mineru_snippets,
    mineru_markdown_path,
)
from docshell_r1.prc_answers import normalize_answer_for_category
from docshell_r1.rewards import dense_reward
from docshell_r1.sft import export_heuristic_sft
from docshell_r1.tools import ToolExecutor
from docshell_r1.workspace import DocumentWorkspace


def main() -> None:
    parser = argparse.ArgumentParser(prog="docshell-r1")
    sub = parser.add_subparsers(dest="cmd", required=True)

    build = sub.add_parser("build", help="Build a document workspace from a PDF.")
    build.add_argument("--pdf", required=True)
    build.add_argument("--out", required=True)
    build.add_argument("--image-zoom", type=float, default=1.5)
    build.add_argument("--thumb-zoom", type=float, default=0.25)

    ask = sub.add_parser("ask", help="Run an agent on one question.")
    ask.add_argument("--workspace", required=True)
    ask.add_argument("--episode")
    ask.add_argument("--question", required=True)
    ask.add_argument("--out")
    _add_agent_flags(ask)

    tool = sub.add_parser("tool", help="Execute one typed tool call.")
    tool.add_argument("--workspace", required=True)
    tool.add_argument("--episode")
    tool.add_argument("--call", required=True)

    export = sub.add_parser("export-sft", help="Append one heuristic trajectory as an SFT JSONL record.")
    export.add_argument("--workspace", required=True)
    export.add_argument("--episode")
    export.add_argument("--question", required=True)
    export.add_argument("--answer")
    export.add_argument("--out", required=True)

    evaluate = sub.add_parser("eval-one", help="Ask and score one example.")
    evaluate.add_argument("--workspace", required=True)
    evaluate.add_argument("--episode")
    evaluate.add_argument("--question", required=True)
    evaluate.add_argument("--answer")
    evaluate.add_argument("--gold-pages", default="")
    evaluate.add_argument("--unanswerable", action="store_true")
    _add_agent_flags(evaluate)

    batch = sub.add_parser(
        "batch-prc",
        help="Batch-run an agent over PRC-Bench: build workspaces from MinerU _origin.pdf and emit eval.py-compatible predictions.",
    )
    batch.add_argument("--gold-path", required=True, help="Path to benchmark/test.json (JSONL of papers).")
    batch.add_argument("--mineru-root", required=True, help="Path to mineru_raw/ (contains <id>/auto/<id>_origin.pdf).")
    batch.add_argument("--runs-root", required=True, help="Output root: per-paper workspace + per-question episode go here.")
    batch.add_argument("--out", required=True, help='Submission JSONL: rows of {id, part_idx, question, category, gen_answer} for eval.py --pred_path.')
    batch.add_argument("--limit-papers", type=int, default=0, help="If >0, only process the first N papers.")
    batch.add_argument("--limit-questions", type=int, default=0, help="If >0, only process the first N QA pairs total (after paper limit).")
    batch.add_argument("--skip-existing", action="store_true", help="Skip (id, part_idx) already present in --out.")
    batch.add_argument("--categories", default="", help="Comma-separated category whitelist; empty = all.")
    batch.add_argument("--concurrency", type=int, default=1, help="Number of parallel question workers (sequential if 1).")
    batch.add_argument(
        "--answer-strategy",
        choices=["docshell", "vanilla-mineru", "hybrid-mineru"],
        default="docshell",
        help="Answering strategy. Default preserves the original docshell agent path.",
    )
    batch.add_argument(
        "--hybrid-selector",
        choices=["heuristic", "llm"],
        default="llm",
        help="For --answer-strategy hybrid-mineru: choose candidate by heuristic or LLM selector.",
    )
    batch.add_argument(
        "--hybrid-snippet-chars",
        type=int,
        default=6000,
        help="Max MinerU snippet characters supplied to the hybrid selector.",
    )
    _add_agent_flags(batch)

    args = parser.parse_args()
    if args.cmd == "build":
        ws = DocumentWorkspace.build(args.pdf, args.out, args.image_zoom, args.thumb_zoom)
        print(json.dumps(ws.manifest.to_json(), ensure_ascii=False, indent=2))
    elif args.cmd == "ask":
        ws = DocumentWorkspace.load(args.workspace)
        episode = _episode(args.episode, ws, "ask")
        agent = _make_agent(args, ws, episode)
        result = agent.answer(args.question)
        payload = result.to_json()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        if args.out:
            _write_json(args.out, payload)
    elif args.cmd == "tool":
        ws = DocumentWorkspace.load(args.workspace)
        obs = ToolExecutor(ws, _episode(args.episode, ws, "tool")).execute_call(args.call)
        print(json.dumps(obs.to_json(), ensure_ascii=False, indent=2))
    elif args.cmd == "export-sft":
        ws = DocumentWorkspace.load(args.workspace)
        record = export_heuristic_sft(ws, args.question, args.out, args.answer, episode=_episode(args.episode, ws, "sft"))
        print(json.dumps(record, ensure_ascii=False, indent=2))
    elif args.cmd == "eval-one":
        ws = DocumentWorkspace.load(args.workspace)
        episode = _episode(args.episode, ws, "eval")
        agent = _make_agent(args, ws, episode)
        result = agent.answer(args.question)
        gold_pages = [int(x) for x in args.gold_pages.split(",") if x.strip()]
        scores = dense_reward(result, args.answer, gold_pages, args.unanswerable)
        if args.answer:
            scores["exact_match"] = exact_match(result.answer, args.answer)
            scores["token_f1"] = token_f1(result.answer, args.answer)
        print(json.dumps({"result": result.to_json(), "scores": scores}, ensure_ascii=False, indent=2))
    elif args.cmd == "batch-prc":
        _run_batch_prc(args)


def _add_agent_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--agent", choices=["heuristic", "llm"], default="heuristic")
    p.add_argument("--model", default="deepseek-chat")
    p.add_argument("--api-base", default="https://api.deepseek.com/v1")
    p.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    p.add_argument("--max-steps", type=int, default=16)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--vision", action="store_true",
                   help="Enable vision mode: tool observations may include base64 image_url blocks.")
    p.add_argument("--image-max-dim", type=int, default=1568,
                   help="Per-image downscale cap (pixels). Default 1568.")
    p.add_argument("--max-images-per-obs", type=int, default=2,
                   help="Cap images attached per single tool observation.")
    p.add_argument("--max-images-per-episode", type=int, default=40,
                   help="Hard ceiling on total images per question (cost guard).")


def _make_agent(args: argparse.Namespace, ws: DocumentWorkspace, episode: EpisodeWorkspace):
    if getattr(args, "agent", "heuristic") == "llm":
        config = LLMConfig(
            model=args.model,
            api_base=args.api_base,
            api_key_env=args.api_key_env,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            vision_enabled=getattr(args, "vision", False),
            image_max_dim=getattr(args, "image_max_dim", 1568),
            max_images_per_obs=getattr(args, "max_images_per_obs", 2),
            max_images_per_episode=getattr(args, "max_images_per_episode", 40),
        )
        return LLMDocShellAgent(ws, episode=episode, config=config, max_steps=args.max_steps)
    return HeuristicDocShellAgent(ws, episode=episode)


def _run_batch_prc(args: argparse.Namespace) -> None:
    mineru_root = Path(args.mineru_root).resolve()
    runs_root = Path(args.runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cat_filter = {c.strip() for c in args.categories.split(",") if c.strip()}
    papers = _load_prc_gold(Path(args.gold_path), args.limit_papers)
    qa_items = _flatten_prc_qa(papers, cat_filter, args.limit_questions)
    print(f"[batch-prc] papers={len(papers)} qa_items={len(qa_items)} concurrency={args.concurrency}", file=sys.stderr)

    done_keys = _load_done_keys(out_path) if args.skip_existing else set()
    if done_keys:
        before = len(qa_items)
        qa_items = [q for q in qa_items if (q["id"], q["part_idx"]) not in done_keys]
        print(f"[batch-prc] resume: skip {before - len(qa_items)} already-emitted rows", file=sys.stderr)

    ws_cache: dict[str, DocumentWorkspace] = {}
    build_lock = threading.Lock()  # serialize all fitz-based builds (PyMuPDF is not reentrant)
    out_lock = threading.Lock()
    counter = {"done": 0}
    counter_lock = threading.Lock()
    total = len(qa_items)

    def get_workspace(paper_id: str) -> DocumentWorkspace:
        with build_lock:
            if paper_id in ws_cache:
                return ws_cache[paper_id]
            ws = _ensure_workspace(mineru_root, paper_id, runs_root / "workspaces" / paper_id)
            ws_cache[paper_id] = ws
            return ws

    def emit(row_writer):
        with out_lock:
            row_writer(out_f)

    def process_one(qa: dict) -> None:
        paper_id = qa["id"]
        part_idx = qa["part_idx"]
        question = qa["question"]
        category = qa["category"]
        episode_dir = runs_root / "episodes" / paper_id / f"q{part_idx:03d}"

        try:
            ws = get_workspace(paper_id)
        except Exception as exc:  # noqa: BLE001
            emit(lambda f: _emit_prc_row(f, paper_id, part_idx, question, category, gen_answer="", error=f"build: {exc}"))
            _bump(counter, counter_lock, total, paper_id, part_idx, category, status=f"BUILD FAIL: {exc}", elapsed=0.0, turns=0)
            return

        episode = EpisodeWorkspace.create(episode_dir)
        agent_question = _augment_question_for_category(question, category)

        t0 = time.time()
        try:
            result_answer = _answer_prc_item(args, ws, episode, mineru_root, paper_id, question, agent_question, category)
        except Exception as exc:  # noqa: BLE001
            emit(lambda f: _emit_prc_row(f, paper_id, part_idx, question, category, gen_answer="", error=f"answer: {exc}"))
            _bump(counter, counter_lock, total, paper_id, part_idx, category, status=f"ANSWER FAIL: {exc}", elapsed=time.time() - t0, turns=0)
            return
        elapsed = time.time() - t0
        gen_answer = normalize_answer_for_category(result_answer["answer"], category)
        emit(lambda f: _emit_prc_row(f, paper_id, part_idx, question, category, gen_answer=gen_answer))
        _bump(counter, counter_lock, total, paper_id, part_idx, category, status="OK", elapsed=elapsed, turns=int(result_answer.get("turns", 0)))

    with out_path.open("a", encoding="utf-8") as out_f:
        if args.concurrency <= 1:
            for qa in qa_items:
                process_one(qa)
        else:
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                futures = [ex.submit(process_one, qa) for qa in qa_items]
                for fut in as_completed(futures):
                    fut.result()  # surface unexpected exceptions; per-task errors are already captured


def _bump(counter: dict, lock: threading.Lock, total: int, paper_id: str, part_idx: int, category: str, status: str, elapsed: float, turns: int) -> None:
    with lock:
        counter["done"] += 1
        i = counter["done"]
    print(
        f"[{i}/{total}] {paper_id} q{part_idx} [{category}] {status} turns={turns} t={elapsed:.1f}s",
        file=sys.stderr,
    )


def _load_prc_gold(path: Path, limit_papers: int) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit_papers and limit_papers > 0:
        rows = rows[:limit_papers]
    return rows


def _flatten_prc_qa(papers: list[dict], cat_filter: set[str], limit_questions: int) -> list[dict]:
    items: list[dict] = []
    for paper in papers:
        paper_id = paper["id"]
        for idx, qa in enumerate(paper.get("qa_pairs", []), start=1):
            category = qa.get("category", "")
            if cat_filter and category not in cat_filter:
                continue
            items.append({
                "id": paper_id,
                "part_idx": int(qa.get("part_idx", idx)),
                "question": qa["question"],
                "category": category,
                "gold_answer": qa.get("answer", ""),
            })
    if limit_questions and limit_questions > 0:
        items = items[:limit_questions]
    return items


def _load_done_keys(out_path: Path) -> set[tuple[str, int]]:
    if not out_path.exists():
        return set()
    done: set[tuple[str, int]] = set()
    for line in out_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
            done.add((str(row["id"]), int(row["part_idx"])))
        except Exception:  # noqa: BLE001
            continue
    return done


def _answer_prc_item(
    args: argparse.Namespace,
    ws: DocumentWorkspace,
    episode: EpisodeWorkspace,
    mineru_root: Path,
    paper_id: str,
    question: str,
    agent_question: str,
    category: str,
) -> dict:
    strategy = getattr(args, "answer_strategy", "docshell")
    if strategy == "docshell":
        agent = _make_agent(args, ws, episode)
        result = agent.answer(agent_question)
        return {"answer": result.answer, "turns": len(result.turns)}

    config = _llm_config_from_args(args)
    md_path = mineru_markdown_path(mineru_root, paper_id)

    if strategy == "vanilla-mineru":
        vanilla = MinerUMarkdownAnswerer(config).answer_file(md_path, question, category)
        _write_final_json(episode, vanilla.answer, category)
        _write_json(episode.file("hybrid.json"), {"strategy": strategy, "vanilla_candidate": vanilla.to_json(), "final_answer": vanilla.answer})
        return {"answer": vanilla.answer, "turns": 0}

    if strategy != "hybrid-mineru":
        raise ValueError(f"Unknown answer strategy: {strategy}")

    docshell_result = None
    docshell_error = None
    try:
        agent = _make_agent(args, ws, episode)
        docshell_result = agent.answer(agent_question)
    except Exception as exc:  # noqa: BLE001
        docshell_error = str(exc)

    vanilla = MinerUMarkdownAnswerer(config).answer_file(md_path, question, category)
    docshell_candidate = candidate_from_agent(docshell_result, docshell_error)
    vanilla_candidate = Candidate(
        name="vanilla",
        answer=vanilla.answer,
        ok=vanilla.ok,
        error=vanilla.error,
    )
    mineru_text = md_path.read_text(encoding="utf-8", errors="replace") if md_path.exists() else ""
    snippets = extract_mineru_snippets(
        mineru_text,
        question,
        [docshell_candidate.answer, vanilla_candidate.answer],
        max_chars=max(0, int(getattr(args, "hybrid_snippet_chars", 6000))),
    )
    notes = _read_episode_notes(episode)
    selector = HybridSelector(config, mode=getattr(args, "hybrid_selector", "llm"))
    selection = selector.select(
        question=question,
        category=category,
        docshell=docshell_candidate,
        vanilla=vanilla_candidate,
        mineru_snippets=snippets,
        docshell_notes=notes,
    )
    final_answer = normalize_answer_for_category(selection.answer, category)
    _write_final_json(episode, final_answer, category)
    _write_json(
        episode.file("hybrid.json"),
        {
            "strategy": strategy,
            "docshell_candidate": docshell_candidate.to_json(),
            "vanilla_candidate": vanilla.to_json(),
            "selector": selection.to_json(),
            "mineru_markdown_path": str(md_path),
            "mineru_snippets": snippets,
            "docshell_notes": notes,
            "final_answer": final_answer,
        },
    )
    return {"answer": final_answer, "turns": len(docshell_result.turns) if docshell_result else 0}


def _write_final_json(episode: EpisodeWorkspace, answer: str, category: str) -> None:
    episode.file("final.json").write_text(
        json.dumps(
            {
                "answer": normalize_answer_for_category(answer, category),
                "evidence_refs": [],
                "confidence": 0.0,
                "unanswerable": False,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _llm_config_from_args(args: argparse.Namespace) -> LLMConfig:
    return LLMConfig(
        model=args.model,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        vision_enabled=getattr(args, "vision", False),
        image_max_dim=getattr(args, "image_max_dim", 1568),
        max_images_per_obs=getattr(args, "max_images_per_obs", 2),
        max_images_per_episode=getattr(args, "max_images_per_episode", 40),
    )


def _read_episode_notes(episode: EpisodeWorkspace) -> list[str]:
    path = episode.file("evidence_notes.jsonl")
    notes: list[str] = []
    if not path.exists():
        return notes
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            content = str(row.get("content", "")).strip()
            if content:
                notes.append(content)
        except Exception:  # noqa: BLE001
            continue
    return notes


def _ensure_workspace(mineru_root: Path, doc_id: str, ws_dir: Path) -> DocumentWorkspace:
    manifest = ws_dir / "manifest.json"
    if manifest.exists():
        _ensure_mineru_sidecar(mineru_root, doc_id, ws_dir)
        return DocumentWorkspace.load(ws_dir)
    pdf_path = mineru_root / doc_id / "auto" / f"{doc_id}_origin.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws = DocumentWorkspace.build(pdf_path, ws_dir)
    _ensure_mineru_sidecar(mineru_root, doc_id, ws_dir)
    return ws


def _ensure_mineru_sidecar(mineru_root: Path, doc_id: str, ws_dir: Path) -> None:
    md_path = mineru_markdown_path(mineru_root, doc_id)
    if not md_path.exists():
        return
    sidecar_dir = ws_dir / "mineru"
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    target = sidecar_dir / "paper.md"
    if not target.exists() or target.stat().st_mtime < md_path.stat().st_mtime:
        shutil.copyfile(md_path, target)
    overview = ws_dir / "overview.md"
    line = "- `mineru/paper.md` | MinerU markdown sidecar (tables/HTML and long-form text when available)"
    if overview.exists():
        text = overview.read_text(encoding="utf-8", errors="replace")
        if line not in text:
            overview.write_text(text.rstrip() + "\n" + line + "\n", encoding="utf-8")
    _ensure_mineru_table_sidecar(mineru_root, doc_id, ws_dir)


def _ensure_mineru_table_sidecar(mineru_root: Path, doc_id: str, ws_dir: Path) -> None:
    content_path = mineru_root / doc_id / "auto" / f"{doc_id}_content_list.json"
    if not content_path.exists():
        return
    try:
        blocks = json.loads(content_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return
    if not isinstance(blocks, list):
        return

    table_blocks = [
        (idx, block)
        for idx, block in enumerate(blocks)
        if isinstance(block, dict) and block.get("type") == "table"
    ]
    if not table_blocks:
        return

    tables_dir = ws_dir / "mineru" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    index_rows = ["# MinerU Tables", "", "| table_id | page | caption | path |", "| --- | ---: | --- | --- |"]
    for table_no, (block_idx, block) in enumerate(table_blocks, start=1):
        table_id = f"table_{table_no:03d}"
        page = int(block.get("page_idx", -1)) + 1 if isinstance(block.get("page_idx"), int) else None
        caption = _join_caption(block.get("table_caption"))
        footnote = _join_caption(block.get("table_footnote"))
        body_html = str(block.get("table_body") or "")
        body_md = _html_table_to_markdown(body_html) if body_html else ""
        flattened_rows = _html_table_to_flattened_rows(body_html) if body_html else ""
        bbox = block.get("bbox")
        img_path = str(block.get("img_path") or "")
        table_text = [
            f"# {table_id}",
            "",
            f"- source_block_idx: {block_idx}",
            f"- page: {page if page is not None else 'unknown'}",
            f"- bbox: {json.dumps(bbox, ensure_ascii=False)}",
            f"- image: {img_path}",
            "",
            "## Caption",
            "",
            caption or "(none)",
            "",
            "## Table",
            "",
            body_md or body_html or "(empty table body)",
        ]
        if flattened_rows:
            table_text.extend(["", "## Flattened Rows", "", flattened_rows])
        if footnote:
            table_text.extend(["", "## Footnote", "", footnote])
        if body_html and body_md != body_html:
            table_text.extend(["", "## Raw HTML", "", body_html])
        rel_path = f"mineru/tables/{table_id}.md"
        (tables_dir / f"{table_id}.md").write_text("\n".join(table_text) + "\n", encoding="utf-8")
        index_rows.append(
            f"| {table_id} | {page if page is not None else ''} | {_md_cell(caption[:220])} | `{rel_path}` |"
        )
    (tables_dir / "index.md").write_text("\n".join(index_rows) + "\n", encoding="utf-8")


def _join_caption(value: object) -> str:
    if isinstance(value, list):
        return " ".join(str(item).strip() for item in value if str(item).strip())
    return str(value or "").strip()


def _md_cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


class _TableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        self._col = 0
        self._cell_colspan = 1
        self._cell_rowspan = 1
        self._pending: dict[int, tuple[str, int]] = {}

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag == "tr":
            self._row = []
            self._col = 0
        elif tag in {"td", "th"} and self._row is not None:
            self._consume_pending()
            attr_map = {str(k).lower(): str(v) for k, v in attrs}
            self._cell_colspan = max(1, _safe_int(attr_map.get("colspan"), 1))
            self._cell_rowspan = max(1, _safe_int(attr_map.get("rowspan"), 1))
            self._cell = []

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._row is not None and self._cell is not None:
            cell = " ".join(unescape("".join(self._cell)).split())
            for offset in range(self._cell_colspan):
                self._row.append(cell)
                if self._cell_rowspan > 1:
                    self._pending[self._col + offset] = (cell, self._cell_rowspan - 1)
            self._col += self._cell_colspan
            self._cell = None
            self._cell_colspan = 1
            self._cell_rowspan = 1
        elif tag == "tr" and self._row is not None:
            while True:
                pending_cols = [col for col in self._pending if col >= self._col]
                if not pending_cols:
                    break
                next_col = min(pending_cols)
                if next_col > self._col:
                    self._row.extend([""] * (next_col - self._col))
                    self._col = next_col
                self._consume_pending()
            if any(cell.strip() for cell in self._row):
                self.rows.append(self._row)
            self._row = None

    def _consume_pending(self) -> None:
        if self._row is None:
            return
        while self._col in self._pending:
            text, remaining = self._pending.pop(self._col)
            self._row.append(text)
            if remaining > 1:
                self._pending[self._col] = (text, remaining - 1)
            self._col += 1


def _html_table_to_markdown(html: str) -> str:
    parser = _TableHTMLParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001
        return html
    rows = parser.rows
    if not rows:
        return html
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    header = "| " + " | ".join(_md_cell(cell) for cell in padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(_md_cell(cell) for cell in row) + " |" for row in padded[1:]]
    return "\n".join([header, sep, *body])


def _html_table_to_flattened_rows(html: str) -> str:
    parser = _TableHTMLParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001
        return ""
    rows = parser.rows
    if len(rows) < 2:
        return ""
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    first_data_idx = _first_data_row_index(padded)
    if first_data_idx <= 0:
        first_data_idx = 1
    header_rows = padded[:first_data_idx]
    data_rows = padded[first_data_idx:]
    out: list[str] = []
    row_header = _combine_label([row[0] for row in header_rows]) or "row"
    for row in data_rows:
        if not any(cell.strip() for cell in row):
            continue
        row_label = row[0].strip()
        parts = [f"{row_header}={row_label}" if row_label else row_header]
        for col, cell in enumerate(row[1:], start=1):
            cell = cell.strip()
            if not cell:
                continue
            label = _combine_label([header[col] for header in header_rows])
            label = label or f"column_{col + 1}"
            parts.append(f"{label}={cell}")
        out.append("- " + " | ".join(parts))
    return "\n".join(out)


def _first_data_row_index(rows: list[list[str]]) -> int:
    for idx, row in enumerate(rows):
        numeric_cells = sum(1 for cell in row[1:] if _looks_numericish(cell))
        if numeric_cells >= 2:
            return idx
    return 1


def _looks_numericish(text: str) -> bool:
    return bool(re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*(?:%|GB|s|h|kbps|x))?", text))


def _combine_label(values: list[str]) -> str:
    labels: list[str] = []
    for value in values:
        value = " ".join(str(value).split())
        if not value:
            continue
        if value.lower() in {"dataset", "setting", "model", "task", "method", "row"} and labels:
            continue
        if value not in labels:
            labels.append(value)
    return " ".join(labels)


def _safe_int(value: object, default: int) -> int:
    try:
        return int(str(value))
    except Exception:  # noqa: BLE001
        return default


def _augment_question_for_category(question: str, category: str) -> str:
    if category == "Claim_Verification":
        return (
            question
            + '\n\n(Output format: end with FINAL(answer, ...) where `answer` is exactly the string "True" or "False" and nothing else.)'
        )
    return question


def _emit_prc_row(f, paper_id: str, part_idx: int, question: str, category: str, gen_answer: str, error: str | None = None) -> None:
    row = {
        "id": paper_id,
        "part_idx": int(part_idx),
        "question": question,
        "category": category,
        "gen_answer": gen_answer,
    }
    if error:
        row["error"] = error
    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    f.flush()


def _write_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _episode(path: str | None, workspace: DocumentWorkspace, name: str) -> EpisodeWorkspace:
    if path:
        return EpisodeWorkspace.create(path)
    return EpisodeWorkspace.create(workspace.root / "episodes" / name)


if __name__ == "__main__":
    main()
