from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from docshell_r1.agent import HeuristicDocShellAgent
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.llm_agent import LLMConfig, LLMDocShellAgent
from docshell_r1.metrics import exact_match, token_f1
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
        agent = _make_agent(args, ws, episode)
        agent_question = _augment_question_for_category(question, category)

        t0 = time.time()
        try:
            result = agent.answer(agent_question)
        except Exception as exc:  # noqa: BLE001
            emit(lambda f: _emit_prc_row(f, paper_id, part_idx, question, category, gen_answer="", error=f"answer: {exc}"))
            _bump(counter, counter_lock, total, paper_id, part_idx, category, status=f"ANSWER FAIL: {exc}", elapsed=time.time() - t0, turns=0)
            return
        elapsed = time.time() - t0
        gen_answer = _normalize_answer_for_category(result.answer, category)
        emit(lambda f: _emit_prc_row(f, paper_id, part_idx, question, category, gen_answer=gen_answer))
        _bump(counter, counter_lock, total, paper_id, part_idx, category, status="OK", elapsed=elapsed, turns=len(result.turns))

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


def _ensure_workspace(mineru_root: Path, doc_id: str, ws_dir: Path) -> DocumentWorkspace:
    manifest = ws_dir / "manifest.json"
    if manifest.exists():
        return DocumentWorkspace.load(ws_dir)
    pdf_path = mineru_root / doc_id / "auto" / f"{doc_id}_origin.pdf"
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")
    ws_dir.mkdir(parents=True, exist_ok=True)
    return DocumentWorkspace.build(pdf_path, ws_dir)


def _augment_question_for_category(question: str, category: str) -> str:
    if category == "Claim_Verification":
        return (
            question
            + '\n\n(Output format: end with FINAL(answer, ...) where `answer` is exactly the string "True" or "False" and nothing else.)'
        )
    return question


_TRUE_TOKENS = {"true", "yes", "correct", "supported", "1"}
_FALSE_TOKENS = {"false", "no", "incorrect", "unsupported", "0"}


def _normalize_answer_for_category(answer: str, category: str) -> str:
    if category != "Claim_Verification":
        return answer
    lowered = answer.strip().lower()
    if lowered in {"true", "false"}:
        return lowered.capitalize()
    # Pick the first token that matches a True/False synonym.
    for tok in re.findall(r"[a-zA-Z]+", lowered):
        if tok in _TRUE_TOKENS:
            return "True"
        if tok in _FALSE_TOKENS:
            return "False"
    return answer  # eval.py drops invalid Claim_Verification answers from ACC.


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
