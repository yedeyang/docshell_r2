from __future__ import annotations

import re

from docshell_r1.actions import action
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.schema import AgentResult, AgentTurn, EvidenceRef
from docshell_r1.text import best_snippet
from docshell_r1.tools import ToolExecutor
from docshell_r1.workspace import DocumentWorkspace


class HeuristicDocShellAgent:
    """Training-free pilot agent.

    This is deliberately modest: it validates the typed tool loop and exports
    auditable traces. A learned policy can later replace only this class.
    """

    def __init__(self, workspace: DocumentWorkspace, episode: EpisodeWorkspace | None = None, max_pages: int = 4):
        self.workspace = workspace
        self.episode = episode or EpisodeWorkspace.create(workspace.root / "_episode_default")
        self.executor = ToolExecutor(workspace, self.episode)
        self.max_pages = max_pages

    def answer(self, question: str) -> AgentResult:
        turns: list[AgentTurn] = []

        if _question_needs_front_page(question):
            overview_call = action("READ_FILE", "overview.md", 1, 80)
            overview_obs = self.executor.execute_call(overview_call)
            turns.append(AgentTurn("Read the lightweight workspace overview only because the question asks for front matter.", overview_call, overview_obs))

        search_call = action("SEARCH_TEXT", question, self.max_pages)
        search_obs = self.executor.execute_call(search_call)
        turns.append(AgentTurn("Find pages whose OCR text overlaps the question.", search_call, search_obs))

        page_ids = [item["page_id"] for item in search_obs.payload.get("results", [])]
        if _question_needs_front_page(question) and 1 not in page_ids:
            page_ids.insert(0, 1)
        if not page_ids:
            retrieve_call = action("RETRIEVE_PAGE", question, self.max_pages)
            retrieve_obs = self.executor.execute_call(retrieve_call)
            turns.append(AgentTurn("Fallback to coarse page retrieval.", retrieve_call, retrieve_obs))
            page_ids = [item["page_id"] for item in retrieve_obs.payload.get("results", [])]

        evidence_refs: list[EvidenceRef] = []
        read_texts: list[tuple[int, str]] = []
        for page_id in page_ids[: self.max_pages]:
            read_call = action("READ_PAGE", page_id)
            read_obs = self.executor.execute_call(read_call)
            turns.append(AgentTurn(f"Read page {page_id} to inspect candidate evidence.", read_call, read_obs))
            if read_obs.ok:
                evidence_refs.append(EvidenceRef(page_id=int(page_id)))
                read_texts.append((int(page_id), str(read_obs.payload.get("text", ""))))
                note_content = best_snippet(str(read_obs.payload.get("text", "")), question, max_chars=320)
                if note_content:
                    note_call = action("MAKE_NOTE", note_content, [f"p{page_id}"], "candidate_evidence", 0.45)
                    note_obs = self.executor.execute_call(note_call)
                    turns.append(AgentTurn(f"Store a compact evidence note for page {page_id}.", note_call, note_obs))
                table_regions = [
                    r for r in read_obs.payload.get("regions", [])
                    if r.get("kind") in {"table", "chart"}
                ]
                if table_regions and _question_needs_table_or_math(question):
                    region_id = table_regions[0]["region_id"]
                    extract_call = action("EXTRACT_TABLE", region_id)
                    extract_obs = self.executor.execute_call(extract_call)
                    turns.append(
                        AgentTurn(
                            f"Extract structured text from likely table/chart region {region_id}.",
                            extract_call,
                            extract_obs,
                        )
                    )
                    if extract_obs.ok:
                        table_note = str(extract_obs.payload.get("markdown", ""))[:500]
                        note_call = action("MAKE_NOTE", table_note, [f"p{page_id}:{region_id}"], "table_or_chart", 0.55)
                        note_obs = self.executor.execute_call(note_call)
                        turns.append(AgentTurn(f"Store extracted table/chart evidence from {region_id}.", note_call, note_obs))

        answer = synthesize_extract_answer(question, read_texts)
        if not answer:
            answer = "Unable to determine from the available evidence."
            unanswerable = True
            confidence = 0.15
        else:
            unanswerable = False
            confidence = 0.45

        verify_call = action("VERIFY", answer, [ref.key() for ref in evidence_refs])
        verify_obs = self.executor.execute_call(verify_call)
        turns.append(AgentTurn("Verify that cited evidence supports the answer.", verify_call, verify_obs))
        if verify_obs.ok:
            support = float(verify_obs.payload.get("support_score", 0.0))
            confidence = max(confidence, min(0.85, support))

        complete_call = action("VERIFY_COMPLETENESS", question, [ref.key() for ref in evidence_refs])
        complete_obs = self.executor.execute_call(complete_call)
        turns.append(AgentTurn("Check whether the accumulated evidence appears sufficient before finalizing.", complete_call, complete_obs))
        if complete_obs.ok and not complete_obs.payload.get("complete", False) and confidence < 0.35:
            abstain_call = action("ABSTAIN", "Available evidence is insufficient to support a grounded answer.", [ref.key() for ref in evidence_refs])
            abstain_obs = self.executor.execute_call(abstain_call)
            turns.append(AgentTurn("Abstain because evidence sufficiency is low.", abstain_call, abstain_obs))
            answer = "Unable to determine from the available evidence."
            unanswerable = True
            confidence = min(confidence, 0.25)

        final_call = action("FINAL", answer, [ref.key() for ref in evidence_refs], confidence, unanswerable)
        final_obs = self.executor.execute_call(final_call)
        turns.append(AgentTurn("Return final answer with auditable evidence refs.", final_call, final_obs))

        result = AgentResult(
            question=question,
            answer=answer,
            evidence_refs=evidence_refs,
            confidence=confidence,
            unanswerable=unanswerable,
            turns=turns,
        )
        self.episode.file("trace.json").write_text(
            __import__("json").dumps(result.to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.episode.file("final.json").write_text(
            __import__("json").dumps(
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


def synthesize_extract_answer(question: str, page_texts: list[tuple[int, str]]) -> str:
    if not page_texts:
        return ""
    lowered_q = question.lower()
    combined = "\n".join(text for _, text in page_texts)

    if "title" in lowered_q:
        title = extract_front_page_title(combined)
        if title:
            return title

    if "how many" in lowered_q or "number of" in lowered_q:
        numbers = re.findall(r"\b\d+(?:\.\d+)?%?\b", combined)
        if numbers:
            return numbers[0]

    # Extract a compact evidence-bearing snippet as the pilot answer. Learned
    # policies should replace this with a VLM/LLM generator.
    return best_snippet(combined, question, max_chars=420)


def first_nonempty_line(text: str) -> str:
    for line in text.splitlines():
        clean = line.strip()
        if 8 <= len(clean) <= 180 and not clean.lower().startswith("arxiv"):
            return clean
    return ""


def extract_front_page_title(text: str) -> str:
    skip_prefixes = ("arxiv:", "preprint", "technical report")
    skip_exact = {"qwen"}
    lines: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        lowered = clean.lower()
        if lowered == "abstract":
            break
        if lowered.startswith(skip_prefixes) or lowered in skip_exact:
            continue
        if re.search(r"\b[A-Z][a-z]+ [A-Z][a-z]+", clean) and "," in clean:
            break
        if "university" in lowered or "lab" in lowered or "group" in lowered:
            break
        if len(clean) >= 12:
            lines.append(clean)
        if len(lines) >= 3:
            break
    return " ".join(lines) if lines else first_nonempty_line(text)


def _question_needs_table_or_math(question: str) -> bool:
    q = question.lower()
    cues = ["table", "chart", "figure", "plot", "how many", "difference", "increase", "decrease", "compare"]
    return any(cue in q for cue in cues)


def _question_needs_front_page(question: str) -> bool:
    q = question.lower()
    cues = ["title", "author", "paper name", "what is this paper", "who wrote"]
    return any(cue in q for cue in cues)
