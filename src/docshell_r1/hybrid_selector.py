from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from docshell_r1.llm_agent import LLMConfig
from docshell_r1.prc_answers import is_valid_claim_answer, normalize_answer_for_category
from docshell_r1.schema import AgentResult


REFUSAL_RE = re.compile(
    r"\b("
    r"insufficient evidence|not enough evidence|not found|not reported|does not report|"
    r"does not contain|could not find|cannot find|no definitive answer|no evidence"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Candidate:
    name: str
    answer: str
    ok: bool = True
    unanswerable: bool = False
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "answer": self.answer,
            "ok": self.ok,
            "unanswerable": self.unanswerable,
            "error": self.error,
        }


@dataclass(frozen=True)
class Selection:
    choice: str
    answer: str
    rationale: str
    fallback_reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "choice": self.choice,
            "answer": self.answer,
            "rationale": self.rationale,
            "fallback_reason": self.fallback_reason,
        }


class HybridSelector:
    def __init__(
        self,
        config: LLMConfig,
        mode: str = "llm",
        chat_fn: Callable[[list[dict[str, str]], int], str] | None = None,
    ) -> None:
        if mode not in {"heuristic", "llm"}:
            raise ValueError(f"Unsupported hybrid selector: {mode}")
        self.config = config
        self.mode = mode
        self._chat_fn = chat_fn
        self._api_key = os.environ.get(config.api_key_env, "").strip()

    def select(
        self,
        question: str,
        category: str,
        docshell: Candidate,
        vanilla: Candidate,
        mineru_snippets: str,
        docshell_notes: list[str] | None = None,
    ) -> Selection:
        if self.mode == "heuristic":
            return heuristic_select(question, category, docshell, vanilla)
        try:
            selected = self._select_llm(
                question, category, docshell, vanilla, mineru_snippets, docshell_notes or []
            )
            if category == "Claim_Verification":
                normalized = normalize_answer_for_category(selected.answer, category)
                if not is_valid_claim_answer(normalized):
                    raise ValueError("LLM selector returned invalid Claim_Verification answer")
                selected = Selection(
                    choice=selected.choice,
                    answer=normalized,
                    rationale=selected.rationale,
                    fallback_reason=selected.fallback_reason,
                )
            return selected
        except Exception as exc:  # noqa: BLE001
            fallback = heuristic_select(question, category, docshell, vanilla)
            return Selection(
                choice=fallback.choice,
                answer=fallback.answer,
                rationale=fallback.rationale,
                fallback_reason=f"llm selector failed: {exc}",
            )

    def _select_llm(
        self,
        question: str,
        category: str,
        docshell: Candidate,
        vanilla: Candidate,
        mineru_snippets: str,
        docshell_notes: list[str],
    ) -> Selection:
        prompt = _selector_prompt(question, category, docshell, vanilla, mineru_snippets, docshell_notes)
        raw = self._chat([{"role": "user", "content": prompt}], max_tokens=min(1200, self.config.max_tokens))
        obj = _parse_json(raw)
        choice = str(obj.get("choice", "")).strip().lower()
        if choice not in {"docshell", "vanilla", "merge"}:
            raise ValueError(f"invalid selector choice: {choice!r}")
        answer = str(obj.get("answer", "")).strip()
        if not answer:
            raise ValueError("selector returned empty answer")
        return Selection(
            choice=choice,
            answer=answer,
            rationale=str(obj.get("rationale", "")).strip(),
        )

    def _chat(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        if self._chat_fn is not None:
            return self._chat_fn(messages, max_tokens)
        if not self._api_key:
            raise RuntimeError(
                f"Missing API key. Set env var ${self.config.api_key_env} before running."
            )
        url = self.config.api_base.rstrip("/") + "/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
        }
        model_lc = (self.config.model or "").lower()
        is_reasoning = model_lc.startswith(("gpt-5", "o1", "o3", "o4"))
        if is_reasoning:
            body["max_completion_tokens"] = max_tokens
            body["reasoning_effort"] = "minimal"
        else:
            body["max_tokens"] = max_tokens
            body["temperature"] = 0
        last_err: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=body, timeout=self.config.timeout_s)
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_backoff_s * (attempt + 1))
        raise RuntimeError(f"Hybrid selector API call failed after retries: {last_err}")


def candidate_from_agent(result: AgentResult | None, error: str | None = None) -> Candidate:
    if result is None:
        return Candidate(name="docshell", answer="", ok=False, error=error)
    return Candidate(
        name="docshell",
        answer=result.answer,
        ok=error is None,
        unanswerable=result.unanswerable,
        error=error,
    )


def heuristic_select(question: str, category: str, docshell: Candidate, vanilla: Candidate) -> Selection:
    da = docshell.answer.strip()
    va = vanilla.answer.strip()
    if category == "Claim_Verification":
        dn = normalize_answer_for_category(da, category)
        vn = normalize_answer_for_category(va, category)
        if is_valid_claim_answer(dn) and not is_valid_claim_answer(vn):
            return Selection("docshell", dn, "docshell is the only valid True/False answer")
        if is_valid_claim_answer(vn) and not is_valid_claim_answer(dn):
            return Selection("vanilla", vn, "vanilla is the only valid True/False answer")
        if is_valid_claim_answer(dn):
            return Selection("docshell", dn, "both candidates are valid; prefer docshell for claim verification")
        if is_valid_claim_answer(vn):
            return Selection("vanilla", vn, "fallback to vanilla valid True/False answer")

    d_bad = _is_bad(docshell)
    v_bad = _is_bad(vanilla)
    if d_bad and not v_bad:
        return Selection("vanilla", va, "docshell is empty/unanswerable/refusal; vanilla is usable")
    if v_bad and not d_bad:
        return Selection("docshell", da, "vanilla is empty/refusal; docshell is usable")
    if not da and va:
        return Selection("vanilla", va, "docshell empty")
    if not va and da:
        return Selection("docshell", da, "vanilla empty")

    numeric_question = _looks_numeric_or_table_question(question, category)
    if numeric_question:
        if _specificity_score(va) > _specificity_score(da):
            return Selection("vanilla", va, "numeric/table question and vanilla is more specific")
    else:
        if category in {"Motivation_Analysis", "Concept_Understanding", "Method_Disambiguation", "Method_Mechanics", "Method_Comparison"}:
            return Selection("docshell", da, "reasoning category; prefer docshell")

    if _specificity_score(va) - _specificity_score(da) >= 3:
        return Selection("vanilla", va, "vanilla contains more concrete details")
    return Selection("docshell", da or va, "default preference")


def _is_bad(candidate: Candidate) -> bool:
    answer = candidate.answer.strip()
    return (
        not candidate.ok
        or candidate.unanswerable
        or not answer
        or bool(REFUSAL_RE.search(answer[:500]))
    )


def _looks_numeric_or_table_question(question: str, category: str) -> bool:
    if category in {"Experimental_Exposition", "Experimental_Setup"}:
        return True
    q = question.lower()
    cues = [
        "table", "figure", "cost", "hyperparameter", "learning rate", "batch size",
        "epoch", "wer", "smos", "visqol", "score", "accuracy", "standard deviation",
        "error bar", "how many", "what value", "number", "percentage", "ablation",
    ]
    return any(cue in q for cue in cues)


def _specificity_score(text: str) -> int:
    return len(re.findall(r"\d+(?:\.\d+)?%?|[A-Z][A-Za-z0-9+-]{2,}", text))


def _selector_prompt(
    question: str,
    category: str,
    docshell: Candidate,
    vanilla: Candidate,
    mineru_snippets: str,
    docshell_notes: list[str],
) -> str:
    notes = "\n".join(f"- {n}" for n in docshell_notes[:12]) or "(none)"
    return f"""You are selecting the most accurate final answer for PRC-Bench document QA.

Return ONLY a JSON object with exactly:
{{"choice":"docshell|vanilla|merge","answer":"...","rationale":"..."}}

Rules:
- If category is Claim_Verification, answer MUST be exactly "True" or "False".
- Prefer a non-empty grounded answer over refusal/not found/insufficient evidence.
- For Experimental_Exposition, Experimental_Setup, and questions asking for numbers, costs, tables, hyperparameters, WER/SMOS/VISQOL, error bars, or ablations, prefer the candidate with concrete values supported by MinerU snippets.
- For concept, motivation, and method reasoning questions, prefer docshell unless vanilla clearly contains important missing facts.
- If both contain useful complementary facts, choose "merge" and write one concise combined answer.

Question: {question}
Category: {category}

DocShell candidate:
{docshell.answer}

DocShell evidence notes:
{notes}

MinerU vanilla candidate:
{vanilla.answer}

MinerU snippets:
{mineru_snippets}
"""


def _parse_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", stripped)
        if not match:
            raise
        return json.loads(match.group(0))
