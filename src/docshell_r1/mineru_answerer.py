from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from docshell_r1.llm_agent import LLMConfig
from docshell_r1.prc_answers import normalize_answer_for_category


PROMPT_OPEN = """You are an expert academic assistant. Your task is to carefully read and analyze the provided complete research paper, and then answer the following question solely based on its content, arguments, and data, without using any external information or assumptions.

Response Requirements:
1. The answer must be professional, precise, concise, and clearly presented.
2. All statements in your answer must be exclusively derived from the paper's content and directly relevant to the question, avoiding any information or claims not supported by the paper.
3. The total length of your response must not exceed 3000 characters (including spaces).

Question:
{question}

Paper:
{content}"""


PROMPT_CV = """You are an academic judgment specialist assigned to classify the following statement as strictly 'True' or 'False' based exclusively on the content of the provided research paper. Carefully read and analyze the entire paper. Use only evidence directly from the text, and not incorporate external knowledge, assumptions, or subjective reasoning.

Output Requirements:
- Respond SOLELY with 'True' or 'False'
- No explanations, disclaimers, or supplementary text

Statement:
{question}

Paper:
{content}"""


MAX_PAPER_CHARS = 200_000


@dataclass(frozen=True)
class MinerUAnswer:
    answer: str
    ok: bool
    error: str | None = None
    prompt_chars: int = 0
    content_chars: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "ok": self.ok,
            "error": self.error,
            "prompt_chars": self.prompt_chars,
            "content_chars": self.content_chars,
        }


class MinerUMarkdownAnswerer:
    """Single-shot PRC-Bench answerer over full MinerU markdown."""

    def __init__(
        self,
        config: LLMConfig,
        chat_fn: Callable[[list[dict[str, str]], int], str] | None = None,
    ) -> None:
        self.config = config
        self._chat_fn = chat_fn
        self._api_key = os.environ.get(config.api_key_env, "").strip()

    def answer_file(self, markdown_path: str | Path, question: str, category: str) -> MinerUAnswer:
        path = Path(markdown_path)
        if not path.exists():
            return MinerUAnswer(answer="", ok=False, error=f"missing MinerU markdown: {path}")
        content = path.read_text(encoding="utf-8", errors="replace")
        return self.answer_content(content, question, category)

    def answer_content(self, content: str, question: str, category: str) -> MinerUAnswer:
        truncated = truncate_paper(content, MAX_PAPER_CHARS)
        template = PROMPT_CV if category == "Claim_Verification" else PROMPT_OPEN
        prompt = template.format(question=question, content=truncated)
        try:
            raw = self._chat([{"role": "user", "content": prompt}], max_tokens=self.config.max_tokens)
            answer = normalize_answer_for_category(raw.strip(), category)
            return MinerUAnswer(
                answer=answer,
                ok=True,
                prompt_chars=len(prompt),
                content_chars=len(content),
            )
        except Exception as exc:  # noqa: BLE001
            return MinerUAnswer(
                answer="",
                ok=False,
                error=str(exc),
                prompt_chars=len(prompt),
                content_chars=len(content),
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
            body["temperature"] = self.config.temperature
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
        raise RuntimeError(f"MinerU markdown API call failed after retries: {last_err}")


def truncate_paper(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.75)
    tail = max_chars - head - 50
    return text[:head] + "\n\n[... TRUNCATED ...]\n\n" + text[-tail:]


def mineru_markdown_path(mineru_root: str | Path, paper_id: str) -> Path:
    return Path(mineru_root) / paper_id / "auto" / f"{paper_id}.md"


def extract_mineru_snippets(
    markdown: str,
    question: str,
    candidate_answers: list[str] | None = None,
    max_chars: int = 6000,
) -> str:
    terms = _keywords(question)
    for ans in candidate_answers or []:
        terms.extend(_keywords(ans))
    priority_terms = [t for t in terms if len(t) >= 4]
    if not priority_terms:
        return markdown[:max_chars]

    lines = markdown.splitlines()
    scored: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        lowered = line.lower()
        score = 0
        for term in priority_terms:
            if term in lowered:
                score += 2 if any(ch.isdigit() for ch in term) else 1
        if score:
            scored.append((score, idx, line))
    scored.sort(key=lambda item: (-item[0], item[1]))

    chunks: list[str] = []
    seen: set[int] = set()
    for _, idx, _ in scored[:30]:
        start = max(0, idx - 2)
        end = min(len(lines), idx + 3)
        if any(i in seen for i in range(start, end)):
            continue
        seen.update(range(start, end))
        chunk = "\n".join(lines[start:end]).strip()
        if chunk:
            chunks.append(f"[lines {start + 1}-{end}]\n{chunk}")
        if sum(len(c) for c in chunks) >= max_chars:
            break

    if not chunks:
        return markdown[:max_chars]
    out = "\n\n".join(chunks)
    return out[:max_chars]


def _keywords(text: str) -> list[str]:
    out = []
    for tok in re.findall(r"[A-Za-z0-9_.%+-]+", text.lower()):
        if len(tok) >= 4 or any(ch.isdigit() for ch in tok):
            out.append(tok)
    return out[:80]
