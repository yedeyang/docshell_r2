from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AnswerContext:
    doc_id: str = ""
    question: str = ""
    answer_format: str = ""
    evidence_sources: list[str] = field(default_factory=list)
    evidence_pages: list[int] = field(default_factory=list)
    diagnostic: bool = False

    def to_prompt(self) -> str:
        lines = [
            "# MMLongBench-Doc answer contract",
            f"- doc_id: {self.doc_id or '(unknown)'}",
            f"- answer_format: {self.answer_format or '(unknown)'}",
        ]
        if self.evidence_sources:
            lines.append(f"- likely evidence sources: {', '.join(self.evidence_sources)}")
        if self.diagnostic and self.evidence_pages:
            lines.append(f"- diagnostic evidence_pages: {self.evidence_pages}")
        lines.extend(
            [
                "",
                "Final answer rules:",
                "- Int: output exactly one integer.",
                "- Float: output exactly one number or percentage.",
                "- Str: output the shortest entity or phrase; avoid explanations and extra alternatives.",
                "- List: output a compact Python/JSON-style list of short items.",
                '- None: output exactly "Not answerable" when the document does not explicitly support the answer.',
                "- Do not infer across mismatched conditions; if only partial conditions are supported, answer Not answerable.",
            ]
        )
        return "\n".join(lines)


def parse_answer_context(data: dict[str, Any] | None) -> AnswerContext | None:
    if not data:
        return None
    return AnswerContext(
        doc_id=str(data.get("doc_id", "")),
        question=str(data.get("question", "")),
        answer_format=str(data.get("answer_format", "")),
        evidence_sources=_coerce_str_list(data.get("evidence_sources")),
        evidence_pages=[int(x) for x in _coerce_list(data.get("evidence_pages")) if _looks_int(x)],
        diagnostic=bool(data.get("diagnostic", False)),
    )


def normalize_mmlong_answer(answer: str, answer_format: str, unanswerable: bool = False) -> str:
    text = " ".join(str(answer or "").strip().split())
    fmt = str(answer_format or "").strip()
    if unanswerable or fmt == "None":
        return "Not answerable"
    if fmt == "Int":
        nums = re.findall(r"[-+]?\d+(?:\.0+)?", text.replace(",", ""))
        if len(nums) == 1:
            return str(int(float(nums[0])))
        return text
    if fmt == "Float":
        match = re.search(r"[-+]?\d+(?:\.\d+)?\s*%?", text.replace(",", ""))
        return match.group(0).replace(" ", "") if match else text
    if fmt == "List":
        try:
            value = ast.literal_eval(text)
            if isinstance(value, list):
                return json.dumps([str(x).strip() for x in value], ensure_ascii=False)
        except Exception:
            pass
        if "\n" in str(answer):
            items = [item.strip(" -*\t") for item in str(answer).splitlines() if item.strip()]
            return json.dumps(items, ensure_ascii=False)
        return text
    if fmt == "Str":
        return _clean_short_string(text)
    return text


def verify_mmlong_final(answer: str, answer_format: str, evidence_refs: list[Any] | None = None, visual_refs: list[Any] | None = None) -> dict[str, Any]:
    answer = str(answer or "").strip()
    fmt = str(answer_format or "").strip()
    evidence_refs = evidence_refs or []
    visual_refs = visual_refs or []
    warnings: list[str] = []
    normalized = normalize_mmlong_answer(answer, fmt, _looks_not_answerable(answer))
    ok = True
    if not answer:
        ok = False
        warnings.append("empty_answer")
    if fmt == "Int" and not re.fullmatch(r"[-+]?\d+", normalized):
        ok = False
        warnings.append("int_answer_not_single_integer")
    if fmt == "Float" and not re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", normalized):
        ok = False
        warnings.append("float_answer_not_single_number")
    if fmt == "List":
        try:
            value = json.loads(normalized)
            if not isinstance(value, list):
                raise ValueError
        except Exception:
            ok = False
            warnings.append("list_answer_not_parseable")
    if fmt == "None" and normalized != "Not answerable":
        warnings.append("none_format_non_not_answerable")
    if fmt != "None" and _looks_not_answerable(normalized):
        warnings.append("answer_claims_not_answerable_for_non_none_format")
    if fmt == "Str" and re.fullmatch(r"[-+]?\d+(?:\.\d+)?%?", normalized):
        ok = False
        warnings.append("str_answer_is_numeric_only")
    if len(answer.split()) > 30 and fmt in {"Int", "Float", "Str"}:
        warnings.append("answer_too_verbose")
    if not evidence_refs and not visual_refs:
        warnings.append("no_evidence_refs")
    if fmt in {"Int", "Float", "Str"} and _has_multiple_alternatives(answer):
        warnings.append("possible_multi_answer")
    return {
        "ok": ok,
        "normalized_answer": normalized,
        "warnings": warnings,
        "evidence_ref_count": len(evidence_refs),
        "visual_ref_count": len(visual_refs),
    }


def _clean_short_string(text: str) -> str:
    text = re.sub(r"^(the answer is|answer:|it is|this is)\s+", "", text, flags=re.I).strip()
    text = re.sub(r"\s*\((?:also known as|i\.e\.|meaning)[^)]*\)\s*$", "", text, flags=re.I).strip()
    text = re.sub(r"\s*/\s*.*$", "", text).strip()
    if " and " in text:
        first, rest = text.split(" and ", 1)
        if 0 < len(first.split()) <= 4 and re.search(r"[A-Z0-9]", first) and rest:
            text = first
    return text.strip(" .")


def _looks_not_answerable(text: str) -> bool:
    return bool(re.search(r"\b(not answerable|cannot be determined|not enough information|not provided|not found|unknown)\b", text or "", re.I))


def _has_multiple_alternatives(text: str) -> bool:
    return bool(re.search(r"\b(and|or)\b.*,", text, re.I)) or text.count(";") >= 1


def _coerce_str_list(value: Any) -> list[str]:
    return [str(x) for x in _coerce_list(value) if str(x).strip()]


def _coerce_list(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return [value]
    return [value]


def _looks_int(value: Any) -> bool:
    try:
        int(value)
        return True
    except Exception:
        return False


def load_mmlong_samples(path: str | Path, limit_questions: int = 0, limit_docs: int = 0) -> list[dict[str, Any]]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if limit_docs > 0:
        doc_ids = []
        seen = set()
        for row in rows:
            doc_id = row.get("doc_id")
            if doc_id not in seen:
                seen.add(doc_id)
                doc_ids.append(doc_id)
            if len(doc_ids) >= limit_docs:
                break
        rows = [row for row in rows if row.get("doc_id") in set(doc_ids)]
    if limit_questions > 0:
        rows = rows[:limit_questions]
    return rows
