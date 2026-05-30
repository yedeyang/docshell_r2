from __future__ import annotations

import re


TRUE_TOKENS = {"true", "yes", "correct", "supported", "1"}
FALSE_TOKENS = {"false", "no", "incorrect", "unsupported", "0"}


def normalize_answer_for_category(answer: str, category: str) -> str:
    if category != "Claim_Verification":
        return answer
    lowered = answer.strip().lower()
    if lowered in {"true", "false"}:
        return lowered.capitalize()
    for tok in re.findall(r"[a-zA-Z]+", lowered):
        if tok in TRUE_TOKENS:
            return "True"
        if tok in FALSE_TOKENS:
            return "False"
    return answer


def is_valid_claim_answer(answer: str) -> bool:
    return answer.strip().lower() in {"true", "false"}

