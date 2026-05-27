from __future__ import annotations

import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def keyword_score(query: str, text: str) -> float:
    q_tokens = tokenize(query)
    if not q_tokens:
        return 0.0
    t_counts = Counter(tokenize(text))
    if not t_counts:
        return 0.0
    score = 0.0
    for token in q_tokens:
        tf = t_counts.get(token, 0)
        if tf:
            score += 1.0 + math.log(tf)
    coverage = len({t for t in q_tokens if t_counts.get(t, 0)}) / max(1, len(set(q_tokens)))
    return score * (0.5 + coverage)


def best_snippet(text: str, query: str, max_chars: int = 500) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    tokens = tokenize(query)
    lowered = clean.lower()
    positions = [lowered.find(t.lower()) for t in tokens if lowered.find(t.lower()) >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - max_chars // 3)
    end = min(len(clean), start + max_chars)
    return clean[start:end]


def normalize_answer(text: str) -> str:
    return " ".join(tokenize(text))
