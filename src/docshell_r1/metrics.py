from __future__ import annotations

from collections.abc import Iterable

from docshell_r1.text import normalize_answer


def exact_match(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1(prediction: str, ground_truth: str) -> float:
    pred = normalize_answer(prediction).split()
    gold = normalize_answer(ground_truth).split()
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    common = set(pred) & set(gold)
    if not common:
        return 0.0
    precision = sum(min(pred.count(t), gold.count(t)) for t in common) / len(pred)
    recall = sum(min(pred.count(t), gold.count(t)) for t in common) / len(gold)
    return 2 * precision * recall / (precision + recall)


def evidence_scores(pred_pages: Iterable[int], gold_pages: Iterable[int]) -> dict[str, float]:
    pred = set(int(x) for x in pred_pages)
    gold = set(int(x) for x in gold_pages)
    if not gold:
        return {
            "evidence_recall": 1.0 if not pred else 0.0,
            "evidence_precision": 1.0 if not pred else 0.0,
            "all_hit": 1.0 if not pred else 0.0,
        }
    recall = len(pred & gold) / len(gold)
    precision = len(pred & gold) / len(pred) if pred else 0.0
    return {
        "evidence_recall": recall,
        "evidence_precision": precision,
        "all_hit": float(gold.issubset(pred)),
    }
