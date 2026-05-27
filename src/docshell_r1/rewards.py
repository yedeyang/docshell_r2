from __future__ import annotations

from dataclasses import dataclass

from docshell_r1.metrics import evidence_scores, token_f1
from docshell_r1.schema import AgentResult


@dataclass(frozen=True)
class RewardWeights:
    answer: float = 1.0
    page: float = 0.5
    tool: float = 0.2
    verify: float = 0.3
    cost: float = -0.02
    unanswerable: float = 0.3


def dense_reward(
    result: AgentResult,
    gold_answer: str | None = None,
    gold_pages: list[int] | None = None,
    gold_unanswerable: bool | None = None,
    weights: RewardWeights = RewardWeights(),
) -> dict[str, float]:
    r_answer = token_f1(result.answer, gold_answer) if gold_answer is not None else 0.0
    pred_pages = [ref.page_id for ref in result.evidence_refs]
    page_metric = evidence_scores(pred_pages, gold_pages or [])
    r_page = 0.5 * page_metric["evidence_recall"] + 0.5 * page_metric["evidence_precision"]
    valid_actions = sum(1 for turn in result.turns if turn.observation.ok)
    r_tool = valid_actions / max(1, len(result.turns))
    verify_turns = [turn for turn in result.turns if turn.action.startswith("VERIFY")]
    r_verify = 0.0
    if verify_turns and verify_turns[-1].observation.ok:
        r_verify = float(verify_turns[-1].observation.payload.get("support_score", 0.0))
    r_cost = float(len(result.turns))
    if gold_unanswerable is None:
        r_unanswerable = 0.0
    else:
        r_unanswerable = float(result.unanswerable == gold_unanswerable)
    total = (
        weights.answer * r_answer
        + weights.page * r_page
        + weights.tool * r_tool
        + weights.verify * r_verify
        + weights.cost * r_cost
        + weights.unanswerable * r_unanswerable
    )
    return {
        "R_total": total,
        "R_answer": r_answer,
        "R_page": r_page,
        "R_tool": r_tool,
        "R_verify": r_verify,
        "R_cost": r_cost,
        "R_unanswerable": r_unanswerable,
        **page_metric,
    }
