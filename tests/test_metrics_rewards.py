from docshell_r1.metrics import evidence_scores, token_f1
from docshell_r1.rewards import dense_reward
from docshell_r1.schema import AgentResult, EvidenceRef


def test_token_f1():
    assert token_f1("The answer is 42", "42") > 0
    assert token_f1("abc", "xyz") == 0


def test_evidence_scores():
    scores = evidence_scores([1, 2], [2, 3])
    assert scores["evidence_recall"] == 0.5
    assert scores["evidence_precision"] == 0.5
    assert scores["all_hit"] == 0.0


def test_dense_reward_minimal():
    result = AgentResult(
        question="q",
        answer="42",
        evidence_refs=[EvidenceRef(page_id=1)],
        confidence=0.5,
        unanswerable=False,
        turns=[],
    )
    rewards = dense_reward(result, gold_answer="42", gold_pages=[1], gold_unanswerable=False)
    assert rewards["R_answer"] == 1.0
    assert rewards["all_hit"] == 1.0
