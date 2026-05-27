from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docshell_r1.agent import HeuristicDocShellAgent
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.schema import AgentResult
from docshell_r1.workspace import DocumentWorkspace


def result_to_sft_record(result: AgentResult, gold_answer: str | None = None) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "You are DocShell-R1, a single document coding agent. "
                "Use only typed actions and cite evidence pages or regions."
            ),
        },
        {"role": "user", "content": result.question},
    ]
    for turn in result.turns:
        messages.append({"role": "assistant", "content": turn.action})
        messages.append({"role": "tool", "content": json.dumps(turn.observation.to_json(), ensure_ascii=False)})
    return {
        "question": result.question,
        "gold_answer": gold_answer,
        "messages": messages,
        "trace": result.to_json(),
    }


def export_heuristic_sft(
    workspace: DocumentWorkspace,
    question: str,
    out_path: str | Path,
    gold_answer: str | None = None,
    episode: EpisodeWorkspace | None = None,
) -> dict[str, Any]:
    agent = HeuristicDocShellAgent(workspace, episode=episode)
    result = agent.answer(question)
    record = result_to_sft_record(result, gold_answer)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
