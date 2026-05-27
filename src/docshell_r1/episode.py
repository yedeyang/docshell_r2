from __future__ import annotations

import json
from pathlib import Path

from docshell_r1.schema import AgentBlackboard


class EpisodeWorkspace:
    """Question-specific writable workspace.

    DocumentWorkspace is built once per PDF and must stay question-agnostic.
    EpisodeWorkspace is created per QA instance and stores notes, scratch files,
    traces, and final answers.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.scratch_dir = self.root / "scratch"
        self.root.mkdir(parents=True, exist_ok=True)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_file("evidence_notes.jsonl", "")
        self._ensure_file("rejected_pages.jsonl", "")
        self._ensure_file("trace.json", "[]\n")
        blackboard = self.root / "blackboard.json"
        if not blackboard.exists():
            blackboard.write_text(
                json.dumps(AgentBlackboard().to_json(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    @classmethod
    def create(cls, root: str | Path, reset: bool = False) -> "EpisodeWorkspace":
        root = Path(root).resolve()
        if reset and root.exists():
            for child in sorted(root.rglob("*"), reverse=True):
                if child.is_file() or child.is_symlink():
                    child.unlink()
                elif child.is_dir():
                    child.rmdir()
        return cls(root)

    def safe_path(self, path: str | Path) -> Path:
        raw = Path(path)
        full = raw if raw.is_absolute() else self.root / raw
        resolved = full.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(f"Path escapes episode workspace: {path}")
        return resolved

    def file(self, name: str) -> Path:
        return self.safe_path(name)

    def load_blackboard(self) -> AgentBlackboard:
        path = self.file("blackboard.json")
        return AgentBlackboard.from_json(json.loads(path.read_text(encoding="utf-8")))

    def save_blackboard(self, blackboard: AgentBlackboard) -> None:
        self.file("blackboard.json").write_text(
            json.dumps(blackboard.to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _ensure_file(self, name: str, content: str) -> None:
        path = self.file(name)
        if not path.exists():
            path.write_text(content, encoding="utf-8")
