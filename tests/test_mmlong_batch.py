import argparse
import json
from pathlib import Path

import fitz

from docshell_r1 import cli
from docshell_r1.schema import EvidenceRef
from docshell_r1.workspace import DocumentWorkspace


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Batch MMLong test.")
    doc.save(path)


def test_batch_mmlong_writes_prediction_jsonl(tmp_path, monkeypatch):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(pdf)
    workspaces_root = tmp_path / "workspaces"
    DocumentWorkspace.build(pdf, workspaces_root / "sample")
    samples_path = tmp_path / "samples.json"
    samples_path.write_text(
        json.dumps(
            [
                {
                    "doc_id": "sample.pdf",
                    "question": "How many?",
                    "answer_format": "Int",
                    "evidence_sources": "['Pure-text (Plain-text)']",
                    "evidence_pages": "[1]",
                }
            ]
        ),
        encoding="utf-8",
    )

    class FakeResult:
        answer = "about 42"
        unanswerable = False
        evidence_refs = [EvidenceRef(page_id=1)]

        def to_json(self):
            return {
                "turns": [
                    {
                        "observation": {
                            "payload": {
                                "visual_id": "p0001_page",
                            }
                        }
                    }
                ]
            }

    class FakeAgent:
        def answer(self, question):
            return FakeResult()

    monkeypatch.setattr(cli, "_make_agent", lambda *args, **kwargs: FakeAgent())
    out = tmp_path / "predictions.jsonl"
    args = argparse.Namespace(
        samples_path=str(samples_path),
        workspaces_root=str(workspaces_root),
        runs_root=str(tmp_path / "runs"),
        out=str(out),
        limit_docs=0,
        limit_questions=0,
        skip_existing=False,
        concurrency=1,
        diagnostic_evidence_pages=False,
        agent="llm",
        vision=True,
    )
    cli._run_batch_mmlong(args)

    row = json.loads(out.read_text(encoding="utf-8").strip())
    assert row["doc_id"] == "sample.pdf"
    assert row["question"] == "How many?"
    assert row["answer_format"] == "Int"
    assert row["gen_answer"] == "42"
    assert row["raw_answer"] == "about 42"
    assert row["visual_refs"] == ["p0001_page"]
