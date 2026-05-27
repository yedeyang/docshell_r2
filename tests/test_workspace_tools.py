from pathlib import Path

import fitz

from docshell_r1.tools import ToolExecutor
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.workspace import DocumentWorkspace


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DocShell Test Document\nTable 1\nYear  Value\n2024  10\n2025  12")
    doc.save(path)


def test_workspace_repo_and_tools(tmp_path):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(pdf)
    ws = DocumentWorkspace.build(pdf, tmp_path / "ws")
    ep = EpisodeWorkspace.create(tmp_path / "runs" / "q1")
    assert (tmp_path / "ws" / "overview.md").exists()
    assert (tmp_path / "ws" / "pages" / "p0001" / "text.md").exists()
    assert (tmp_path / "runs" / "q1" / "blackboard.json").exists()

    tools = ToolExecutor(ws, ep)
    assert tools.execute_call("LIST_DIR('.')").ok
    grep = tools.execute_call("GREP('Table', 'pages')")
    assert grep.ok
    assert grep.payload["results"]
    write = tools.execute_call("WRITE_FILE('scratch/calc.py', 'print(10 + 12)')")
    assert write.ok
    run = tools.execute_call("RUN_PYTHON_FILE('scratch/calc.py')")
    assert run.ok
    assert "22" in run.payload["stdout"]
    assert (tmp_path / "runs" / "q1" / "scratch" / "calc.out").exists()
    assert not (tmp_path / "ws" / "scratch" / "calc.out").exists()
    note = tools.execute_call("MAKE_NOTE('Value in 2024 is 10.', ['p1'], 'table_fact', 0.8)")
    assert note.ok
    assert (tmp_path / "runs" / "q1" / "evidence_notes.jsonl").read_text(encoding="utf-8").strip()
    complete = tools.execute_call("VERIFY_COMPLETENESS('What is the value in 2024?', ['p1'])")
    assert complete.ok
