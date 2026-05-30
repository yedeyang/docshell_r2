from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.schema import PageRecord, WorkspaceManifest
from docshell_r1.tools import ToolExecutor, tableish_text_to_markdown
from docshell_r1.workspace import DocumentWorkspace


def test_tableish_text_to_markdown():
    text = "Year  Value\n2024  10\n2025  12"
    md = tableish_text_to_markdown(text)
    assert "|" in md
    assert "2024" in md


def test_final_keeps_answer_when_mineru_ref_is_invalid(tmp_path):
    manifest = WorkspaceManifest(
        pdf_path=str(tmp_path / "dummy.pdf"),
        workspace_dir=str(tmp_path / "ws"),
        page_count=1,
        pages=[PageRecord(page_id=1, width=100, height=100, text="Evidence text", image_path="", thumbnail_path="")],
    )
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    ws = DocumentWorkspace(manifest)
    ep = EpisodeWorkspace.create(tmp_path / "ep")
    obs = ToolExecutor(ws, ep).execute_call(
        "FINAL(answer='The answer is 42.', evidence_refs=['p1', 'mineru/paper.md:12'])"
    )
    assert obs.ok
    assert obs.payload["answer"] == "The answer is 42."
    assert obs.payload["evidence_refs"] == [{"page_id": 1, "region_id": None, "bbox": None}]
    assert obs.payload["invalid_evidence_refs"] == ["mineru/paper.md:12"]


def test_abstain_returns_reason_as_answer(tmp_path):
    manifest = WorkspaceManifest(
        pdf_path=str(tmp_path / "dummy.pdf"),
        workspace_dir=str(tmp_path / "ws"),
        page_count=1,
        pages=[PageRecord(page_id=1, width=100, height=100, text="Evidence text", image_path="", thumbnail_path="")],
    )
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    ws = DocumentWorkspace(manifest)
    ep = EpisodeWorkspace.create(tmp_path / "ep")
    obs = ToolExecutor(ws, ep).execute_call("ABSTAIN(reason='Not enough evidence.', checked_refs=['mineru/paper.md'])")
    assert obs.ok
    assert obs.payload["answer"] == "Not enough evidence."
    assert obs.payload["unanswerable"] is True
    assert obs.payload["invalid_evidence_refs"] == ["mineru/paper.md"]
