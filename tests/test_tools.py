from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.actions import Action
from docshell_r1.llm_agent import LLMConfig, LLMDocShellAgent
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


def test_llm_agent_final_guard_blocks_raw_page_dump_and_negative_without_table_check(tmp_path, monkeypatch):
    monkeypatch.setenv("NOOP_KEY", "x")
    manifest = WorkspaceManifest(
        pdf_path=str(tmp_path / "dummy.pdf"),
        workspace_dir=str(tmp_path / "ws"),
        page_count=1,
        pages=[PageRecord(page_id=1, width=100, height=100, text="Evidence text", image_path="", thumbnail_path="")],
    )
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    (ws_root / "overview.md").write_text("overview", encoding="utf-8")
    ws = DocumentWorkspace(manifest)
    agent = LLMDocShellAgent(ws, EpisodeWorkspace.create(tmp_path / "ep"), LLMConfig(api_key_env="NOOP_KEY"))

    raw = Action("FINAL", ("Published as a conference paper at ICLR 2024 Figure 4: raw page text", ["p1"], 0.2, False), {})
    assert "raw extracted page text" in (agent._final_guard_message("What is the error bar?", raw, []) or "")

    negative = Action(
        "FINAL",
        ("The paper does not report the WER and SMOS results.", ["p1"], 0.4, False),
        {},
    )
    assert "TABLE_SEARCH" in (agent._final_guard_message("What WER and SMOS results are in the table?", negative, []) or "")

    turns = [
        type(
            "Turn",
            (),
            {
                "action": "TABLE_SEARCH('WER SMOS')",
                "observation": type("Obs", (), {"ok": True, "payload": {}})(),
            },
        )()
    ]
    assert agent._final_guard_message("What WER and SMOS results are in the table?", negative, turns) is None
