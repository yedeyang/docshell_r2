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


def test_llm_agent_final_guard_blocks_raw_page_dump_and_audits_negative_answers(tmp_path, monkeypatch):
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
    guard = agent._final_guard_message("What WER and SMOS results are in the table?", negative, []) or ""
    assert "NEGATIVE ANSWER AUDIT" in guard
    assert "Decide whether" in guard

    already_checked_text = [
        type(
            "Turn",
            (),
            {
                "action": "GREP('adversarial robustness', path='mineru')",
                "observation": type("Obs", (), {"ok": True, "payload": {}})(),
            },
        )()
    ]
    guard = agent._final_guard_message(
        "What additional experiments were conducted to evaluate adversarial robustness?",
        negative,
        already_checked_text,
    ) or ""
    assert "NEGATIVE ANSWER AUDIT" in guard

    after_audit_guard = already_checked_text + [
        type(
            "Turn",
            (),
            {
                "action": negative.to_call(),
                "observation": type(
                    "Obs",
                    (),
                    {
                        "ok": False,
                        "payload": {"final_guard": True, "final_guard_type": "negative_answer_audit"},
                        "error": "NEGATIVE ANSWER AUDIT: decide whether to inspect more evidence.",
                    },
                )(),
            },
        )()
    ]
    assert agent._final_guard_message(
        "What additional experiments were conducted to evaluate adversarial robustness?",
        negative,
        after_audit_guard,
    ) is None

    assert agent._looks_like_negative_answer("No, the method was not tested on 30B models.")


def test_llm_agent_forced_final_sanitizes_raw_page_dump(tmp_path, monkeypatch):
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
    agent = LLMDocShellAgent(ws, EpisodeWorkspace.create(tmp_path / "ep2"), LLMConfig(api_key_env="NOOP_KEY"))

    raw = "Published as a conference paper at ICLR 2024 Figure 4: raw page dump"
    cleaned = agent._sanitize_forced_answer("What is the error bar?", raw, [])
    assert not cleaned.startswith("Published as a conference paper")
    assert "step budget was exhausted" in cleaned


def test_llm_agent_forced_final_uses_read_table_and_mineru_file_evidence(tmp_path, monkeypatch):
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
    agent = LLMDocShellAgent(ws, EpisodeWorkspace.create(tmp_path / "ep3"), LLMConfig(api_key_env="NOOP_KEY"))

    turns = [
        type(
            "Turn",
            (),
            {
                "action": "READ_TABLE('table_004')",
                "observation": type(
                    "Obs",
                    (),
                    {
                        "ok": True,
                        "payload": {
                            "caption": "Table 4: Humanoid results.",
                            "flattened_rows": "Task=Mujoco Humanoid | Eureka=7.68 | Human=5.92",
                        },
                    },
                )(),
            },
        )(),
        type(
            "Turn",
            (),
            {
                "action": "READ_FILE('mineru/paper.md', start_line=10, end_line=12)",
                "observation": type(
                    "Obs",
                    (),
                    {
                        "ok": True,
                        "payload": {
                            "path": "mineru/paper.md",
                            "text": "The appendix reports Humanoid tuning details.",
                        },
                    },
                )(),
            },
        )(),
    ]

    synthesized = agent._synthesize_best_effort(turns, include_broad=False)
    assert "Task=Mujoco Humanoid" in synthesized
    assert "Eureka=7.68" in synthesized
    assert "Humanoid tuning details" in synthesized
