from pathlib import Path

import fitz

from docshell_r1.cli import _ensure_mmlong_workspace, _ensure_workspace
from docshell_r1.hybrid_selector import Candidate, HybridSelector
from docshell_r1.llm_agent import LLMConfig
from docshell_r1.mineru_answerer import MinerUMarkdownAnswerer
from docshell_r1.prc_answers import normalize_answer_for_category
from docshell_r1.tools import ToolExecutor
from docshell_r1.episode import EpisodeWorkspace


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hybrid Test Paper\nThe PDF contains baseline text.")
    doc.save(path)


def test_mineru_answerer_open_and_claim_prompts(tmp_path):
    seen = []

    def fake_chat(messages, max_tokens):
        prompt = messages[0]["content"]
        seen.append(prompt)
        if "Output Requirements:" in prompt:
            return "yes"
        return "The answer is 42."

    answerer = MinerUMarkdownAnswerer(LLMConfig(api_key_env="NO_SUCH_KEY"), chat_fn=fake_chat)
    open_ans = answerer.answer_content("Paper body", "What is the answer?", "Experimental_Setup")
    cv_ans = answerer.answer_content("Paper body", "The answer is supported.", "Claim_Verification")

    assert open_ans.ok
    assert open_ans.answer == "The answer is 42."
    assert cv_ans.ok
    assert cv_ans.answer == "True"
    assert "Question:" in seen[0]
    assert "Statement:" in seen[1]


def test_mineru_answerer_missing_markdown_does_not_need_api_key(tmp_path):
    answerer = MinerUMarkdownAnswerer(LLMConfig(api_key_env="NO_SUCH_KEY"))
    ans = answerer.answer_file(tmp_path / "missing.md", "Q?", "Experimental_Setup")
    assert not ans.ok
    assert ans.answer == ""
    assert "missing MinerU markdown" in (ans.error or "")


def test_claim_verification_normalization():
    assert normalize_answer_for_category("yes, this is supported", "Claim_Verification") == "True"
    assert normalize_answer_for_category("No, unsupported", "Claim_Verification") == "False"
    assert normalize_answer_for_category("maybe", "Claim_Verification") == "maybe"
    assert normalize_answer_for_category("yes", "Experimental_Setup") == "yes"


def test_hybrid_heuristic_fallbacks():
    selector = HybridSelector(LLMConfig(api_key_env="NO_SUCH_KEY"), mode="heuristic")
    sel = selector.select(
        "What was the learning rate?",
        "Experimental_Setup",
        Candidate("docshell", "The paper does not report this.", unanswerable=False),
        Candidate("vanilla", "The learning rate was 1e-5 and batch size was 64."),
        "",
    )
    assert sel.choice == "vanilla"
    assert "1e-5" in sel.answer

    sel = selector.select(
        "Was the claim true?",
        "Claim_Verification",
        Candidate("docshell", "False"),
        Candidate("vanilla", "The evidence suggests yes because..."),
        "",
    )
    assert sel.choice == "docshell"
    assert sel.answer == "False"


def test_hybrid_llm_invalid_json_falls_back():
    selector = HybridSelector(
        LLMConfig(api_key_env="NO_SUCH_KEY"),
        mode="llm",
        chat_fn=lambda messages, max_tokens: "not json",
    )
    sel = selector.select(
        "How many runs?",
        "Experimental_Exposition",
        Candidate("docshell", ""),
        Candidate("vanilla", "There were 5 runs."),
        "runs",
    )
    assert sel.choice == "vanilla"
    assert sel.fallback_reason


def test_workspace_mineru_sidecar_and_grep(tmp_path):
    mineru_root = tmp_path / "mineru_raw"
    paper_id = "paper123"
    auto = mineru_root / paper_id / "auto"
    auto.mkdir(parents=True)
    _make_pdf(auto / f"{paper_id}_origin.pdf")
    (auto / f"{paper_id}.md").write_text("A MinerU table says special_keyword = 42.", encoding="utf-8")
    (auto / f"{paper_id}_content_list.json").write_text(
        """
        [
          {
            "type": "table",
            "table_caption": ["Table 1: Special results"],
            "table_body": "<table><tr><td>Metric</td><td>Value</td></tr><tr><td>special_keyword</td><td>42</td></tr></table>",
            "table_footnote": [],
            "bbox": [1, 2, 3, 4],
            "page_idx": 0,
            "img_path": "images/table.jpg"
          }
        ]
        """,
        encoding="utf-8",
    )

    ws = _ensure_workspace(mineru_root, paper_id, tmp_path / "runs" / "workspaces" / paper_id)
    assert (ws.root / "mineru" / "paper.md").exists()
    assert (ws.root / "mineru" / "tables" / "index.md").exists()
    table_text = (ws.root / "mineru" / "tables" / "table_001.md").read_text(encoding="utf-8")
    assert "Table 1: Special results" in table_text
    assert "| Metric | Value |" in table_text
    assert "## Flattened Rows" in table_text
    assert "Metric=special_keyword" in table_text
    assert "Value=42" in table_text
    assert "mineru/paper.md" in (ws.root / "overview.md").read_text(encoding="utf-8")

    ep = EpisodeWorkspace.create(tmp_path / "episode")
    grep = ToolExecutor(ws, ep).execute_call("GREP('special_keyword', path='mineru')")
    assert grep.ok
    assert grep.payload["results"]
    table_search = ToolExecutor(ws, ep).execute_call("TABLE_SEARCH('special_keyword value')")
    assert table_search.ok
    assert table_search.payload["results"][0]["table_id"] == "table_001"
    read_table = ToolExecutor(ws, ep).execute_call("READ_TABLE('table_001')")
    assert read_table.ok
    assert "Metric=special_keyword" in read_table.payload["flattened_rows"]
    extracted = ToolExecutor(ws, ep).execute_call("EXTRACT_TABLE(1)")
    assert extracted.ok
    assert "special_keyword" in extracted.payload["markdown"]


def test_workspace_without_mineru_markdown_still_builds(tmp_path):
    mineru_root = tmp_path / "mineru_raw"
    paper_id = "paper456"
    auto = mineru_root / paper_id / "auto"
    auto.mkdir(parents=True)
    _make_pdf(auto / f"{paper_id}_origin.pdf")

    ws = _ensure_workspace(mineru_root, paper_id, tmp_path / "runs" / "workspaces" / paper_id)
    assert (ws.root / "manifest.json").exists()
    assert not (ws.root / "mineru" / "paper.md").exists()


def test_mmlong_workspace_uses_pdf_documents_and_mineru_sidecar(tmp_path):
    docs_dir = tmp_path / "data" / "documents"
    docs_dir.mkdir(parents=True)
    doc_id = "Example Report.pdf"
    _make_pdf(docs_dir / doc_id)

    mineru_root = tmp_path / "mineru_raw"
    mineru_id = "Example Report"
    auto = mineru_root / mineru_id / "auto"
    auto.mkdir(parents=True)
    (auto / f"{mineru_id}.md").write_text("MMLong MinerU text mentions market share.", encoding="utf-8")
    (auto / f"{mineru_id}_content_list.json").write_text(
        """
        [
          {
            "type": "table",
            "table_caption": ["Table A: Market share"],
            "table_body": "<table><tr><th>Year</th><th>Share</th></tr><tr><td>2024</td><td>58%</td></tr></table>",
            "table_footnote": [],
            "bbox": [10, 20, 30, 40],
            "page_idx": 0,
            "img_path": "images/table-a.jpg"
          }
        ]
        """,
        encoding="utf-8",
    )

    ws = _ensure_mmlong_workspace(
        docs_dir=docs_dir,
        mineru_root=mineru_root,
        doc_id=doc_id,
        ws_dir=tmp_path / "runs" / "workspaces" / "Example_Report",
    )

    assert (ws.root / "manifest.json").exists()
    assert (ws.root / "mmlong" / "doc_id").read_text(encoding="utf-8").strip() == doc_id
    assert (ws.root / "mineru" / "paper.md").exists()
    assert (ws.root / "mineru" / "tables" / "index.md").exists()
    table_text = (ws.root / "mineru" / "tables" / "table_001.md").read_text(encoding="utf-8")
    assert "Table A: Market share" in table_text
    assert "Share=58%" in table_text
