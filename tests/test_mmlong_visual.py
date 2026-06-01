import json
from pathlib import Path

import fitz

from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.mmlong import normalize_mmlong_answer, verify_mmlong_final
from docshell_r1.schema import ChartFact, PageSummary, TableFact, VisualRecord
from docshell_r1.tools import ToolExecutor
from docshell_r1.visual_workspace import build_visual_index
from docshell_r1.workspace import DocumentWorkspace


def _make_pdf(path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Figure 1: Eiffel Tower photo\nTable 1\nModel Cladder\nGPT-4 70")
    page.draw_rect(fitz.Rect(72, 120, 260, 220))
    doc.save(path)


def test_visual_schema_roundtrip():
    visual = VisualRecord("p0001_page", 1, "page", (0, 0, 100, 100), "visuals/p0001_page.png", vlm_caption="tower")
    assert VisualRecord.from_json(visual.to_json()).visual_id == "p0001_page"
    page = PageSummary(1, "text", "visual", ["Eiffel"], ["p0001_page"], [], [])
    assert PageSummary.from_json(page.to_json()).important_terms == ["Eiffel"]
    table = TableFact("table_001", 1, caption="Table", facts=["Model=GPT-4 | Cladder=70"])
    assert TableFact.from_json(table.to_json()).facts[0].startswith("Model")
    chart = ChartFact("chart_001", 1, title="Chart", facts=["Puerto Rican is highest"])
    assert ChartFact.from_json(chart.to_json()).title == "Chart"


def test_build_visual_index_and_visual_tools(tmp_path):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(pdf)
    ws = DocumentWorkspace.build(pdf, tmp_path / "ws")
    summary = build_visual_index(ws, visual_dpi=100, force=True)
    assert summary["visual_count"] >= 1
    assert (ws.root / "visual_index.jsonl").exists()

    ep = EpisodeWorkspace.create(tmp_path / "ep")
    tools = ToolExecutor(ws, ep)
    listed = tools.execute_call("LIST_VISUALS(page_id=1)")
    assert listed.ok
    assert listed.payload["visuals"]
    visual_id = listed.payload["visuals"][0]["visual_id"]
    read = tools.execute_call(f"READ_VISUAL('{visual_id}')")
    assert read.ok
    assert read.payload["image_paths"]
    search = tools.execute_call("VISUAL_SEARCH('Eiffel Tower')")
    assert search.ok
    assert search.payload["results"]
    sheet = tools.execute_call(f"MAKE_CONTACT_SHEET(['{visual_id}'], cols=1)")
    assert sheet.ok
    assert Path(sheet.payload["contact_sheet_path"]).exists()


def test_table_facts_crop_and_mmlong_finalizer(tmp_path):
    pdf = tmp_path / "sample.pdf"
    _make_pdf(pdf)
    ws = DocumentWorkspace.build(pdf, tmp_path / "ws")
    build_visual_index(ws, visual_dpi=100, force=True)
    tools = ToolExecutor(ws, EpisodeWorkspace.create(tmp_path / "ep"))

    crop = tools.execute_call("CROP(1, [72, 72, 260, 220], dpi=100, margin=10, mode='context')")
    assert crop.ok
    assert crop.payload["dpi"] == 100
    assert Path(crop.payload["crop_path"]).exists()

    facts = tools.execute_call("TABLE_FACT_SEARCH('Cladder GPT-4')")
    assert facts.ok
    verifier = tools.execute_call("VERIFY_MMLONG_FINAL('Which model?', '70', 'Str', ['p1'], [])")
    assert verifier.ok
    assert "normalized_answer" in verifier.payload

    assert normalize_mmlong_answer("The answer is Eiffel Tower.", "Str") == "Eiffel Tower"
    assert normalize_mmlong_answer("Eiffel Tower and Pont Alexandre III", "Str") == "Eiffel Tower"
    assert normalize_mmlong_answer("about 54 icons", "Int") == "54"
    assert normalize_mmlong_answer("No matching visual evidence found.", "None") == "Not answerable"
    assert normalize_mmlong_answer("No matching visual evidence found.", "Str", unanswerable=True) == "Not answerable"
    assert verify_mmlong_final("", "Int")["ok"] is False
    assert verify_mmlong_final("70", "Str")["ok"] is False
