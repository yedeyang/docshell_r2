from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import fitz

from docshell_r1.schema import ChartFact, PageSummary, TableFact, VisualRecord
from docshell_r1.text import best_snippet
from docshell_r1.vision_client import VisionClient
from docshell_r1.workspace import DocumentWorkspace


def build_visual_index(
    workspace: DocumentWorkspace,
    visual_dpi: int = 300,
    force: bool = False,
    summary_client: VisionClient | None = None,
) -> dict[str, Any]:
    root = workspace.root
    visual_index_path = root / "visual_index.jsonl"
    if visual_index_path.exists() and not force:
        return _summarize_existing(root)

    visuals_dir = root / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)
    records: list[VisualRecord] = []
    page_summaries: list[PageSummary] = []
    table_facts: list[TableFact] = []
    chart_facts: list[ChartFact] = []

    doc = fitz.open(workspace.manifest.pdf_path)
    try:
        for page in workspace.iter_pages():
            page_obj = doc[page.page_id - 1]
            page_visual_id = f"p{page.page_id:04d}_page"
            page_crop = visuals_dir / f"{page_visual_id}.png"
            if force or not page_crop.exists():
                _render_page(page_obj, page_crop, visual_dpi)
            terms = _important_terms(page.text)
            page_caption = _summarize_with_client(summary_client, page_crop, page.text[:1200]) if summary_client else ""
            page_record = VisualRecord(
                visual_id=page_visual_id,
                page_id=page.page_id,
                kind="page",
                bbox=(0.0, 0.0, page.width, page.height),
                crop_path=str(page_crop.relative_to(root)),
                nearby_text=page.snippet(1200),
                vlm_caption=page_caption,
                entities=[],
                numbers=_numbers(page.text),
                source="page_render",
            )
            records.append(page_record)

            page_visual_ids = [page_visual_id]
            for idx, region in enumerate(page.regions, start=1):
                if region.kind not in {"table", "figure", "chart"}:
                    continue
                visual_id = f"p{page.page_id:04d}_{region.kind}{idx:03d}"
                crop_path = visuals_dir / f"{visual_id}.png"
                bbox = _clamp_bbox(region.bbox, page.width, page.height)
                if force or not crop_path.exists():
                    _render_crop(page_obj, crop_path, bbox, visual_dpi)
                caption = _caption_from_region(region.text)
                vlm_caption = _summarize_with_client(summary_client, crop_path, region.text[:1200]) if summary_client else ""
                record = VisualRecord(
                    visual_id=visual_id,
                    page_id=page.page_id,
                    kind=region.kind,
                    bbox=bbox,
                    crop_path=str(crop_path.relative_to(root)),
                    caption=caption,
                    nearby_text=region.text[:2000],
                    vlm_caption=vlm_caption,
                    numbers=_numbers(region.text),
                    source="pymupdf_region",
                )
                records.append(record)
                page_visual_ids.append(visual_id)
                if region.kind == "table":
                    table_facts.append(_table_fact_from_visual(record, region.text))
                elif region.kind == "chart":
                    chart_facts.append(_chart_fact_from_visual(record, region.text))

            page_summaries.append(
                PageSummary(
                    page_id=page.page_id,
                    text_summary=page.snippet(500),
                    visual_summary=page_caption,
                    important_terms=terms,
                    visual_ids=page_visual_ids,
                    table_ids=[f.table_id for f in table_facts if f.page_id == page.page_id],
                    chart_ids=[f.chart_id for f in chart_facts if f.page_id == page.page_id],
                )
            )
    finally:
        doc.close()

    table_facts.extend(_mineru_table_facts(root))
    _write_jsonl(root / "visual_index.jsonl", [record.to_json() for record in records])
    _write_jsonl(root / "visual_summaries.jsonl", [record.to_json() for record in records if record.vlm_caption or record.caption])
    _write_jsonl(root / "page_summaries.jsonl", [summary.to_json() for summary in page_summaries])
    _write_jsonl(root / "table_facts.jsonl", [fact.to_json() for fact in _dedupe_table_facts(table_facts)])
    _write_jsonl(root / "chart_facts.jsonl", [fact.to_json() for fact in chart_facts])
    return _summarize_existing(root)


def load_visual_records(root: Path) -> list[VisualRecord]:
    return [VisualRecord.from_json(row) for row in _read_jsonl(root / "visual_index.jsonl")]


def load_table_facts(root: Path) -> list[TableFact]:
    return [TableFact.from_json(row) for row in _read_jsonl(root / "table_facts.jsonl")]


def load_chart_facts(root: Path) -> list[ChartFact]:
    return [ChartFact.from_json(row) for row in _read_jsonl(root / "chart_facts.jsonl")]


def load_page_summaries(root: Path) -> list[PageSummary]:
    return [PageSummary.from_json(row) for row in _read_jsonl(root / "page_summaries.jsonl")]


def _summarize_existing(root: Path) -> dict[str, Any]:
    return {
        "visual_index": str(root / "visual_index.jsonl"),
        "visual_count": len(_read_jsonl(root / "visual_index.jsonl")),
        "page_summary_count": len(_read_jsonl(root / "page_summaries.jsonl")),
        "table_fact_count": len(_read_jsonl(root / "table_facts.jsonl")),
        "chart_fact_count": len(_read_jsonl(root / "chart_facts.jsonl")),
    }


def _render_page(page: fitz.Page, path: Path, dpi: int) -> None:
    scale = dpi / 72.0
    page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False).save(path)


def _render_crop(page: fitz.Page, path: Path, bbox: tuple[float, float, float, float], dpi: int) -> None:
    scale = dpi / 72.0
    page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=fitz.Rect(*bbox), alpha=False).save(path)


def _summarize_with_client(client: VisionClient | None, image_path: Path, text_hint: str) -> str:
    if client is None:
        return ""
    try:
        import base64

        b64 = base64.b64encode(image_path.read_bytes()).decode()
        prompt = (
            "Summarize this PDF page or visual crop for document question answering. "
            "Return one compact paragraph with visible objects, chart/table titles, key labels, and important numbers. "
            f"Text hint:\n{text_hint}"
        )
        return client.chat([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ]).strip()[:2000]
    except Exception as exc:  # noqa: BLE001
        return f"(summary failed: {str(exc)[:160]})"


def _important_terms(text: str, limit: int = 20) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", text)
    seen = set()
    out = []
    for word in words:
        lw = word.lower()
        if lw in seen or lw in {"this", "that", "with", "from", "have", "page", "figure", "table"}:
            continue
        seen.add(lw)
        out.append(word)
        if len(out) >= limit:
            break
    return out


def _numbers(text: str) -> list[str]:
    return re.findall(r"[-+]?\d+(?:\.\d+)?%?", text or "")[:50]


def _caption_from_region(text: str) -> str:
    for line in (text or "").splitlines():
        clean = line.strip()
        if re.search(r"\b(table|figure|fig\.|chart)\b", clean, re.I):
            return clean[:300]
    return ""


def _table_fact_from_visual(record: VisualRecord, text: str) -> TableFact:
    facts = [line.strip() for line in (text or "").splitlines() if line.strip()][:20]
    return TableFact(
        table_id=record.visual_id,
        page_id=record.page_id,
        source=record.source,
        caption=record.caption,
        rows=[],
        facts=facts,
        visual_id=record.visual_id,
    )


def _chart_fact_from_visual(record: VisualRecord, text: str) -> ChartFact:
    facts = [line.strip() for line in (text or "").splitlines() if line.strip()][:20]
    return ChartFact(
        chart_id=record.visual_id,
        page_id=record.page_id,
        title=record.caption,
        facts=facts,
        visual_id=record.visual_id,
    )


def _mineru_table_facts(root: Path) -> list[TableFact]:
    out: list[TableFact] = []
    tables_dir = root / "mineru" / "tables"
    if not tables_dir.is_dir():
        return out
    for path in sorted(tables_dir.glob("table_*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        page = _extract_field_int(text, "page") or 0
        caption = _extract_section(text, "Caption")
        flattened = _extract_section(text, "Flattened Rows")
        facts = [line.strip("- ").strip() for line in flattened.splitlines() if line.strip()] or [
            line.strip() for line in _extract_section(text, "Table").splitlines() if line.strip()
        ][:30]
        out.append(TableFact(table_id=path.stem, page_id=page, source="mineru", caption=caption, facts=facts))
    return out


def _dedupe_table_facts(facts: list[TableFact]) -> list[TableFact]:
    seen = set()
    out = []
    for fact in facts:
        key = fact.table_id
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
    return out


def _extract_field_int(text: str, field: str) -> int | None:
    match = re.search(rf"^-\s*{re.escape(field)}:\s*(\d+)", text, re.MULTILINE)
    return int(match.group(1)) if match else None


def _extract_section(text: str, heading: str) -> str:
    start = re.search(rf"^##\s+{re.escape(heading)}\s*$", text, flags=re.MULTILINE)
    if not start:
        return ""
    next_heading = re.search(r"^##\s+", text[start.end():], flags=re.MULTILINE)
    end = start.end() + next_heading.start() if next_heading else len(text)
    return text[start.end():end].strip()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _clamp_bbox(bbox: tuple[float, float, float, float], width: float, height: float) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    return (max(0.0, x0), max(0.0, y0), min(width, x1), min(height, y1))
