"""MinerU-first workspace enhancement.

Augments the default PyMuPDF-based workspace with MinerU's structured output:
- visual_index.jsonl: prepend MinerU-detected tables/figures/equations (precise bbox + reading order)
- visuals/: copy MinerU-extracted image crops (table/figure JPGs) into the visuals dir
- table_facts.jsonl: rebuild from MinerU table_body HTML rather than PyMuPDF region text
- pages/p{NNNN}/text.md: re-emit using MinerU reading order (multi-column safe)

The default visual_workspace.build_visual_index already runs PyMuPDF first; this
module reads <doc>/auto/<doc>_content_list.json and overlays MinerU evidence on
top. MinerU sidecar generation (mineru/paper.md + mineru/tables/*.md) is handled
by cli._ensure_mineru_sidecar -- this module operates after that step.
"""
from __future__ import annotations

import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from docshell_r1.schema import ChartFact, TableFact, VisualRecord
from docshell_r1.workspace import DocumentWorkspace


def apply_mineru_overlay(
    workspace: DocumentWorkspace,
    mineru_root: Path | None,
) -> dict[str, Any]:
    """Overlay MinerU-derived elements onto an existing PyMuPDF workspace.

    Returns a stats dict for logging.
    """
    if mineru_root is None:
        return {"status": "skip", "reason": "no mineru_root"}
    doc_id = workspace.manifest.pdf_path.split("/")[-1].replace(".pdf", "") if isinstance(workspace.manifest.pdf_path, str) else workspace.manifest.pdf_path.stem
    content_path = mineru_root / doc_id / "auto" / f"{doc_id}_content_list.json"
    if not content_path.exists():
        return {"status": "skip", "reason": f"missing {content_path}"}
    images_dir = mineru_root / doc_id / "auto" / "images"
    try:
        blocks = json.loads(content_path.read_text(encoding="utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "reason": f"json parse: {exc}"}
    if not isinstance(blocks, list):
        return {"status": "error", "reason": "content_list not a list"}

    root = workspace.root
    visuals_dir = root / "visuals"
    visuals_dir.mkdir(parents=True, exist_ok=True)

    existing_records = _load_jsonl(root / "visual_index.jsonl")
    pymupdf_records: list[dict[str, Any]] = list(existing_records)

    mineru_records: list[dict[str, Any]] = []
    mineru_table_facts: list[TableFact] = []
    mineru_chart_facts: list[ChartFact] = []

    per_page_blocks: dict[int, list[dict[str, Any]]] = {}
    counters: dict[tuple[int, str], int] = {}

    for block in blocks:
        if not isinstance(block, dict):
            continue
        page_idx = block.get("page_idx")
        if not isinstance(page_idx, int):
            continue
        page_id = page_idx + 1
        per_page_blocks.setdefault(page_id, []).append(block)

        btype = block.get("type")
        if btype not in ("table", "image", "chart", "equation"):
            continue
        kind_map = {"table": "table", "image": "figure", "chart": "chart", "equation": "equation"}
        kind = kind_map[btype]
        key = (page_id, kind)
        counters[key] = counters.get(key, 0) + 1
        idx = counters[key]
        visual_id = f"p{page_id:04d}_{kind}{idx:03d}_mineru"

        caption_field = block.get("table_caption") if btype == "table" else block.get("image_caption") or block.get("caption")
        caption = _join_text(caption_field)
        bbox = block.get("bbox") or (0.0, 0.0, 0.0, 0.0)
        crop_rel = ""
        img_path = block.get("img_path")
        if img_path and images_dir.is_dir():
            src = images_dir / Path(img_path).name
            if src.is_file():
                dst = visuals_dir / f"{visual_id}{src.suffix}"
                if not dst.exists():
                    try:
                        shutil.copyfile(src, dst)
                    except Exception:
                        pass
                crop_rel = str(dst.relative_to(root))

        nearby_text = ""
        if btype == "table":
            nearby_text = caption + "\n" + _flatten_html_table(block.get("table_body") or "")
        elif btype == "equation":
            nearby_text = block.get("text") or ""
        else:
            nearby_text = caption

        record = {
            "visual_id": visual_id,
            "page_id": page_id,
            "kind": kind,
            "bbox": list(bbox) if isinstance(bbox, (list, tuple)) else [0.0, 0.0, 0.0, 0.0],
            "crop_path": crop_rel,
            "caption": caption[:300],
            "nearby_text": nearby_text[:2000],
            "vlm_caption": "",
            "entities": [],
            "numbers": _numbers(nearby_text),
            "source": "mineru",
        }
        mineru_records.append(record)

        if btype == "table":
            mineru_table_facts.append(
                TableFact(
                    table_id=visual_id,
                    page_id=page_id,
                    source="mineru",
                    caption=caption[:400],
                    rows=_html_table_to_rows(block.get("table_body") or ""),
                    facts=_flatten_html_table(block.get("table_body") or "").splitlines()[:30],
                    visual_id=visual_id,
                )
            )
        elif btype == "chart":
            mineru_chart_facts.append(
                ChartFact(
                    chart_id=visual_id,
                    page_id=page_id,
                    title=caption[:300],
                    facts=[caption] if caption else [],
                    visual_id=visual_id,
                )
            )

    # Combined visual_index: MinerU records first (more reliable bbox + reading order),
    # then PyMuPDF page-render records (keep them for full-page READ_PAGE), but drop
    # PyMuPDF region records when MinerU has good coverage on same page.
    pages_with_mineru = {r["page_id"] for r in mineru_records if r["kind"] in ("table", "figure", "chart")}
    filtered_pymupdf: list[dict[str, Any]] = []
    for rec in pymupdf_records:
        if rec.get("kind") == "page":
            filtered_pymupdf.append(rec)
            continue
        if rec.get("source") == "mineru":
            continue  # avoid double-count if re-run
        if rec.get("page_id") in pages_with_mineru and rec.get("kind") in ("table", "figure", "chart"):
            continue  # MinerU supersedes PyMuPDF on this page
        filtered_pymupdf.append(rec)

    page_recs = [r for r in filtered_pymupdf if r.get("kind") == "page"]
    other_pymupdf = [r for r in filtered_pymupdf if r.get("kind") != "page"]
    merged_records = page_recs + mineru_records + other_pymupdf

    _write_jsonl(root / "visual_index.jsonl", merged_records)

    # table_facts: MinerU primary, dedupe-keep PyMuPDF tables on pages where MinerU is absent
    existing_tf = _load_jsonl(root / "table_facts.jsonl")
    existing_tf_filtered = [
        f for f in existing_tf
        if f.get("page_id") not in pages_with_mineru
        and f.get("source") != "mineru"
    ]
    merged_tf = [
        {
            "table_id": fact.table_id,
            "page_id": fact.page_id,
            "source": fact.source,
            "caption": fact.caption,
            "rows": fact.rows,
            "facts": fact.facts,
            "visual_id": fact.visual_id,
        }
        for fact in mineru_table_facts
    ] + existing_tf_filtered
    _write_jsonl(root / "table_facts.jsonl", merged_tf)

    # chart_facts: append MinerU charts
    existing_cf = _load_jsonl(root / "chart_facts.jsonl")
    merged_cf = [
        {
            "chart_id": fact.chart_id,
            "page_id": fact.page_id,
            "title": fact.title,
            "facts": fact.facts,
            "visual_id": fact.visual_id,
        }
        for fact in mineru_chart_facts
    ] + existing_cf
    _write_jsonl(root / "chart_facts.jsonl", merged_cf)

    # pages/p{NNNN}/text.md: rewrite from MinerU reading order
    rewritten_pages = 0
    for page_id, page_blocks in per_page_blocks.items():
        page_dir = root / "pages" / f"p{page_id:04d}"
        if not page_dir.is_dir():
            continue
        md_parts = []
        for block in page_blocks:
            btype = block.get("type")
            if btype == "text":
                md_parts.append(block.get("text", ""))
            elif btype == "title":
                md_parts.append(f"# {block.get('text', '')}")
            elif btype == "table":
                cap = _join_text(block.get("table_caption"))
                if cap:
                    md_parts.append(f"\n**{cap}**\n")
                body_html = block.get("table_body") or ""
                if body_html:
                    md_parts.append(body_html)
                ftn = _join_text(block.get("table_footnote"))
                if ftn:
                    md_parts.append(f"\n_{ftn}_\n")
            elif btype == "image":
                cap = _join_text(block.get("image_caption"))
                if cap:
                    md_parts.append(f"\n[Figure] {cap}\n")
                else:
                    md_parts.append("\n[Figure: no caption]\n")
            elif btype == "chart":
                cap = _join_text(block.get("caption"))
                md_parts.append(f"\n[Chart] {cap}\n" if cap else "\n[Chart: no caption]\n")
            elif btype == "equation":
                eq = block.get("text", "")
                md_parts.append(f"\n$${eq}$$\n")
            elif btype == "list":
                items = block.get("items") or block.get("text")
                if isinstance(items, list):
                    md_parts.extend(f"- {item}" for item in items)
                elif isinstance(items, str):
                    md_parts.append(items)
        text_md = "\n\n".join(p for p in md_parts if p)
        (page_dir / "text.md").write_text(text_md, encoding="utf-8")
        rewritten_pages += 1

    return {
        "status": "ok",
        "mineru_records_added": len(mineru_records),
        "mineru_tables": len(mineru_table_facts),
        "mineru_charts": len(mineru_chart_facts),
        "pages_rewritten": rewritten_pages,
        "pages_with_mineru_visuals": len(pages_with_mineru),
    }


# ---------- helpers ----------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _join_text(value: object) -> str:
    if isinstance(value, list):
        return " ".join(str(x) for x in value if x).strip()
    if isinstance(value, str):
        return value.strip()
    return ""


def _numbers(text: str) -> list[str]:
    return re.findall(r"[-+]?\d+(?:\.\d+)?%?", text or "")[:50]


class _TableHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] = []
        self._cell: list[str] = []
        self._in_cell = False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []
            self._in_cell = True

    def handle_endtag(self, tag):
        if tag == "tr":
            if self._row:
                self.rows.append(self._row)
        elif tag in ("td", "th"):
            text = "".join(self._cell).strip()
            self._row.append(text)
            self._in_cell = False

    def handle_data(self, data):
        if self._in_cell:
            self._cell.append(data)


def _html_table_to_rows(html: str) -> list[list[str]]:
    if not html:
        return []
    p = _TableHTMLParser()
    try:
        p.feed(html)
        return p.rows
    except Exception:
        return []


def _flatten_html_table(html: str) -> str:
    rows = _html_table_to_rows(html)
    if not rows:
        return ""
    if len(rows) < 2:
        return " | ".join(rows[0]) if rows else ""
    header = rows[0]
    out = []
    for row in rows[1:]:
        parts = []
        for i, cell in enumerate(row):
            h = header[i] if i < len(header) else f"col{i}"
            if cell:
                parts.append(f"{h}: {cell}")
        if parts:
            out.append("; ".join(parts))
    return "\n".join(out)
