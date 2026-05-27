from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import fitz

from docshell_r1.schema import AgentBlackboard, PageRecord, Region, TextLine, WorkspaceManifest


MANIFEST_NAME = "manifest.json"


class DocumentWorkspace:
    def __init__(self, manifest: WorkspaceManifest):
        self.manifest = manifest
        self.pages = {page.page_id: page for page in manifest.pages}
        self.regions = {
            region.region_id: region
            for page in manifest.pages
            for region in page.regions
        }

    @classmethod
    def build(
        cls,
        pdf_path: str | Path,
        out_dir: str | Path,
        image_zoom: float = 1.5,
        thumb_zoom: float = 0.25,
    ) -> "DocumentWorkspace":
        pdf_path = Path(pdf_path).resolve()
        out_dir = Path(out_dir).resolve()
        pages_dir = out_dir / "pages"
        thumbs_dir = out_dir / "thumbs"
        crops_dir = out_dir / "crops"
        notes_dir = out_dir / "notes"
        scratch_dir = out_dir / "scratch"
        pages_dir.mkdir(parents=True, exist_ok=True)
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)
        notes_dir.mkdir(parents=True, exist_ok=True)
        scratch_dir.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(pdf_path)
        page_records: list[PageRecord] = []
        for idx, page in enumerate(doc):
            page_id = idx + 1
            text = page.get_text("text") or ""
            page_dir = pages_dir / f"p{page_id:04d}"
            region_dir = page_dir / "regions"
            page_dir.mkdir(parents=True, exist_ok=True)
            region_dir.mkdir(parents=True, exist_ok=True)
            image_path = page_dir / "page.png"
            thumb_path = thumbs_dir / f"page_{page_id:04d}.png"
            page.get_pixmap(matrix=fitz.Matrix(image_zoom, image_zoom), alpha=False).save(image_path)
            page.get_pixmap(matrix=fitz.Matrix(thumb_zoom, thumb_zoom), alpha=False).save(thumb_path)
            regions = _extract_regions(page, page_id)
            text_lines = _extract_text_lines(text, page_id)
            (page_dir / "text.md").write_text(text, encoding="utf-8")
            (page_dir / "lines.jsonl").write_text(
                "\n".join(json.dumps(line.to_json(), ensure_ascii=False) for line in text_lines) + "\n",
                encoding="utf-8",
            )
            (page_dir / "regions.json").write_text(
                json.dumps([region.to_json() for region in regions], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            for region in regions:
                suffix = "md" if region.kind in {"text", "table", "unknown"} else "txt"
                (region_dir / f"{region.region_id}.{suffix}").write_text(region.text, encoding="utf-8")
            page_records.append(
                PageRecord(
                    page_id=page_id,
                    width=float(page.rect.width),
                    height=float(page.rect.height),
                    text=text,
                    image_path=str(image_path.relative_to(out_dir)),
                    thumbnail_path=str(thumb_path.relative_to(out_dir)),
                    regions=regions,
                )
            )

        manifest = WorkspaceManifest(
            pdf_path=str(pdf_path),
            workspace_dir=str(out_dir),
            page_count=len(page_records),
            pages=page_records,
        )
        (out_dir / MANIFEST_NAME).write_text(
            json.dumps(manifest.to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _write_overview(out_dir, manifest)
        _write_jsonl(notes_dir / "evidence_notes.jsonl", [])
        _write_jsonl(notes_dir / "rejected_pages.jsonl", [])
        (notes_dir / "blackboard.json").write_text(
            json.dumps(AgentBlackboard().to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cls(manifest)

    @classmethod
    def load(cls, workspace_dir: str | Path) -> "DocumentWorkspace":
        path = Path(workspace_dir).resolve() / MANIFEST_NAME
        data = json.loads(path.read_text(encoding="utf-8"))
        data["workspace_dir"] = str(path.parent)
        return cls(WorkspaceManifest.from_json(data))

    @property
    def root(self) -> Path:
        return self.manifest.root

    def page_path(self, page_id: int) -> Path:
        return self.root / self.pages[page_id].image_path

    def thumbnail_path(self, page_id: int) -> Path:
        return self.root / self.pages[page_id].thumbnail_path

    def overview(self, max_pages: int = 12, snippet_chars: int = 180) -> list[dict[str, object]]:
        items = []
        for page in self.manifest.pages[:max_pages]:
            headings = infer_headings(page.text)
            items.append(
                {
                    "page_id": page.page_id,
                    "headings": headings[:3],
                    "snippet": page.snippet(snippet_chars),
                    "regions": [{"id": r.region_id, "kind": r.kind} for r in page.regions[:5]],
                }
            )
        return items

    def iter_pages(self) -> Iterable[PageRecord]:
        return iter(self.manifest.pages)

    def safe_path(self, path: str | Path) -> Path:
        raw = Path(path)
        full = raw if raw.is_absolute() else self.root / raw
        resolved = full.resolve()
        root = self.root.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Path escapes workspace: {path}")
        return resolved

    def notes_path(self, name: str) -> Path:
        return self.safe_path(Path("notes") / name)


def infer_headings(text: str) -> list[str]:
    headings: list[str] = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean or len(clean) > 120:
            continue
        if re.match(r"^(\d+(\.\d+)*)\s+[A-ZA-Za-z]", clean):
            headings.append(clean)
        elif clean.isupper() and len(clean.split()) <= 12:
            headings.append(clean)
    return headings


def _extract_regions(page: fitz.Page, page_id: int) -> list[Region]:
    regions: list[Region] = []
    blocks = page.get_text("blocks") or []
    for idx, block in enumerate(blocks):
        x0, y0, x1, y1, text, *_ = block
        clean = str(text or "").strip()
        if not clean:
            continue
        kind = _guess_region_kind(clean)
        regions.append(
            Region(
                region_id=f"p{page_id}_r{idx}",
                page_id=page_id,
                kind=kind,
                bbox=(float(x0), float(y0), float(x1), float(y1)),
                text=clean,
            )
        )
    return regions


def _extract_text_lines(text: str, page_id: int) -> list[TextLine]:
    lines: list[TextLine] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        lines.append(TextLine(page_id=page_id, line_id=idx, text=line))
    return lines


def _guess_region_kind(text: str) -> str:
    lowered = text.lower()
    if "table" in lowered or _looks_tabular(text):
        return "table"
    if "figure" in lowered or "fig." in lowered:
        return "figure"
    if "chart" in lowered or "plot" in lowered or "graph" in lowered:
        return "chart"
    return "text"


def _looks_tabular(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    numeric_lines = sum(1 for line in lines if len(re.findall(r"\d", line)) >= 3)
    multi_space_lines = sum(1 for line in lines if re.search(r"\S\s{2,}\S", line))
    return numeric_lines >= 2 and multi_space_lines >= 1


def _write_overview(out_dir: Path, manifest: WorkspaceManifest) -> None:
    lines = [
        f"# Document Workspace Overview",
        "",
        f"- Source PDF: `{manifest.pdf_path}`",
        f"- Pages: {manifest.page_count}",
        "",
        "## Pages",
        "",
    ]
    for page in manifest.pages:
        headings = infer_headings(page.text)
        region_counts: dict[str, int] = {}
        for region in page.regions:
            region_counts[region.kind] = region_counts.get(region.kind, 0) + 1
        region_summary = ", ".join(f"{k}:{v}" for k, v in sorted(region_counts.items())) or "none"
        title = headings[0] if headings else page.snippet(90)
        lines.append(f"- `pages/p{page.page_id:04d}/text.md` | page {page.page_id} | regions {region_summary} | {title}")
    (out_dir / "overview.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
