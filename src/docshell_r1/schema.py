from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


BBox = tuple[float, float, float, float]
RegionKind = Literal["text", "table", "figure", "chart", "unknown"]
VisualKind = Literal["page", "image", "table", "figure", "chart", "icon_group", "layout", "unknown"]


@dataclass(frozen=True)
class Region:
    region_id: str
    page_id: int
    kind: RegionKind
    bbox: BBox
    text: str = ""
    score: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "page_id": self.page_id,
            "kind": self.kind,
            "bbox": list(self.bbox),
            "text": self.text,
            "score": self.score,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Region":
        return cls(
            region_id=str(data["region_id"]),
            page_id=int(data["page_id"]),
            kind=data.get("kind", "unknown"),
            bbox=tuple(float(x) for x in data["bbox"]),  # type: ignore[arg-type]
            text=str(data.get("text", "")),
            score=float(data.get("score", 0.0)),
        )


@dataclass(frozen=True)
class PageRecord:
    page_id: int
    width: float
    height: float
    text: str
    image_path: str
    thumbnail_path: str
    regions: list[Region] = field(default_factory=list)

    def snippet(self, max_chars: int = 500) -> str:
        text = " ".join(self.text.split())
        return text[:max_chars]

    def to_json(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "width": self.width,
            "height": self.height,
            "text": self.text,
            "image_path": self.image_path,
            "thumbnail_path": self.thumbnail_path,
            "regions": [r.to_json() for r in self.regions],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "PageRecord":
        return cls(
            page_id=int(data["page_id"]),
            width=float(data["width"]),
            height=float(data["height"]),
            text=str(data.get("text", "")),
            image_path=str(data["image_path"]),
            thumbnail_path=str(data["thumbnail_path"]),
            regions=[Region.from_json(r) for r in data.get("regions", [])],
        )


@dataclass(frozen=True)
class EvidenceRef:
    page_id: int
    region_id: str | None = None
    bbox: BBox | None = None

    def key(self) -> str:
        if self.region_id:
            return f"p{self.page_id}:{self.region_id}"
        if self.bbox:
            values = ",".join(f"{x:.1f}" for x in self.bbox)
            return f"p{self.page_id}:[{values}]"
        return f"p{self.page_id}"

    def to_json(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "region_id": self.region_id,
            "bbox": list(self.bbox) if self.bbox else None,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "EvidenceRef":
        bbox = data.get("bbox")
        return cls(
            page_id=int(data["page_id"]),
            region_id=data.get("region_id"),
            bbox=tuple(float(x) for x in bbox) if bbox else None,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TextLine:
    page_id: int
    line_id: int
    text: str
    bbox: BBox | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "line_id": self.line_id,
            "text": self.text,
            "bbox": list(self.bbox) if self.bbox else None,
        }


@dataclass(frozen=True)
class VisualRecord:
    visual_id: str
    page_id: int
    kind: VisualKind
    bbox: BBox
    crop_path: str
    caption: str = ""
    nearby_text: str = ""
    ocr_text: str = ""
    vlm_caption: str = ""
    entities: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    source: str = "heuristic"
    score: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "visual_id": self.visual_id,
            "page_id": self.page_id,
            "kind": self.kind,
            "bbox": list(self.bbox),
            "crop_path": self.crop_path,
            "caption": self.caption,
            "nearby_text": self.nearby_text,
            "ocr_text": self.ocr_text,
            "vlm_caption": self.vlm_caption,
            "entities": self.entities,
            "numbers": self.numbers,
            "source": self.source,
            "score": self.score,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "VisualRecord":
        return cls(
            visual_id=str(data["visual_id"]),
            page_id=int(data["page_id"]),
            kind=data.get("kind", "unknown"),
            bbox=tuple(float(x) for x in data["bbox"]),  # type: ignore[arg-type]
            crop_path=str(data["crop_path"]),
            caption=str(data.get("caption", "")),
            nearby_text=str(data.get("nearby_text", "")),
            ocr_text=str(data.get("ocr_text", "")),
            vlm_caption=str(data.get("vlm_caption", "")),
            entities=[str(x) for x in data.get("entities", [])],
            numbers=[str(x) for x in data.get("numbers", [])],
            source=str(data.get("source", "heuristic")),
            score=float(data.get("score", 0.0)),
        )


@dataclass(frozen=True)
class PageSummary:
    page_id: int
    text_summary: str = ""
    visual_summary: str = ""
    important_terms: list[str] = field(default_factory=list)
    visual_ids: list[str] = field(default_factory=list)
    table_ids: list[str] = field(default_factory=list)
    chart_ids: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "page_id": self.page_id,
            "text_summary": self.text_summary,
            "visual_summary": self.visual_summary,
            "important_terms": self.important_terms,
            "visual_ids": self.visual_ids,
            "table_ids": self.table_ids,
            "chart_ids": self.chart_ids,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "PageSummary":
        return cls(
            page_id=int(data["page_id"]),
            text_summary=str(data.get("text_summary", "")),
            visual_summary=str(data.get("visual_summary", "")),
            important_terms=[str(x) for x in data.get("important_terms", [])],
            visual_ids=[str(x) for x in data.get("visual_ids", [])],
            table_ids=[str(x) for x in data.get("table_ids", [])],
            chart_ids=[str(x) for x in data.get("chart_ids", [])],
        )


@dataclass(frozen=True)
class TableFact:
    table_id: str
    page_id: int
    source: str = "heuristic"
    caption: str = ""
    rows: list[dict[str, Any]] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    visual_id: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "table_id": self.table_id,
            "page_id": self.page_id,
            "source": self.source,
            "caption": self.caption,
            "rows": self.rows,
            "facts": self.facts,
            "visual_id": self.visual_id,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "TableFact":
        return cls(
            table_id=str(data["table_id"]),
            page_id=int(data.get("page_id") or 0),
            source=str(data.get("source", "heuristic")),
            caption=str(data.get("caption", "")),
            rows=list(data.get("rows", [])),
            facts=[str(x) for x in data.get("facts", [])],
            visual_id=str(data.get("visual_id", "")),
        )


@dataclass(frozen=True)
class ChartFact:
    chart_id: str
    page_id: int
    title: str = ""
    series: list[dict[str, Any]] = field(default_factory=list)
    visible_values: list[dict[str, Any]] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)
    visual_id: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "chart_id": self.chart_id,
            "page_id": self.page_id,
            "title": self.title,
            "series": self.series,
            "visible_values": self.visible_values,
            "facts": self.facts,
            "visual_id": self.visual_id,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ChartFact":
        return cls(
            chart_id=str(data["chart_id"]),
            page_id=int(data.get("page_id") or 0),
            title=str(data.get("title", "")),
            series=list(data.get("series", [])),
            visible_values=list(data.get("visible_values", [])),
            facts=[str(x) for x in data.get("facts", [])],
            visual_id=str(data.get("visual_id", "")),
        )


@dataclass(frozen=True)
class EvidenceNote:
    note_id: str
    content: str
    refs: list[EvidenceRef]
    note_type: str = "evidence"
    confidence: float = 0.5

    def to_json(self) -> dict[str, Any]:
        return {
            "note_id": self.note_id,
            "content": self.content,
            "refs": [ref.to_json() for ref in self.refs],
            "note_type": self.note_type,
            "confidence": self.confidence,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "EvidenceNote":
        return cls(
            note_id=str(data["note_id"]),
            content=str(data["content"]),
            refs=[EvidenceRef.from_json(ref) for ref in data.get("refs", [])],
            note_type=str(data.get("note_type", "evidence")),
            confidence=float(data.get("confidence", 0.5)),
        )


@dataclass
class AgentBlackboard:
    question: str = ""
    task_type: dict[str, Any] = field(default_factory=dict)
    open_subgoals: list[dict[str, Any]] = field(default_factory=list)
    candidate_pages: list[dict[str, Any]] = field(default_factory=list)
    read_pages: list[int] = field(default_factory=list)
    rejected_pages: list[dict[str, Any]] = field(default_factory=list)
    evidence_notes: list[EvidenceNote] = field(default_factory=list)
    claims: list[dict[str, Any]] = field(default_factory=list)
    budget: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "task_type": self.task_type,
            "open_subgoals": self.open_subgoals,
            "candidate_pages": self.candidate_pages,
            "read_pages": self.read_pages,
            "rejected_pages": self.rejected_pages,
            "evidence_notes": [note.to_json() for note in self.evidence_notes],
            "claims": self.claims,
            "budget": self.budget,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "AgentBlackboard":
        return cls(
            question=str(data.get("question", "")),
            task_type=dict(data.get("task_type", {})),
            open_subgoals=list(data.get("open_subgoals", [])),
            candidate_pages=list(data.get("candidate_pages", [])),
            read_pages=[int(x) for x in data.get("read_pages", [])],
            rejected_pages=list(data.get("rejected_pages", [])),
            evidence_notes=[EvidenceNote.from_json(n) for n in data.get("evidence_notes", [])],
            claims=list(data.get("claims", [])),
            budget=dict(data.get("budget", {})),
        )


@dataclass
class ToolObservation:
    action: str
    ok: bool
    payload: dict[str, Any]
    error: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "ok": self.ok,
            "payload": self.payload,
            "error": self.error,
        }


@dataclass
class AgentTurn:
    thought: str
    action: str
    observation: ToolObservation

    def to_json(self) -> dict[str, Any]:
        return {
            "thought": self.thought,
            "action": self.action,
            "observation": self.observation.to_json(),
        }


@dataclass
class AgentResult:
    question: str
    answer: str
    evidence_refs: list[EvidenceRef]
    confidence: float
    unanswerable: bool
    turns: list[AgentTurn]

    def to_json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "evidence_refs": [e.to_json() for e in self.evidence_refs],
            "confidence": self.confidence,
            "unanswerable": self.unanswerable,
            "turns": [t.to_json() for t in self.turns],
        }


@dataclass(frozen=True)
class WorkspaceManifest:
    pdf_path: str
    workspace_dir: str
    page_count: int
    pages: list[PageRecord]

    @property
    def root(self) -> Path:
        return Path(self.workspace_dir)

    def to_json(self) -> dict[str, Any]:
        return {
            "pdf_path": self.pdf_path,
            "workspace_dir": self.workspace_dir,
            "page_count": self.page_count,
            "pages": [p.to_json() for p in self.pages],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "WorkspaceManifest":
        return cls(
            pdf_path=str(data["pdf_path"]),
            workspace_dir=str(data["workspace_dir"]),
            page_count=int(data["page_count"]),
            pages=[PageRecord.from_json(p) for p in data.get("pages", [])],
        )
