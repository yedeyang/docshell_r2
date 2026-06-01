from __future__ import annotations

import contextlib
import difflib
import io
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

import fitz
from PIL import Image

from docshell_r1.actions import Action, ActionParser
from docshell_r1.episode import EpisodeWorkspace
from docshell_r1.mmlong import verify_mmlong_final
from docshell_r1.schema import AgentBlackboard, EvidenceNote, EvidenceRef, ToolObservation
from docshell_r1.text import best_snippet, keyword_score, normalize_answer
from docshell_r1.visual_workspace import load_chart_facts, load_page_summaries, load_table_facts, load_visual_records
from docshell_r1.workspace import DocumentWorkspace


class ToolExecutor:
    def __init__(self, workspace: DocumentWorkspace, episode: EpisodeWorkspace | None = None):
        self.workspace = workspace
        self.episode = episode or EpisodeWorkspace.create(workspace.root / "_episode_default")
        self.parser = ActionParser()

    def execute_call(self, call: str) -> ToolObservation:
        try:
            parsed = self.parser.parse(call)
            return self.execute(parsed)
        except Exception as exc:  # noqa: BLE001 - tool errors must be serializable.
            return ToolObservation(action=call, ok=False, payload={}, error=str(exc))

    def execute(self, action: Action) -> ToolObservation:
        try:
            handler = getattr(self, f"_tool_{action.name.lower()}")
            payload = handler(*action.args, **action.kwargs)
            return ToolObservation(action=action.to_call(), ok=True, payload=payload)
        except Exception as exc:  # noqa: BLE001
            return ToolObservation(action=action.to_call(), ok=False, payload={}, error=str(exc))

    def _tool_list_dir(self, path: str = ".") -> dict[str, Any]:
        target = self.workspace.safe_path(path)
        if not target.is_dir():
            raise ValueError(f"Not a directory: {path}")
        entries = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
            entries.append(
                {
                    "name": child.name,
                    "path": str(child.relative_to(self.workspace.root)),
                    "type": "dir" if child.is_dir() else "file",
                    "size": child.stat().st_size if child.is_file() else None,
                }
            )
        return {"path": str(target.relative_to(self.workspace.root)), "entries": entries}

    def _tool_read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        max_chars: int = 8000,
    ) -> dict[str, Any]:
        target = self.workspace.safe_path(path)
        if not target.is_file():
            raise ValueError(f"Not a file: {path}")
        text = target.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = 1 if start_line is None else max(1, int(start_line))
        end = len(lines) if end_line is None else min(len(lines), int(end_line))
        selected = "\n".join(lines[start - 1:end])
        truncated = len(selected) > max_chars
        if truncated:
            selected = selected[:max_chars]
        return {
            "path": str(target.relative_to(self.workspace.root)),
            "start_line": start,
            "end_line": end,
            "text": selected,
            "truncated": truncated,
        }

    def _tool_grep(
        self,
        pattern: str,
        path: str = ".",
        file_glob: str | None = None,
        max_results: int = 50,
        case_sensitive: bool = False,
    ) -> dict[str, Any]:
        root = self.workspace.safe_path(path)
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
        results = []
        files = [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
        for file_path in files:
            if file_glob and not file_path.match(file_glob):
                continue
            if _is_binary_file(file_path):
                continue
            try:
                lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line_no, line in enumerate(lines, start=1):
                if regex.search(line):
                    results.append(
                        {
                            "path": str(file_path.relative_to(self.workspace.root)),
                            "line": line_no,
                            "text": line[:500],
                        }
                    )
                    if len(results) >= max_results:
                        return {"pattern": pattern, "results": results}
        return {"pattern": pattern, "results": results}

    def _tool_write_file(self, path: str, content: str, overwrite: bool = True) -> dict[str, Any]:
        target = self.episode.safe_path(path)
        if "scratch" not in target.relative_to(self.episode.root).parts and target.parent != self.episode.root:
            raise ValueError("WRITE_FILE is restricted to the episode root and scratch/")
        if target.exists() and not overwrite:
            raise ValueError(f"File exists and overwrite=False: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"path": str(target.relative_to(self.episode.root)), "bytes": len(content.encode("utf-8"))}

    def _tool_run_python_file(self, path: str, timeout_s: int = 10) -> dict[str, Any]:
        target = self.episode.safe_path(path)
        if target.suffix != ".py":
            raise ValueError("RUN_PYTHON_FILE only accepts .py files")
        if "scratch" not in target.relative_to(self.episode.root).parts:
            raise ValueError("RUN_PYTHON_FILE is restricted to scratch/")
        proc = subprocess.run(
            ["python", str(target)],
            cwd=self.episode.root,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        output_path = self.episode.safe_path(Path("scratch") / f"{target.stem}.out")
        output_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        return {
            "path": str(target.relative_to(self.episode.root)),
            "returncode": proc.returncode,
            "stdout": proc.stdout[-4000:],
            "stderr": proc.stderr[-4000:],
            "output_path": str(output_path.relative_to(self.episode.root)),
        }

    def _tool_patch_file(self, path: str, old: str, new: str) -> dict[str, Any]:
        target = self.episode.safe_path(path)
        if "scratch" not in target.relative_to(self.episode.root).parts and target.parent != self.episode.root:
            raise ValueError("PATCH_FILE is restricted to the episode root and scratch/")
        text = target.read_text(encoding="utf-8")
        if old not in text:
            raise ValueError("old text not found")
        updated = text.replace(old, new, 1)
        diff = "\n".join(
            difflib.unified_diff(
                text.splitlines(),
                updated.splitlines(),
                fromfile=str(target),
                tofile=str(target),
                lineterm="",
            )
        )
        target.write_text(updated, encoding="utf-8")
        return {"path": str(target.relative_to(self.episode.root)), "diff": diff}

    def _tool_search_text(self, query: str, top_k: int = 5) -> dict[str, Any]:
        scored = []
        for page in self.workspace.iter_pages():
            score = keyword_score(query, page.text)
            if score > 0:
                scored.append(
                    {
                        "page_id": page.page_id,
                        "score": score,
                        "snippet": best_snippet(page.text, query),
                    }
                )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return {"results": scored[: int(top_k)]}

    def _tool_retrieve_page(self, query: str, top_k: int = 5) -> dict[str, Any]:
        # v1 infrastructure retriever: lexical page scoring. This is explicitly
        # not a contribution; it only supplies coarse candidates for tool use.
        return self._tool_search_text(query, top_k)

    def _tool_read_page(self, page_id: int) -> dict[str, Any]:
        page = self.workspace.pages[int(page_id)]
        image_path = str(self.workspace.page_path(page.page_id))
        return {
            "page_id": page.page_id,
            "image_path": image_path,
            "image_paths": [image_path],
            "text": page.text,
            "snippet": page.snippet(1200),
            "regions": [r.to_json() for r in page.regions],
        }

    def _tool_list_regions(self, page_id: int, region_type: str | None = None) -> dict[str, Any]:
        page = self.workspace.pages[int(page_id)]
        regions = page.regions
        if region_type:
            regions = [region for region in regions if region.kind == region_type]
        return {"page_id": page.page_id, "regions": [r.to_json() for r in regions]}

    def _tool_read_region(self, region_id: str) -> dict[str, Any]:
        if region_id not in self.workspace.regions:
            raise ValueError(f"Unknown region id: {region_id}")
        region = self.workspace.regions[region_id]
        out = region.to_json()
        # Render the region as a crop so vision-enabled agents can see it
        try:
            crop_meta = self._tool_crop(region.page_id, region.region_id)
            if crop_meta.get("crop_path"):
                out["image_paths"] = [crop_meta["crop_path"]]
        except Exception:
            pass
        return out

    def _tool_list_tables(self, query: str | None = None, top_k: int = 20) -> dict[str, Any]:
        tables = self._load_mineru_table_index()
        if query:
            tables = sorted(
                tables,
                key=lambda item: keyword_score(query, " ".join([item.get("caption", ""), item.get("preview", "")])),
                reverse=True,
            )
            tables = [
                item
                for item in tables
                if keyword_score(query, " ".join([item.get("caption", ""), item.get("preview", "")])) > 0
            ]
        return {"query": query, "tables": tables[: int(top_k)]}

    def _tool_table_search(self, query: str, top_k: int = 5) -> dict[str, Any]:
        scored: list[dict[str, Any]] = []
        for item in self._load_mineru_table_index(include_body=True):
            haystack = "\n".join(
                [
                    str(item.get("table_id", "")),
                    str(item.get("caption", "")),
                    str(item.get("flattened_rows", "")),
                    str(item.get("body", "")),
                ]
            )
            score = keyword_score(_expand_table_query(query), haystack)
            if score <= 0:
                continue
            scored.append(
                {
                    "table_id": item["table_id"],
                    "page": item.get("page"),
                    "caption": item.get("caption", ""),
                    "path": item["path"],
                    "score": score,
                    "snippet": best_snippet(haystack, query),
                    "preview": item.get("preview", ""),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return {"query": query, "results": scored[: int(top_k)]}

    def _tool_read_table(self, table_id: str, max_chars: int = 12000) -> dict[str, Any]:
        table_id = str(table_id).strip()
        if not table_id.endswith(".md"):
            table_id = table_id if table_id.startswith("table_") else f"table_{int(table_id):03d}"
            path = self.workspace.root / "mineru" / "tables" / f"{table_id}.md"
        else:
            path = self.workspace.safe_path(table_id)
            table_id = path.stem
        if not path.is_file():
            raise ValueError(f"Unknown MinerU table: {table_id}")
        text = path.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars]
        page = _extract_table_page(text)
        caption = _extract_section(text, "Caption", stop_headings={"Table", "Flattened Rows", "Footnote", "Raw HTML"}).strip()
        flattened = _extract_section(text, "Flattened Rows", stop_headings={"Footnote", "Raw HTML"}).strip()
        return {
            "table_id": table_id,
            "page": page,
            "path": str(path.relative_to(self.workspace.root)),
            "caption": caption,
            "text": text,
            "flattened_rows": flattened,
            "truncated": truncated,
        }

    def _tool_list_visuals(
        self,
        page_id: int | None = None,
        kind: str | None = None,
        query: str | None = None,
        top_k: int = 20,
    ) -> dict[str, Any]:
        records = load_visual_records(self.workspace.root)
        if page_id is not None:
            records = [record for record in records if record.page_id == int(page_id)]
        if kind:
            records = [record for record in records if record.kind == kind]
        scored = []
        for record in records:
            haystack = _visual_haystack(record.to_json())
            score = keyword_score(query or "", haystack) if query else float(record.score)
            if query and score <= 0:
                continue
            row = record.to_json()
            row["match_score"] = score
            row["preview"] = best_snippet(haystack, query or record.caption or record.nearby_text) if haystack else ""
            scored.append(row)
        scored.sort(key=lambda item: item.get("match_score", 0), reverse=True)
        return {"page_id": page_id, "kind": kind, "query": query, "visuals": scored[: int(top_k)]}

    def _tool_visual_search(self, query: str, top_k: int = 10) -> dict[str, Any]:
        results: list[dict[str, Any]] = []
        for record in load_visual_records(self.workspace.root):
            haystack = _visual_haystack(record.to_json())
            score = keyword_score(query, haystack)
            if score > 0:
                row = record.to_json()
                row.update({"score": score, "snippet": best_snippet(haystack, query), "result_type": "visual"})
                results.append(row)
        for summary in load_page_summaries(self.workspace.root):
            haystack = "\n".join([summary.text_summary, summary.visual_summary, " ".join(summary.important_terms)])
            score = keyword_score(query, haystack)
            if score > 0:
                results.append({
                    "result_type": "page_summary",
                    "page_id": summary.page_id,
                    "score": score,
                    "snippet": best_snippet(haystack, query),
                    "visual_ids": summary.visual_ids,
                })
        for fact in load_table_facts(self.workspace.root):
            haystack = "\n".join([fact.caption, *fact.facts, json.dumps(fact.rows, ensure_ascii=False)])
            score = keyword_score(query, haystack)
            if score > 0:
                results.append({
                    "result_type": "table_fact",
                    "table_id": fact.table_id,
                    "page_id": fact.page_id,
                    "visual_id": fact.visual_id,
                    "score": score,
                    "snippet": best_snippet(haystack, query),
                })
        for fact in load_chart_facts(self.workspace.root):
            haystack = "\n".join([fact.title, *fact.facts, json.dumps(fact.visible_values, ensure_ascii=False)])
            score = keyword_score(query, haystack)
            if score > 0:
                results.append({
                    "result_type": "chart_fact",
                    "chart_id": fact.chart_id,
                    "page_id": fact.page_id,
                    "visual_id": fact.visual_id,
                    "score": score,
                    "snippet": best_snippet(haystack, query),
                })
        results.sort(key=lambda item: item.get("score", 0), reverse=True)
        return {"query": query, "results": results[: int(top_k)]}

    def _tool_read_visual(self, visual_id: str, detail: str = "auto") -> dict[str, Any]:
        records = {record.visual_id: record for record in load_visual_records(self.workspace.root)}
        if visual_id not in records:
            raise ValueError(f"Unknown visual_id: {visual_id}")
        record = records[visual_id]
        payload = record.to_json()
        image_paths = [str(self.workspace.root / record.crop_path)]
        if detail == "page_context":
            image_paths.append(str(self.workspace.page_path(record.page_id)))
        payload["image_paths"] = image_paths
        return payload

    def _tool_make_contact_sheet(self, visual_ids: list[str], cols: int = 4, label: bool = True) -> dict[str, Any]:
        records = {record.visual_id: record for record in load_visual_records(self.workspace.root)}
        selected = [records[visual_id] for visual_id in visual_ids if visual_id in records]
        if not selected:
            raise ValueError("No known visual_ids supplied.")
        out_dir = self.workspace.root / "contact_sheets"
        out_dir.mkdir(exist_ok=True)
        cols = max(1, int(cols))
        thumb_w, thumb_h = 360, 280
        rows = (len(selected) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), "white")
        from PIL import ImageDraw

        draw = ImageDraw.Draw(sheet)
        for idx, record in enumerate(selected):
            img = Image.open(self.workspace.root / record.crop_path).convert("RGB")
            img.thumbnail((thumb_w - 16, thumb_h - 36 if label else thumb_h - 16))
            x = (idx % cols) * thumb_w + 8
            y = (idx // cols) * thumb_h + (28 if label else 8)
            sheet.paste(img, (x, y))
            if label:
                draw.text((x, (idx // cols) * thumb_h + 8), record.visual_id, fill=(0, 0, 0))
        out_path = out_dir / f"contact_{abs(hash(tuple(visual_ids))) % 10_000_000}.png"
        sheet.save(out_path)
        return {
            "visual_ids": [record.visual_id for record in selected],
            "contact_sheet_path": str(out_path),
            "image_paths": [str(out_path)],
            "cols": cols,
        }

    def _tool_table_fact_search(self, query: str, top_k: int = 10) -> dict[str, Any]:
        scored = []
        for fact in load_table_facts(self.workspace.root):
            haystack = "\n".join([fact.table_id, fact.caption, *fact.facts, json.dumps(fact.rows, ensure_ascii=False)])
            score = keyword_score(query, haystack)
            if score <= 0:
                continue
            scored.append({
                "table_id": fact.table_id,
                "page_id": fact.page_id,
                "visual_id": fact.visual_id,
                "caption": fact.caption,
                "source": fact.source,
                "score": score,
                "snippet": best_snippet(haystack, query),
            })
        scored.sort(key=lambda item: item["score"], reverse=True)
        return {"query": query, "results": scored[: int(top_k)]}

    def _tool_read_table_facts(self, table_id: str) -> dict[str, Any]:
        for fact in load_table_facts(self.workspace.root):
            if fact.table_id == table_id:
                payload = fact.to_json()
                if fact.visual_id:
                    records = {record.visual_id: record for record in load_visual_records(self.workspace.root)}
                    record = records.get(fact.visual_id)
                    if record:
                        payload["image_paths"] = [str(self.workspace.root / record.crop_path)]
                return payload
        raise ValueError(f"Unknown table fact: {table_id}")

    def _tool_verify_mmlong_final(
        self,
        question: str,
        answer: str,
        answer_format: str,
        evidence_refs: list[Any] | None = None,
        visual_refs: list[Any] | None = None,
    ) -> dict[str, Any]:
        payload = verify_mmlong_final(answer, answer_format, evidence_refs=evidence_refs, visual_refs=visual_refs)
        payload["question"] = question
        return payload

    def _tool_crop(
        self,
        page_id: int,
        bbox_or_region_id: Any = None,
        dpi: int = 144,
        margin: float = 0.0,
        mode: str = "tight",
    ) -> dict[str, Any]:
        page_id = int(page_id)
        page = self.workspace.pages[page_id]
        if mode == "full_page" or bbox_or_region_id is None:
            bbox = (0.0, 0.0, page.width, page.height)
        else:
            bbox = self._resolve_bbox(page_id, bbox_or_region_id)
        if mode == "page_width":
            bbox = (0.0, bbox[1], page.width, bbox[3])
        if mode == "context" and margin <= 0:
            margin = 36.0
        if margin:
            bbox = (
                max(0.0, bbox[0] - float(margin)),
                max(0.0, bbox[1] - float(margin)),
                min(page.width, bbox[2] + float(margin)),
                min(page.height, bbox[3] + float(margin)),
            )
        out_dir = self.workspace.root / "crops"
        out_dir.mkdir(exist_ok=True)
        crop_path = out_dir / f"page_{page_id:04d}_{_bbox_slug(bbox)}_{int(dpi)}dpi.png"

        # Use original PDF coordinates so crops are geometrically faithful.
        doc = fitz.open(self.workspace.manifest.pdf_path)
        pdf_page = doc[page_id - 1]
        rect = fitz.Rect(*bbox)
        scale = int(dpi) / 72.0
        pix = pdf_page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=rect, alpha=False)
        pix.save(crop_path)
        doc.close()
        return {
            "page_id": page_id,
            "bbox": list(bbox),
            "crop_path": str(crop_path),
            "image_paths": [str(crop_path)],
            "dpi": int(dpi),
            "mode": mode,
        }

    def _tool_read_crop(self, crop_path: str) -> dict[str, Any]:
        try:
            target = self.workspace.safe_path(crop_path)
        except ValueError:
            target = self.episode.safe_path(crop_path)
        if not target.is_file():
            raise ValueError(f"Crop not found: {crop_path}")
        with Image.open(target) as img:
            return {
                "crop_path": _relative_to_known_root(target, self.workspace.root, self.episode.root),
                "width": img.width,
                "height": img.height,
                "mode": img.mode,
                "image_paths": [str(target)],
            }

    def _tool_extract_table(self, page_id_or_region_id: Any) -> dict[str, Any]:
        image_paths: list[str] = []
        mineru_markdown: str | None = None
        if isinstance(page_id_or_region_id, str) and page_id_or_region_id in self.workspace.regions:
            region = self.workspace.regions[page_id_or_region_id]
            text = region.text
            page_id = region.page_id
            region_id = region.region_id
            try:
                crop_meta = self._tool_crop(region.page_id, region.region_id)
                if crop_meta.get("crop_path"):
                    image_paths = [crop_meta["crop_path"]]
            except Exception:
                pass
        else:
            page_id = int(page_id_or_region_id)
            region_id = None
            page = self.workspace.pages[page_id]
            table_regions = [r for r in page.regions if r.kind == "table"]
            text = "\n\n".join(r.text for r in table_regions) if table_regions else page.text
            mineru_tables = self._mineru_tables_for_page(page_id)
            if mineru_tables:
                mineru_markdown = "\n\n".join(mineru_tables)
                text = mineru_markdown
            # Crop the first table region if present
            if table_regions:
                try:
                    crop_meta = self._tool_crop(page_id, table_regions[0].region_id)
                    if crop_meta.get("crop_path"):
                        image_paths = [crop_meta["crop_path"]]
                except Exception:
                    pass
        markdown = mineru_markdown if mineru_markdown is not None else tableish_text_to_markdown(text)
        out = {
            "page_id": page_id,
            "region_id": region_id,
            "markdown": markdown,
            "raw_text": text,
        }
        if image_paths:
            out["image_paths"] = image_paths
        return out

    def _mineru_tables_for_page(self, page_id: int) -> list[str]:
        tables_dir = self.workspace.root / "mineru" / "tables"
        if not tables_dir.is_dir():
            return []
        out: list[str] = []
        page_marker = f"- page: {page_id}"
        for path in sorted(tables_dir.glob("table_*.md")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if page_marker in text:
                out.append(text)
        return out

    def _load_mineru_table_index(self, include_body: bool = False) -> list[dict[str, Any]]:
        tables_dir = self.workspace.root / "mineru" / "tables"
        if not tables_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(tables_dir.glob("table_*.md")):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            table_id = path.stem
            page = _extract_table_page(text)
            caption = _extract_section(text, "Caption", stop_headings={"Table", "Flattened Rows", "Footnote", "Raw HTML"}).strip()
            flattened = _extract_section(text, "Flattened Rows", stop_headings={"Footnote", "Raw HTML"}).strip()
            table_body = _extract_section(text, "Table", stop_headings={"Flattened Rows", "Footnote", "Raw HTML"}).strip()
            preview_source = flattened or table_body or caption
            item = {
                "table_id": table_id,
                "page": page,
                "caption": caption,
                "path": str(path.relative_to(self.workspace.root)),
                "preview": preview_source[:900],
            }
            if include_body:
                item["flattened_rows"] = flattened
                item["body"] = table_body
            items.append(item)
        return items

    def _tool_extract_chart(self, page_id_or_region_id: Any, target: str | None = None) -> dict[str, Any]:
        # Vision-aware: attach the chart/figure region image so a multimodal
        # agent can describe it directly. Text-only callers see the caption.
        image_paths: list[str] = []
        if isinstance(page_id_or_region_id, str) and page_id_or_region_id in self.workspace.regions:
            region = self.workspace.regions[page_id_or_region_id]
            try:
                crop_meta = self._tool_crop(region.page_id, region.region_id)
                if crop_meta.get("crop_path"):
                    image_paths = [crop_meta["crop_path"]]
            except Exception:
                pass
            out = {
                "page_id": region.page_id,
                "region_id": region.region_id,
                "target": target,
                "description": region.text,
                "data": [],
            }
        else:
            page = self.workspace.pages[int(page_id_or_region_id)]
            candidates = [r for r in page.regions if r.kind in {"chart", "figure"}]
            if candidates:
                try:
                    crop_meta = self._tool_crop(page.page_id, candidates[0].region_id)
                    if crop_meta.get("crop_path"):
                        image_paths = [crop_meta["crop_path"]]
                except Exception:
                    pass
            out = {
                "page_id": page.page_id,
                "region_id": candidates[0].region_id if candidates else None,
                "target": target,
                "description": candidates[0].text if candidates else page.snippet(800),
                "data": [],
            }
        if image_paths:
            out["image_paths"] = image_paths
        return out

    def _tool_python(self, code: str) -> dict[str, Any]:
        safe_globals = {
            "__builtins__": {
                "abs": abs,
                "min": min,
                "max": max,
                "sum": sum,
                "len": len,
                "round": round,
                "sorted": sorted,
                "range": range,
                "float": float,
                "int": int,
                "str": str,
                "print": print,
            },
            "math": math,
        }
        stdout = io.StringIO()
        locals_dict: dict[str, Any] = {}
        with contextlib.redirect_stdout(stdout):
            exec(code, safe_globals, locals_dict)  # noqa: S102 - intentionally sandbox-lite for local deterministic math.
        return {
            "stdout": stdout.getvalue(),
            "locals": _jsonable(locals_dict),
        }

    def _tool_verify(self, answer: str, evidence_refs: list[Any]) -> dict[str, Any]:
        refs = [parse_evidence_ref(ref) for ref in evidence_refs]
        evidence_text = "\n".join(self._evidence_text(ref) for ref in refs)
        answer_tokens = set(normalize_answer(answer).split())
        evidence_tokens = set(normalize_answer(evidence_text).split())
        if not answer_tokens:
            support = 0.0
        else:
            support = len(answer_tokens & evidence_tokens) / len(answer_tokens)
        return {
            "supported": support >= 0.35 or len(answer) < 4,
            "support_score": support,
            "evidence_chars": len(evidence_text),
            "evidence_preview": evidence_text[:1200],
        }

    def _tool_make_note(
        self,
        content: str,
        evidence_refs: list[Any],
        note_type: str = "evidence",
        confidence: float = 0.5,
    ) -> dict[str, Any]:
        refs = [parse_evidence_ref(ref) for ref in evidence_refs]
        note_path = self.episode.file("evidence_notes.jsonl")
        note_id = f"n{_count_jsonl(note_path) + 1}"
        note = EvidenceNote(note_id=note_id, content=content, refs=refs, note_type=note_type, confidence=float(confidence))
        with note_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(note.to_json(), ensure_ascii=False) + "\n")
        blackboard = self.episode.load_blackboard()
        blackboard.evidence_notes.append(note)
        self.episode.save_blackboard(blackboard)
        return note.to_json()

    def _tool_verify_claim(self, claim: str, evidence_refs: list[Any]) -> dict[str, Any]:
        obs = self._tool_verify(claim, evidence_refs)
        blackboard = self.episode.load_blackboard()
        blackboard.claims.append(
            {
                "claim": claim,
                "refs": [parse_evidence_ref(ref).to_json() for ref in evidence_refs],
                "verified": obs["supported"],
                "support_score": obs["support_score"],
            }
        )
        self.episode.save_blackboard(blackboard)
        return obs

    def _tool_verify_completeness(
        self,
        question: str,
        evidence_refs: list[Any] | None = None,
        notes: list[str] | None = None,
    ) -> dict[str, Any]:
        blackboard = self.episode.load_blackboard()
        note_texts = [note.content for note in blackboard.evidence_notes]
        if notes:
            note_texts.extend(notes)
        refs = [parse_evidence_ref(ref) for ref in (evidence_refs or [])]
        evidence_text = "\n".join(self._evidence_text(ref) for ref in refs)
        combined = "\n".join([*note_texts, evidence_text])
        q_tokens = set(normalize_answer(question).split())
        e_tokens = set(normalize_answer(combined).split())
        coverage = len(q_tokens & e_tokens) / max(1, len(q_tokens))
        has_note = bool(note_texts)
        complete = coverage >= 0.35 and (has_note or bool(refs))
        return {
            "complete": complete,
            "coverage": coverage,
            "note_count": len(note_texts),
            "evidence_ref_count": len(refs),
            "missing_hint": "" if complete else "More evidence may be needed before FINAL.",
        }

    def _tool_abstain(self, reason: str, checked_refs: list[Any] | None = None) -> dict[str, Any]:
        refs, invalid_refs = parse_evidence_refs(checked_refs or [], strict=False)
        payload = {
            "answer": reason,
            "reason": reason,
            "checked_refs": [ref.to_json() for ref in refs],
            "unanswerable": True,
        }
        if invalid_refs:
            payload["invalid_evidence_refs"] = invalid_refs
        return payload

    def _tool_final(
        self,
        answer: str,
        evidence_refs: list[Any] | None = None,
        confidence: float = 0.0,
        unanswerable: bool = False,
    ) -> dict[str, Any]:
        refs, invalid_refs = parse_evidence_refs(evidence_refs or [], strict=False)
        payload = {
            "answer": answer,
            "evidence_refs": [ref.to_json() for ref in refs],
            "confidence": float(confidence),
            "unanswerable": bool(unanswerable),
        }
        if invalid_refs:
            payload["invalid_evidence_refs"] = invalid_refs
        return payload

    def _resolve_bbox(self, page_id: int, bbox_or_region_id: Any) -> tuple[float, float, float, float]:
        if isinstance(bbox_or_region_id, str):
            if bbox_or_region_id not in self.workspace.regions:
                raise ValueError(f"Unknown region id: {bbox_or_region_id}")
            region = self.workspace.regions[bbox_or_region_id]
            if region.page_id != page_id:
                raise ValueError(f"Region {bbox_or_region_id} is on page {region.page_id}, not {page_id}")
            return region.bbox
        if isinstance(bbox_or_region_id, (list, tuple)) and len(bbox_or_region_id) == 4:
            return tuple(float(x) for x in bbox_or_region_id)  # type: ignore[return-value]
        raise ValueError("bbox_or_region_id must be a region id or [x0, y0, x1, y1]")

    def _evidence_text(self, ref: EvidenceRef) -> str:
        if ref.region_id and ref.region_id in self.workspace.regions:
            return self.workspace.regions[ref.region_id].text
        return self.workspace.pages[ref.page_id].text


def parse_evidence_ref(value: Any) -> EvidenceRef:
    if isinstance(value, EvidenceRef):
        return value
    if isinstance(value, dict):
        return EvidenceRef.from_json(value)
    if isinstance(value, int):
        return EvidenceRef(page_id=value)
    if isinstance(value, str):
        match = re.match(r"^p?(\d+)(?::([A-Za-z0-9_]+))?$", value.strip())
        if match:
            return EvidenceRef(page_id=int(match.group(1)), region_id=match.group(2))
    raise ValueError(f"Cannot parse evidence ref: {value!r}")


def parse_evidence_refs(values: list[Any], strict: bool = True) -> tuple[list[EvidenceRef], list[str]]:
    refs: list[EvidenceRef] = []
    invalid_refs: list[str] = []
    for value in values:
        try:
            refs.append(parse_evidence_ref(value))
        except ValueError:
            if strict:
                raise
            invalid_refs.append(str(value))
    return refs, invalid_refs


def tableish_text_to_markdown(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    rows = []
    for line in lines:
        parts = re.split(r"\s{2,}|\t+| \| ", line)
        parts = [p.strip() for p in parts if p.strip()]
        if len(parts) >= 2:
            rows.append(parts)
    if not rows:
        return text.strip()
    width = max(len(row) for row in rows)
    padded = [row + [""] * (width - len(row)) for row in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(row) + " |" for row in padded[1:]]
    return "\n".join([header, sep, *body])


def _extract_table_page(text: str) -> int | None:
    match = re.search(r"^- page:\s*(\d+)", text, flags=re.MULTILINE)
    return int(match.group(1)) if match else None


def _extract_section(text: str, heading: str, stop_headings: set[str] | None = None) -> str:
    stop_headings = stop_headings or set()
    start = re.search(rf"^##\s+{re.escape(heading)}\s*$", text, flags=re.MULTILINE)
    if not start:
        return ""
    body_start = start.end()
    stop_re = re.compile(r"^##\s+(.+?)\s*$", flags=re.MULTILINE)
    body_end = len(text)
    for match in stop_re.finditer(text, body_start):
        if not stop_headings or match.group(1).strip() in stop_headings:
            body_end = match.start()
            break
    return text[body_start:body_end].strip()


def _expand_table_query(query: str) -> str:
    expansions = {
        r"\bwer\b": "word error rate ASR robustness",
        r"\bsmos\b": "speaker similarity similarity mean opinion score subjective metrics",
        r"\bcmos\b": "comparative mean opinion score naturalness subjective metrics",
        r"\bvisqol\b": "audio codec codec reconstruction quality bitrate kbps",
        r"\bdiffusion steps?\b": "latency RTF generation latency inference efficiency",
        r"\bprompt length\b|\bseconds?\b": "3s 5s 10s 1s prompt speech zero-shot",
        r"\bhyperparameters?\b": "learning rate LR warmup batch size epoch optimizer FastChat",
        r"\blatency\b|\boverhead\b": "RTF tokens/s throughput warp CUDA memory access load sparse outlier",
        r"\bablation\b": "w/o without remove disable component study",
        r"\bcost\b|\bmemory\b": "GPU GB hours dollars annotation A100 A6000 RTX",
        r"\berror bar\b|\bp-value\b": "confidence interval statistically significant t-test Mann-Whitney",
    }
    extra = []
    for pattern, words in expansions.items():
        if re.search(pattern, query, flags=re.IGNORECASE):
            extra.append(words)
    return " ".join([query, *extra])


def _visual_haystack(row: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(row.get("visual_id", "")),
            str(row.get("kind", "")),
            str(row.get("caption", "")),
            str(row.get("nearby_text", "")),
            str(row.get("ocr_text", "")),
            str(row.get("vlm_caption", "")),
            " ".join(str(x) for x in row.get("entities", []) or []),
            " ".join(str(x) for x in row.get("numbers", []) or []),
        ]
    )


def _bbox_slug(bbox: tuple[float, float, float, float]) -> str:
    return "_".join(str(int(x)) for x in bbox)


def _jsonable(data: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for key, value in data.items():
        try:
            json.dumps(value)
            result[key] = value
        except TypeError:
            result[key] = repr(value)
    return result


def _is_binary_file(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf", ".bin", ".pt", ".npy"}


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _relative_to_known_root(path: Path, *roots: Path) -> str:
    for root in roots:
        try:
            return str(path.relative_to(root))
        except ValueError:
            continue
    return str(path)
