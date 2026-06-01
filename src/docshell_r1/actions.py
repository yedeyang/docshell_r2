from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Any


ACTION_NAMES = {
    "LIST_DIR",
    "READ_FILE",
    "GREP",
    "WRITE_FILE",
    "RUN_PYTHON_FILE",
    "PATCH_FILE",
    "SEARCH_TEXT",
    "RETRIEVE_PAGE",
    "READ_PAGE",
    "LIST_REGIONS",
    "READ_REGION",
    "LIST_TABLES",
    "TABLE_SEARCH",
    "READ_TABLE",
    "LIST_VISUALS",
    "VISUAL_SEARCH",
    "READ_VISUAL",
    "MAKE_CONTACT_SHEET",
    "TABLE_FACT_SEARCH",
    "READ_TABLE_FACTS",
    "VERIFY_MMLONG_FINAL",
    "CROP",
    "READ_CROP",
    "EXTRACT_TABLE",
    "EXTRACT_CHART",
    "MAKE_NOTE",
    "VERIFY_CLAIM",
    "VERIFY_COMPLETENESS",
    "ABSTAIN",
    "PYTHON",
    "VERIFY",
    "FINAL",
}


@dataclass(frozen=True)
class Action:
    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]

    def __post_init__(self) -> None:
        if self.name not in ACTION_NAMES:
            raise ValueError(f"Unsupported action: {self.name}")

    def to_call(self) -> str:
        parts = [repr(x) for x in self.args]
        parts.extend(f"{k}={v!r}" for k, v in self.kwargs.items())
        return f"{self.name}({', '.join(parts)})"


class ActionParser:
    """Parse a strict single-call action string.

    The parser accepts Python-call syntax only, which keeps policy output easy to
    validate and straightforward to convert into SFT trajectories.
    """

    _call_re = re.compile(r"^\s*([A-Z_]+)\s*\((.*)\)\s*$", re.DOTALL)

    def parse(self, text: str) -> Action:
        match = self._call_re.match(text)
        if not match:
            raise ValueError(f"Action must be a single call: {text!r}")
        name = match.group(1)
        if name not in ACTION_NAMES:
            raise ValueError(f"Unsupported action: {name}")
        expr = ast.parse(text.strip(), mode="eval").body
        if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Name):
            raise ValueError(f"Action must be a direct call: {text!r}")
        if expr.func.id != name:
            raise ValueError(f"Action name mismatch in: {text!r}")
        args = tuple(ast.literal_eval(arg) for arg in expr.args)
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in expr.keywords if kw.arg}
        return Action(name=name, args=args, kwargs=kwargs)


def action(name: str, *args: Any, **kwargs: Any) -> str:
    return Action(name=name, args=args, kwargs=kwargs).to_call()
