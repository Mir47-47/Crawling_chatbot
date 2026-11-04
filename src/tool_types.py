from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolResultItem:
    title: str
    url: str
    source_title: str | None = None
    content_kind: str | None = None
    date: str | None = None
    snippet: str | None = None
    content: str | None = None
    attachments: list[dict[str, Any]] = field(default_factory=list)
    score: float = 0.0
    confidence: str | None = None
    match_type: str | None = None
    filter_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ToolResult:
    tool_name: str
    label: int
    query: str
    success: bool
    items: list[ToolResultItem]
    error: str | None = None
    used_cache: bool = False
    debug_info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["items"] = [item.to_dict() for item in self.items]
        return payload


def tool_result_from_error(tool_name: str, label: int, query: str, error: str) -> ToolResult:
    return ToolResult(tool_name=tool_name, label=label, query=query, success=False, items=[], error=error)
