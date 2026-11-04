from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.department_match import canonical_department, extract_department
from src.tool_types import ToolResult, ToolResultItem
from src.tools.common import query_terms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_PATH = ROOT / "data" / "crawl_fallback.json"
SNAPSHOT_VERSION = 1


def _snapshot_path() -> Path:
    raw = os.getenv("CNU_CRAWL_SNAPSHOT_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_SNAPSHOT_PATH


def _compact_key(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def snapshot_intent(query: str, label: int) -> str:
    q = _compact_key(query)
    if label == 0:
        return "graduation"
    if label == 1:
        if any(term in q for term in ("최근", "최신", "새글", "새공지", "최근글", "최근공지")):
            return "recent_notice"
        if any(term in q for term in ("장학", "등록금", "수강", "휴학", "복학", "졸업", "채용", "취업")):
            terms = [t for t in query_terms(query) if t not in {"공지", "공지사항", "알려줘"}]
            return "topic_notice:" + ",".join(terms[:3])
        return "generic_notice"
    if label == 2:
        if any(term in q for term in ("종강", "수업종료", "강의종료")):
            return "calendar:end_of_classes"
        if "방학" in q:
            return "calendar:vacation"
        return "calendar"
    if label == 3:
        return "menu"
    if label == 4:
        return "bus"
    return f"label:{label}"


def snapshot_key(label: int, department: str | None, intent: str) -> str:
    dept = canonical_department(department) if department else ""
    return f"{label}|{_compact_key(dept)}|{intent}"


def _load_snapshot() -> dict[str, Any]:
    path = _snapshot_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict) or data.get("version") != SNAPSHOT_VERSION:
        return {}
    return data


def _item_from_dict(data: dict[str, Any]) -> ToolResultItem:
    allowed = ToolResultItem.__dataclass_fields__
    payload = {key: data.get(key) for key in allowed if key in data}
    payload.setdefault("attachments", [])
    payload.setdefault("metadata", {})
    return ToolResultItem(**payload)


def _result_from_dict(data: dict[str, Any], query: str, *, snapshot_meta: dict[str, Any]) -> ToolResult | None:
    try:
        items = [_item_from_dict(item) for item in data.get("items", []) if isinstance(item, dict)]
        debug_info = data.get("debug_info") if isinstance(data.get("debug_info"), dict) else {}
        debug_info = {
            **debug_info,
            "snapshot_fallback": True,
            "snapshot_query": snapshot_meta.get("query"),
            "snapshot_key": snapshot_meta.get("key"),
            "snapshot_generated_at": snapshot_meta.get("generated_at"),
        }
        return ToolResult(
            tool_name=str(data.get("tool_name") or "crawl_snapshot"),
            label=int(data.get("label", snapshot_meta.get("label", 1))),
            query=query,
            success=bool(data.get("success", bool(items))),
            items=items,
            error=data.get("error"),
            used_cache=True,
            debug_info=debug_info,
        )
    except Exception:
        return None


def _candidate_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    entries = data.get("entries")
    return [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []


def get_snapshot_result(query: str, label: int, department: str | None = None) -> ToolResult | None:
    data = _load_snapshot()
    if not data:
        return None
    department = canonical_department(department or extract_department(query))
    intent = snapshot_intent(query, label)
    keys = [snapshot_key(label, department, intent)]
    if label == 1 and intent.startswith("topic_notice:"):
        keys.append(snapshot_key(label, department, "generic_notice"))
    if label in {2, 3, 4}:
        keys.append(snapshot_key(label, None, intent))
    entries = _candidate_entries(data)
    by_key = {str(entry.get("key")): entry for entry in entries}
    for key in keys:
        entry = by_key.get(key)
        if entry and isinstance(entry.get("tool_result"), dict):
            return _result_from_dict(
                entry["tool_result"],
                query,
                snapshot_meta={
                    "key": key,
                    "query": entry.get("query"),
                    "label": label,
                    "generated_at": data.get("generated_at"),
                },
            )

    # Last resort for category-level questions: choose a matching label without
    # crossing department boundaries.
    scored: list[tuple[int, dict[str, Any]]] = []
    q_terms = set(query_terms(query))
    for entry in entries:
        if int(entry.get("label", -1)) != label:
            continue
        entry_dept = canonical_department(entry.get("department")) if entry.get("department") else None
        if department and entry_dept != department:
            continue
        entry_terms = set(query_terms(str(entry.get("query") or "")))
        score = len(q_terms & entry_terms)
        if str(entry.get("intent")) == intent:
            score += 10
        if department and entry_dept == department:
            score += 20
        if score > 0:
            scored.append((score, entry))
    if not scored:
        return None
    scored.sort(key=lambda pair: pair[0], reverse=True)
    entry = scored[0][1]
    if not isinstance(entry.get("tool_result"), dict):
        return None
    return _result_from_dict(
        entry["tool_result"],
        query,
        snapshot_meta={
            "key": entry.get("key"),
            "query": entry.get("query"),
            "label": label,
            "generated_at": data.get("generated_at"),
        },
    )


def snapshot_entry(query: str, label: int, tool_result: ToolResult, department: str | None = None) -> dict[str, Any]:
    department = canonical_department(department or extract_department(query))
    intent = snapshot_intent(query, label)
    key = snapshot_key(label, department, intent)
    return {
        "key": key,
        "label": label,
        "department": department,
        "intent": intent,
        "query": query,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "tool_result": tool_result.to_dict(),
    }
