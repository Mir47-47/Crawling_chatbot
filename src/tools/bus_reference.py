from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from src.tool_types import ToolResultItem
from src.tools.common import compact

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE_PATH = ROOT / "data" / "cnu_bus_reference.json"


def _reference_path() -> Path:
    raw = os.getenv("CNU_BUS_REFERENCE_PATH", str(DEFAULT_REFERENCE_PATH)).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _origin_from_query(query: str) -> str:
    text = re.sub(r"\s+", " ", str(query or "")).strip()
    if not text:
        return ""
    target = r"(?:충남대학교|충남대|충대|학교|캠퍼스)"
    patterns = (
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?={target})",
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?:{target})(?:행|까지|로)?",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        origin = match.group(1).strip(" ,./?~")
        origin = re.sub(r"^(?:오늘|내일|지금|현재|평일|주말|이번 주|이번주)\s+", "", origin).strip()
        if origin and _norm(origin) not in {"충남대", "충남대학교", "충대", "학교", "캠퍼스"}:
            return origin
    return ""


def load_bus_reference() -> dict[str, Any]:
    path = _reference_path()
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _route_text(routes: list[Any]) -> str:
    values = [str(route).strip().replace("번", "") for route in routes if str(route).strip()]
    return ", ".join(f"{route}번" if route and not route.endswith("번") else route for route in values)


def _find_origin_guide(reference: dict[str, Any], origin: str) -> dict[str, Any] | None:
    origin_key = _norm(origin)
    if not origin_key:
        return None
    partial_matches: list[tuple[int, dict[str, Any]]] = []
    for guide in reference.get("origin_guides") or []:
        if not isinstance(guide, dict):
            continue
        aliases = [guide.get("origin", ""), *(guide.get("aliases") or [])]
        alias_keys = [_norm(alias) for alias in aliases if _norm(alias)]
        if any(alias_key == origin_key for alias_key in alias_keys):
            return guide
        for alias_key in alias_keys:
            # Avoid "서대전역" being matched as "대전역". Short station names
            # should be exact matches; longer terminal/place aliases can still
            # support natural variants such as "복합터미널 근처".
            if len(alias_key) >= 4 and (alias_key in origin_key or origin_key in alias_key):
                partial_matches.append((len(alias_key), guide))
    if partial_matches:
        partial_matches.sort(key=lambda row: row[0], reverse=True)
        return partial_matches[0][1]
    return None


def _generic_school_routes(reference: dict[str, Any]) -> str:
    groups = reference.get("route_groups") or {}
    if not isinstance(groups, dict):
        return ""
    front = _route_text(groups.get("front_gate") or [])
    west = _route_text(groups.get("west_gate") or [])
    east = _route_text(groups.get("east_gate") or [])
    inside = _route_text(groups.get("campus_entry") or [])
    parts: list[str] = []
    if inside:
        parts.append(f"교내 진입 노선은 {inside}입니다.")
    if front:
        parts.append(f"정문 정류소 기준 노선은 {front}입니다.")
    if west:
        parts.append(f"서문은 {west} 노선을 확인하세요.")
    if east:
        parts.append(f"동문(농업생명과학대학)은 {east} 노선을 확인하세요.")
    return " ".join(parts)


def cnu_public_route_numbers(reference: dict[str, Any] | None = None) -> list[str]:
    reference = reference or load_bus_reference()
    groups = reference.get("route_groups") or {}
    if not isinstance(groups, dict):
        return []
    routes: list[str] = []
    for key in ("campus_entry", "front_gate", "west_gate", "east_gate"):
        values = groups.get(key) or []
        if isinstance(values, list):
            routes.extend(str(value).strip().replace("번", "") for value in values if str(value).strip())
    return list(dict.fromkeys(routes))


def _station_ids_for_name(reference: dict[str, Any], station_name: str) -> list[str]:
    target = _norm(station_name)
    if not target:
        return []
    candidates = reference.get("station_candidates") or {}
    if not isinstance(candidates, dict):
        return []
    matched_rows: list[dict[str, Any]] = []
    for key, rows in candidates.items():
        key_norm = _norm(key)
        if key_norm != target and key_norm not in target and target not in key_norm:
            continue
        if isinstance(rows, list):
            matched_rows.extend(row for row in rows if isinstance(row, dict))
    out: list[str] = []
    for row in matched_rows:
        ids = row.get("ids") or []
        if isinstance(ids, list):
            out.extend(str(value) for value in ids if str(value).strip())
        node_id = str(row.get("NODEID") or "").strip()
        if re.fullmatch(r"\d{5,9}", node_id):
            out.append(node_id)
    return list(dict.fromkeys(out))


def bus_reference_item(query: str) -> ToolResultItem | None:
    reference = load_bus_reference()
    if not reference:
        return None
    origin = _origin_from_query(query)
    source = reference.get("source") or {}
    source_title = str(source.get("title") or "충남대학교 교통편 안내")
    source_url = str(source.get("url") or "")
    guide = _find_origin_guide(reference, origin)
    if guide:
        routes = _route_text(guide.get("routes") or [])
        boarding = str(guide.get("boarding") or "").strip()
        boarding_station = boarding.replace(" 정류장", "").replace(" 정류소", "").strip()
        manual_stop_ids = [str(value).strip() for value in (guide.get("arrival_stop_ids") or []) if str(value).strip()]
        boarding_station_ids = manual_stop_ids or _station_ids_for_name(reference, boarding_station)
        destination = str(guide.get("destination_stop") or "충남대 주변 정류소").strip()
        estimated = str(guide.get("estimated_time") or "").strip()
        notes = [str(note).strip() for note in (guide.get("notes") or []) if str(note).strip()]
        lines = [f"{guide.get('origin') or origin}에서 충남대학교로 오는 공식 교통편 참고 안내입니다."]
        if boarding and routes:
            lines.append(f"{boarding}에서 {routes} 노선을 타고 {destination}에서 하차하세요.")
        elif routes:
            lines.append(f"{routes}을/를 확인하세요.")
        if estimated:
            lines.append(f"예상 소요시간은 {estimated}입니다.")
        if notes:
            lines.extend(notes[:2])
        return ToolResultItem(
            title=f"{guide.get('origin') or origin} 출발 충남대행 버스 참고 안내",
            url=source_url,
            source_title=source_title,
            content_kind="bus_reference_route",
            snippet=compact(" ".join(lines), 900),
            content=compact(" ".join(lines), 1600),
            score=18.0,
            confidence="high",
            match_type="origin_route_reference",
            metadata={
                "origin": origin,
                "routes": guide.get("routes") or [],
                "boarding": boarding,
                "boarding_station": boarding_station,
                "boarding_station_ids": boarding_station_ids,
                "destination_stop": destination,
                "reference_generated_at": reference.get("generated_at"),
            },
        )

    generic = _generic_school_routes(reference)
    if not generic:
        return None
    prefix = (
        f"{origin} 출발 노선은 현재 참고 데이터에 직접 등록되어 있지 않아 충남대 주변 정류소 기준 노선을 안내합니다."
        if origin else "충남대 주변 정류소 기준 시내버스 노선입니다."
    )
    return ToolResultItem(
        title="충남대 주변 시내버스 참고 안내",
        url=source_url,
        source_title=source_title,
        content_kind="bus_reference_route",
        snippet=compact(f"{prefix} {generic}", 900),
        content=compact(f"{prefix} {generic}", 1600),
        score=8.0,
        confidence="medium",
        match_type="generic_cnu_route_reference",
        metadata={"origin": origin, "reference_generated_at": reference.get("generated_at")},
    )
