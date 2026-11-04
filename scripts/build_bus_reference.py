from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.public_bus_api import (  # noqa: E402
    _fetch_station_items,
    _station_ids_from_item,
    _station_name_from_item,
    load_public_bus_location_api_config,
    load_public_bus_station_api_config,
    redacted_endpoint,
)

OUTPUT_PATH = ROOT / "data" / "cnu_bus_reference.json"
SOURCE = {
    "title": "충남대학교 교통편안내(대중교통)",
    "url": "https://plus.cnu.ac.kr/html/kr/sub01/sub01_01080302.html",
}

ROUTE_GROUPS = {
    "campus_entry": ["48", "108"],
    "front_gate": ["101", "102", "105", "106", "113", "114", "115", "121", "704"],
    "west_gate": ["704", "912"],
    "east_gate": ["105", "115"],
}

ORIGIN_GUIDES = [
    {
        "origin": "대전역",
        "aliases": ["대전역", "목척교"],
        "boarding": "목척교 정류장",
        "arrival_stop_ids": ["183012420", "12420", "12450"],
        "routes": ["101"],
        "destination_stop": "충남대 정문",
        "estimated_time": "약 45분",
        "notes": ["대전역 하차 후 목척교 정류장에서 충남대 정문 방면 101번을 확인하세요."],
    },
    {
        "origin": "서대전역",
        "aliases": ["서대전역", "서대전네거리역"],
        "boarding": "서대전네거리역 정류장",
        "routes": ["101", "119"],
        "destination_stop": "충남대 정문",
        "estimated_time": "약 40분",
        "notes": ["서대전역에서는 서대전네거리역 정류장 기준 101번, 119번을 확인하세요."],
    },
    {
        "origin": "대전복합터미널",
        "aliases": ["대전복합터미널", "복합터미널", "동부시외버스", "동부고속버스"],
        "boarding": "복합터미널 정류장",
        "routes": ["102", "105", "106"],
        "destination_stop": "충남대 정문",
        "estimated_time": "약 50분",
        "notes": ["복합터미널 정류장에서 충남대 정문 방면 102번, 105번, 106번을 확인하세요."],
    },
    {
        "origin": "유성시외버스",
        "aliases": ["유성시외버스", "유성시외버스터미널"],
        "boarding": "유성시외버스 정류장",
        "routes": ["102", "113", "704"],
        "destination_stop": "충남대 정문",
        "estimated_time": "약 15분",
        "notes": ["유성시외버스 정류장에서는 102번, 113번, 704번을 확인하세요."],
    },
    {
        "origin": "유성금호고속",
        "aliases": ["유성금호고속", "유성고속버스터미널", "유성고속"],
        "boarding": "장대네거리 정류장",
        "routes": ["104"],
        "destination_stop": "충남대 정문",
        "estimated_time": "약 13분",
        "notes": ["유성금호고속 방면은 장대네거리 정류장 기준 104번을 확인하세요."],
    },
    {
        "origin": "유성온천역",
        "aliases": ["유성온천역", "온천역"],
        "boarding": "유성온천역 7번 출구",
        "routes": [],
        "destination_stop": "충남대학교",
        "estimated_time": "약 45분",
        "notes": ["충남대 공식 안내는 유성온천역 7번 출구 하차 후 택시 또는 충남대 방면 교통편 확인을 안내합니다."],
    },
]

CNU_STOP_QUERIES = ["충남대학교", "충남대", "충남대학교입구", "충대서문", "충대농대", "한빛아파트"]
EXTRA_ORIGIN_QUERIES = ["구암역", "대전오월드", "정부청사역", "월평역"]


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _clean_station_query(text: str) -> str:
    value = re.sub(r"\s+", "", str(text or ""))
    for suffix in ("정류장", "정류소", "승강장"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value


def _station_summary(item: dict[str, Any]) -> dict[str, Any]:
    ids = _station_ids_from_item(item)
    out = {
        "name": _station_name_from_item(item),
        "ids": ids,
    }
    for key in ("NODEID", "BUS_STOP_ID", "LATITUDE", "LONGITUDE", "gpsX", "gpsY", "x", "y"):
        if item.get(key) is not None:
            out[key] = item.get(key)
    return {key: value for key, value in out.items() if value not in ("", [], None)}


def _query_station_candidates(queries: list[str], budget: int) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str], int]:
    config = load_public_bus_station_api_config()
    if not config.configured:
        return {}, {"station_api": "not configured"}, 0
    candidates: dict[str, list[dict[str, Any]]] = {}
    errors: dict[str, str] = {}
    calls = 0
    for query in queries:
        if calls >= budget:
            errors["budget"] = f"station query budget exhausted ({budget})"
            break
        station_query = _clean_station_query(query)
        if not station_query or station_query in candidates:
            continue
        items, error = _fetch_station_items(config, station_query)
        calls += 1
        if error:
            errors[station_query] = error
        candidates[station_query] = [_station_summary(item) for item in items[:8]]
    return candidates, errors, calls


def _load_existing_route_id_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    mapping = data.get("route_id_map") if isinstance(data, dict) else None
    if not isinstance(mapping, dict):
        return {}
    return {str(k): str(v) for k, v in mapping.items() if str(k).strip() and str(v).strip()}


def main() -> None:
    output = Path(os.getenv("CNU_BUS_REFERENCE_PATH", str(OUTPUT_PATH))).expanduser()
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    budget = _env_int("CNU_BUS_REF_API_BUDGET", 30)
    station_queries: list[str] = []
    station_queries.extend(CNU_STOP_QUERIES)
    station_queries.extend(EXTRA_ORIGIN_QUERIES)
    for guide in ORIGIN_GUIDES:
        station_queries.append(str(guide.get("origin") or ""))
        station_queries.append(str(guide.get("boarding") or ""))
        station_queries.extend(str(alias) for alias in guide.get("aliases") or [])
    station_queries = list(dict.fromkeys(q for q in station_queries if q))

    station_candidates, station_errors, station_calls = _query_station_candidates(station_queries, budget)
    route_id_map = _load_existing_route_id_map(output)
    location_config = load_public_bus_location_api_config()

    data = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": SOURCE,
        "api_usage": {
            "station_api_configured": bool(load_public_bus_station_api_config().configured),
            "station_api_calls": station_calls,
            "station_api_budget": budget,
            "station_errors": station_errors,
            "location_api_configured": bool(location_config.configured),
            "location_endpoint": redacted_endpoint(location_config.endpoint) if location_config.endpoint else "",
            "location_note": "위치정보 API는 busRouteId가 필요하므로 route_id_map에 노선번호별 ID가 있을 때만 조회에 사용합니다.",
        },
        "route_groups": ROUTE_GROUPS,
        "route_id_map": route_id_map,
        "cnu_stop_queries": CNU_STOP_QUERIES,
        "station_candidates": station_candidates,
        "origin_guides": ORIGIN_GUIDES,
    }
    output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[bus-reference] wrote {output}")
    print(f"[bus-reference] station_api_calls={station_calls}/{budget}, route_id_map={len(route_id_map)} routes")


if __name__ == "__main__":
    main()
