#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.board_discovery import discover_boards
from src.department_discovery import discover_all_department_seeds
from src.department_match import canonical_department
from src.fallback_corpus import CORPUS_VERSION
from src.tool_types import ToolResultItem
from src.tools.bus_tool import crawl_bus_info
from src.tools.calendar_tool import crawl_academic_calendar
from src.tools.common import allowed_domains, compact, load_source_config, seeds_for_label
from src.tools.graduation_tool import crawl_graduation_info
from src.tools.menu_tool import crawl_cafeteria_menu
from src.tools.notice_tool import _detail_item, _is_department_local_url, _is_detail_like, _list_candidates


def _entry_from_item(
    *,
    label: int,
    category: str,
    item: ToolResultItem,
    department: str | None = None,
    kind: str = "",
) -> dict[str, Any]:
    return {
        "label": label,
        "category": category,
        "department": canonical_department(department) if department else None,
        "kind": kind or item.content_kind or category,
        "title": item.title,
        "url": item.url,
        "source_title": item.source_title,
        "content_kind": item.content_kind,
        "date": item.date,
        "snippet": item.snippet,
        "content": item.content,
        "confidence": item.confidence,
        "match_type": item.match_type,
        "captured_at": datetime.now(timezone.utc).isoformat(),
    }


def _row_fallback_item(candidate: dict[str, str]) -> ToolResultItem:
    return ToolResultItem(
        title=compact(candidate.get("title") or "공지", 160),
        url=candidate.get("url", ""),
        source_title=candidate.get("source_title"),
        content_kind="board_detail" if _is_detail_like(candidate.get("url", "")) else candidate.get("content_kind"),
        date=candidate.get("date") or None,
        snippet="목록 행의 제목/날짜/URL 기준으로 수집된 fallback 항목입니다.",
        content="",
        score=float(candidate.get("score") or 0),
        confidence="low",
        match_type="related_only",
        filter_reason="corpus list-row fallback",
    )


def _collect_notice_entries_from_seed(
    *,
    seed: dict[str, Any],
    domains: list[str],
    query: str,
    department: str | None,
    max_pages: int,
    items_per_board: int,
    direct_department: bool,
) -> list[dict[str, Any]]:
    seed_candidates = _list_candidates(seed, domains, query, max_pages=max_pages, prefer_recent=True)
    if direct_department:
        seed_url = str(seed.get("source_seed_url") or seed.get("url") or "")
        seed_candidates = [
            candidate
            for candidate in seed_candidates
            if _is_department_local_url(candidate.get("url", ""), str(candidate.get("source_seed_url") or seed_url))
        ]
    entries: list[dict[str, Any]] = []
    for candidate in seed_candidates[:items_per_board]:
        if not (candidate.get("content_kind") == "board_detail" or _is_detail_like(candidate.get("url", ""))):
            continue
        item = _detail_item(candidate, query, domains, include_attachments=False, min_score=0.0)
        if item is None:
            item = _row_fallback_item(candidate)
        entries.append(
            _entry_from_item(
                label=1,
                category="notice",
                item=item,
                department=department,
                kind=str(seed.get("title") or "notice_board"),
            )
        )
    return entries


def _expanded_notice_seeds(seed: dict[str, Any], domains: list[str], *, boards_per_seed: int) -> list[dict[str, Any]]:
    expanded = [dict(seed)]
    base_url = str(seed.get("url") or "")
    for board in discover_boards(base_url, domains)[:boards_per_seed]:
        expanded.append(
            {
                "title": board.get("title", "공지사항"),
                "url": board.get("url", ""),
                "type": "board",
                "content_kind": board.get("content_kind", "board_list"),
                "source_title": seed.get("title", ""),
                "source_seed_url": base_url,
            }
        )
    return expanded


def _dedupe_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for entry in entries:
        key = "|".join(
            [
                str(entry.get("label")),
                str(entry.get("department") or ""),
                str(entry.get("url") or ""),
                str(entry.get("title") or ""),
            ]
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(entry)
    return out


def _collect_school_notice_entries(domains: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for seed in seeds_for_label(1):
        for expanded in _expanded_notice_seeds(seed, domains, boards_per_seed=args.boards_per_seed):
            entries.extend(
                _collect_notice_entries_from_seed(
                    seed=expanded,
                    domains=domains,
                    query="충남대학교 학교 전체 공지사항",
                    department=None,
                    max_pages=args.notice_pages,
                    items_per_board=args.items_per_board,
                    direct_department=False,
                )
            )
    return entries


def _collect_department_notice_entries(
    departments: list[dict[str, str]],
    domains: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for idx, dept_seed in enumerate(departments, start=1):
        department = str(dept_seed.get("department") or dept_seed.get("title") or "").replace("충남대학교", "").strip()
        print(f"[corpus] department notices {idx}/{len(departments)} {department}", flush=True)
        for expanded in _expanded_notice_seeds(dept_seed, domains, boards_per_seed=args.boards_per_department):
            entries.extend(
                _collect_notice_entries_from_seed(
                    seed=expanded,
                    domains=domains,
                    query=f"{department} 공지사항",
                    department=department,
                    max_pages=args.notice_pages,
                    items_per_board=args.items_per_board,
                    direct_department=True,
                )
            )
    return entries


def _collect_graduation_entries(departments: list[dict[str, str]], args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    queries = [("충남대학교 졸업요건 졸업학점", None)]
    for dept_seed in departments:
        department = str(dept_seed.get("department") or "").strip()
        if department:
            queries.append((f"{department} 졸업요건 졸업학점 졸업논문 졸업시험", department))
    for idx, (query, department) in enumerate(queries, start=1):
        print(f"[corpus] graduation {idx}/{len(queries)} {department or 'university'}", flush=True)
        result = crawl_graduation_info(query, department=department, top_k=args.top_k, include_attachments=False)
        for item in result.items:
            entries.append(_entry_from_item(label=0, category="graduation", item=item, department=department, kind="graduation"))
    return entries


def _collect_fixed_category_entries(args: argparse.Namespace) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for query in ["학사일정 알려줘", "이번 학기 종강일 언제야", "방학 날짜 알려줘", "수강신청 일정 알려줘", "시험기간 알려줘"]:
        result = crawl_academic_calendar(query, top_k=args.top_k)
        for item in result.items:
            entries.append(_entry_from_item(label=2, category="academic_calendar", item=item, kind="calendar"))
    for query in ["오늘 학생식당 메뉴 뭐야", "이번 주 학생식당 식단 알려줘"]:
        result = crawl_cafeteria_menu(query)
        for item in result.items:
            entries.append(_entry_from_item(label=3, category="cafeteria_menu", item=item, kind="menu"))
    for query in ["셔틀버스 정류장 어디야", "통학버스 노선 알려줘", "버스 시간표 알려줘"]:
        result = crawl_bus_info(query, top_k=args.top_k)
        for item in result.items:
            entries.append(_entry_from_item(label=4, category="bus", item=item, kind="bus"))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description="Build category-wide fallback corpus from official CNU pages")
    parser.add_argument("--output", default="data/fallback_corpus.json")
    parser.add_argument("--department-limit", type=int, default=0, help="0 means all discovered departments")
    parser.add_argument("--department-contains", default="", help="comma-separated department name filters for quick partial builds")
    parser.add_argument("--notice-pages", type=int, default=int(os.getenv("CNU_CORPUS_NOTICE_PAGES", "1")))
    parser.add_argument("--items-per-board", type=int, default=int(os.getenv("CNU_CORPUS_ITEMS_PER_BOARD", "5")))
    parser.add_argument("--boards-per-department", type=int, default=int(os.getenv("CNU_CORPUS_BOARDS_PER_DEPARTMENT", "10")))
    parser.add_argument("--boards-per-seed", type=int, default=int(os.getenv("CNU_CORPUS_BOARDS_PER_SEED", "10")))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("CNU_TOOL_TOP_K", "5")))
    parser.add_argument("--skip-departments", action="store_true")
    parser.add_argument("--skip-graduation", action="store_true")
    args = parser.parse_args()

    os.environ["CNU_ENABLE_TOOLS"] = "1"
    os.environ["CNU_ENABLE_FALLBACK_CORPUS"] = "0"
    os.environ["CNU_ENABLE_CRAWL_SNAPSHOT_FALLBACK"] = "0"
    os.environ["CNU_TOOL_INCLUDE_ATTACHMENTS"] = "0"

    config = load_source_config()
    domains = allowed_domains(config)
    departments = discover_all_department_seeds(max_items=args.department_limit or None)
    filters = [part.strip() for part in args.department_contains.split(",") if part.strip()]
    if filters:
        departments = [dept for dept in departments if any(f in str(dept.get("department") or "") for f in filters)]
    print(f"[corpus] discovered departments={len(departments)}", flush=True)

    entries: list[dict[str, Any]] = []
    print("[corpus] school-wide notices", flush=True)
    entries.extend(_collect_school_notice_entries(domains, args))
    if not args.skip_departments:
        entries.extend(_collect_department_notice_entries(departments, domains, args))
    if not args.skip_graduation:
        entries.extend(_collect_graduation_entries(departments, args))
    print("[corpus] fixed categories calendar/menu/bus", flush=True)
    entries.extend(_collect_fixed_category_entries(args))
    entries = _dedupe_entries(entries)

    output = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": CORPUS_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "department_count": len(departments),
        "entry_count": len(entries),
        "limits": {
            "notice_pages": args.notice_pages,
            "items_per_board": args.items_per_board,
            "boards_per_department": args.boards_per_department,
            "boards_per_seed": args.boards_per_seed,
        },
        "departments": departments,
        "entries": entries,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[corpus] wrote {output} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
