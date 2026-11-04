from __future__ import annotations

import re

from src.tool_types import ToolResult, tool_result_from_error
from src.department_match import extract_department
from src.crawl_snapshot import get_snapshot_result
from src.fallback_corpus import get_corpus_result
from src.tool_runtime import tool_budget
from src.tools.common import env_bool, env_int

def tools_enabled() -> bool:
    return env_bool("CNU_ENABLE_TOOLS", True)


def is_incomplete_question(question: str) -> bool:
    q = re.sub(r"\s+", "", question or "")
    return len(q) <= 1 or q in {"그거", "이거", "저거", "어디", "언제"}


def _should_keep_strict_menu_failure(result: ToolResult | None) -> bool:
    if not result or result.label != 3 or result.success:
        return False
    error = str(result.error or "")
    strict_errors = (
        "target cafeteria operating hours not found",
        "target cafeteria not found",
        "target meal not found",
        "target cafeteria date not found",
        "price not found",
        "no cafeteria menu matched",
    )
    if any(term in error for term in strict_errors):
        return True
    debug = result.debug_info or {}
    menu_query = debug.get("menu_query") if isinstance(debug, dict) else None
    if not isinstance(menu_query, dict):
        return False
    if menu_query.get("asks_hours") or menu_query.get("asks_price"):
        return True
    return menu_query.get("cafeteria_match_type") in {"exact", "ambiguous"}


def _is_link_only_notice_fallback(result: ToolResult | None) -> bool:
    if not result or result.label != 1 or not result.success or not result.items:
        return False
    error = str(result.error or "")
    if "링크를 대신" not in error and "게시판 링크" not in error:
        return False
    fallback_match_types = {
        "department_fallback",
        "university_general_fallback",
        "notice_source_fallback",
        "notice_general_fallback",
    }
    fallback_kinds = {"board_list", "department_homepage", "notice_general_fallback"}
    return all(
        (item.match_type in fallback_match_types)
        and (item.content_kind in fallback_kinds or item.url.endswith(".do"))
        for item in result.items
    )


def _is_public_bus_lookup_result(result: ToolResult | None) -> bool:
    if not result or result.label != 4 or not result.items:
        return False
    return any(
        getattr(item, "content_kind", None) in {"public_bus_api", "public_bus_station"}
        for item in result.items
    )


def run_tool_for_question(question: str, label: int, use_tools: bool = True) -> ToolResult | None:
    total_timeout = env_int("CNU_TOOL_TOTAL_TIMEOUT", 25)
    fetch_limit = env_int("CNU_TOOL_FETCH_LIMIT", 50)
    with tool_budget(total_timeout_seconds=total_timeout, max_fetches=fetch_limit):
        return _run_tool_for_question_impl(question, label, use_tools=use_tools)


def _run_tool_for_question_impl(question: str, label: int, use_tools: bool = True) -> ToolResult | None:
    if not use_tools:
        return None
    if label not in {0, 1, 2, 3, 4}:
        return None
    if is_incomplete_question(question):
        return tool_result_from_error("tool_router", label, question, "incomplete question")
    top_k = env_int("CNU_TOOL_TOP_K", 5)
    max_pages = env_int("CNU_TOOL_MAX_PAGES", 1)
    include_attachments = env_bool("CNU_TOOL_INCLUDE_ATTACHMENTS", False)
    if label == 0:
        include_attachments = env_bool("CNU_GRADUATION_INCLUDE_ATTACHMENTS", include_attachments)
    department = extract_department(question)
    prefer_snapshot = env_bool("CNU_PREFER_CRAWL_SNAPSHOT", False)
    prefer_corpus = env_bool("CNU_PREFER_FALLBACK_CORPUS", False)
    use_snapshot_fallback = env_bool("CNU_ENABLE_CRAWL_SNAPSHOT_FALLBACK", True)
    use_corpus_fallback = env_bool("CNU_ENABLE_FALLBACK_CORPUS", True)
    if prefer_corpus:
        corpus = get_corpus_result(question, label, department)
        if corpus is not None and corpus.items:
            return corpus
    if prefer_snapshot:
        snapshot = get_snapshot_result(question, label, department)
        if snapshot is not None and snapshot.items:
            return snapshot
    # 학과명이 없는 일반 공지/장학 질문을 특정 기본 학과로 강제하면
    # 학교 공통 공지 결과가 department filter에서 탈락한다.
    # 학과 공지는 질문에 학과명이 명시된 경우에만 학과 seed로 좁힌다.
    try:
        result: ToolResult | None = None
        if label == 0:
            from src.tools.graduation_tool import crawl_graduation_info

            result = crawl_graduation_info(question, department=department, top_k=top_k, include_attachments=include_attachments)
        elif label == 1:
            from src.tools.scholarship_tool import crawl_scholarship_info, is_scholarship_info_query
            from src.tools.notice_tool import crawl_notices

            if is_scholarship_info_query(question):
                result = crawl_scholarship_info(question, label=label)
            else:
                result = crawl_notices(question, label=label, department=department, max_pages=max_pages, top_k=top_k, include_attachments=include_attachments)
        elif label == 2:
            from src.tools.calendar_tool import crawl_academic_calendar

            result = crawl_academic_calendar(question, top_k=top_k)
        elif label == 3:
            from src.tools.menu_tool import crawl_cafeteria_menu

            result = crawl_cafeteria_menu(question)
        elif label == 4:
            from src.tools.bus_tool import crawl_bus_info

            result = crawl_bus_info(question, top_k=top_k)
        # Live tools are the primary source. If the live lookup failed or found
        # no exact value, continue to the stored fallback layers instead of
        # returning a low-confidence explanatory item immediately.
        if result and result.success and result.items and not _is_link_only_notice_fallback(result):
            return result
        if _is_public_bus_lookup_result(result):
            return result
        if (
            result
            and label == 2
            and result.error
            and result.items
            and any(getattr(item, "content_kind", None) == "calendar_fallback" for item in result.items)
        ):
            return result
        if _should_keep_strict_menu_failure(result):
            return result
        if use_corpus_fallback:
            corpus = get_corpus_result(question, label, department)
            if corpus is not None and corpus.items:
                if result and result.error:
                    corpus.debug_info["live_tool_error"] = result.error
                return corpus
        if use_snapshot_fallback:
            snapshot = get_snapshot_result(question, label, department)
            if snapshot is not None and snapshot.items:
                if result and result.error:
                    snapshot.debug_info["live_tool_error"] = result.error
                return snapshot
        return result
    except Exception as exc:
        if use_corpus_fallback:
            corpus = get_corpus_result(question, label, department)
            if corpus is not None and corpus.items:
                corpus.debug_info["live_tool_exception"] = str(exc)
                return corpus
        if use_snapshot_fallback:
            snapshot = get_snapshot_result(question, label, department)
            if snapshot is not None and snapshot.items:
                snapshot.debug_info["live_tool_exception"] = str(exc)
                return snapshot
        return tool_result_from_error("tool_router", label, question, str(exc))
    return None
