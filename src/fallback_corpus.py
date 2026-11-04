from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from src.department_match import canonical_department, extract_department
from src.query_time import parse_relative_date
from src.tool_types import ToolResult, ToolResultItem
from src.tools.common import compact, env_int, query_terms, score_text

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORPUS_PATH = ROOT / "data" / "fallback_corpus.json"
CORPUS_VERSION = 1


def _corpus_path() -> Path:
    raw = os.getenv("CNU_FALLBACK_CORPUS_PATH", "").strip()
    return Path(raw) if raw else DEFAULT_CORPUS_PATH


def _compact_key(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "").lower()


DATE_RE = re.compile(r"(?<!\d)((?:20)?\d{2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)")
DATE_SENSITIVE_SOURCES = {
    "explicit_date",
    "relative_today",
    "relative_tomorrow",
    "relative_day_after_tomorrow",
    "this_week_reference_today",
    "next_week_start",
}
PUBLIC_TRANSPORT_TERMS = (
    "대중교통", "시내버스", "일반버스", "지하철", "도시철도", "대전역", "서대전역",
    "터미널", "복합터미널", "유성온천역", "정부청사", "학교 오는", "학교가는",
    "학교까지", "학교로", "충남대", "충남대학교", "충남대로", "충남대학교로",
    "오는 방법", "가는 방법", "어떻게 가", "가려면",
)
PUBLIC_TRANSPORT_KNOWN_ORIGINS = (
    "유성온천역", "유성온천", "대전역", "서대전역", "복합터미널", "유성금호고속",
    "유성시외버스", "서부시외버스", "정부청사고속", "정부청사", "목척교", "장대네거리",
)
PUBLIC_TRANSPORT_REALTIME_TERMS = (
    "도착", "도착정보", "실시간", "몇분", "몇시", "언제와", "언제도착", "대기",
)
NOTICE_TOPIC_TERMS = (
    "졸업시험", "졸업논문", "졸업작품", "졸업프로젝트", "장학", "장학금", "국가장학",
    "국가근로", "근로장학", "수강신청", "수강정정", "수강취소", "취업", "채용",
    "기숙사", "생활관", "입사", "등록금", "납부", "도서관", "휴관", "학사공지",
    "학사", "세미나", "특강", "설명회", "모집", "신청",
)


def _date_key(value: str | None) -> tuple[int, int, int]:
    match = DATE_RE.search(value or "")
    if not match:
        return (0, 0, 0)
    year = int(match.group(1))
    if year < 100:
        year += 2000
    month = int(match.group(2))
    day = int(match.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return (0, 0, 0)
    return (year, month, day)


def _query_target_date(query: str) -> tuple[str | None, str | None]:
    info = parse_relative_date(query)
    return info.get("target_date"), info.get("date_source")


def _entry_date_matches_query(entry: dict[str, Any], query: str, label: int) -> bool:
    target_date, source = _query_target_date(query)
    if not target_date:
        return True
    if label == 3:
        return str(entry.get("date") or "") == target_date
    # For academic calendar, only exact day questions should block corpus
    # fallback. Broad "이번 주" queries are better handled by the live tool.
    if label == 2 and source in DATE_SENSITIVE_SOURCES:
        try:
            _, month, day = target_date.split("-")
        except ValueError:
            return True
        compact_date = _compact_key(str(entry.get("date") or ""))
        return f"{int(month):02d}.{int(day):02d}" in compact_date or f"{int(month):02d}-{int(day):02d}" in compact_date
    return True


def _asks_public_transport(query: str) -> bool:
    q = _compact_key(query)
    return any(_compact_key(term) in q for term in PUBLIC_TRANSPORT_TERMS)


def _asks_realtime_public_transport(query: str) -> bool:
    q = _compact_key(query)
    return any(_compact_key(term) in q for term in PUBLIC_TRANSPORT_REALTIME_TERMS)


def _public_transport_fallback_allowed(query: str) -> bool:
    q = _compact_key(query)
    if _asks_realtime_public_transport(query):
        return False
    return True


def _notice_topic_terms(query: str) -> list[str]:
    q = _compact_key(query)
    return [_compact_key(term) for term in NOTICE_TOPIC_TERMS if _compact_key(term) in q]


def _load_corpus() -> dict[str, Any]:
    path = _corpus_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict) or data.get("version") != CORPUS_VERSION:
        return {}
    return data


def _entry_department(entry: dict[str, Any]) -> str | None:
    raw = entry.get("department")
    return canonical_department(str(raw)) if raw else None


def _entry_text(entry: dict[str, Any]) -> str:
    return "\n".join(
        str(entry.get(key) or "")
        for key in ("title", "source_title", "snippet", "content", "category", "kind", "department")
    )


def _entry_score(entry: dict[str, Any], query: str, label: int, department: str | None) -> float:
    title = str(entry.get("title") or "")
    content = f"{entry.get('snippet') or ''}\n{entry.get('content') or ''}"
    source_title = str(entry.get("source_title") or entry.get("category") or "")
    score = score_text(query, title=title, content=content, source_title=source_title)
    entry_dept = _entry_department(entry)
    if department and entry_dept == department:
        score += 25.0
    elif department and entry_dept and entry_dept != department:
        score -= 30.0
    if label == 1 and any(term in _compact_key(query) for term in ("최근", "최신", "새글", "새공지")):
        y, m, d = _date_key(str(entry.get("date") or ""))
        score += (y * 10000 + m * 100 + d) / 1_000_000.0
    entry_compact = _compact_key(_entry_text(entry))
    query_compact = _compact_key(query)
    title_url_compact = _compact_key(f"{entry.get('title') or ''} {entry.get('url') or ''} {entry.get('source_title') or ''}")
    if label == 0:
        if any(term in query_compact for term in ("졸업요건", "졸업학점", "졸업기준")):
            if any(term in title_url_compact for term in ("졸업요건", "졸업학점", "졸업기준", "requirements.do", "졸업이수학점")):
                score += 80.0
            elif any(term in entry_compact for term in ("졸업요건", "졸업학점", "졸업기준", "졸업이수학점")):
                score += 25.0
            if "졸업논문제출" in entry_compact or "졸업논문 제출" in _entry_text(entry):
                score -= 35.0
        elif any(term in entry_compact for term in ("졸업요건", "졸업학점", "졸업논문", "졸업시험", "졸업인증")):
            score += 8.0
    if label == 2:
        calendar_targets = [
            (("종강", "수업종료", "강의종료"), ("종강", "수업종료", "방학시작", "하기방학")),
            (("방학",), ("방학", "하기방학", "동기방학")),
            (("수강신청", "수강 신청"), ("수강신청", "예비수강신청")),
            (("시험", "기말"), ("시험", "기말")),
            (("등록금", "등록"), ("등록금", "등록")),
        ]
        for query_terms_group, entry_terms_group in calendar_targets:
            if any(term in query_compact for term in query_terms_group):
                if any(term in title_url_compact for term in entry_terms_group):
                    score += 90.0
                elif any(term in entry_compact for term in entry_terms_group):
                    score += 15.0
                else:
                    score -= 10.0
    if label in {2, 3, 4} and score <= 0:
        score += 1.0
    if not query_terms(query) and label == int(entry.get("label", -1)):
        score += 0.5
    return score


def _passes_department_filter(entry: dict[str, Any], label: int, department: str | None) -> bool:
    if not department:
        return True
    entry_dept = _entry_department(entry)
    if entry_dept == department:
        return True
    # General university graduation/calendar/menu/bus entries can support a
    # department question, but another department's notice must not.
    if label in {0, 2, 3, 4} and entry_dept is None:
        return True
    return False


def _item_from_entry(entry: dict[str, Any], score: float, department: str | None) -> ToolResultItem:
    entry_dept = _entry_department(entry)
    match_type = "exact_department" if department and entry_dept == department else entry.get("match_type")
    if department and entry_dept is None and int(entry.get("label", -1)) == 0:
        match_type = "university_general_fallback"
    return ToolResultItem(
        title=compact(str(entry.get("title") or "공식 근거 자료"), 160),
        url=str(entry.get("url") or ""),
        source_title=str(entry.get("source_title") or entry.get("category") or "공식 근거 자료"),
        content_kind=str(entry.get("content_kind") or entry.get("kind") or "official_context"),
        date=str(entry.get("date") or "") or None,
        snippet=compact(str(entry.get("snippet") or entry.get("content") or ""), 450),
        content=compact(str(entry.get("content") or entry.get("snippet") or ""), 1000),
        attachments=[],
        score=score,
        confidence="medium" if not entry.get("confidence") else str(entry.get("confidence")),
        match_type=match_type or ("related_only" if not department else "exact_department"),
        filter_reason="fallback corpus result",
        metadata={"fallback_corpus": True, "department": entry.get("department"), "kind": entry.get("kind")},
    )


def _dedupe_ranked_entries(candidates: list[tuple[float, dict[str, Any]]]) -> list[tuple[float, dict[str, Any]]]:
    seen: set[tuple[str, tuple[int, int, int], str]] = set()
    out: list[tuple[float, dict[str, Any]]] = []
    for score, entry in candidates:
        title_key = _compact_key(str(entry.get("title") or ""))
        date_key = _date_key(str(entry.get("date") or ""))
        dept_key = _compact_key(str(entry.get("department") or ""))
        url_key = _compact_key(str(entry.get("url") or ""))
        article_match = re.search(r"(?:articleNo|article_no|no)=?(\d+)", str(entry.get("url") or ""), flags=re.I)
        stable_url_key = article_match.group(1) if article_match else url_key
        key = (title_key or stable_url_key, date_key, dept_key)
        if key in seen:
            continue
        seen.add(key)
        out.append((score, entry))
    return out


def _department_notice_homepage_fallback(data: dict[str, Any], query: str, label: int, department: str | None) -> ToolResult | None:
    if label != 1 or not department:
        return None
    homepage = ""
    source_title = "충남대학교 학과 홈페이지"
    for row in data.get("departments") or []:
        if not isinstance(row, dict):
            continue
        if canonical_department(str(row.get("department") or "")) != department:
            continue
        homepage = str(row.get("url") or "").strip()
        source_title = str(row.get("title") or source_title).strip() or source_title
        break
    if not homepage:
        for entry in data.get("entries") or []:
            if not isinstance(entry, dict):
                continue
            if _entry_department(entry) != department:
                continue
            homepage = str(entry.get("url") or "").strip()
            source_title = str(entry.get("source_title") or source_title).strip() or source_title
            if homepage:
                break
    if not homepage:
        return None
    item = ToolResultItem(
        title=f"{department} 공식 홈페이지",
        url=homepage,
        source_title=source_title,
        content_kind="department_homepage",
        snippet="직접 일치하는 공지 게시글은 확인되지 않았지만, 공식 학과 홈페이지에서 공지사항 메뉴를 확인할 수 있습니다.",
        content="공식 학과 홈페이지에서 공지사항, 학사공지, 장학공지 등 세부 메뉴를 확인하세요.",
        score=1.0,
        confidence="low",
        match_type="notice_source_fallback",
        filter_reason="직접 일치하는 공지 게시글이 없어 공식 학과 홈페이지를 반환했습니다.",
        metadata={"fallback_corpus": True, "department": department, "kind": "department_homepage_fallback"},
    )
    return ToolResult(
        tool_name="fallback_corpus",
        label=label,
        query=query,
        success=True,
        items=[item],
        error="직접 일치하는 공지 게시글은 없어 공식 학과 홈페이지를 안내합니다.",
        used_cache=True,
        debug_info={
            "fallback_corpus": True,
            "corpus_path": str(_corpus_path()),
            "corpus_generated_at": data.get("generated_at"),
            "entry_count": data.get("entry_count"),
            "extracted_department": department,
            "homepage_fallback": True,
        },
    )


def _notice_general_fallback(data: dict[str, Any], query: str, label: int, department: str | None) -> ToolResult | None:
    if label != 1:
        return None
    entries = data.get("entries") if isinstance(data, dict) else []
    candidates: list[tuple[float, dict[str, Any]]] = []
    for entry in entries or []:
        if not isinstance(entry, dict) or int(entry.get("label", -1)) != 1:
            continue
        if _entry_department(entry) is not None:
            continue
        if not _entry_date_matches_query(entry, query, label):
            continue
        candidates.append((_entry_score(entry, query, label, None), entry))
    if not candidates:
        for entry in entries or []:
            if not isinstance(entry, dict) or int(entry.get("label", -1)) != 1:
                continue
            if not _entry_date_matches_query(entry, query, label):
                continue
            candidates.append((_entry_score(entry, query, label, None) - 20.0, entry))
    prefer_recent = any(term in _compact_key(query) for term in ("최근", "최신", "새글", "새공지", "공지"))
    candidates.sort(
        key=lambda pair: (
            pair[0],
            _date_key(str(pair[1].get("date") or "")) if prefer_recent else (0, 0, 0),
        ),
        reverse=True,
    )
    candidates = _dedupe_ranked_entries(candidates)
    items = [_item_from_entry(entry, score, None) for score, entry in candidates[: env_int("CNU_TOOL_TOP_K", 3)]]
    if not items:
        items = [
            ToolResultItem(
                title="충남대학교 대표 홈페이지 공지사항",
                url="https://www.cnu.ac.kr/",
                source_title="충남대학교 대표 홈페이지",
                content_kind="notice_general_fallback",
                snippet="질문과 직접 일치하는 학과 공지는 확인되지 않았지만, 충남대학교 대표 홈페이지와 Plus에서 학교 전체 공지사항을 확인할 수 있습니다.",
                content="학과가 명확히 확인되지 않거나 학과별 공지 수집 결과가 없으면 학교 전체 공지사항과 소속 학과 홈페이지를 함께 확인하세요.",
                score=1.0,
                confidence="low",
                match_type="notice_general_fallback",
                filter_reason="직접 일치하는 학과 공지가 없어 학교 전체 공지 확인 경로를 반환했습니다.",
                metadata={"fallback_corpus": True, "department": department, "kind": "notice_general_fallback"},
            )
        ]
    return ToolResult(
        tool_name="fallback_corpus",
        label=label,
        query=query,
        success=True,
        items=items,
        error="직접 일치하는 학과 공지는 확인되지 않아 학교 전체 공지 또는 관련 공지를 안내합니다.",
        used_cache=True,
        debug_info={
            "fallback_corpus": True,
            "corpus_path": str(_corpus_path()),
            "corpus_generated_at": data.get("generated_at"),
            "entry_count": data.get("entry_count"),
            "extracted_department": department,
            "notice_general_fallback": True,
        },
    )


def _graduation_general_fallback(data: dict[str, Any], query: str, label: int, department: str | None) -> ToolResult | None:
    if label != 0:
        return None
    entries = data.get("entries") if isinstance(data, dict) else []
    candidates: list[tuple[float, dict[str, Any]]] = []
    for entry in entries or []:
        if not isinstance(entry, dict) or int(entry.get("label", -1)) != 0:
            continue
        entry_dept = _entry_department(entry)
        if department and entry_dept not in {department, None}:
            continue
        candidates.append((_entry_score(entry, query, label, department), entry))
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    candidates = _dedupe_ranked_entries(candidates)
    items = [_item_from_entry(entry, score, department) for score, entry in candidates[:3]]
    if not items:
        items = [
            ToolResultItem(
                title="충남대학교 졸업이수학점 안내",
                url="https://plus.cnu.ac.kr/html/kr/sub05/sub05_051202.html",
                source_title="충남대학교 Plus",
                content_kind="graduation_general_fallback",
                snippet=(
                    "학과별 세부 졸업요건 근거가 확인되지 않을 때는 졸업이수학점, 전공/교양 이수, "
                    "학과별 졸업논문·시험·작품, 영어능력인정, 통합정보시스템 졸업자가진단을 함께 확인해야 합니다."
                ),
                content=(
                    "졸업요건은 총 졸업학점, 전공필수/전공선택, 교양필수/교양선택, 학과별 졸업논문·시험·작품, "
                    "영어능력인정/졸업인증, 졸업자가진단 미충족 항목을 기준으로 확인하세요."
                ),
                score=1.0,
                confidence="low",
                match_type="graduation_general_fallback",
                filter_reason="학과별 직접 근거가 부족해 학교 공통 졸업요건 확인 방법을 반환했습니다.",
                metadata={"fallback_corpus": True, "department": department, "kind": "graduation_general_fallback"},
            )
        ]
    return ToolResult(
        tool_name="fallback_corpus",
        label=label,
        query=query,
        success=True,
        items=items,
        error="학과별 직접 졸업요건 근거가 부족해 학교 공통 졸업요건 근거를 안내합니다.",
        used_cache=True,
        debug_info={
            "fallback_corpus": True,
            "corpus_path": str(_corpus_path()),
            "corpus_generated_at": data.get("generated_at"),
            "entry_count": data.get("entry_count"),
            "extracted_department": department,
            "graduation_general_fallback": True,
        },
    )


def get_corpus_result(query: str, label: int, department: str | None = None) -> ToolResult | None:
    data = _load_corpus()
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        return None
    department = canonical_department(department or extract_department(query))
    candidates: list[tuple[float, dict[str, Any]]] = []
    related_candidates: list[tuple[float, dict[str, Any]]] = []
    topic_terms = _notice_topic_terms(query) if label == 1 else []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        if int(entry.get("label", -1)) != label:
            continue
        if not _passes_department_filter(entry, label, department):
            continue
        if not _entry_date_matches_query(entry, query, label):
            continue
        if label == 4 and str(entry.get("content_kind") or "") == "public_transport" and not _public_transport_fallback_allowed(query):
            continue
        if label == 4 and _asks_public_transport(query) and str(entry.get("content_kind") or "") != "public_transport":
            continue
        if label == 1:
            if topic_terms and not any(term in _compact_key(_entry_text(entry)) for term in topic_terms):
                related_score = _entry_score(entry, query, label, department) - 20.0
                if related_score > -10.0:
                    related_candidates.append((related_score, entry))
                continue
        score = _entry_score(entry, query, label, department)
        # Generic department notice questions often have few meaningful terms.
        if score <= 0 and label not in {1, 2, 3, 4}:
            continue
        candidates.append((score, entry))
    if not candidates:
        if label == 1 and related_candidates:
            candidates = related_candidates
            fallback_error = "질문한 세부 주제와 직접 일치하는 공지는 없어 같은 범위의 관련 공지를 대신 안내합니다."
        else:
            return (
                _department_notice_homepage_fallback(data, query, label, department)
                or _notice_general_fallback(data, query, label, department)
                or _graduation_general_fallback(data, query, label, department)
            )
    else:
        fallback_error = "저장된 공식 근거 자료에서 검색했습니다."
    prefer_recent = label == 1 and any(term in _compact_key(query) for term in ("최근", "최신", "새글", "새공지", "공지"))
    candidates.sort(
        key=lambda pair: (
            pair[0],
            _date_key(str(pair[1].get("date") or "")) if prefer_recent else (0, 0, 0),
        ),
        reverse=True,
    )
    candidates = _dedupe_ranked_entries(candidates)
    top_k = env_int("CNU_TOOL_TOP_K", 3)
    items = [_item_from_entry(entry, score, department) for score, entry in candidates[:top_k]]
    if not items:
        return None
    return ToolResult(
        tool_name="fallback_corpus",
        label=label,
        query=query,
        success=True,
        items=items,
        error=fallback_error,
        used_cache=True,
        debug_info={
            "fallback_corpus": True,
            "corpus_path": str(_corpus_path()),
            "corpus_generated_at": data.get("generated_at"),
            "entry_count": data.get("entry_count"),
            "extracted_department": department,
        },
    )
