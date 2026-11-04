from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from src.query_time import parse_relative_date
from src.tool_types import ToolResult, ToolResultItem, tool_result_from_error
from src.tools.common import compact, dedupe_items, fetch_html_text, load_source_config, query_terms, score_text, seeds_for_label

DATE_TOKEN_RE = re.compile(r"(?P<date>\d{2}\.\d{2}\([^)]+\)(?:\s*~\s*\d{2}\.\d{2}\([^)]+\))?)")
MONTH_LABEL_RE = re.compile(r"\b\d{2}월(?:\s+[A-Za-z]+)?\b")
ACADEMIC_YEAR_RE = re.compile(r"(20\d{2})\s*학년도")
CALENDAR_EVENTS: dict[str, list[str]] = {
    "수강신청": ["수강신청", "수강 신청"],
    "수강정정": ["수강정정", "수강 정정", "정정기간", "확인및변경", "확인 및 변경", "수강신청 확인 및 변경"],
    "수강취소": ["수강취소", "수강 취소", "수강신청취소", "수강신청 취소", "수강철회", "수강 철회", "철회기간", "철회 기간"],
    "중간고사": ["중간고사", "중간시험"],
    "기말고사": ["기말고사", "기말시험"],
    "시험기간": ["시험기간", "시험 기간"],
    "개강": ["개강", "개강일"],
    "종강": ["종강", "종강일", "학기종료", "수업종료", "하기방학", "동기방학"],
    "방학": ["방학", "방학시작", "방학 시작", "방학시작일", "방학 시작일", "하기방학", "하계방학", "여름방학", "동기방학", "동계방학", "겨울방학"],
    "휴학": ["휴학", "휴학 신청"],
    "복학": ["복학", "복학 신청"],
    "등록금": ["등록금", "등록 기간", "납부 기간", "등록금 납부"],
    "성적조회": ["성적조회", "성적 조회", "성적확인", "성적 확인", "성적 열람", "성적 발표", "성적발표", "성적확인기간", "성적 확인 기간"],
    "성적이의신청": ["성적이의신청", "성적 이의신청", "성적정정", "성적 정정", "성적정정기간", "성적 정정 기간"],
    "계절학기": ["계절학기", "계절수업"],
    "졸업식": ["졸업식", "학위수여식"],
    "입학식": ["입학식"],
    "보충수업": [
        "보충수업", "보충 수업", "보충강의", "보충 강의", "보강", "보강기간",
        "수업결손보충강의", "수업결손 보충강의", "정기휴업일", "정기휴업일 수업결손 보충강의",
    ],
    "공휴일": ["공휴일", "휴일"],
}
CALENDAR_HINTS = sorted({alias for aliases in CALENDAR_EVENTS.values() for alias in aliases} | {"학사일정", "방학", "논문"})


def _compact_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def extract_calendar_event(query: str) -> dict[str, Any]:
    q = _compact_key(query)
    # Highly specific modifiers must win over the generic 수강신청 token.
    if "수강" in q and any(x in q for x in ["정정", "변경", "확인및변경"]):
        return {"target_event": "수강정정", "aliases": CALENDAR_EVENTS["수강정정"], "matched_alias": "정정/변경"}
    if "수강" in q and any(x in q for x in ["취소", "철회"]):
        return {"target_event": "수강취소", "aliases": CALENDAR_EVENTS["수강취소"], "matched_alias": "취소/철회"}
    if "성적" in q and any(x in q for x in ["정정", "이의신청", "이의"]):
        return {"target_event": "성적이의신청", "aliases": CALENDAR_EVENTS["성적이의신청"], "matched_alias": "정정/이의신청"}
    if "성적" in q and any(x in q for x in ["확인", "조회", "열람", "발표"]):
        return {"target_event": "성적조회", "aliases": CALENDAR_EVENTS["성적조회"], "matched_alias": "성적확인/조회"}
    if "공휴일" in q or "휴일" in q:
        return {"target_event": "공휴일", "aliases": CALENDAR_EVENTS["공휴일"], "matched_alias": "공휴일"}
    matches: list[tuple[str, str]] = []
    for event, aliases in CALENDAR_EVENTS.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if _compact_key(alias) in q:
                matches.append((event, alias))
                break
    if not matches:
        return {"target_event": None, "aliases": [], "matched_alias": None}
    event, alias = sorted(matches, key=lambda x: (len(_compact_key(x[1])), len(x[0])), reverse=True)[0]
    return {"target_event": event, "aliases": CALENDAR_EVENTS[event], "matched_alias": alias}


def _requested_semester(query: str) -> int | None:
    q = _compact_key(query)
    if any(token in q for token in ("1학기", "일학기", "firstsemester", "springsemester")):
        return 1
    if any(token in q for token in ("2학기", "이학기", "secondsemester", "fallsemester")):
        return 2
    if any(token in q for token in ("여름방학", "하계방학", "하기방학")):
        return 1
    if any(token in q for token in ("겨울방학", "동계방학", "동기방학")):
        return 2
    today = parse_relative_date("").get("today")
    try:
        current_month = date.fromisoformat(str(today)).month
    except Exception:
        current_month = date.today().month
    current_semester = 1 if 1 <= current_month <= 6 else 2
    if any(token in q for token in ("이번학기", "현재학기", "이번semester", "currentsemester", "학기중", "학기중주요")):
        return current_semester
    if any(token in q for token in ("다음학기", "차기학기", "nextsemester")):
        return 2 if current_semester == 1 else 1
    return None


def _requested_academic_year(query: str) -> int | None:
    match = ACADEMIC_YEAR_RE.search(query or "")
    return int(match.group(1)) if match else None


def _event_academic_year(event: dict[str, str]) -> int | None:
    match = ACADEMIC_YEAR_RE.search(event.get("event", "") or "")
    return int(match.group(1)) if match else None


def _prefers_current_or_future_event(query: str) -> bool:
    q = _compact_key(query)
    if any(token in q for token in ("지난", "과거", "작년", "전년도", "이전학기")):
        return False
    # "이번 학기 개강일"처럼 이미 지난 현재 학기 일정도 사용자가
    # 물어볼 수 있다. Future-only 필터는 명확한 상대 날짜/다음 학기
    # 질문에만 적용해 현재 학기 공식 일정을 과도하게 버리지 않는다.
    return any(token in q for token in ("다음학기", "차기학기", "오늘", "내일", "이번주", "다음주", "차주"))


def _event_date_span(event: dict[str, str], reference: date) -> tuple[date, date] | None:
    # Calendar events are rendered as MM.DD or MM.DD ~ MM.DD. Use `reference`
    # to place the date in a concrete year, including Dec-Jan ranges.
    pairs = re.findall(r"(\d{2})\.(\d{2})", event.get("date", "") or "")
    if not pairs:
        return None
    start_month, start_day = int(pairs[0][0]), int(pairs[0][1])
    end_month, end_day = int(pairs[-1][0]), int(pairs[-1][1])
    start_year = reference.year
    end_year = reference.year
    if start_month > end_month:
        if reference.month <= end_month:
            start_year = reference.year - 1
            end_year = reference.year
        else:
            start_year = reference.year
            end_year = reference.year + 1
    try:
        return date(start_year, start_month, start_day), date(end_year, end_month, end_day)
    except ValueError:
        return None


def _event_end_date_this_year(event: dict[str, str], today: date) -> date | None:
    span = _event_date_span(event, today)
    return span[1] if span else None


def _is_past_event_for_current_query(event: dict[str, str], today: date) -> bool:
    event_end = _event_end_date_this_year(event, today)
    return bool(event_end and event_end < today)


def _is_broad_calendar_query(query: str) -> bool:
    q = _compact_key(query)
    broad_terms = ("학사일정", "전체일정", "학기일정", "오늘학사일정", "주요일정", "일정정리", "학년도학사일정")
    return any(term in q for term in broad_terms) and not extract_calendar_event(query)["target_event"]


def _event_month(event: dict[str, str]) -> int | None:
    match = re.match(r"(\d{2})\.", event.get("date", "") or "")
    return int(match.group(1)) if match else None


def _event_sort_key(event: dict[str, str]) -> tuple[int, int]:
    match = re.match(r"(\d{2})\.(\d{2})", event.get("date", "") or "")
    if not match:
        return (99, 99)
    return (int(match.group(1)), int(match.group(2)))


def _event_semester_guess(event: dict[str, str]) -> int | None:
    event_text = _compact_key(event.get("event", ""))
    if "제1학기" in event_text or "1학기" in event_text:
        return 1
    if "제2학기" in event_text or "2학기" in event_text:
        return 2
    month = _event_month(event)
    if month is None:
        return None
    return 1 if 1 <= month <= 6 else 2


def _semester_filtered_events(events: list[dict[str, str]], semester: int | None, *, broad_summary: bool = False) -> list[dict[str, str]]:
    if semester is None:
        return events
    if broad_summary:
        months = {1, 2, 3, 4, 5, 6} if semester == 1 else {7, 8, 9, 10, 11, 12}
        opposite = ("제2학기", "2학기") if semester == 1 else ("제1학기", "1학기")
        return sorted([e for e in events if (_event_month(e) or 0) in months and not any(t in e.get("event", "") for t in opposite)], key=_event_sort_key)
    return [event for event in events if _event_semester_guess(event) == semester]


def _clean_event_name(text: str) -> str:
    text = MONTH_LABEL_RE.sub(" ", text or "")
    return re.sub(r"\s+", " ", text).strip(" -\t\n")


def _extract_calendar_events(text: str) -> list[dict[str, str]]:
    matches = list(DATE_TOKEN_RE.finditer(text or ""))
    events: list[dict[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        event = _clean_event_name(text[start:end])
        if not event or len(event) < 2 or event in {"검색", "전체"}:
            continue
        events.append({"date": match.group("date"), "event": event, "text": f"{match.group('date')} {event}"})
    return events


def _date_matches(event: dict[str, str], target_date: str | None) -> bool:
    if not target_date:
        return True
    try:
        target = date.fromisoformat(target_date)
    except Exception:
        return True
    span = _event_date_span(event, target)
    if not span:
        return False
    start, end = span
    return start <= target <= end


def _date_window_from_query(date_info: dict[str, Any]) -> tuple[date, date] | None:
    source = str(date_info.get("date_source") or "")
    if source not in {"this_week_reference_today", "next_week_start"}:
        return None
    try:
        start = date.fromisoformat(str(date_info.get("target_date")))
    except Exception:
        return None
    return start, start + timedelta(days=6)


def _date_window_matches(event: dict[str, str], window: tuple[date, date] | None) -> bool:
    if not window:
        return True
    start, end = window
    span = _event_date_span(event, start)
    if not span:
        return False
    event_start, event_end = span
    return event_start <= end and event_end >= start


def _matches_target_event(event: dict[str, str], target_event: str | None) -> tuple[bool, str | None]:
    if not target_event:
        return True, None
    target = _compact_key(event.get("event", ""))
    if target_event == "공휴일":
        holiday_terms = (
            "신정", "설날", "삼일절", "3.1절", "대체공휴일", "어린이날", "부처님오신날",
            "개교기념일", "지방선거일", "현충일", "광복절", "추석", "개천절", "한글날", "기독탄신일",
        )
        for alias in holiday_terms:
            if _compact_key(alias) in target:
                return True, alias
        return False, None
    for alias in CALENDAR_EVENTS.get(target_event, []):
        if _compact_key(alias) in target:
            return True, alias
    return False, None


def _event_score(query: str, event: dict[str, str], target_event: str | None, source_title: str = "") -> float:
    event_text = _compact_key(event.get("event", ""))
    score = 0.0
    matched, _alias = _matches_target_event(event, target_event)
    if target_event:
        if not matched:
            return -50.0
        score += 25.0
    terms = [_compact_key(t) for t in query_terms(query)]
    for term in terms:
        if term and term in _compact_key(event.get("text", "")):
            score += 2.5
    requested_semester = _requested_semester(query)
    if requested_semester is not None:
        event_semester = _event_semester_guess(event)
        if event_semester == requested_semester:
            score += 8.0
        elif event_semester is not None:
            score -= 8.0
    if "기간" in _compact_key(query) and "~" in event.get("date", ""):
        score += 1.0
    if "예비" not in _compact_key(query) and "예비수강신청" in event_text:
        score -= 4.0
    if target_event == "성적조회" and _requested_semester(query) is None:
        today_value = parse_relative_date("").get("today")
        try:
            today = date.fromisoformat(str(today_value))
        except Exception:
            today = date.today()
        event_end = _event_end_date_this_year(event, today)
        if event_end is not None:
            score += 6.0 if event_end >= today else -6.0
    if score <= 0:
        score = score_text(query, content=event.get("text", ""), source_title=source_title)
    return score


def _unsupported_specific_calendar_query(query: str) -> str | None:
    q = _compact_key(query)
    if "졸업식" in q or "학위수여식" in q:
        return None
    if "졸업" in q and "신청" in q:
        return "graduation_application_period"
    return None


def _build_summary_item(events: list[dict[str, str]], seed: dict, semester: int | None) -> ToolResultItem | None:
    filtered = _semester_filtered_events(events, semester, broad_summary=True)
    if not filtered:
        return None
    selected = filtered[:80 if semester else 120]
    content = "\n".join(event["text"] for event in selected)
    label = f"{semester}학기 학사일정" if semester else "전체 학사일정"
    return ToolResultItem(
        title=label,
        url=seed.get("url", ""),
        source_title=seed.get("title"),
        content_kind="calendar_summary",
        date=selected[0].get("date"),
        snippet=compact(content, 900),
        content=compact(content, 3500),
        score=50.0,
        confidence="medium",
        match_type="calendar_summary",
    )


def _fallback_item(seed: dict | None, target_event: str | None, reason: str) -> ToolResultItem:
    title = f"{target_event} 학사일정 확인 필요" if target_event else "학사일정 확인 필요"
    if "target event" in reason:
        reason_ko = "질문한 학사일정 항목은 도구 결과에서 확인되지 않았습니다."
    elif "target date" in reason:
        reason_ko = "질문한 날짜와 일치하는 학사일정은 도구 결과에서 확인되지 않았습니다."
    else:
        reason_ko = "질문과 정확히 일치하는 학사일정은 도구 결과에서 확인되지 않았습니다."
    text = reason_ko + " 질문한 일정과 다른 학사일정 날짜를 대신 답하지 않습니다. 공식 학사일정 페이지에서 확인이 필요합니다."
    return ToolResultItem(
        title=title,
        url=(seed or {}).get("url", "https://plus.cnu.ac.kr/_prog/academic_calendar/"),
        source_title=(seed or {}).get("title", "충남대학교 학사일정"),
        content_kind="calendar_fallback",
        snippet=text,
        content=text,
        score=0.0,
        confidence="low",
        match_type="no_exact_match",
        filter_reason=reason,
    )


def _vacation_source_matches_semester(raw_event: str, requested_semester: int | None) -> bool:
    if requested_semester is None:
        return True
    raw = _compact_key(raw_event)
    if requested_semester == 1:
        return any(term in raw for term in ("하기방학", "하계방학", "여름방학"))
    if requested_semester == 2:
        return any(term in raw for term in ("동기방학", "동계방학", "겨울방학"))
    return True


def _display_event(event: dict[str, str], target_event: str | None, requested_semester: int | None) -> tuple[str, str]:
    raw_event = event.get("event", "")
    raw_text = event.get("text", "")
    if target_event == "방학" and "방학" in raw_event:
        display_name = "겨울방학" if requested_semester == 2 else "여름방학" if requested_semester == 1 else "방학"
        if raw_event != display_name:
            suffix = f" (학사일정 원문: {raw_event})" if _vacation_source_matches_semester(raw_event, requested_semester) else ""
            return display_name, f"{event.get('date', '')} {display_name}{suffix}".strip()
    if target_event == "종강" and "방학" in raw_event:
        display_name = "종강/방학 시작"
        suffix = f" (학사일정 원문: {raw_event})" if _vacation_source_matches_semester(raw_event, requested_semester) else ""
        return display_name, f"{event.get('date', '')} {display_name}{suffix}".strip()
    return raw_event, raw_text


def crawl_academic_calendar(query: str, top_k: int = 5) -> ToolResult:
    tool_name = "calendar_tool"
    try:
        config = load_source_config()
        seed_list = list(seeds_for_label(2, config))
        first_seed: dict | None = seed_list[0] if seed_list else None
        requested_semester = _requested_semester(query)
        event_info = extract_calendar_event(query)
        target_event = event_info["target_event"]
        unsupported_reason = _unsupported_specific_calendar_query(query)
        if unsupported_reason:
            reason = "target event not found in academic calendar results"
            return ToolResult(
                tool_name=tool_name,
                label=2,
                query=query,
                success=False,
                items=[_fallback_item(first_seed, target_event, reason)],
                error=reason,
                debug_info={
                    "target_event": target_event,
                    "matched_alias": event_info.get("matched_alias"),
                    "unsupported_specific_calendar_query": unsupported_reason,
                    "requested_semester": requested_semester,
                },
            )
        date_info = parse_relative_date(query)
        try:
            today_for_filter = date.fromisoformat(str(date_info.get("today")))
        except Exception:
            today_for_filter = date.today()
        current_or_future_only = _prefers_current_or_future_event(query) and not date_info.get("target_date")
        requested_academic_year = _requested_academic_year(query)
        broad_calendar_query = _is_broad_calendar_query(query)
        date_window = _date_window_from_query(date_info)
        items: list[ToolResultItem] = []
        rejected_events: list[str] = []
        matched_events: list[str] = []
        for seed in seed_list:
            title, text, error, used_cache, _ = fetch_html_text(seed.get("url", ""))
            if not text:
                continue
            events = _extract_calendar_events(text)
            if not events:
                continue
            if broad_calendar_query and not date_info.get("target_date"):
                summary = _build_summary_item(events, seed, requested_semester)
                if summary:
                    items.append(summary)
                continue
            for event in events:
                if requested_semester is not None and _event_semester_guess(event) != requested_semester:
                    rejected_events.append(event["text"])
                    continue
                event_academic_year = _event_academic_year(event)
                if requested_academic_year is not None and event_academic_year is not None and event_academic_year != requested_academic_year:
                    rejected_events.append(event["text"] + " [academic_year_mismatch]")
                    continue
                if date_window is not None and not _date_window_matches(event, date_window):
                    rejected_events.append(event["text"])
                    continue
                if date_window is None and date_info.get("target_date") and not _date_matches(event, date_info.get("target_date")):
                    rejected_events.append(event["text"])
                    continue
                matched_target, _alias = _matches_target_event(event, target_event)
                if target_event and not matched_target:
                    rejected_events.append(event["text"])
                    continue
                if target_event and current_or_future_only and _is_past_event_for_current_query(event, today_for_filter):
                    rejected_events.append(event["text"] + " [past_event_for_current_query]")
                    continue
                s = _event_score(query, event, target_event, source_title=seed.get("title", ""))
                if s <= 0 and not target_event:
                    continue
                matched_events.append(event["text"])
                display_title, display_text = _display_event(event, target_event, requested_semester)
                items.append(ToolResultItem(
                    title=compact(display_title, 140),
                    url=seed.get("url", ""),
                    source_title=seed.get("title"),
                    content_kind="calendar_event",
                    date=event["date"],
                    snippet=compact(display_text, 500),
                    content=compact(display_text, 1000),
                    score=s,
                    confidence="high" if target_event else "medium",
                    match_type="exact_event" if target_event else "related_event",
                ))
        debug_info = {
            "target_event": target_event,
            "matched_alias": event_info.get("matched_alias"),
            "matched_events": matched_events[:20],
            "rejected_events": rejected_events[:30],
            "target_date": date_info.get("target_date"),
            "target_date_window": [d.isoformat() for d in date_window] if date_window else None,
            "weekday": date_info.get("weekday"),
            "date_source": date_info.get("date_source"),
            "requested_semester": requested_semester,
            "requested_academic_year": requested_academic_year,
            "current_or_future_only": current_or_future_only,
        }
        if target_event == "공휴일" and items:
            selected_holidays = sorted(items, key=lambda item: _event_sort_key({"date": item.date or "", "event": item.title or ""}))[:12]
            content = "\n".join(f"{item.date} {item.title}".strip() for item in selected_holidays)
            title_prefix = f"{requested_semester}학기 " if requested_semester else ""
            summary = ToolResultItem(
                title=f"{title_prefix}공휴일/휴일 학사일정",
                url=selected_holidays[0].url,
                source_title=selected_holidays[0].source_title,
                content_kind="calendar_summary",
                date=selected_holidays[0].date,
                snippet=compact(content, 700),
                content=compact(content, 1800),
                score=60.0,
                confidence="high",
                match_type="calendar_summary",
            )
            debug_info["holiday_event_count"] = len(items)
            return ToolResult(tool_name=tool_name, label=2, query=query, success=True, items=[summary], debug_info=debug_info)
        ranked = dedupe_items(items)[:top_k]
        if ranked:
            return ToolResult(tool_name=tool_name, label=2, query=query, success=True, items=ranked, debug_info=debug_info)
        reason = "target event not found in academic calendar results" if target_event else "target date not found in academic calendar results"
        return ToolResult(tool_name=tool_name, label=2, query=query, success=False, items=[_fallback_item(first_seed, target_event, reason)], error=reason, debug_info=debug_info)
    except Exception as exc:
        return tool_result_from_error(tool_name, 2, query, str(exc))
