from __future__ import annotations

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Any

SEOUL_TZ = ZoneInfo("Asia/Seoul")
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
WEEKDAY_ALIASES = {
    "월요일": "월", "월": "월",
    "화요일": "화", "화": "화",
    "수요일": "수", "수": "수",
    "목요일": "목", "목": "목",
    "금요일": "금", "금": "금",
    "토요일": "토", "토": "토",
    "일요일": "일", "일": "일",
}
_EXPLICIT_PATTERNS = [
    re.compile(r"(20\d{2})[-.](\d{1,2})[-.](\d{1,2})"),
    re.compile(r"(20\d{2})\s*년\s*(\d{1,2})\s*월\s*(\d{1,2})\s*일"),
]
_MONTH_DAY_PATTERNS = [
    re.compile(r"(?<!\d)(\d{1,2})\s*월\s*(\d{1,2})\s*일"),
    re.compile(r"(?<!\d)(\d{1,2})\s*[./]\s*(\d{1,2})(?!\d)"),
]


def seoul_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(SEOUL_TZ)
    if now.tzinfo is None:
        return now.replace(tzinfo=SEOUL_TZ)
    return now.astimezone(SEOUL_TZ)


def _pack(
    dt: datetime,
    source: str,
    *,
    is_relative: bool,
    base: datetime | None = None,
    original_expression: str | None = None,
) -> dict[str, Any]:
    target = dt.strftime("%Y-%m-%d")
    today = (base or seoul_now()).strftime("%Y-%m-%d")
    expr = original_expression or None
    return {
        "target_date": target,
        "weekday": WEEKDAYS[dt.weekday()],
        "date_source": source,
        "is_relative": is_relative,
        "today": today,
        "original_expression": expr,
        "resolved_text": f"{expr or '질문 날짜'} 기준 날짜는 {target}({WEEKDAYS[dt.weekday()]})입니다.",
    }


def _weekday_from_query(q: str) -> tuple[str | None, str | None]:
    # Long aliases first so "월요일" does not get consumed as "월".
    for alias, short in sorted(WEEKDAY_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        if len(alias) > 1 and alias in q:
            return short, alias

    # Single-character weekday aliases are common Korean syllables (e.g. 수 in
    # 수업/수강/보충수업). Do not match them inside normal words. Support only
    # explicit short forms such as "이번주금", "다음주월", or standalone "금".
    m = re.search(r"(이번주|다음주|차주)([월화수목금토일])(?:요일)?", q)
    if m:
        return m.group(2), m.group(2)
    m = re.search(r"(?<![가-힣])([월화수목금토일])(?![가-힣])", q)
    if m:
        return m.group(1), m.group(1)
    return None, None


def parse_relative_date(query: str, now: datetime | None = None) -> dict[str, Any]:
    """Resolve Korean relative/explicit dates in Asia/Seoul.

    Returns a stable dict even when no date is present. LLMs should consume this
    result instead of recalculating dates from natural language.
    """
    base = seoul_now(now)
    q = re.sub(r"\s+", "", query or "")
    for pattern in _EXPLICIT_PATTERNS:
        m = pattern.search(q)
        if m:
            try:
                dt = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=SEOUL_TZ)
                expr = f"{int(m.group(1))}년 {int(m.group(2))}월 {int(m.group(3))}일"
                return _pack(dt, "explicit_date", is_relative=False, base=base, original_expression=expr)
            except ValueError:
                break
    for pattern in _MONTH_DAY_PATTERNS:
        m = pattern.search(q)
        if m:
            try:
                dt = datetime(base.year, int(m.group(1)), int(m.group(2)), tzinfo=SEOUL_TZ)
                expr = f"{int(m.group(1))}월 {int(m.group(2))}일"
                return _pack(dt, "explicit_month_day", is_relative=False, base=base, original_expression=expr)
            except ValueError:
                break

    if "모레" in q:
        return _pack(base + timedelta(days=2), "relative_day_after_tomorrow", is_relative=True, base=base, original_expression="모레")
    if "내일" in q:
        return _pack(base + timedelta(days=1), "relative_tomorrow", is_relative=True, base=base, original_expression="내일")
    if "어제" in q or "전날" in q:
        return _pack(base - timedelta(days=1), "relative_yesterday", is_relative=True, base=base, original_expression="어제" if "어제" in q else "전날")
    if "오늘" in q or "금일" in q:
        return _pack(base, "relative_today", is_relative=True, base=base, original_expression="오늘" if "오늘" in q else "금일")

    weekday, alias = _weekday_from_query(q)
    if weekday:
        target_idx = WEEKDAYS.index(weekday)
        monday = base - timedelta(days=base.weekday())
        if "다음주" in q or "차주" in q:
            target = monday + timedelta(days=7 + target_idx)
            return _pack(target, f"next_week_{weekday}", is_relative=True, base=base, original_expression=f"다음 주 {alias or weekday}")
        if "이번주" in q:
            target = monday + timedelta(days=target_idx)
            return _pack(target, f"this_week_{weekday}", is_relative=True, base=base, original_expression=f"이번 주 {alias or weekday}")
        # Bare weekday: choose the nearest upcoming occurrence in Seoul time.
        delta = (target_idx - base.weekday()) % 7
        target = base + timedelta(days=delta)
        return _pack(target, f"weekday_{weekday}_upcoming", is_relative=True, base=base, original_expression=alias or weekday)

    if "다음주" in q or "차주" in q:
        monday = base - timedelta(days=base.weekday())
        target = monday + timedelta(days=7)
        return _pack(target, "next_week_start", is_relative=True, base=base, original_expression="다음 주")
    if "이번주" in q:
        # A week range is wider than the current tool schema. Use today as the
        # representative date instead of leaving the date unset and accidentally
        # relying on whatever date the source page defaults to.
        return _pack(base, "this_week_reference_today", is_relative=True, base=base, original_expression="이번 주")

    return {"target_date": None, "weekday": None, "date_source": None, "is_relative": False, "today": base.strftime("%Y-%m-%d"), "original_expression": None, "resolved_text": None}
