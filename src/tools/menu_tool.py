from __future__ import annotations

from datetime import datetime
from typing import Any

from src.tool_types import ToolResult, ToolResultItem, tool_result_from_error
from src.tools.common import compact, load_source_config
from src.tools.menu_parsers import (
    DORM_URL,
    MOBILE_URL,
    date_to_dot,
    extract_dorm_date_links,
    extract_mobileadmin_date_links,
    parse_dorm_menu,
    parse_menu_query,
    parse_mobileadmin_menu,
    score_menu_item,
)
from src.web_fetcher import fetch_url


FIRST_STUDENT_HALL_STATIC_MENU: list[dict[str, Any]] = [
    {
        "name": "라면&간식",
        "aliases": ["라면", "간식", "ramyun", "snack", "김밥"],
        "menus": [
            "라면: 2,500원",
            "떡만두라면: 3,000원",
            "해장라면: 3,000원",
            "치즈라면: 3,000원",
            "부대라면: 4,000원",
            "김밥: 3,000원",
            "공기밥: 500원",
        ],
        "origins": [
            "쌀: 국내산",
            "배추김치: 배추(국내산), 고춧가루(국내산)",
            "김밥햄: 돼지고기(국산)",
            "런천미트: 돼지고기(외국산), 돈지방(국산)",
            "후랑크: 닭고기, 돼지고기(국산)",
            "참치: 가다랑어(베트남산)",
        ],
    },
    {
        "name": "양식",
        "aliases": ["양식", "western", "돈까스", "스테이크", "파스타", "로제"],
        "menus": [
            "등심왕돈까스: 5,500원",
            "눈꽃치즈돈까스: 6,000원",
            "파채돈까스: 6,000원",
            "돈까스&파스타: 6,500원",
            "닭다리살스테이크: 6,000원",
            "파닭스테이크: 6,500원",
            "베이컨로제파스타: 5,800원",
        ],
        "origins": [
            "쌀: 국내산",
            "닭다리살: 브라질산",
            "장각: 국내산",
            "돈까스: 돼지고기(국내산)",
            "베이컨: 돼지고기(외국산)",
        ],
    },
    {
        "name": "스낵",
        "aliases": ["스낵", "snack", "알밥", "토핑", "컵버터감자칩"],
        "menus": [
            "버터김치별달알밥: 5,600원",
            "버터김치치즈알밥: 6,700원",
            "돼지고기플러스알밥: 6,600원",
            "날치알플러스알밥: 6,600원",
            "치즈 토핑: 1,000원",
            "소불고기 토핑: 2,000원",
            "떡갈비 토핑: 1,000원",
            "감자고로케 토핑: 1,000원",
            "날치알 토핑: 1,000원",
            "구운계란 토핑: 500원",
            "컵버터감자칩: 2,000원",
        ],
        "origins": [],
    },
    {
        "name": "한식",
        "aliases": ["한식", "korean", "비빔밥", "김치찌개", "된장찌개", "국밥", "닭갈비", "제육"],
        "menus": [
            "비빔밥: 7,000원",
            "묵은지김치찌개: 5,800원",
            "부대햄플러스김치찌개: 7,000원",
            "우삼겹된장찌개: 6,600원",
            "별달소고기국밥: 7,000원",
            "뚝배기닭갈비덮밥: 5,600원",
            "뚝배기제육덮밥: 6,500원",
            "치즈 추가: 1,500원",
            "구운계란 2개: 1,000원",
            "공기밥: 500원",
        ],
        "origins": [],
    },
    {
        "name": "일식",
        "aliases": ["일식", "japanese", "우동", "부타동", "카레", "가라아게", "마제소바", "포케", "어묵"],
        "menus": [
            "얼큰순두부우동국밥: 6,500원",
            "매운부타동고기덮밥: 7,500원",
            "부타동고기덮밥: 5,600원",
            "매운부타동: 6,600원",
            "뚝배기매운부타동: 7,500원",
            "고소한카레덮밥: 5,900원",
            "치킨가라아게마요: 6,500원",
            "뚝배기가라아게마요: 6,700원",
            "세곱빼기우동: 6,600원",
            "매운속풀이해장우동: 5,300원",
            "가스오부시생우동: 5,000원",
            "가스오부시생우동+주먹밥: 5,600원",
            "마제소바: 6,000원",
            "마제소바+공기밥: 6,300원",
            "얼큰칼국수+공기밥: 6,300원",
            "1L치킨포케샐러드: 6,800원",
            "½우동+주먹밥+가라아게4p: 7,500원",
            "꼬치어묵2p+생우동: 6,500원",
            "컵가라아게4p: 2,200원",
            "½우동: 3,500원",
            "주먹밥 2개: 1,500원",
            "주먹밥 1개: 1,000원",
        ],
        "origins": [],
    },
    {
        "name": "중식",
        "aliases": ["중식", "chinese", "차돌온면", "온국밥", "비빔면", "냉면", "마라"],
        "menus": [
            "차돌온면: 6,500원",
            "매운차돌온면: 6,500원",
            "온국밥: 6,500원",
            "매운온국밥: 6,500원",
            "비빔면: 5,800원",
            "냉면: 5,800원",
            "마라맛: 500원",
            "공기밥: 500원",
        ],
        "origins": [
            "쌀: 국내산",
            "배추김치: 배추(중국산), 고춧가루(중국산)",
            "소고기: 미국산",
            "돼지고기: 국내산",
        ],
    },
]

COMMON_SNACK_KOREAN_JAPANESE_ORIGINS = [
    "쌀: 국내산",
    "배추김치: 배추(중국산), 고춧가루(중국산)",
    "소고기: 미국산, 호주산",
    "닭고기: 국내산",
    "돼지고기: 국내산",
    "스팸: 돼지고기(외국산)",
    "부대햄: 돼지고기(국산, 미국산)",
    "떡갈비: 돼지고기(국산)",
    "두부: 콩(외국산)",
]

WEEKEND_WEEKDAYS = {"토", "일"}
HOLIDAY_QUERY_TERMS = (
    "공휴일",
    "휴일",
    "신정",
    "설날",
    "삼일절",
    "3.1절",
    "어린이날",
    "부처님오신날",
    "석가탄신일",
    "개교기념일",
    "지방선거일",
    "현충일",
    "광복절",
    "추석",
    "개천절",
    "한글날",
    "성탄절",
    "기독탄신일",
    "대체공휴일",
)
MENU_CLOSED_HOLIDAYS = {
    "2026-01-01": "신정",
    "2026-02-07": "설날",
    "2026-02-17": "설날",
    "2026-03-01": "3.1절",
    "2026-03-02": "대체공휴일",
    "2026-05-01": "노동절",
    "2026-05-05": "어린이날",
    "2026-05-24": "부처님오신날",
    "2026-05-25": "개교기념일/대체공휴일",
    "2026-06-03": "지방선거일",
    "2026-06-06": "현충일",
    "2026-08-15": "광복절",
    "2026-08-17": "대체공휴일",
    "2026-09-25": "추석",
    "2026-10-03": "개천절",
    "2026-10-05": "대체공휴일",
    "2026-10-09": "한글날",
    "2026-12-25": "기독탄신일",
}
FIXED_MENU_CLOSED_HOLIDAYS = {
    "01-01": "신정",
    "03-01": "3.1절",
    "05-05": "어린이날",
    "06-06": "현충일",
    "08-15": "광복절",
    "10-03": "개천절",
    "10-09": "한글날",
    "12-25": "기독탄신일",
}


def _fetch_text(url: str) -> tuple[str, str | None, bool]:
    result = fetch_url(url)
    if not result.text:
        return "", result.error or "empty response", result.from_cache
    return result.text, result.error, result.from_cache


def _source_seed_url(source: str) -> str:
    config = load_source_config()
    for seed in (config.get("category_seeds") or {}).get("3", []):
        url = str(seed.get("url") or "")
        if source == "mobileadmin" and "mobileadmin.cnu.ac.kr/food" in url:
            return url
        if source == "dorm" and "dorm.cnu.ac.kr" in url:
            return url
    return MOBILE_URL if source == "mobileadmin" else DORM_URL


def _build_target_url(source: str, base_url: str, target_date: str | None) -> str:
    if not target_date:
        return base_url
    if source == "mobileadmin":
        return f"{MOBILE_URL}?searchYmd={date_to_dot(target_date)}&searchLang=OCL04.10&searchView=cafeteria&searchCafeteria=OCL03.02"
    if source == "dorm":
        return f"{DORM_URL}?dt={target_date}#tab"
    return base_url


def _is_next_week_menu_query(query_info: dict[str, Any]) -> bool:
    date_source = str(query_info.get("date_source") or "")
    return date_source == "next_week_start" or date_source.startswith("next_week_")


def _next_week_unpublished_item(query_info: dict[str, Any], source: str) -> ToolResultItem:
    target_date = query_info.get("target_date")
    weekday = query_info.get("weekday")
    expr = query_info.get("original_expression") or "다음 주"
    meal_name = {"breakfast": "아침", "lunch": "점심", "dinner": "저녁"}.get(query_info.get("meal"), "식단")
    cafeteria = query_info.get("matched_cafeteria")
    if not cafeteria:
        cafeteria = "생활관 식당" if source == "dorm" else "학생식당"
    date_text = f"{target_date}({weekday})" if target_date and weekday else str(target_date or expr)
    body = (
        f"{expr} {cafeteria} {meal_name}은 공식 식단 페이지에 아직 올라오지 않았습니다. "
        "충남대학교 식단은 보통 다음 주 메뉴를 미리 공개하지 않으므로 해당 주에 다시 확인해 주세요."
    )
    base_url = _source_seed_url(source)
    url = _build_target_url(source, base_url, target_date)
    return ToolResultItem(
        title=f"{date_text} 식단 미공개 안내",
        url=url,
        source_title="충남대학교 식당",
        content_kind="cafeteria_menu_unpublished",
        date=target_date,
        snippet=compact(body, 500),
        content=compact(body, 900),
        score=999.0,
        confidence="high",
        match_type="future_menu_unpublished",
        filter_reason="next week menu not published yet",
        metadata={
            "menu_record": {
                "source": source,
                "date": target_date,
                "weekday": weekday,
                "cafeteria": cafeteria,
                "meal": query_info.get("meal"),
                "status": "unpublished",
            },
            "query_time": {
                k: query_info.get(k)
                for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                if query_info.get(k) is not None
            },
        },
    )


def _compact_key(text: str) -> str:
    return "".join(str(text or "").split()).lower()


def _is_first_student_hall_query(query: str, query_info: dict[str, Any]) -> bool:
    if query_info.get("matched_cafeteria") == "제1학생회관":
        return True
    compact_query = _compact_key(query)
    return any(_compact_key(alias) in compact_query for alias in ("제1학생회관", "1학생회관", "1학"))


def _is_student_hall_scope(query: str, query_info: dict[str, Any]) -> bool:
    if query_info.get("cafeteria_type") == "dorm" or query_info.get("matched_cafeteria") == "생활관 식당":
        return False
    matched = query_info.get("matched_cafeteria")
    if matched in {"제1학생회관", "제2학생회관", "제3학생회관", "제4학생회관", "생활과학대학", "학생식당"}:
        return True
    compact_query = _compact_key(query)
    return any(
        alias in compact_query
        for alias in [
            "학생회관",
            "학생식당",
            "학식",
            "교내식당",
            "1학생회관",
            "2학생회관",
            "3학생회관",
            "4학생회관",
            "1학",
            "2학",
            "3학",
            "4학",
        ]
    )


def _weekday_from_iso(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return ["월", "화", "수", "목", "금", "토", "일"][datetime.strptime(value, "%Y-%m-%d").weekday()]
    except ValueError:
        return None


def _holiday_name_for_date(value: str | None) -> str | None:
    if not value:
        return None
    if value in MENU_CLOSED_HOLIDAYS:
        return MENU_CLOSED_HOLIDAYS[value]
    if len(value) == 10:
        return FIXED_MENU_CLOSED_HOLIDAYS.get(value[5:])
    return None


def _closed_day_reason(query: str, query_info: dict[str, Any]) -> tuple[str | None, str | None]:
    target_date = query_info.get("target_date")
    weekday = query_info.get("weekday") or _weekday_from_iso(target_date)
    if weekday in WEEKEND_WEEKDAYS:
        date_text = f"{target_date}({weekday})" if target_date else f"{weekday}요일"
        return "weekend", f"{date_text}은 주말"

    holiday_name = _holiday_name_for_date(target_date)
    if target_date and holiday_name:
        date_text = f"{target_date}({weekday})" if weekday else str(target_date)
        return "holiday", f"{date_text}은 {holiday_name}"

    compact_query = _compact_key(query)
    if "주말" in compact_query:
        return "weekend", "주말"
    for term in HOLIDAY_QUERY_TERMS:
        if _compact_key(term) in compact_query:
            return "holiday", term
    return None, None


def _student_hall_closed_day_item(query: str, query_info: dict[str, Any], reason: str, reason_text: str) -> ToolResultItem:
    target_date = query_info.get("target_date")
    weekday = query_info.get("weekday") or _weekday_from_iso(target_date)
    cafeteria = query_info.get("matched_cafeteria")
    if not cafeteria or cafeteria == "학생식당":
        cafeteria = "학생회관"
    if _is_first_student_hall_query(query, query_info):
        cafeteria = "제1학생회관"
        weekday_rule = "평일 운영 시 제1학생회관은 09:00~18:00 기준입니다."
    else:
        weekday_rule = (
            "평일 운영 시 제1학생회관을 제외한 식당은 제2학생회관과 같은 기준으로 "
            "아침 08:00~09:00, 점심 11:30~13:00, 저녁은 메뉴가 있는 경우 17:30~19:00 운영합니다."
        )
    date_text = f"{target_date}({weekday})" if target_date and weekday else str(target_date or reason_text)
    closed_label = "주말" if reason == "weekend" else "공휴일"
    body = (
        f"{reason_text}이므로 {cafeteria} 식당은 운영하지 않습니다. "
        f"학생회관 식당은 {closed_label}에는 운영하지 않는 것으로 안내합니다. {weekday_rule}"
    )
    return ToolResultItem(
        title=f"{date_text} {cafeteria} 운영안함",
        url=MOBILE_URL,
        source_title="충남대학교 식당",
        content_kind="cafeteria_hours",
        date=target_date,
        snippet=compact(body, 800),
        content=compact(body, 1200),
        score=1800.0,
        confidence="high",
        match_type=f"closed_{reason}",
        filter_reason=f"student hall closed on {reason}",
        metadata={
            "menu_record": {
                "source": "student_hall_operation_rule",
                "date": target_date,
                "weekday": weekday,
                "cafeteria": cafeteria,
                "meal": query_info.get("meal"),
                "status": f"closed_{reason}",
                "hours_rule": "student_halls_closed_on_weekends_and_holidays",
            },
            "query_time": {
                k: query_info.get(k)
                for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                if query_info.get(k) is not None
            },
        },
    )


def _category_origins(category: dict[str, Any]) -> list[str]:
    origins = list(category.get("origins") or [])
    if not origins and category.get("name") in {"스낵", "한식", "일식"}:
        origins = COMMON_SNACK_KOREAN_JAPANESE_ORIGINS
    return origins


def _format_static_category(category: dict[str, Any]) -> str:
    lines = [f"{category['name']} 메뉴"]
    lines.extend(f"- {menu}" for menu in category.get("menus") or [])
    origins = _category_origins(category)
    if origins:
        lines.append("원산지 표시")
        lines.extend(f"- {origin}" for origin in origins)
    return "\n".join(lines)


def _static_category_matches(query: str) -> list[dict[str, Any]]:
    compact_query = _compact_key(query)
    hits: list[dict[str, Any]] = []
    for category in FIRST_STUDENT_HALL_STATIC_MENU:
        aliases = [category.get("name"), *(category.get("aliases") or [])]
        if any(_compact_key(alias) in compact_query for alias in aliases if alias):
            hits.append(category)
    return hits


def _first_student_hall_static_items(query: str, query_info: dict[str, Any]) -> list[ToolResultItem]:
    if query_info.get("asks_hours") or not _is_first_student_hall_query(query, query_info):
        return []

    categories = _static_category_matches(query) or FIRST_STUDENT_HALL_STATIC_MENU
    target_date = query_info.get("target_date")
    date_note = f"{target_date} 기준 " if target_date else ""
    if len(categories) == len(FIRST_STUDENT_HALL_STATIC_MENU):
        body = "\n\n".join(_format_static_category(category) for category in categories)
        summary = (
            f"{date_note}제1학생회관 상시 메뉴는 라면&간식, 양식, 스낵, 한식, 일식, 중식 코너 기준입니다. "
            + " / ".join(
                f"{category['name']}: "
                + ", ".join((category.get("menus") or [])[:4])
                for category in categories
            )
        )
        return [
            ToolResultItem(
                title=f"{date_note}제1학생회관 전체 메뉴",
                url=MOBILE_URL,
                source_title="충남대학교 제1학생회관 메뉴",
                content_kind="cafeteria_static_menu",
                date=target_date,
                snippet=compact(summary, 1600),
                content=compact(body, 5000),
                score=1500.0,
                confidence="high",
                match_type="first_student_hall_static_menu",
                filter_reason=None,
                metadata={
                    "menu_record": {
                        "source": "static_first_student_hall",
                        "date": target_date,
                        "weekday": query_info.get("weekday"),
                        "cafeteria": "제1학생회관",
                        "meal": query_info.get("meal"),
                        "status": "static_menu",
                        "categories": [category["name"] for category in categories],
                    },
                    "query_time": {
                        k: query_info.get(k)
                        for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                        if query_info.get(k) is not None
                    },
                },
            )
        ]

    items: list[ToolResultItem] = []
    for idx, category in enumerate(categories):
        body = _format_static_category(category)
        snippet = f"{date_note}제1학생회관 {category['name']} 메뉴: " + ", ".join(category.get("menus") or [])
        items.append(
            ToolResultItem(
                title=f"{date_note}제1학생회관 {category['name']} 메뉴",
                url=MOBILE_URL,
                source_title="충남대학교 제1학생회관 메뉴",
                content_kind="cafeteria_static_menu",
                date=target_date,
                snippet=compact(snippet, 1200),
                content=compact(body, 2600),
                score=1600.0 - idx,
                confidence="high",
                match_type="first_student_hall_static_menu",
                filter_reason=None,
                metadata={
                    "menu_record": {
                        "source": "static_first_student_hall",
                        "date": target_date,
                        "weekday": query_info.get("weekday"),
                        "cafeteria": "제1학생회관",
                        "meal": query_info.get("meal"),
                        "status": "static_menu",
                        "category": category["name"],
                        "items": category.get("menus") or [],
                    },
                    "query_time": {
                        k: query_info.get(k)
                        for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                        if query_info.get(k) is not None
                    },
                },
            )
        )
    return items


def _meal_time_text(meal: str | None) -> str:
    return {
        "breakfast": "아침 08:00~09:00",
        "lunch": "점심 11:30~13:00",
        "dinner": "저녁 17:30~19:00",
    }.get(str(meal or ""), "아침 08:00~09:00, 점심 11:30~13:00, 저녁은 메뉴가 있는 경우 17:30~19:00")


def _first_student_hall_hours_item(query_info: dict[str, Any]) -> ToolResultItem:
    target_date = query_info.get("target_date")
    weekday = query_info.get("weekday")
    date_text = f"{target_date}({weekday}) " if target_date and weekday else f"{target_date} " if target_date else ""
    body = (
        f"{date_text}제1학생회관은 상시 메뉴 운영 기준으로 09:00~18:00 운영합니다. "
        "제1학생회관 메뉴는 라면&간식, 양식, 스낵, 한식, 일식, 중식 코너 기준입니다."
    )
    return ToolResultItem(
        title=f"{date_text}제1학생회관 운영시간",
        url=MOBILE_URL,
        source_title="충남대학교 제1학생회관 메뉴",
        content_kind="cafeteria_hours",
        date=target_date,
        snippet=compact(body, 700),
        content=compact(body, 1000),
        score=1700.0,
        confidence="high",
        match_type="first_student_hall_static_hours",
        metadata={
            "menu_record": {
                "source": "static_first_student_hall",
                "date": target_date,
                "weekday": weekday,
                "cafeteria": "제1학생회관",
                "status": "static_hours",
                "hours": "09:00~18:00",
            },
            "query_time": {
                k: query_info.get(k)
                for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                if query_info.get(k) is not None
            },
        },
    )


def _records_for_operating_hours(records: list[dict[str, Any]], query_info: dict[str, Any]) -> list[dict[str, Any]]:
    rows = list(records)
    if query_info.get("target_date"):
        rows = [r for r in rows if r.get("date") == query_info.get("target_date")]
    if query_info.get("meal"):
        rows = [r for r in rows if r.get("meal") == query_info.get("meal")]

    matched_cafe = query_info.get("matched_cafeteria")
    cafe_match_type = query_info.get("cafeteria_match_type")
    if matched_cafe and cafe_match_type == "exact":
        rows = [r for r in rows if matched_cafe in str(r.get("cafeteria") or "")]
    elif matched_cafe == "학생식당":
        rows = [r for r in rows if r.get("source") == "mobileadmin"]
    elif matched_cafe == "교직원 식당":
        rows = [r for r in rows if r.get("user_type") == "staff"]

    prefs = query_info.get("source_preference") or []
    if prefs:
        preferred = [r for r in rows if r.get("source") == prefs[0]]
        if preferred:
            rows = preferred
    return rows


def _operating_hours_items(records: list[dict[str, Any]], query_info: dict[str, Any]) -> list[ToolResultItem]:
    rows = _records_for_operating_hours(records, query_info)
    target_date = query_info.get("target_date")
    weekday = query_info.get("weekday")
    date_text = f"{target_date}({weekday})" if target_date and weekday else str(target_date or "해당일")
    cafeteria = query_info.get("matched_cafeteria")
    if not cafeteria or cafeteria == "학생식당":
        cafeteria = "학생회관"

    operating = [r for r in rows if r.get("status") != "closed" and (r.get("items") or r.get("menu_name"))]
    if not operating:
        meal_text = _meal_time_text(query_info.get("meal"))
        body = (
            f"{date_text} {cafeteria}은 확인된 메뉴가 없어 운영하지 않는 것으로 안내합니다. "
            f"제1학생회관을 제외한 식당은 제2학생회관과 같은 기준으로, 운영 시 기준 시간은 {meal_text}입니다."
        )
        return [
            ToolResultItem(
                title=f"{date_text} {cafeteria} 운영안함",
                url=MOBILE_URL,
                source_title="충남대학교 식당",
                content_kind="cafeteria_hours",
                date=target_date,
                snippet=compact(body, 700),
                content=compact(body, 1000),
                score=1200.0,
                confidence="high",
                match_type="menu_absent_operation_closed",
                filter_reason="menu not found for operating hours query",
                metadata={
                    "menu_record": {
                        "source": "mobileadmin",
                        "date": target_date,
                        "weekday": weekday,
                        "cafeteria": cafeteria,
                        "meal": query_info.get("meal"),
                        "status": "closed_by_absent_menu",
                        "hours_rule": "same_as_second_student_hall",
                    },
                    "query_time": {
                        k: query_info.get(k)
                        for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                        if query_info.get(k) is not None
                    },
                },
            )
        ]

    meals = list(dict.fromkeys(str(r.get("meal") or "") for r in operating if r.get("meal")))
    if query_info.get("meal"):
        hours_text = _meal_time_text(query_info.get("meal"))
    else:
        meal_hours = [_meal_time_text(meal) for meal in meals if meal in {"breakfast", "lunch", "dinner"}]
        hours_text = ", ".join(dict.fromkeys(meal_hours)) or _meal_time_text(None)
    cafeterias = list(dict.fromkeys(str(r.get("cafeteria") or cafeteria) for r in operating if r.get("cafeteria") or cafeteria))
    cafeteria_text = ", ".join(cafeterias[:4]) if cafeterias else str(cafeteria)
    if query_info.get("meal") == "dinner":
        hours_sentence = "운영시간은 저녁 메뉴가 있는 경우 17:30~19:00입니다."
    else:
        hours_sentence = f"운영시간은 {hours_text}입니다."
        if not query_info.get("meal"):
            hours_sentence += " 저녁은 메뉴가 있는 경우에만 17:30~19:00 운영 기준으로 안내합니다."
    body = (
        f"{date_text} {cafeteria_text}은 메뉴가 확인되어 운영하는 것으로 안내합니다. "
        f"제1학생회관을 제외한 식당은 제2학생회관과 같은 기준으로 답변하며, {hours_sentence}"
    )
    return [
        ToolResultItem(
            title=f"{date_text} {cafeteria_text} 운영시간",
            url=operating[0].get("url") or MOBILE_URL,
            source_title=operating[0].get("source_title") or "충남대학교 식당",
            content_kind="cafeteria_hours",
            date=target_date,
            snippet=compact(body, 900),
            content=compact(body, 1200),
            score=1400.0,
            confidence="high",
            match_type="menu_present_operation_hours",
            metadata={
                "menu_record": {
                    "source": operating[0].get("source"),
                    "date": target_date,
                    "weekday": weekday,
                    "cafeteria": cafeteria_text,
                    "meal": query_info.get("meal"),
                    "status": "open_by_menu_presence",
                    "hours": hours_text,
                    "hours_rule": "same_as_second_student_hall",
                },
                "query_time": {
                    k: query_info.get(k)
                    for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                    if query_info.get(k) is not None
                },
            },
        )
    ]


def _parse_source(source: str, query_info: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_url = _source_seed_url(source)
    first_html, first_error, first_cache = _fetch_text(base_url)
    debug: dict[str, Any] = {
        "source": source,
        "url": base_url,
        "success": bool(first_html),
        "error": first_error,
        "used_cache": first_cache,
        "date_candidates": [],
        "weekday_tabs": [],
        "parsed_menu_count": 0,
    }
    if not first_html:
        return [], debug

    target_date = query_info.get("target_date")
    html = first_html
    final_url = base_url
    if source == "mobileadmin":
        links = extract_mobileadmin_date_links(first_html)
        debug["date_candidates"] = sorted(links)
        if target_date:
            final_url = _build_target_url(source, base_url, target_date)
            if target_date not in links and target_date not in first_html:
                debug["note"] = "target date not in visible date tabs; trying direct query"
            html2, err2, cache2 = _fetch_text(final_url)
            if html2:
                html = html2
                debug["url"] = final_url
                debug["success"] = True
                debug["error"] = err2
                debug["used_cache"] = cache2
        rows = parse_mobileadmin_menu(html, final_url)
    else:
        links = extract_dorm_date_links(first_html, base_url)
        debug["date_candidates"] = sorted(links)
        debug["weekday_tabs"] = [links[k].get("weekday") for k in sorted(links)]
        if target_date:
            final_url = links.get(target_date, {}).get("url") or _build_target_url(source, base_url, target_date)
            html2, err2, cache2 = _fetch_text(final_url)
            if html2:
                html = html2
                debug["url"] = final_url
                debug["success"] = True
                debug["error"] = err2
                debug["used_cache"] = cache2
        rows = parse_dorm_menu(html, final_url)
    debug["parsed_menu_count"] = len(rows)
    return rows, debug


def _filter_and_rank(records: list[dict[str, Any]], query_info: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    if not records:
        return [], ["no parsed menu records"]
    if query_info.get("asks_hours"):
        return [], ["target cafeteria operating hours not found in menu results"]
    scored: list[dict[str, Any]] = []
    for rec in records:
        rec = dict(rec)
        rec["score"] = score_menu_item(rec, query_info)
        scored.append(rec)

    reasons: list[str] = []
    rows = scored

    def strict_keep(label: str, predicate, reason: str) -> None:
        nonlocal rows
        matched = [r for r in rows if predicate(r)]
        if matched:
            rows = matched
        else:
            rows = []
            reasons.append(reason)

    if query_info.get("target_date"):
        strict_keep("date", lambda r: r.get("date") == query_info.get("target_date"), "target cafeteria date not found in menu results")
    if rows and query_info.get("meal"):
        strict_keep("meal", lambda r: r.get("meal") == query_info.get("meal"), "target meal not found in menu results")
    if rows and query_info.get("user_type"):
        matched_user = [r for r in rows if r.get("user_type") == query_info.get("user_type")]
        if matched_user:
            rows = matched_user
    matched_cafe = query_info.get("matched_cafeteria")
    cafe_match_type = query_info.get("cafeteria_match_type")
    if rows and matched_cafe and cafe_match_type == "ambiguous":
        rows = []
        reasons.append("target cafeteria not found in menu results")
    if rows and matched_cafe and cafe_match_type == "exact":
        strict_keep("cafeteria", lambda r: matched_cafe in str(r.get("cafeteria") or ""), "target cafeteria not found in menu results")
    elif rows and matched_cafe and cafe_match_type == "generic":
        # 학생식당/교직원 식당은 실제 열 이름이 제N학생회관 등으로 제공된다.
        if matched_cafe == "교직원 식당":
            matched = [r for r in rows if r.get("user_type") == "staff"]
            if matched:
                rows = matched
        elif matched_cafe == "학생식당":
            matched = [r for r in rows if r.get("source") == "mobileadmin"]
            if matched:
                rows = matched

    prefs = query_info.get("source_preference") or []
    if rows and prefs:
        pref_matched = [r for r in rows if r.get("source") == prefs[0]]
        if pref_matched:
            rows = pref_matched + [r for r in rows if r.get("source") != prefs[0]]

    non_closed = [r for r in rows if r.get("status") != "closed"]
    if non_closed:
        rows = non_closed
    if rows and query_info.get("asks_price"):
        priced = [r for r in rows if r.get("price")]
        if priced:
            rows = priced
        else:
            rows = []
            reasons.append("price not found in menu results")
    rows.sort(key=lambda r: float(r.get("score") or 0), reverse=True)
    return rows, reasons

def _record_to_item(record: dict[str, Any], query_info: dict[str, Any] | None = None) -> ToolResultItem:
    meal_name = {"breakfast": "아침", "lunch": "점심", "dinner": "저녁"}.get(record.get("meal"), str(record.get("meal") or "식단"))
    date = record.get("date") or "날짜 미상"
    cafeteria = record.get("cafeteria") or record.get("source_title") or "식당"
    menu_name = record.get("menu_name") or "식단"
    price = record.get("price")
    status = record.get("status")
    items = record.get("items") or []
    if status == "closed":
        body = f"{date} {cafeteria} {meal_name}: 운영안함"
    else:
        item_text = ", ".join(str(x) for x in items[:20])
        if price:
            body = f"{date} {cafeteria} {meal_name} {menu_name}({price}원): {item_text}"
        else:
            body = f"{date} {cafeteria} {meal_name} {menu_name}: {item_text}"
    title = f"{date} {cafeteria} {meal_name} 식단"
    query_info = query_info or {}
    cafe_match_type = query_info.get("cafeteria_match_type")
    confidence = "high"
    match_type = "exact_cafeteria"
    filter_reason = None
    if status == "closed":
        confidence = "high"
        match_type = "exact_cafeteria"
        filter_reason = "menu status closed"
    if cafe_match_type == "ambiguous":
        confidence = "medium"
        match_type = "related_only"
        filter_reason = f"'{query_info.get('matched_cafeteria')}' 표현을 식단 페이지의 공식 식당명으로 확정하지 못했습니다."
    elif query_info.get("asks_price") and not price:
        confidence = "medium"
        filter_reason = "price not found in menu result"
    return ToolResultItem(
        title=title,
        url=record.get("url") or "",
        source_title=record.get("source_title"),
        content_kind="cafeteria_menu",
        date=record.get("date"),
        snippet=compact(body, 500),
        content=compact(body, 900),
        score=float(record.get("score") or 0),
        confidence=confidence,
        match_type=match_type,
        filter_reason=filter_reason,
        metadata={
            "menu_record": {k: record.get(k) for k in ["source", "date", "weekday", "cafeteria", "meal", "user_type", "status", "menu_name", "price", "items"]},
            "query_time": {
                k: query_info.get(k)
                for k in ["target_date", "weekday", "date_source", "today", "original_expression", "resolved_text"]
                if query_info.get(k) is not None
            },
        },
    )


def crawl_cafeteria_menu(query: str, date: str | None = None, cafeteria: str | None = None, meal: str | None = None) -> ToolResult:
    tool_name = "menu_tool"
    try:
        query_text = " ".join(x for x in [query, date, cafeteria, meal] if x)
        query_info = parse_menu_query(query_text)
        if date and not query_info.get("target_date"):
            query_info["target_date"] = date
        if meal and not query_info.get("meal"):
            query_info["meal"] = meal
        if cafeteria:
            query_info.setdefault("cafeteria_keywords", []).append(cafeteria)

        if _is_student_hall_scope(query_text, query_info):
            closed_reason, closed_text = _closed_day_reason(query_text, query_info)
            if closed_reason and closed_text:
                item = _student_hall_closed_day_item(query_text, query_info, closed_reason, closed_text)
                return ToolResult(
                    tool_name=tool_name,
                    label=3,
                    query=query,
                    success=True,
                    items=[item],
                    debug_info={
                        "menu_query": query_info,
                        "fetched_sources": [],
                        "filtered_menu_count": 1,
                        "filter_reasons": [f"student hall closed on {closed_reason}"],
                        "hours_rule": "student_halls_closed_on_weekends_and_holidays",
                    },
                )

        if _is_first_student_hall_query(query_text, query_info):
            if query_info.get("asks_hours"):
                items = [_first_student_hall_hours_item(query_info)]
                items.extend(_first_student_hall_static_items(query_text, {**query_info, "asks_hours": False})[:1])
                return ToolResult(
                    tool_name=tool_name,
                    label=3,
                    query=query,
                    success=True,
                    items=items,
                    debug_info={
                        "menu_query": query_info,
                        "fetched_sources": [],
                        "filtered_menu_count": len(items),
                        "filter_reasons": [],
                        "static_menu_source": "first_student_hall_hours_with_menu",
                    },
                )
            static_items = _first_student_hall_static_items(query_text, query_info)
            if static_items:
                return ToolResult(
                    tool_name=tool_name,
                    label=3,
                    query=query,
                    success=True,
                    items=static_items,
                    debug_info={
                        "menu_query": query_info,
                        "fetched_sources": [],
                        "filtered_menu_count": len(static_items),
                        "filter_reasons": [],
                        "static_menu_source": "first_student_hall_menu",
                    },
                )

        sources: list[str] = []
        for source in query_info.get("source_preference") or ["mobileadmin"]:
            if source not in sources:
                sources.append(source)
        if not sources:
            sources = ["mobileadmin", "dorm"]

        if _is_next_week_menu_query(query_info) and not query_info.get("asks_hours"):
            source = sources[0] if sources else "mobileadmin"
            item = _next_week_unpublished_item(query_info, source)
            return ToolResult(
                tool_name=tool_name,
                label=3,
                query=query,
                success=True,
                items=[item],
                debug_info={
                    "menu_query": query_info,
                    "fetched_sources": [],
                    "filtered_menu_count": 1,
                    "filter_reasons": ["next week menu not published yet"],
                },
            )

        all_records: list[dict[str, Any]] = []
        debug_sources: list[dict[str, Any]] = []
        for source in sources:
            records, debug = _parse_source(source, query_info)
            debug_sources.append(debug)
            all_records.extend(records)

        if query_info.get("asks_hours"):
            items = _operating_hours_items(all_records, query_info)
            debug_info = {
                "menu_query": query_info,
                "fetched_sources": debug_sources,
                "filtered_menu_count": len(items),
                "filter_reasons": [],
                "hours_rule": "menu_present_open_else_closed",
            }
            return ToolResult(tool_name=tool_name, label=3, query=query, success=bool(items), items=items, debug_info=debug_info)

        ranked, filter_reasons = _filter_and_rank(all_records, query_info)
        selected_records = ranked[:5]
        if len(sources) > 1 and ranked:
            diversified: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for source in sources:
                hit = next((r for r in ranked if r.get("source") == source), None)
                if hit is not None and id(hit) not in seen_ids:
                    diversified.append(hit)
                    seen_ids.add(id(hit))
            for record in ranked:
                if len(diversified) >= 5:
                    break
                if id(record) not in seen_ids:
                    diversified.append(record)
                    seen_ids.add(id(record))
            selected_records = diversified[:5]
        items = [_record_to_item(record, query_info) for record in selected_records]
        debug_info = {
            "menu_query": query_info,
            "fetched_sources": debug_sources,
            "filtered_menu_count": len(ranked),
            "filter_reasons": filter_reasons,
            "top_menu_items": [
                {
                    "source": r.get("source"),
                    "date": r.get("date"),
                    "weekday": r.get("weekday"),
                    "cafeteria": r.get("cafeteria"),
                    "meal": r.get("meal"),
                    "menu_name": r.get("menu_name"),
                    "score": r.get("score"),
                }
                for r in ranked[:5]
            ],
        }
        error = None if items else (filter_reasons[0] if filter_reasons else "no cafeteria menu matched query filters")
        if not items and debug_sources:
            source_errors = [d.get("error") for d in debug_sources if d.get("error")]
            if source_errors:
                error = "; ".join(str(e) for e in source_errors[:3])
        return ToolResult(tool_name=tool_name, label=3, query=query, success=bool(items), items=items, error=error, debug_info=debug_info)
    except Exception as exc:
        return tool_result_from_error(tool_name, 3, query, str(exc))
