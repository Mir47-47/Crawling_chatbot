from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from datetime import date
from pathlib import Path

from src.attachment_reader import extract_attachment_text
from src.query_time import parse_relative_date
from src.tool_types import ToolResult, ToolResultItem, tool_result_from_error
from src.tools.bus_reference import bus_reference_item, cnu_public_route_numbers
from src.tools.common import ATTACHMENT_EXTS, clean_text, compact, dedupe_items, extract_links, first_date, html_to_text, load_source_config, score_text, seeds_for_label
from src.tools.public_bus_api import public_bus_api_item, public_bus_origin_arrival_item, public_bus_origin_route_candidates_item, public_bus_station_info_item
from src.web_fetcher import fetch_url

SHUTTLE_HINTS = "셔틀 통학버스 순환버스 캠퍼스버스 보운 대덕 버스시간표 시간표 노선 정류장 운행 배차 첫차 막차 방학 주말 요금 예약 지연 결행".split()
PUBLIC_TRANSPORT_HINTS = "대중교통 일반버스 시내버스 지하철 도시철도 유성온천 유성온천역 온천역 대전역 서대전역 터미널 복합터미널 유성시외버스 유성금호고속 서부시외버스 정부청사 장대네거리 목척교 정문 서문 동문 택시 유성IC 북대전IC 찾아오시는길 교통편 통학할때 통학할 때 학교가는 학교 가는 학교오는 학교 오는".split()
BUS_HINTS = list(dict.fromkeys(SHUTTLE_HINTS + PUBLIC_TRANSPORT_HINTS + ["버스", "노선", "정류장"]))
EXPLICIT_SHUTTLE_TERMS = (
    "셔틀",
    "셔틀버스",
    "교내버스",
    "교내순환",
    "교내셔틀",
    "통학버스",
    "순환버스",
    "캠퍼스버스",
    "학교버스",
)
GENERAL_BUS_ACTION_TERMS = (
    "버스",
    "시내버스",
    "일반버스",
    "몇번버스",
    "몇번",
    "어떤버스",
    "무슨버스",
    "버스번호",
    "노선",
    "타야",
    "타면",
    "타고",
    "타는",
    "타는지",
    "갈때",
    "갈 때",
    "가려면",
    "오려면",
)
BUS_ROUTE_TERMS = [
    "도안동", "둔산동", "노은역", "현충원역", "대전역", "서대전역", "유성온천", "유성온천역", "온천역", "월평역",
    "정문", "서문", "동문", "중앙도서관", "보운캠퍼스", "대덕캠퍼스", "세종",
]
INTERNAL_ROUTE_TERMS = {"정문", "서문", "동문", "중앙도서관", "보운캠퍼스", "대덕캠퍼스", "월평역"}
WEEKEND_WEEKDAYS = {"토", "일"}
PUBLIC_BUS_ARRIVAL_TERMS = ["도착", "도착정보", "실시간", "몇분", "몇시도착", "몇시", "언제와", "언제도착", "대기"]
ROOT = Path(__file__).resolve().parents[2]
SCHOOL_BOUND_PUBLIC_BUS_TERMS = [
    "학교까지",
    "학교로",
    "학교가려면",
    "학교가는",
    "학교오려면",
    "학교오는",
    "학교까지가는",
    "충남대까지",
    "충남대로",
    "충남대가려면",
    "충남대가는",
    "충남대오려면",
    "충남대학교까지",
    "충남대학교로",
    "충남대학교가려면",
    "충남대학교가는",
    "충남대학교오려면",
    "충남대학교오는",
    "충대까지",
    "충대로",
    "충대가려면",
    "충대가는",
    "충대오려면",
    "충대오는",
]
SHUTTLE_STOP_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("정심화 국제문화회관", ("정심화", "정심화국제문화회관", "국제문화회관")),
    ("사회과학대학 입구(한누리회관 뒤)", ("사회과학대학", "사회대", "한누리회관", "사회과학대학입구")),
    ("서문(공동실험실습관 앞)", ("서문", "공동실험실습관", "공실관")),
    ("음악 2호관 앞", ("음악2호관", "음악 2호관", "음악관", "음대")),
    ("공동동물실험센터", ("공동동물실험센터", "동물실험센터")),
    ("체육관 입구", ("체육관", "체육관입구")),
    ("예술대학 앞", ("예술대학", "예대", "예술대")),
    ("도서관 앞", ("도서관", "도서관삼거리")),
    ("학생생활관 3거리", ("학생생활관", "생활관", "기숙사", "학생생활관3거리", "생활관3거리")),
    ("농업생명과학대학 앞", ("농업생명과학대학", "농생대", "농대", "농업생명과학대학앞")),
    ("동문주차장", ("동문주차장", "동문", "동문 주차장")),
    ("산학연교육연구관 앞", ("산학연교육연구관", "산학연", "산학연교육연구관앞")),
    ("골프연습장", ("골프연습장", "골프장")),
    ("중앙도서관", ("중앙도서관",)),
    ("충남대학교입구 버스정류장", ("충남대학교입구", "충남대입구", "홈플러스", "홈플러스유성점")),
    ("월평역", ("월평역",)),
    ("보운캠퍼스", ("보운캠퍼스", "보운")),
    ("다솔아파트 건너편", ("다솔아파트", "다솔")),
    ("제2학생회관", ("제2학생회관", "2학생회관", "제2학")),
)


def _attachments_for_page(url: str, html: str) -> list[dict]:
    from src.tools.common import allowed_domains
    from src.url_utils import is_allowed_url
    domains = allowed_domains(load_source_config())
    attachments: list[dict] = []
    for link in extract_links(html, url, domains)[:30]:
        low = f"{link.get('title','')} {link.get('url','')}".lower()
        if not any(ext in low for ext in ATTACHMENT_EXTS):
            continue
        if not is_allowed_url(link["url"], domains):
            continue
        fetched = fetch_url(link["url"])
        if fetched.content:
            parsed = extract_attachment_text(fetched.content, link.get("title") or link["url"], fetched.content_type)
            parsed["url"] = link["url"]
            attachments.append(parsed)
    return attachments[:5]


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def _stop_query_terms(query: str) -> list[str]:
    q = re.sub(r"\s+", " ", query or "").strip()
    if not q:
        return []
    # Remove common command words so a location phrase such as "생활관" has a
    # chance to match the closest official shuttle stop.
    cleaned = re.sub(
        r"(셔틀버스|셔틀|교내버스|통학버스|순환버스|캠퍼스버스|정류장|정류소|정거장|승강장|위치|근처|에서|으로|로|타려면|타는|타고|어디|알려줘|확인|가야|해|되나요|돼)",
        " ",
        q,
    )
    raw_terms = [part.strip(" ,./?~()[]{}") for part in re.split(r"\s+|,", cleaned) if part.strip(" ,./?~()[]{}")]
    return [term for term in raw_terms if len(_norm(term)) >= 2]


def _matched_shuttle_stops(query: str, *, limit: int = 3) -> list[dict[str, str]]:
    q_norm = _norm(query)
    candidates: list[tuple[float, str, str]] = []
    query_terms = _stop_query_terms(query)
    for stop_name, aliases in SHUTTLE_STOP_ALIASES:
        stop_norm = _norm(stop_name)
        best_score = 0.0
        best_alias = ""
        for alias in (stop_name, *aliases):
            alias_norm = _norm(alias)
            if not alias_norm or alias_norm in {"정류장", "정류소", "버스"}:
                continue
            score = 0.0
            if alias_norm in q_norm:
                score = 1.0
            elif q_norm in alias_norm and len(q_norm) >= 3:
                score = 0.9
            else:
                for term in query_terms:
                    term_norm = _norm(term)
                    if not term_norm:
                        continue
                    if term_norm in alias_norm or term_norm in stop_norm:
                        score = max(score, 0.82)
                    elif alias_norm in term_norm and len(alias_norm) >= 3:
                        score = max(score, 0.78)
                    elif len(term_norm) >= 3:
                        score = max(score, SequenceMatcher(None, term_norm, alias_norm).ratio() * 0.75)
            if score > best_score:
                best_score = score
                best_alias = alias
        if best_score >= 0.62:
            candidates.append((best_score, stop_name, best_alias))
    candidates.sort(key=lambda row: (-row[0], len(row[1])))
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for score, stop_name, alias in candidates:
        if stop_name in seen:
            continue
        seen.add(stop_name)
        out.append({"stop": stop_name, "matched": alias, "score": f"{score:.2f}"})
        if len(out) >= limit:
            break
    return out


def _shuttle_stop_match_section(query: str) -> tuple[str, list[dict[str, str]]]:
    matches = _matched_shuttle_stops(query)
    if not matches:
        return "", []
    if len(matches) == 1:
        match = matches[0]
        return (
            f"[질문 위치와 가까운 셔틀 정류장]\n"
            f"- 질문한 위치({match['matched']})와 가장 가까운 공식 셔틀 정류장은 '{match['stop']}'입니다. 해당 정류장에서 탑승하세요.",
            matches,
        )
    stop_names = ", ".join(f"'{match['stop']}'" for match in matches)
    matched_terms = ", ".join(dict.fromkeys(match["matched"] for match in matches))
    return (
        f"[질문 위치와 가까운 셔틀 정류장]\n"
        f"- '{matched_terms}'와 비슷한 공식 셔틀 정류장은 {stop_names}입니다. 실제 탑승 방향에 맞는 정류장을 확인하세요.",
        matches,
    )


def _has_explicit_shuttle_term(query: str) -> bool:
    q = _norm(query)
    return any(_norm(term) in q for term in EXPLICIT_SHUTTLE_TERMS)


def _has_school_target(query: str) -> bool:
    q = _norm(query)
    return any(target in q for target in ("학교", "충남대", "충남대학교", "충대"))


def _has_general_bus_action(query: str) -> bool:
    q = _norm(query)
    return any(_norm(term) in q for term in GENERAL_BUS_ACTION_TERMS)


def _is_public_bus_station_id_query(query: str) -> bool:
    q = _norm(query).lower()
    if _has_explicit_shuttle_term(query):
        return False
    has_stop = any(term in q for term in ("정류장", "정류소", "승강장", "버스정류장"))
    has_id = any(term in q for term in ("id", "아이디", "정류장번호", "정류소번호", "정류장id", "정류소id", "정류장명", "정류소명"))
    return has_stop and has_id


def _is_public_bus_realtime_query(query: str) -> bool:
    q = _norm(query)
    if _has_explicit_shuttle_term(query):
        return False
    if any(term in q for term in PUBLIC_BUS_ARRIVAL_TERMS):
        return True
    if any(term in q for term in ("버스도착", "도착정보", "실시간정보")):
        return True
    return bool(re.search(r"(?<!\d)\d{2,4}번(?!\d)", q) and any(term in q for term in ("언제", "몇시", "몇분", "도착", "오는지", "오나요")))


def extract_bus_route_terms(query: str) -> list[str]:
    q = _norm(query)
    terms = [term for term in BUS_ROUTE_TERMS if _norm(term) in q]
    for route_no in re.findall(r"(?<!\d)(\d{2,4})번(?!\d)", q):
        terms.append(route_no)
    return list(dict.fromkeys(terms))


def _looks_like_school_bound_public_bus_query(query: str) -> bool:
    q = _norm(query)
    if _has_explicit_shuttle_term(query):
        return False
    target_terms = ("학교", "충남대", "충남대학교", "충대")
    route_patterns = (
        "어떻게가",
        "어떻게갈",
        "어떻게가는",
        "어떻게와",
        "어떻게오",
        "어떻게오는",
        "가는길",
        "가는법",
        "가는방법",
        "오는길",
        "오는법",
        "오는방법",
        "가려면",
        "오려면",
        "가면돼",
        "오면돼",
        "갈수있",
        "올수있",
    )
    if any(target in q for target in target_terms) and any(pattern in q for pattern in route_patterns):
        return True
    if _has_school_target(query) and _has_general_bus_action(query):
        return True
    return any(term in q for term in SCHOOL_BOUND_PUBLIC_BUS_TERMS)


def _query_intent(query: str) -> str:
    q = _norm(query)
    if _has_explicit_shuttle_term(query):
        return "shuttle_bus"
    if _is_public_bus_station_id_query(query) or _is_public_bus_realtime_query(query):
        return "public_transport"
    if _looks_like_school_bound_public_bus_query(query):
        return "public_transport"
    public_hits = sum(1 for h in PUBLIC_TRANSPORT_HINTS if _norm(h) and _norm(h) in q)
    shuttle_hits = sum(1 for h in SHUTTLE_HINTS if _norm(h) and _norm(h) in q)
    # "버스"만 있는 질문은 셔틀/통학버스 과제 라벨에 맞춰 셔틀 쪽으로 남기되,
    # 역/터미널/지하철/시내버스/대중교통이 보이면 일반 교통편 안내를 우선한다.
    if public_hits and (public_hits >= shuttle_hits or any(k in q for k in ["대중교통", "일반버스", "시내버스", "지하철", "대전역", "서대전역", "터미널", "유성온천", "유성온천역", "온천역", "통학할때", "학교가는", "학교오는"])):
        return "public_transport"
    if re.search(r"(?<!\d)\d{2,4}번(?!\d)", q) and not any(k in q for k in ["셔틀", "통학버스", "순환버스"]):
        return "public_transport"
    return "shuttle_bus"


def _should_use_public_bus_api(query: str, intent: str) -> bool:
    q = _norm(query)
    if _has_explicit_shuttle_term(query):
        return False
    if _is_public_bus_station_id_query(query):
        return True
    if intent == "public_transport":
        return True
    if any(term in q for term in PUBLIC_BUS_ARRIVAL_TERMS):
        return True
    if any(term in q for term in ["버스도착", "도착정보"]):
        return True
    return bool(
        re.search(r"(?<!\d)\d{2,4}번(?!\d)", q)
        and any(term in q for term in ["충남대", "충남대학교", "충대", "정문", "서문", "동문", "정류소", "정류장"])
        and not any(term in q for term in ["어떻게", "가는법", "오는법", "타야", "타면", "가려면", "오려면"])
    )


_ACADEMIC_BREAK_MARKERS: list[tuple[int, int, str]] | None = None


def _academic_break_markers() -> list[tuple[int, int, str]]:
    """Return MM/DD break starts captured in the generated fallback corpus."""
    global _ACADEMIC_BREAK_MARKERS
    if _ACADEMIC_BREAK_MARKERS is not None:
        return _ACADEMIC_BREAK_MARKERS

    markers: list[tuple[int, int, str]] = []
    path = ROOT / "data" / "fallback_corpus.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data.get("entries") if isinstance(data, dict) else []
    except Exception:
        entries = []

    def add_marker(month: str, day: str, raw_name: str) -> None:
        try:
            m = int(month)
            d = int(day)
        except ValueError:
            return
        if not (1 <= m <= 12 and 1 <= d <= 31):
            return
        name = "동계방학" if any(token in raw_name for token in ("동기", "동계", "겨울")) else "하계방학"
        markers.append((m, d, name))

    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or int(entry.get("label", -1)) != 2:
            continue
        kind = str(entry.get("content_kind") or "")
        text = " ".join(str(entry.get(key) or "") for key in ("date", "title", "snippet", "content"))
        if kind == "calendar_event" and any(token in text for token in ("하기방학", "하계방학", "여름방학", "동기방학", "동계방학", "겨울방학")):
            match = re.search(r"(\d{2})\.(\d{2})", text)
            if match:
                add_marker(match.group(1), match.group(2), text)
        elif kind == "calendar_summary":
            for match in re.finditer(
                r"(\d{2})\.(\d{2})\([^)]+\)[^0-9]{0,80}(하기방학|하계방학|여름방학|동기방학|동계방학|겨울방학)",
                text,
            ):
                add_marker(match.group(1), match.group(2), match.group(3))

    _ACADEMIC_BREAK_MARKERS = list(dict.fromkeys(markers))
    return _ACADEMIC_BREAK_MARKERS


def _academic_break_status(target_date: str | None) -> dict[str, str] | None:
    if not target_date:
        return None
    try:
        target = date.fromisoformat(target_date)
    except ValueError:
        return None
    markers = _academic_break_markers()
    summer = sorted((date(target.year, m, d), name) for m, d, name in markers if name == "하계방학" and 5 <= m <= 8)
    winter = sorted((date(target.year, m, d), name) for m, d, name in markers if name == "동계방학" and m >= 11)

    if summer:
        summer_start, summer_name = summer[0]
        fall_semester_start = date(target.year, 9, 1)
        if target < summer_start and target.month <= 8:
            return {
                "status": "term_before_break",
                "name": summer_name,
                "start_date": summer_start.isoformat(),
            }
        if summer_start <= target < fall_semester_start:
            return {
                "status": "academic_break",
                "name": summer_name,
                "start_date": summer_start.isoformat(),
            }

    if winter:
        winter_start, winter_name = winter[0]
        if target < winter_start and target.month >= 9:
            return {
                "status": "term_before_break",
                "name": winter_name,
                "start_date": winter_start.isoformat(),
            }
        if target >= winter_start:
            return {
                "status": "academic_break",
                "name": winter_name,
                "start_date": winter_start.isoformat(),
            }

    return None


def _shuttle_date_status(query: str) -> tuple[str, dict | None, str | None]:
    """Return an explicit date operation status for shuttle questions."""
    q = _norm(query)
    date_info = parse_relative_date(query)
    if not date_info.get("target_date") and any(term in q for term in ("지금", "현재")):
        date_info = parse_relative_date("오늘")
        date_info["original_expression"] = "지금" if "지금" in q else "현재"
    weekday = date_info.get("weekday")
    resolved = date_info.get("resolved_text")
    target_date = date_info.get("target_date")
    expression = date_info.get("original_expression") or "질문한 날짜"

    if "주말" in q and not weekday:
        return (
            "주말은 공식 운영기준상 셔틀버스 미운영일입니다. 셔틀버스는 학기 중 평일 주간에만 운영합니다.",
            date_info,
            "closed_weekend",
        )
    if "방학" in q and not target_date:
        return (
            "방학 기간에는 공식 운영기준상 셔틀버스가 미운영입니다. 셔틀버스는 학기 중 평일 주간에만 운영합니다.",
            date_info,
            "closed_academic_break",
        )

    if not target_date or not weekday:
        return "", date_info, None

    prefix = f"{resolved} " if resolved else ""
    if weekday in WEEKEND_WEEKDAYS:
        expression_phrase = f"{expression}에는"
        if expression in {"오늘", "지금", "현재"}:
            expression_phrase = "오늘은"
        return (
            f"{prefix}공식 운영기준은 학기 중 평일 주간 운영이며 주말은 미운영이므로, {expression_phrase} 셔틀버스가 운행하지 않습니다. 평일 시간표는 참고용입니다.",
            date_info,
            "closed_weekend",
        )

    break_status = _academic_break_status(str(target_date))
    if break_status and break_status.get("status") == "academic_break":
        start = break_status.get("start_date")
        name = break_status.get("name") or "방학"
        start_text = f"{name} 시작일은 {start}입니다. " if start else ""
        expression_phrase = "오늘은" if expression in {"오늘", "지금", "현재"} else f"{expression}에는"
        return (
            f"{prefix}{start_text}공식 학사일정상 {expression_phrase} 방학 기간으로 판단되어 셔틀버스는 미운영입니다. 학기 중 평일 시간표는 참고용입니다.",
            date_info,
            "closed_academic_break",
        )
    if break_status and break_status.get("status") == "term_before_break":
        start = break_status.get("start_date")
        name = break_status.get("name") or "방학"
        start_text = f"{name} 시작일은 {start}입니다. " if start else ""
        expression_phrase = "오늘은" if expression in {"오늘", "지금", "현재"} else f"{expression}에는"
        return (
            f"{prefix}{start_text}공식 학사일정상 {expression_phrase} 아직 방학 기간이 아닙니다. 공식 운영기준상 학기 중 평일 주간 운영 대상입니다.",
            date_info,
            "weekday_service_possible",
        )

    return (
        f"{prefix}공식 운영기준상 학기 중 평일 주간 운영 대상입니다. 단, 공휴일·방학·학교 행사·교통상황에 따라 미운영 또는 변경될 수 있습니다.",
        date_info,
        "weekday_service_possible",
    )


def _seed_kind(seed: dict) -> str:
    seed_type = str(seed.get("type") or "").lower()
    url = str(seed.get("url") or "")
    title = str(seed.get("title") or "")
    if seed_type in {"campus_map", "map"} or "캠퍼스 안내" in title:
        return "campus_map"
    if seed_type in {"public_transport", "directions"} or "01080302" in url or "01080301" in url or "교통편" in title or "대중교통" in title or "찾아오시는길" in title:
        return "public_transport"
    return "shuttle_bus"


def _trim_page_noise(text: str) -> str:
    text = text or ""
    for marker in ["만족도조사", "자료관리 담당부서", "주요사이트"]:
        idx = text.find(marker)
        if idx > 0:
            text = text[:idx]
    drop_lines = ["캐시미삭제", "각 폴더에 대한 특성 컨텐츠", "TAB MENU", "지도보기"]
    lines = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line:
            continue
        if any(token in line for token in drop_lines):
            continue
        lines.append(line)
    return "\n".join(lines)


def _html_cell_text(fragment: str) -> str:
    text = re.sub(r"<br\s*/?>", " ", fragment or "", flags=re.I)
    text = re.sub(r"</p>|</li>|</div>", " ", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = clean_text(text)
    text = re.sub(r"(\d{1,2}):\s+(\d{2})", r"\1:\2", text)
    text = re.sub(r"\s+", " ", text).strip()
    for bad, good in {
        "사회과 학대학": "사회과학대학",
        "공동 실험실습관": "공동실험실습관",
        "체 육관": "체육관",
        "도서 관": "도서관",
        "학생 생활관": "학생생활관",
        "농업생명과 학대학": "농업생명과학대학",
        "입 구": "입구",
        "산학연교육연 구관": "산학연교육연구관",
        "중앙도 서관": "중앙도서관",
        "홈 플러스": "홈플러스",
        "( 08:15)": "(08:15)",
    }.items():
        text = text.replace(bad, good)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _extract_html_tables(html: str) -> list[dict[str, object]]:
    tables: list[dict[str, object]] = []
    pattern = re.compile(
        r"(?P<header><h[1-6]\b[^>]*>.*?</h[1-6]>\s*)?"
        r"(?P<table><table\b[^>]*>.*?</table>)",
        flags=re.I | re.S,
    )
    for match in pattern.finditer(html or ""):
        table_html = match.group("table") or ""
        header = _html_cell_text(match.group("header") or "")
        caption_match = re.search(r"<caption\b[^>]*>(.*?)</caption>", table_html, flags=re.I | re.S)
        caption = _html_cell_text(caption_match.group(1)) if caption_match else ""
        # The first table can be preceded by a large navigation block if the
        # optional header regex spans too far. Prefer the compact caption when
        # the captured header is clearly not a local section heading.
        title = header if header and len(header) <= 80 else caption or header[:80] or "표"
        rows: list[list[str]] = []
        for tr in re.findall(r"<tr\b[^>]*>.*?</tr>", table_html, flags=re.I | re.S):
            cells = [
                _html_cell_text(cell)
                for cell in re.findall(r"<(?:th|td)\b[^>]*>(.*?)</(?:th|td)>", tr, flags=re.I | re.S)
            ]
            cells = [c for c in cells if c]
            if cells:
                rows.append(cells)
        if rows:
            tables.append({"title": title, "caption": caption, "rows": rows})
    return tables


def _format_shuttle_timetable(rows: list[list[str]]) -> list[str]:
    lines: list[str] = []
    for cells in rows:
        first = cells[0] if cells else ""
        if not first or first in {"구분", "오전", "오후"} or "구분" == first.replace(" ", ""):
            continue
        if not any(token in first for token in ["교내", "캠퍼스", "대덕", "보운"]):
            continue
        values = [c for c in cells[1:] if c and c not in {"오전", "오후", "미운영"}]
        closed = any("미운영" in c for c in cells[1:])
        detail = ", ".join(values)
        if closed:
            detail = f"{detail}, 일부 시간대 미운영" if detail else "미운영"
        if detail:
            lines.append(f"- {first}: {detail}")
    return lines


def _format_shuttle_routes(rows: list[list[str]]) -> list[str]:
    lines: list[str] = []
    for cells in rows:
        joined = " ".join(cells)
        if "구 분" in joined or "첫차" in joined and "막차" in joined and len(cells) <= 3:
            continue
        if not any(token in joined for token in ["교내", "캠퍼스", "정심화", "골프연습장", "월평역", "보운"]):
            continue
        if len(cells) >= 5:
            route_name, first, last, stops, count = cells[0], cells[1], cells[2], cells[3], cells[4]
            lines.append(f"- {route_name}: 첫차 {first}, 막차 {last}, 노선/정류장 {stops}, 운행횟수 {count}")
        elif len(cells) >= 4:
            lines.append(f"- {cells[0]}: {' / '.join(cells[1:])}")
    return lines


def _shuttle_notes(text: str) -> str:
    lines = [line.strip() for line in _trim_page_noise(text).splitlines() if line.strip()]
    selected = []
    for line in lines:
        if line in {"셔틀버스 운행 시간표", "셔틀버스 운행 노선"}:
            continue
        if any(token in line for token in ["운영기준", "운행 시간표는", "운행시간은", "교통상황", "운행 주체", "운행 내용", "운행 노선"]):
            selected.append(line)
    return "\n".join(_dedupe_lines(selected)[:8])


def _shuttle_context_from_html(html: str, text: str, query: str) -> str:
    q = _norm(query)
    wants_route = any(token in q for token in ["정류장", "정류소", "정거장", "승차장", "노선", "타는곳", "타는장소", "승강장", "어디서타", "어디에서타", "타려면", "탑승", "승차", "하차", "근처", "위치"])
    wants_time = any(token in q for token in ["시간표", "시간", "첫차", "막차", "언제", "몇시", "운행"])
    notes = _shuttle_notes(text)
    stop_match_section, _ = _shuttle_stop_match_section(query)
    timetable: list[str] = []
    routes: list[str] = []
    for table in _extract_html_tables(html):
        title = str(table.get("title") or table.get("caption") or "")
        rows = table.get("rows")
        if not isinstance(rows, list):
            continue
        if "시간표" in title:
            timetable.extend(_format_shuttle_timetable(rows))  # type: ignore[arg-type]
        if "노선" in title or "정류" in title:
            routes.extend(_format_shuttle_routes(rows))  # type: ignore[arg-type]

    route_section = "[셔틀버스 운행 노선/정류장]\n" + "\n".join(_dedupe_lines(routes)) if routes else ""
    time_section = "[셔틀버스 운행 시간표]\n" + "\n".join(_dedupe_lines(timetable)) if timetable else ""
    note_section = "[운영 기준]\n" + notes if notes else ""

    sections: list[str] = []
    if wants_route:
        # 정류장/노선 질문은 실제 정류장 목록이 snippet 앞쪽에 오도록 한다.
        sections.extend([stop_match_section, route_section, time_section if wants_time else "", note_section])
    elif wants_time:
        sections.extend([time_section, note_section, route_section if not time_section else ""])
    else:
        sections.extend([note_section, time_section, route_section])
    if not sections and (timetable or routes):
        sections.extend(["[셔틀버스 운행 시간표]\n" + "\n".join(timetable), "[셔틀버스 운행 노선/정류장]\n" + "\n".join(routes)])
    return "\n\n".join(s for s in sections if s.strip()) or _windows_for_query(text, query, "shuttle_bus")




def _dedupe_lines(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for line in lines:
        key = _norm(line)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(line)
    return out


def _public_transport_text(lines: list[str], query: str) -> str:
    q = _norm(query)
    selected: list[str] = []

    def add_window(term: str, before: int = 1, after: int = 3, *, first_only: bool = False, exact_line: bool = False) -> None:
        term_n = _norm(term)
        for idx, line in enumerate(lines):
            line_n = _norm(line)
            matched = line_n == term_n if exact_line else term_n and term_n in line_n
            if matched:
                selected.extend(lines[max(0, idx - before): min(len(lines), idx + after + 1)])
                if first_only:
                    break

    # General campus access summary: subway exit + campus gate bus numbers.
    for term in ["유성온천역", "시내버스"]:
        add_window(term, before=1, after=2, first_only=True)

    specific_terms = [
        "대전역", "서대전역", "복합터미널", "동부시외버스", "동부고속버스", "유성금호고속",
        "유성시외버스", "서부시외버스", "정부청사고속", "정부청사 시외버스", "정부청사역",
        "장대네거리", "목척교",
    ]
    if not any(_norm(t) in q for t in ["대전역", "서대전역", "터미널", "유성온천역", "정부청사", "장대네거리", "목척교"]):
        specific_terms.extend(["정문", "서문", "동문"])
    for term in specific_terms:
        if _norm(term) in q:
            exact = term == "대전역" and "서대전역" not in query
            add_window(term, before=1, after=2 if exact else 3, exact_line=exact)

    if not selected:
        start = next((i for i, line in enumerate(lines) if "지하철" in line or "시내버스" in line), 0)
        selected = lines[start:start + 28]
    return "\n".join(_dedupe_lines(selected)[:45])

def _windows_for_query(text: str, query: str, seed_kind: str) -> str:
    text = _trim_page_noise(text)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    query_terms = [h for h in BUS_HINTS if _norm(h) and _norm(h) in _norm(query)]
    if seed_kind == "public_transport":
        return _public_transport_text(lines, query)
    else:
        query_terms.extend(["셔틀", "통학버스", "순환버스", "시간표", "정류장", "운행"])
    # Preserve order and remove duplicates.
    query_terms = list(dict.fromkeys(t for t in query_terms if t))
    windows: list[str] = []
    for idx, line in enumerate(lines):
        line_norm = _norm(line)
        if any(_norm(term) in line_norm for term in query_terms) or score_text(query, content=line) > 0:
            windows.append("\n".join(lines[max(0, idx - 3): min(len(lines), idx + 7)]))
    if not windows and seed_kind == "public_transport":
        # The public transport page is compact after noise trimming; returning the
        # core body is safer than an empty result.
        return "\n".join(lines[:40])
    return "\n---\n".join(windows[:8]) or text


def _score_bus_seed(query: str, *, seed: dict, seed_kind: str, selected: str, attachment_text: str, intent: str, route_terms: list[str] | None = None) -> float:
    title = seed.get("title", "교통 안내")
    score = score_text(query, title=title, content=f"{selected}\n{attachment_text}", source_title=title)
    if seed_kind == intent:
        score += 6.0
    elif intent == "public_transport" and seed_kind != "public_transport":
        score -= 2.0
    if seed_kind == "public_transport" and any(_norm(k) in _norm(query) for k in PUBLIC_TRANSPORT_HINTS):
        score += 3.0
    if seed_kind == "shuttle_bus" and any(_norm(k) in _norm(query) for k in SHUTTLE_HINTS):
        score += 3.0
    if any(_norm(k) in _norm(selected) for k in ["유성온천역", "대전역", "서대전역", "복합터미널", "시내버스"]):
        score += 1.0 if seed_kind == "public_transport" else 0.2
    for term in route_terms or []:
        if _norm(term) in _norm(selected):
            score += 18.0
        elif term not in INTERNAL_ROUTE_TERMS:
            score -= 12.0
    return score or 0.1


def crawl_bus_info(query: str, top_k: int = 5) -> ToolResult:
    tool_name = "bus_tool"
    try:
        config = load_source_config()
        intent = _query_intent(query)
        route_terms = extract_bus_route_terms(query)
        shuttle_status_text, bus_date_info, operation_status = (
            _shuttle_date_status(query) if intent == "shuttle_bus" else ("", None, None)
        )
        items: list[ToolResultItem] = []
        debug_sources: list[dict] = []
        matched_route_terms: set[str] = set()
        use_public_bus_api = _should_use_public_bus_api(query, intent)
        reference_item = bus_reference_item(query) if intent == "public_transport" else None
        if _is_public_bus_station_id_query(query):
            station_item = public_bus_station_info_item(query)
            success = station_item.confidence != "low"
            return ToolResult(
                tool_name=tool_name,
                label=4,
                query=query,
                success=success,
                items=[station_item],
                error=None if success else (station_item.filter_reason or "station id not found"),
                debug_info={
                    "intent": intent,
                    "route_terms": route_terms,
                    "matched_route_terms": [],
                    "route_match": True,
                    "sources": debug_sources,
                    "public_bus_station_lookup": True,
                },
            )
        if reference_item is not None and use_public_bus_api:
            metadata = getattr(reference_item, "metadata", None) or {}
            if isinstance(metadata, dict):
                origin_arrival_item = public_bus_origin_arrival_item(
                    query,
                    origin=str(metadata.get("origin") or ""),
                    boarding_stop=str(metadata.get("boarding_station") or metadata.get("boarding") or ""),
                    stop_ids=[str(value) for value in (metadata.get("boarding_station_ids") or []) if str(value).strip()],
                    routes=[str(value) for value in (metadata.get("routes") or []) if str(value).strip()],
                    destination_stop=str(metadata.get("destination_stop") or "충남대 정문"),
                )
                if origin_arrival_item is not None and origin_arrival_item.confidence != "low":
                    return ToolResult(
                        tool_name=tool_name,
                        label=4,
                        query=query,
                        success=True,
                        items=[origin_arrival_item],
                        error=None,
                        debug_info={
                            "intent": intent,
                            "route_terms": route_terms,
                            "matched_route_terms": sorted(matched_route_terms),
                            "route_match": True,
                            "sources": debug_sources,
                            "query_time": bus_date_info,
                            "target_date": (bus_date_info or {}).get("target_date"),
                            "weekday": (bus_date_info or {}).get("weekday"),
                            "operation_status": operation_status,
                            "bus_reference_used": True,
                            "origin_reference_arrival_used": True,
                        },
                    )
                if origin_arrival_item is not None:
                    return ToolResult(
                        tool_name=tool_name,
                        label=4,
                        query=query,
                        success=True,
                        items=[reference_item, origin_arrival_item],
                        error=origin_arrival_item.filter_reason or "public bus api empty; using bus reference",
                        debug_info={
                            "intent": intent,
                            "route_terms": route_terms,
                            "matched_route_terms": sorted(matched_route_terms),
                            "route_match": True,
                            "sources": debug_sources,
                            "query_time": bus_date_info,
                            "target_date": (bus_date_info or {}).get("target_date"),
                            "weekday": (bus_date_info or {}).get("weekday"),
                            "operation_status": operation_status,
                            "bus_reference_used": True,
                            "origin_reference_arrival_used": True,
                            "origin_reference_arrival_empty": True,
                        },
                    )
        if reference_item is not None:
            metadata = getattr(reference_item, "metadata", None) or {}
            routes = [str(value) for value in (metadata.get("routes") or []) if str(value).strip()] if isinstance(metadata, dict) else []
            origin = str((metadata or {}).get("origin") or "") if isinstance(metadata, dict) else ""
            needs_dynamic_route_candidates = (
                intent == "public_transport"
                and origin
                and (
                    not routes
                    or getattr(reference_item, "match_type", None) == "generic_cnu_route_reference"
                )
            )
            if needs_dynamic_route_candidates:
                candidate_item = public_bus_origin_route_candidates_item(
                    query,
                    origin=origin,
                    official_routes=cnu_public_route_numbers(),
                )
                if candidate_item is not None and candidate_item.confidence != "low":
                    return ToolResult(
                        tool_name=tool_name,
                        label=4,
                        query=query,
                        success=True,
                        items=[candidate_item],
                        error=None,
                        debug_info={
                            "intent": intent,
                            "route_terms": route_terms,
                            "matched_route_terms": sorted(matched_route_terms),
                            "route_match": True,
                            "sources": debug_sources,
                            "query_time": bus_date_info,
                            "target_date": (bus_date_info or {}).get("target_date"),
                            "weekday": (bus_date_info or {}).get("weekday"),
                            "operation_status": operation_status,
                            "bus_reference_used": True,
                            "origin_route_candidates_used": True,
                        },
                    )
                if candidate_item is not None:
                    return ToolResult(
                        tool_name=tool_name,
                        label=4,
                        query=query,
                        success=True,
                        items=[reference_item, candidate_item],
                        error=candidate_item.filter_reason or "public bus api empty; using bus reference",
                        debug_info={
                            "intent": intent,
                            "route_terms": route_terms,
                            "matched_route_terms": sorted(matched_route_terms),
                            "route_match": True,
                            "sources": debug_sources,
                            "query_time": bus_date_info,
                            "target_date": (bus_date_info or {}).get("target_date"),
                            "weekday": (bus_date_info or {}).get("weekday"),
                            "operation_status": operation_status,
                            "bus_reference_used": True,
                            "origin_route_candidates_used": True,
                            "origin_route_candidates_empty": True,
                        },
                    )
        if reference_item is not None and not use_public_bus_api:
            return ToolResult(
                tool_name=tool_name,
                label=4,
                query=query,
                success=True,
                items=[reference_item],
                error=None,
                debug_info={
                    "intent": intent,
                    "route_terms": route_terms,
                    "matched_route_terms": [],
                    "route_match": not route_terms,
                    "sources": debug_sources,
                    "query_time": bus_date_info,
                    "target_date": (bus_date_info or {}).get("target_date"),
                    "weekday": (bus_date_info or {}).get("weekday"),
                    "operation_status": operation_status,
                    "bus_reference_used": True,
                    "public_bus_api_skipped": "route guidance query without realtime arrival intent",
                },
            )
        if use_public_bus_api:
            api_item = public_bus_api_item(query)
            if api_item is not None:
                items.append(api_item)
                api_text = f"{api_item.snippet or ''}\n{api_item.content or ''}"
                matched_route_terms.update(term for term in route_terms if _norm(term) in _norm(api_text))
                debug_sources.append({
                    "title": api_item.source_title,
                    "url": api_item.url,
                    "kind": api_item.content_kind,
                    "ok": api_item.confidence != "low",
                    "error": api_item.filter_reason,
                })
                success = api_item.confidence != "low"
                if not success and reference_item is not None:
                    if _is_public_bus_realtime_query(query) and getattr(reference_item, "match_type", None) == "generic_cnu_route_reference":
                        return ToolResult(
                            tool_name=tool_name,
                            label=4,
                            query=query,
                            success=False,
                            items=[api_item],
                            error=api_item.filter_reason or "no public bus api items",
                            debug_info={
                                "intent": intent,
                                "route_terms": route_terms,
                                "matched_route_terms": sorted(matched_route_terms),
                                "route_match": bool(matched_route_terms) or not route_terms,
                                "sources": debug_sources,
                                "query_time": bus_date_info,
                                "target_date": (bus_date_info or {}).get("target_date"),
                                "weekday": (bus_date_info or {}).get("weekday"),
                                "operation_status": operation_status,
                                "public_bus_api_only": True,
                                "generic_reference_suppressed": True,
                            },
                        )
                    return ToolResult(
                        tool_name=tool_name,
                        label=4,
                        query=query,
                        success=True,
                        items=[reference_item, api_item],
                        error=api_item.filter_reason or "public bus api empty; using bus reference",
                        debug_info={
                            "intent": intent,
                            "route_terms": route_terms,
                            "matched_route_terms": sorted(matched_route_terms),
                            "route_match": bool(matched_route_terms) or not route_terms,
                            "sources": debug_sources,
                            "query_time": bus_date_info,
                            "target_date": (bus_date_info or {}).get("target_date"),
                            "weekday": (bus_date_info or {}).get("weekday"),
                            "operation_status": operation_status,
                            "public_bus_api_fallback": True,
                            "bus_reference_used": True,
                        },
                    )
                return ToolResult(
                    tool_name=tool_name,
                    label=4,
                    query=query,
                    success=success,
                    items=[api_item],
                    error=None if success else (api_item.filter_reason or "no public bus api items"),
                    debug_info={
                        "intent": intent,
                        "route_terms": route_terms,
                        "matched_route_terms": sorted(matched_route_terms),
                        "route_match": bool(matched_route_terms) or not route_terms,
                        "sources": debug_sources,
                        "query_time": bus_date_info,
                        "target_date": (bus_date_info or {}).get("target_date"),
                        "weekday": (bus_date_info or {}).get("weekday"),
                        "operation_status": operation_status,
                        "public_bus_api_only": True,
                    },
                )
            fallback = ToolResultItem(
                title="학교행 버스 도착정보 조회 설정 필요",
                url="",
                source_title="공공데이터포털 버스 API",
                content_kind="public_bus_api",
                snippet="학교행 버스 도착정보 조회 설정이 없어 학교 주변 정류소 실시간 도착정보를 확인하지 못했습니다.",
                content="학교행 버스 도착정보 조회 설정이 없어 학교 주변 정류소 실시간 도착정보를 확인하지 못했습니다.",
                score=0.0,
                confidence="low",
                match_type="api_not_configured",
                filter_reason="public bus api not configured",
            )
            suppress_reference = _is_public_bus_realtime_query(query) and (
                reference_item is None or getattr(reference_item, "match_type", None) == "generic_cnu_route_reference"
            )
            fallback_items = [fallback] if suppress_reference else ([reference_item, fallback] if reference_item is not None else [fallback])
            return ToolResult(
                tool_name=tool_name,
                label=4,
                query=query,
                success=bool(reference_item is not None and not suppress_reference),
                items=fallback_items,
                error="public bus api not configured; bus arrival unavailable",
                debug_info={
                    "intent": intent,
                    "route_terms": route_terms,
                    "matched_route_terms": [],
                    "route_match": reference_item is not None,
                    "sources": debug_sources,
                    "query_time": bus_date_info,
                    "target_date": (bus_date_info or {}).get("target_date"),
                    "weekday": (bus_date_info or {}).get("weekday"),
                    "operation_status": operation_status,
                    "public_bus_api_only": True,
                    "bus_reference_used": reference_item is not None,
                },
            )
        for seed in seeds_for_label(4, config):
            kind = _seed_kind(seed)
            fetched = fetch_url(seed.get("url", ""))
            debug_sources.append({
                "title": seed.get("title"),
                "url": seed.get("url"),
                "kind": kind,
                "ok": fetched.ok,
                "error": fetched.error,
            })
            if not fetched.ok or not fetched.text:
                continue
            text = html_to_text(fetched.text)
            selected = (
                _shuttle_context_from_html(fetched.text, text, query)
                if kind == "shuttle_bus"
                else _windows_for_query(text, query, kind)
            )
            if kind == "shuttle_bus" and shuttle_status_text:
                selected = f"[질문 날짜 운영 여부]\n{shuttle_status_text}\n\n{selected}"
            shuttle_stop_matches = _matched_shuttle_stops(query) if kind == "shuttle_bus" else []
            attachments = _attachments_for_page(seed.get("url", ""), fetched.text) if kind == "shuttle_bus" else []
            attachment_text = "\n".join(a.get("text", "") for a in attachments if a.get("success"))
            selected_with_att = f"{selected}\n{attachment_text}"
            item_matched_terms = [term for term in route_terms if _norm(term) in _norm(selected_with_att)]
            matched_route_terms.update(item_matched_terms)
            s = _score_bus_seed(query, seed=seed, seed_kind=kind, selected=selected, attachment_text=attachment_text, intent=intent, route_terms=route_terms)
            exact_route = bool(route_terms) and bool(item_matched_terms)
            if route_terms and not exact_route and not all(term in INTERNAL_ROUTE_TERMS for term in route_terms):
                confidence = "low"
                match_type = "no_exact_match"
                filter_reason = "target route term not found in bus page"
            else:
                confidence = "high" if exact_route else "medium"
                match_type = "exact_route" if exact_route else ("related_route" if kind == intent else "related_only")
                filter_reason = None
            if kind == "shuttle_bus" and operation_status:
                confidence = "high"
                if operation_status in {"closed_weekend", "closed_academic_break"}:
                    match_type = "date_operation_closed"
                    filter_reason = "weekend shuttle closed" if operation_status == "closed_weekend" else "academic break shuttle closed"
                elif match_type == "related_route":
                    match_type = "date_operation_basis"
            item_title = seed.get("title", "교통 안내")
            if kind == "shuttle_bus" and bus_date_info and operation_status:
                expr = bus_date_info.get("original_expression") or bus_date_info.get("target_date") or "질문 날짜"
                if operation_status in {"closed_weekend", "closed_academic_break"}:
                    item_title = f"{expr} 셔틀버스 미운영"
                else:
                    item_title = f"{expr} 셔틀버스 운영 기준"
            items.append(
                ToolResultItem(
                    title=item_title,
                    url=seed.get("url", ""),
                    source_title=seed.get("title"),
                    content_kind=kind,
                    date=first_date(selected),
                    snippet=compact(selected, 550),
                    content=compact(selected, 1600),
                    attachments=attachments,
                    score=s,
                    confidence=confidence,
                    match_type=match_type,
                    filter_reason=filter_reason,
                    metadata={
                        "route_terms": route_terms,
                        "matched_route_terms": item_matched_terms,
                        "matched_shuttle_stops": shuttle_stop_matches,
                        "query_time": bus_date_info if kind == "shuttle_bus" else None,
                        "operation_status": operation_status if kind == "shuttle_bus" else None,
                    },
                )
            )
        if reference_item is not None:
            items.insert(0, reference_item)
        ranked = dedupe_items(items)
        if route_terms and not matched_route_terms and not all(term in INTERNAL_ROUTE_TERMS for term in route_terms):
            reason = "target route term not found in bus page"
            fallback = ToolResultItem(
                title="버스 노선 확인 필요",
                url=(items[0].url if items else "https://plus.cnu.ac.kr/html/kr/sub01/sub01_01080302.html"),
                source_title="충남대학교 교통/셔틀 안내",
                content_kind="bus_fallback",
                snippet=f"도구 결과에서 {', '.join(route_terms)} 노선 정보는 확인되지 않았습니다. 내부 순환버스 정보를 해당 지역 노선처럼 대신 답하지 않습니다.",
                content=f"도구 결과에서 {', '.join(route_terms)} 노선 정보는 확인되지 않았습니다. 확인 가능한 공식 교통/셔틀 페이지에서 다시 확인이 필요합니다.",
                score=0.0,
                confidence="low",
                match_type="no_exact_match",
                filter_reason=reason,
            )
            return ToolResult(tool_name=tool_name, label=4, query=query, success=False, items=[fallback], error=reason, debug_info={"intent": intent, "route_terms": route_terms, "matched_route_terms": [], "route_match": False, "sources": debug_sources, "query_time": bus_date_info, "target_date": (bus_date_info or {}).get("target_date"), "weekday": (bus_date_info or {}).get("weekday"), "operation_status": operation_status})
        if any(item.score >= 2.0 for item in ranked):
            ranked = [item for item in ranked if item.score >= 1.0]
        api_items = [item for item in ranked if item.content_kind == "public_bus_api" and item.confidence != "low"]
        if api_items and _should_use_public_bus_api(query, intent):
            ranked = api_items + [item for item in ranked if item.content_kind != "public_bus_api"]
        else:
            preferred = [item for item in ranked if item.content_kind == intent]
            if preferred and preferred[0].score >= 2.0:
                ranked = preferred + [item for item in ranked if item.content_kind != intent and item.score >= preferred[0].score + 2.0]
        ranked = ranked[:top_k]
        return ToolResult(
            tool_name=tool_name,
            label=4,
            query=query,
            success=bool(ranked),
            items=ranked,
            error=None if ranked else "no relevant bus results",
            debug_info={"intent": intent, "route_terms": route_terms, "matched_route_terms": sorted(matched_route_terms), "route_match": bool(matched_route_terms) or not route_terms, "sources": debug_sources, "query_time": bus_date_info, "target_date": (bus_date_info or {}).get("target_date"), "weekday": (bus_date_info or {}).get("weekday"), "operation_status": operation_status},
        )
    except Exception as exc:
        return tool_result_from_error(tool_name, 4, query, str(exc))
