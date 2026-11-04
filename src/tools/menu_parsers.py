from __future__ import annotations

import html as html_lib
import re
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

from src.query_time import parse_relative_date

WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]
WEEKDAY_LONG = {"월요일": "월", "화요일": "화", "수요일": "수", "목요일": "목", "금요일": "금", "토요일": "토", "일요일": "일"}
MEAL_ALIASES = {
    "breakfast": ["아침", "조식"],
    "lunch": ["점심", "중식"],
    "dinner": ["저녁", "석식"],
}
MEAL_KO = {"breakfast": "아침", "lunch": "점심", "dinner": "저녁"}
MEAL_FROM_KO = {"아침": "breakfast", "조식": "breakfast", "점심": "lunch", "중식": "lunch", "저녁": "dinner", "석식": "dinner"}
SOURCE_ALIASES = {
    "mobileadmin": [
        "학생식당", "학식", "학생회관", "제1학생회관", "제2학생회관", "제3학생회관", "제4학생회관",
        "생활과학대학", "교내식당", "교내 식당",
    ],
    "dorm": ["생활관", "기숙사", "관생", "생활관 식당", "기숙사 식당"],
}
CAFETERIA_NAMES = ["제1학생회관", "제2학생회관", "제3학생회관", "제4학생회관", "생활과학대학"]
CAFETERIA_ALIASES = {
    "제1학생회관": ["제1학생회관", "1학생회관", "1학"],
    "제2학생회관": ["제2학생회관", "2학생회관", "2학"],
    "제3학생회관": ["제3학생회관", "3학생회관", "3학"],
    "제4학생회관": ["제4학생회관", "4학생회관", "4학"],
    "생활관 식당": ["생활관", "기숙사", "기숙사 식당", "관생"],
    "생활과학대학": ["생활과학대학", "생활대"],
    "학생식당": ["학생식당", "학식", "학생회관"],
    "교직원 식당": ["교직원", "직원 식당", "교직원 식당"],
}
AMBIGUOUS_CAFETERIA_ALIASES = {
    "공대 식당": ["공대식당", "공대 식당", "공과대학 식당"],
    "농대 식당": ["농대식당", "농대 식당", "농업생명과학대학 식당"],
    "중앙도서관 근처 식당": ["중앙도서관근처식당", "중앙도서관 근처 식당", "도서관 근처 식당"],
    "상록회관": ["상록회관", "상록"],
}
MOBILE_URL = "https://mobileadmin.cnu.ac.kr/food/index.jsp"
DORM_URL = "https://dorm.cnu.ac.kr/html/kr/sub04/sub04_040301.html"
DATE_DOT_RE = re.compile(r"(20\d{2})[.\-/](\d{1,2})[.\-/](\d{1,2})")
MOBILE_GO_TAB_RE = re.compile(r"goTab\(['\"]?(20\d{2}\.\d{2}\.\d{2})['\"]?\).*?<span>\s*20\d{2}\.\d{2}\.\d{2}\((.)\)", re.S)
DORM_DATE_LINK_RE = re.compile(r"href=[\"']([^\"']*\?dt=(20\d{2}-\d{2}-\d{2})[^\"']*)[\"'][^>]*>\s*<span>\s*([월화수목금토일])요일", re.S)
HANGUL_RE = re.compile(r"[가-힣]")


@dataclass
class Cell:
    tag: str
    text: str
    attrs: dict[str, str]


class TableParser(HTMLParser):
    """Small table extractor used when bs4/lxml is unavailable in grading envs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[dict[str, str], list[list[Cell]]]] = []
        self._table_depth = 0
        self._table_attrs: dict[str, str] = {}
        self._rows: list[list[Cell]] = []
        self._in_tr = False
        self._row: list[Cell] = []
        self._in_cell = False
        self._cell_tag = ""
        self._cell_attrs: dict[str, str] = {}
        self._cell_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_d = {k: (v or "") for k, v in attrs}
        if tag == "table":
            if self._table_depth == 0:
                self._table_attrs = attrs_d
                self._rows = []
            self._table_depth += 1
        elif self._table_depth and tag == "tr":
            self._in_tr = True
            self._row = []
        elif self._in_tr and tag in {"td", "th"}:
            self._in_cell = True
            self._cell_tag = tag
            self._cell_attrs = attrs_d
            self._cell_parts = []
        elif self._in_cell and tag == "br":
            self._cell_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self._in_cell and tag in {"td", "th"}:
            self._row.append(Cell(self._cell_tag, _clean_cell_text("".join(self._cell_parts)), self._cell_attrs))
            self._in_cell = False
        elif self._in_tr and tag == "tr":
            if self._row:
                self._rows.append(self._row)
            self._in_tr = False
        elif self._table_depth and tag == "table":
            self._table_depth -= 1
            if self._table_depth == 0:
                self.tables.append((self._table_attrs, self._rows))


def _clean_cell_text(text: str) -> str:
    text = html_lib.unescape(text or "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*", "\n", text)
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln).strip()


def _strip_tags(html: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", html or "", flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return _clean_cell_text(text)


def _extract_tables(html: str) -> list[tuple[dict[str, str], list[list[Cell]]]]:
    parser = TableParser()
    try:
        parser.feed(html or "")
    except Exception:
        return []
    return parser.tables


def _iso_from_parts(y: str, m: str, d: str) -> str:
    return f"{int(y):04d}-{int(m):02d}-{int(d):02d}"


def normalize_date(value: str | None) -> str | None:
    if not value:
        return None
    m = DATE_DOT_RE.search(value.strip())
    if not m:
        return None
    return _iso_from_parts(m.group(1), m.group(2), m.group(3))


def date_to_dot(value: str) -> str:
    y, m, d = value.split("-")
    return f"{y}.{m}.{d}"


def weekday_for_date(value: str | None) -> str | None:
    if not value:
        return None
    try:
        return WEEKDAYS[datetime.strptime(value, "%Y-%m-%d").weekday()]
    except Exception:
        return None


def _compact_query(text: str) -> str:
    return re.sub(r"\s+", "", text or "")


def parse_menu_query(query: str, now: datetime | None = None) -> dict[str, Any]:
    q = query or ""
    compact_q = _compact_query(q)
    date_info = parse_relative_date(q, now=now)
    target_date = date_info.get("target_date")
    weekday = date_info.get("weekday")

    meal: str | None = None
    # "학식"은 식당 유형 표현이기도 하므로 "저녁 학식" 같은 질문에서
    # 점심으로 먼저 고정하지 않는다. 명시적 식사명(아침/점심/저녁)을 우선한다.
    for key, aliases in MEAL_ALIASES.items():
        if any(alias in q for alias in aliases):
            meal = key
            break
    if meal is None and any(x in q for x in ["학식", "오늘 밥", "점심 메뉴", "학생식당 메뉴"]):
        meal = "lunch"

    matched_cafeteria: str | None = None
    cafeteria_match_type = "none"
    cafeteria_keywords: list[str] = []
    for canonical, aliases in sorted(CAFETERIA_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        hits = [alias for alias in aliases if _compact_query(alias) in compact_q]
        if hits:
            matched_cafeteria = canonical
            cafeteria_match_type = "exact" if canonical not in {"학생식당", "교직원 식당"} else "generic"
            cafeteria_keywords.extend(hits + [canonical])
            break
    if matched_cafeteria is None:
        for label, aliases in AMBIGUOUS_CAFETERIA_ALIASES.items():
            hits = [alias for alias in aliases if _compact_query(alias) in compact_q]
            if hits:
                matched_cafeteria = label
                cafeteria_match_type = "ambiguous"
                cafeteria_keywords.extend(hits + [label])
                break

    source_preference: list[str] = []
    for source, aliases in SOURCE_ALIASES.items():
        if any(_compact_query(alias) in compact_q for alias in aliases):
            source_preference.append(source)
    if matched_cafeteria == "생활관 식당":
        source_preference = ["dorm"] + [s for s in source_preference if s != "dorm"]
    elif matched_cafeteria in {"제1학생회관", "제2학생회관", "제3학생회관", "제4학생회관", "생활과학대학", "학생식당", "교직원 식당"}:
        source_preference = ["mobileadmin"] + [s for s in source_preference if s != "mobileadmin"]
    elif not source_preference:
        if "밥" in q or "메뉴" in q or "식단" in q:
            source_preference = ["mobileadmin", "dorm"]
        else:
            source_preference = ["mobileadmin"]

    user_type = None
    if any(x in q for x in ["교직원", "직원"]):
        user_type = "staff"
    elif any(x in q for x in ["학생", "학식", "학생식당"]):
        user_type = "student"

    return {
        "target_date": target_date,
        "weekday": weekday,
        "date_source": date_info.get("date_source"),
        "is_relative_date": date_info.get("is_relative"),
        "today": date_info.get("today"),
        "original_expression": date_info.get("original_expression"),
        "resolved_text": date_info.get("resolved_text"),
        "meal": meal,
        "cafeteria_type": "dorm" if source_preference and source_preference[0] == "dorm" else "student",
        "cafeteria_keywords": list(dict.fromkeys(cafeteria_keywords)),
        "matched_cafeteria": matched_cafeteria,
        "cafeteria_match_type": cafeteria_match_type,
        "source_preference": list(dict.fromkeys(source_preference)),
        "user_type": user_type,
        "asks_hours": any(
            x in q
            for x in [
                "운영시간",
                "운영 시간",
                "운영해",
                "운영하",
                "운영 여부",
                "운영여부",
                "영업",
                "몇 시",
                "몇시",
                "문 열",
                "문열",
                "문닫",
                "문 닫",
                "열어",
                "닫아",
            ]
        ),
        "asks_price": any(x in q for x in ["가격", "금액", "얼마", "식권"]),
    }

def extract_mobileadmin_date_links(html: str) -> dict[str, str]:
    links: dict[str, str] = {}
    for m in re.finditer(r"goTab\(['\"]?(20\d{2}\.\d{2}\.\d{2})['\"]?\).*?<span>\s*(20\d{2}\.\d{2}\.\d{2})\(([월화수목금토일])\)", html or "", re.S):
        iso = normalize_date(m.group(1))
        if iso:
            links[iso] = m.group(3)
    return links


def extract_dorm_date_links(html: str, base_url: str) -> dict[str, dict[str, str]]:
    links: dict[str, dict[str, str]] = {}
    for href, date, weekday in DORM_DATE_LINK_RE.findall(html or ""):
        iso = normalize_date(date)
        if iso:
            links[iso] = {"weekday": weekday, "url": urljoin(base_url, href)}
    return links


def _current_mobile_date(html: str) -> str | None:
    for pat in [r'name=["\']searchYmd["\']\s+value=["\']([^"\']+)', r'<span class=["\']term["\']>\s*([^<]+)']:
        m = re.search(pat, html or "", re.I)
        if m:
            date = normalize_date(m.group(1))
            if date:
                return date
    return None


def _current_dorm_date(html: str) -> str | None:
    m = re.search(r'<div class=["\']diet_table_top["\']>\s*<strong>\s*(20\d{2}-\d{2}-\d{2})', html or "", re.I)
    if m:
        return m.group(1)
    return normalize_date((html or "")[:5000])


def _clean_menu_lines(text: str) -> list[str]:
    text = re.sub(r"\([^가-힣)]*included[^)]*\)", "", text or "", flags=re.I)
    lines: list[str] = []
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip(" -*·•")
        if not line:
            continue
        if line in {"메뉴운영내역", "운영안함"}:
            lines.append(line)
            continue
        if not HANGUL_RE.search(line) and not re.match(r"메인[A-Z]|정식", line):
            continue
        # Remove English translations mixed after Korean dorm menu blocks.
        if len(re.findall(r"[A-Za-z]", line)) > len(re.findall(r"[가-힣]", line)) * 2 and not re.match(r"메인[A-Z]|정식", line):
            continue
        lines.append(line)
    return lines


def _record_from_menu_text(*, source: str, source_title: str, date: str | None, weekday: str | None, cafeteria: str, meal: str | None, user_type: str | None, text: str, url: str) -> dict[str, Any] | None:
    lines = _clean_menu_lines(text)
    if not lines:
        return None
    status = "closed" if any("운영안함" in line for line in lines) and len(lines) <= 2 else None
    if lines == ["메뉴운영내역"]:
        return None
    if status == "closed":
        return {
            "source": source,
            "source_title": source_title,
            "date": date,
            "weekday": weekday,
            "cafeteria": cafeteria,
            "meal": meal,
            "user_type": user_type,
            "menu_name": "운영안함",
            "price": None,
            "items": [],
            "status": status,
            "raw_text": "운영안함",
            "url": url,
        }
    menu_name = lines[0]
    price = None
    price_match = re.search(r"\((\d{3,6})\)", menu_name)
    if price_match:
        price = price_match.group(1)
    items = lines[1:] if re.match(r"^(정식|메인[A-Z])", menu_name) else lines
    return {
        "source": source,
        "source_title": source_title,
        "date": date,
        "weekday": weekday,
        "cafeteria": cafeteria,
        "meal": meal,
        "user_type": user_type,
        "menu_name": menu_name,
        "price": price,
        "items": items[:40],
        "status": None,
        "raw_text": "\n".join(lines[:60]),
        "url": url,
    }


def parse_mobileadmin_menu(html: str, base_url: str = MOBILE_URL) -> list[dict[str, Any]]:
    date = _current_mobile_date(html)
    weekday = weekday_for_date(date)
    m = re.search(r'<span class=["\']loca["\']>\s*([월화수목금토일])요일', html or "", re.I)
    if m:
        weekday = m.group(1)
    tables = _extract_tables(html)
    target_table = None
    for attrs, rows in tables:
        text = " ".join(cell.text for row in rows for cell in row)
        if "제1학생회관" in text and ("조식" in text or "중식" in text or "석식" in text):
            target_table = rows
            break
    if not target_table:
        return []
    header_cells = [cell.text for cell in target_table[0] if cell.tag == "th"]
    cafeterias = [h for h in header_cells if h not in {"구분", ""}]
    if not cafeterias:
        cafeterias = CAFETERIA_NAMES
    records: list[dict[str, Any]] = []
    current_meal: str | None = None
    for row in target_table[1:]:
        cells = [cell.text for cell in row]
        if not cells:
            continue
        idx = 0
        first = cells[0]
        if first in MEAL_FROM_KO:
            current_meal = MEAL_FROM_KO[first]
            idx = 1
        if idx >= len(cells):
            continue
        user_text = cells[idx]
        user_type = "staff" if "직원" in user_text else "student" if "학생" in user_text else None
        idx += 1
        menu_cells = cells[idx:]
        if not current_meal or not menu_cells:
            continue
        if len(menu_cells) == len(cafeterias):
            mapped_cafeterias = cafeterias
        elif len(menu_cells) == len(cafeterias) - 1:
            # Some mobileadmin rows use rowspan for the first cafeteria column.
            mapped_cafeterias = cafeterias[1:]
        else:
            mapped_cafeterias = cafeterias[: len(menu_cells)]
        for cafeteria, menu_text in zip(mapped_cafeterias, menu_cells):
            rec = _record_from_menu_text(
                source="mobileadmin",
                source_title="충남대학교 식당",
                date=date,
                weekday=weekday,
                cafeteria=cafeteria,
                meal=current_meal,
                user_type=user_type,
                text=menu_text,
                url=base_url,
            )
            if rec:
                records.append(rec)
    return records


def _split_dorm_sets(text: str) -> list[tuple[str, str]]:
    lines = _clean_menu_lines(text)
    starts = [idx for idx, line in enumerate(lines) if re.match(r"^메인[A-Z]", line)]
    if not starts:
        return [("생활관 식단", "\n".join(lines))] if lines else []
    out: list[tuple[str, str]] = []
    for pos, start in enumerate(starts):
        end = starts[pos + 1] if pos + 1 < len(starts) else len(lines)
        seg = lines[start:end]
        if len(seg) > 1:
            out.append((seg[0], "\n".join(seg)))
    return out


def parse_dorm_menu(html: str, base_url: str = DORM_URL) -> list[dict[str, Any]]:
    date = _current_dorm_date(html)
    weekday = weekday_for_date(date)
    tables = _extract_tables(html)
    target_table = None
    for attrs, rows in tables:
        text = " ".join(cell.text for row in rows for cell in row)
        cls = attrs.get("class", "")
        if ("diet_table" in cls or "오늘의식단" in text) and all(k in text for k in ["아침", "점심", "저녁"]):
            target_table = rows
            break
    if not target_table or len(target_table) < 2:
        return []
    headers = [cell.text for cell in target_table[0] if cell.text in MEAL_FROM_KO]
    if not headers:
        headers = ["아침", "점심", "저녁"]
    data_cells: list[Cell] = []
    for row in target_table[1:]:
        data_cells.extend([cell for cell in row if cell.tag == "td"])
        if data_cells:
            break
    records: list[dict[str, Any]] = []
    for idx, cell in enumerate(data_cells[: len(headers)]):
        meal_ko = cell.attrs.get("data-cell-header") or headers[idx]
        meal = MEAL_FROM_KO.get(meal_ko, MEAL_FROM_KO.get(headers[idx]))
        for menu_name, set_text in _split_dorm_sets(cell.text):
            rec = _record_from_menu_text(
                source="dorm",
                source_title="충남대학교 학생생활관 오늘의 식단",
                date=date,
                weekday=weekday,
                cafeteria="생활관 식당",
                meal=meal,
                user_type=None,
                text=set_text,
                url=base_url,
            )
            if rec:
                rec["menu_name"] = menu_name
                records.append(rec)
    return records


def score_menu_item(record: dict[str, Any], menu_query: dict[str, Any]) -> float:
    score = 0.0
    if menu_query.get("target_date") and record.get("date") == menu_query["target_date"]:
        score += 50
    if menu_query.get("weekday") and record.get("weekday") == menu_query["weekday"]:
        score += 20
    if menu_query.get("meal") and record.get("meal") == menu_query["meal"]:
        score += 30
    if record.get("source") in (menu_query.get("source_preference") or []):
        pref = menu_query["source_preference"].index(record.get("source"))
        score += max(5, 20 - pref * 5)
    cafe_text = str(record.get("cafeteria") or "")
    matched_cafeteria = menu_query.get("matched_cafeteria")
    if matched_cafeteria and menu_query.get("cafeteria_match_type") == "exact" and matched_cafeteria in cafe_text:
        score += 40
    for keyword in menu_query.get("cafeteria_keywords") or []:
        if keyword in cafe_text or (keyword in {"학생식당", "학식", "교내식당", "밥", "학생회관"} and record.get("source") == "mobileadmin"):
            score += 30
        if keyword in {"생활관", "기숙사", "관생", "생활관 식당"} and record.get("source") == "dorm":
            score += 30
    if menu_query.get("user_type") and record.get("user_type") == menu_query["user_type"]:
        score += 10
    if record.get("status") == "closed":
        score -= 15
    if record.get("items"):
        score += min(8, len(record["items"]))
    return score
