from __future__ import annotations

import re

from src.tool_types import ToolResult, ToolResultItem
from src.tools.common import compact_prompt_text, fetch_html_text, score_text

SCHOLARSHIP_INFO_URL = "https://plus.cnu.ac.kr/html/hub/support/support_030302.html"
SOURCE_TITLE = "충남대학교 Plus 교내장학금"

SCHOLARSHIP_TERMS = (
    "장학", "장학금", "장학생", "장학제도", "교내장학", "교내장학금",
    "성적우수", "학업증진", "격려", "엘리트", "복지장학", "cnu복지",
    "백마", "영탑", "외국어성적우수", "토익", "toeic", "toefl",
    "보훈", "새터민", "학생활동", "정심화", "법인장학",
)
NOTICE_LIKE_TERMS = (
    "공지", "공지사항", "최근", "최신", "새글", "게시글", "올라온",
    "모집", "선발 공지", "신청 안내", "국가장학금 신청",
    "국가근로", "근로장학",
)
GUIDE_LIKE_TERMS = (
    "종류", "설명", "제도", "조건", "기준", "금액", "얼마", "평균평점",
    "평점", "받을 수", "대상", "자격", "뭐", "무엇", "알려",
)

FALLBACK_OVERVIEW = (
    "충남대학교 교내장학금은 공식 안내 페이지에서 신입생 장학금, 재학생 장학금, 법인 장학금으로 구분해 안내합니다. "
    "재학생 장학금에는 성적 장학금, 복지 장학금, 특별 장학금 등이 있으며, 장학금별 선발기준과 직전학기 평균평점 기준이 다릅니다. "
    "등록금일부A급은 수업료 II 상당액, 등록금일부B급은 수업료 II 상당액의 반액, 등록금일부C급은 수업료 I 상당액으로 안내됩니다."
)


def _compact_key(text: str | None) -> str:
    return re.sub(r"\s+", "", str(text or "").lower())


def is_scholarship_info_query(question: str) -> bool:
    q = _compact_key(question)
    if not any(_compact_key(term) in q for term in SCHOLARSHIP_TERMS):
        return False
    if any(_compact_key(term) in q for term in NOTICE_LIKE_TERMS):
        return False
    return True


def _find_section(text: str, heading: str, next_headings: tuple[str, ...]) -> str:
    if heading == "재학생 장학금":
        marker = "\n재학생 장학금\n구분"
        start = text.find(marker)
        if start >= 0:
            start += 1
        else:
            start = text.rfind("\n재학생 장학금\n")
    else:
        start = text.find(f"\n{heading}\n")
        if start < 0 and text.startswith(f"{heading}\n"):
            start = 0
    if start < 0:
        return ""
    end_candidates = []
    for next_heading in next_headings:
        pos = text.find(f"\n{next_heading}\n", start + len(heading))
        if pos >= 0:
            end_candidates.append(pos)
    end = min(end_candidates) if end_candidates else len(text)
    return text[start:end].strip()


def _table_rows(section: str) -> list[str]:
    rows = []
    current = ""
    for line in section.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if "|" in line and len(line) >= 12:
            if current and (current.rstrip().endswith("※") or line.startswith("자격취득일부터")):
                current = f"{current} {line}"
            else:
                if current:
                    rows.append(current)
                current = line
        elif current and (
            current.rstrip().endswith("※")
            or line.startswith(("자격취득일부터", "재학중", "재학 중"))
        ):
            current = f"{current} {line}"
        elif current and len(line) > 18:
            current = f"{current} {line}"
        elif current:
            if current:
                rows.append(current)
            current = ""
    if current:
        rows.append(current)
    return rows


def _split_cells(row: str) -> list[str]:
    return [cell.strip() for cell in row.split("|") if cell.strip()]


def _name_cells(row: str) -> list[str]:
    cells = _split_cells(row)
    if not cells:
        return []
    return cells[:2]


def _name_matches(cell: str, keyword: str) -> bool:
    cell_key = _compact_key(cell)
    keyword_key = _compact_key(keyword)
    return cell_key == keyword_key or (len(keyword_key) >= 3 and cell_key.startswith(keyword_key))


def _rows_by_names(section: str, names: tuple[str, ...], limit: int = 8) -> list[str]:
    rows = []
    seen = set()
    for row in _table_rows(section):
        if not any(_name_matches(cell, name) for cell in _name_cells(row) for name in names):
            continue
        row_key = _compact_key(row)
        if row_key in seen:
            continue
        seen.add(row_key)
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def _rows_matching(section: str, keywords: tuple[str, ...], limit: int = 8) -> list[str]:
    rows = []
    seen = set()
    for row in _table_rows(section):
        row_key = _compact_key(row)
        if not any(_compact_key(keyword) in row_key for keyword in keywords):
            continue
        if row_key in seen:
            continue
        seen.add(row_key)
        rows.append(row)
        if len(rows) >= limit:
            break
    return rows


def _rows_to_text(rows: list[str], limit: int = 1400) -> str:
    if not rows:
        return ""
    text = " / ".join(re.sub(r"\s*\|\s*", " | ", row).strip() for row in rows)
    return compact_prompt_text(text, limit=limit)


def _extract_note_summary(text: str) -> str:
    notes = []
    for phrase in (
        "등록금일부A급: 수업료Ⅱ 상당액",
        "등록금일부B급: 수업료Ⅱ 상당액의 반액",
        "등록금일부C급: 수업료Ⅰ 상당액",
        "학점취득 기준은 직전학기 기준을 적용 (직전학기 15학점 이상 이수)",
    ):
        if phrase in text:
            notes.append(phrase)
    return " / ".join(notes)


def _query_kind(question: str) -> str:
    q = _compact_key(question)
    if "신입생" in q:
        return "freshman"
    if "법인" in q or "정심화" in q or "동원" in q:
        return "foundation"
    if "외국어" in q or "토익" in q or "toeic" in q or "toefl" in q:
        return "language"
    if "복지" in q or "백마" in q or "영탑" in q:
        return "welfare"
    if "성적" in q or "성적우수" in q or "학업증진" in q or "격려" in q or "엘리트" in q:
        return "merit"
    if "보훈" in q or "새터민" in q:
        return "special"
    if "재학생" in q:
        return "enrolled"
    return "overview"


def _build_items(question: str, text: str, *, used_cache: bool) -> list[ToolResultItem]:
    freshman = _find_section(text, "신입생 장학금", ("참고사항", "재학생 장학금", "법인 장학금"))
    enrolled = _find_section(text, "재학생 장학금", ("법인 장학금",))
    foundation = _find_section(text, "법인 장학금", ())
    kind = _query_kind(question)
    note_summary = _extract_note_summary(text)

    if kind == "freshman":
        rows = _rows_by_names(
            freshman,
            ("CNU Honor Scholarship", "CNU Community Scholarship", "MEGA CNUGLOBAL", "글로벌엘리트", "대전", "성적우수"),
            limit=7,
        )
        title = "신입생 교내장학금"
        snippet = "신입생 장학금은 성적장학금, 복지장학금, 특별장학금 등으로 구분되며 장학명별 장학금액·선발기준·계속지급 평균평점이 다릅니다."
        content = _rows_to_text(rows, 1800)
        section = "freshman"
    elif kind in {"merit", "enrolled"}:
        rows = _rows_by_names(enrolled, ("성적우수", "학업증진", "격려", "엘리트", "우수(대학원)"), limit=7)
        title = "재학생 성적 장학금"
        snippet = "재학생 성적 장학금에는 성적우수, 학업증진, 격려, 엘리트, 우수(대학원) 등이 안내되어 있습니다."
        content = _rows_to_text(rows, 1800)
        section = "enrolled_merit"
    elif kind == "welfare":
        rows = _rows_by_names(enrolled, ("백마", "CNU복지", "영탑A", "영탑B"), limit=6)
        title = "재학생 복지 장학금"
        snippet = "재학생 복지 장학금에는 백마, CNU복지, 영탑A, 영탑B 등이 안내되어 있습니다."
        content = _rows_to_text(rows, 1600)
        section = "enrolled_welfare"
    elif kind == "language":
        rows = _rows_by_names(enrolled, ("외국어성적우수",), limit=4)
        title = "외국어성적우수 장학금"
        snippet = "외국어성적우수 장학금은 TOEIC/TOEFL 성적 기준과 자격취득일·재학 중 수혜 제한을 함께 확인해야 합니다."
        content = _rows_to_text(rows, 1200)
        section = "language"
    elif kind == "special":
        rows = _rows_by_names(enrolled, ("보훈", "새터민", "학생활동", "체육특기자"), limit=6)
        title = "재학생 특별 장학금"
        snippet = "특별 장학금에는 보훈, 새터민, 학생활동, 체육특기자 등 대상별 장학금이 안내되어 있습니다."
        content = _rows_to_text(rows, 1500)
        section = "special"
    elif kind == "foundation":
        rows = _rows_by_names(foundation, ("정심화", "동원"), limit=4)
        title = "법인 장학금"
        snippet = "법인 장학금은 별도 명칭, 장학금액, 선발기준, 평균평점 기준으로 안내됩니다."
        content = _rows_to_text(rows, 1000)
        section = "foundation"
    else:
        rows = []
        rows.extend(_rows_by_names(enrolled, ("성적우수", "학업증진", "격려", "CNU복지", "영탑A", "외국어성적우수"), limit=6))
        rows.extend(_rows_by_names(foundation, ("정심화",), limit=1))
        title = "교내장학금 제도 안내"
        snippet = "충남대학교 교내장학금은 신입생 장학금, 재학생 장학금, 법인 장학금으로 구분됩니다."
        content = _rows_to_text(rows, 2000)
        section = "overview"

    if note_summary:
        content = compact_prompt_text(f"{content} 참고사항: {note_summary}", limit=2200)
    if not content:
        content = FALLBACK_OVERVIEW

    score = score_text(question, title=title, content=f"{snippet} {content}", source_title=SOURCE_TITLE)
    return [
        ToolResultItem(
            title=title,
            url=SCHOLARSHIP_INFO_URL,
            source_title=SOURCE_TITLE,
            content_kind="scholarship_info",
            snippet=snippet,
            content=content,
            score=score,
            confidence="high" if text else "medium",
            match_type="official_scholarship_page",
            filter_reason="scholarship guide query",
            metadata={"query_kind": kind, "section": section, "used_page_cache": used_cache},
        )
    ]


def crawl_scholarship_info(question: str, label: int = 1) -> ToolResult:
    title, text, error, used_cache, content_type = fetch_html_text(SCHOLARSHIP_INFO_URL)
    if not text:
        item = ToolResultItem(
            title="교내장학금 제도 안내",
            url=SCHOLARSHIP_INFO_URL,
            source_title=SOURCE_TITLE,
            content_kind="scholarship_info",
            snippet="교내장학금 안내 페이지를 실시간으로 읽지 못해 공식 링크와 기본 확인 항목을 안내합니다.",
            content=FALLBACK_OVERVIEW,
            score=score_text(question, title="교내장학금 제도 안내", content=FALLBACK_OVERVIEW, source_title=SOURCE_TITLE),
            confidence="medium",
            match_type="official_scholarship_page_fallback",
            filter_reason="live fetch failed",
            metadata={"query_kind": _query_kind(question)},
        )
        return ToolResult(
            tool_name="scholarship_tool",
            label=label,
            query=question,
            success=True,
            items=[item],
            error=f"교내장학금 안내 페이지 실시간 조회 실패: {error or 'empty response'}",
            used_cache=used_cache,
            debug_info={"source_url": SCHOLARSHIP_INFO_URL, "content_type": content_type},
        )

    items = _build_items(question, text, used_cache=used_cache)
    return ToolResult(
        tool_name="scholarship_tool",
        label=label,
        query=question,
        success=True,
        items=items,
        error=None,
        used_cache=used_cache,
        debug_info={
            "source_url": SCHOLARSHIP_INFO_URL,
            "page_title": title,
            "content_type": content_type,
            "query_kind": items[0].metadata.get("query_kind") if items else None,
        },
    )
