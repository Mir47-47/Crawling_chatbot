from __future__ import annotations

import html as html_lib
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from src.attachment_reader import extract_attachment_text
from src.board_discovery import classify_board_link, discover_boards, is_detail_url
from src.department_discovery import discover_department_seeds
from src.department_match import department_match_type, text_matches_department
from src.tool_types import ToolResult, ToolResultItem, tool_result_from_error
from src.tools.common import (
    ATTACHMENT_EXTS,
    ATTACHMENT_HINTS,
    allowed_domains,
    compact,
    dedupe_items,
    env_bool,
    env_int,
    extract_links,
    first_date,
    html_to_text,
    load_source_config,
    score_text,
    seeds_for_department,
    seeds_for_label,
)
from src.url_utils import is_allowed_url, normalize_url
from src.web_fetcher import fetch_url

GENERIC_LINK_TITLES = {
    "본문 바로가기", "사이드메뉴 바로가기", "주요메뉴 바로가기", "네비게이션메뉴",
    "통합검색 열기 버튼", "url복사", "sns", "print", "facebook", "카카오톡", "naver",
    "로그인", "login", "eng", "홈", "cnu", "웹메일", "cnu포털", "사이트맵", "충남대학교 로고",
    "홈페이지 바로가기 클릭☞", "홈페이지바로가기 클릭☞",
}
ROOT_SEED_TYPES = {"notice_root", "site_root"}
BOARD_NAME_PATTERNS = [
    "학부공지", "대학원공지", "교육대학원공지", "학사공지", "장학공지", "일반공지",
    "사업단 소식", "사업단소식", "새소식", "자료실", "동문게시판", "백마게시판", "공지/과제",
]


def _norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", title or "").strip().lower()


def _is_pagination_title(title: str) -> bool:
    norm = _norm_title(title)
    if re.fullmatch(r"\d{1,4}", norm):
        return True
    return any(token in norm for token in ("페이지로 이동", "마지막 페이지", "처음 페이지", "이전 페이지", "다음 페이지", "전체목록"))


def _is_generic_link(title: str, url: str, current_url: str) -> bool:
    norm = _norm_title(title)
    if not norm or norm in {t.lower() for t in GENERIC_LINK_TITLES} or _is_pagination_title(title):
        return True
    if "바로가기" in norm and len(norm) <= 20:
        return True
    if url.rstrip("/") == current_url.rstrip("/"):
        return True
    return False


def _is_detail_like(url: str) -> bool:
    return is_detail_url(url)


def _looks_like_login_page(title: str, content: str) -> bool:
    text = f"{title}\n{content}"
    login_markers = ["아이디저장", "비밀번호", "포털에서 비밀번호", "홈페이지 및 게시권한"]
    return ("로그인" in text and "비밀번호" in text) or sum(1 for marker in login_markers if marker in text) >= 2


def _strip_board_neighbor_links(text: str) -> str:
    """Remove previous/next/list fragments from detail pages.

    Many CNU department boards append "이전글/다음글" titles at the bottom.
    Those titles are useful for navigation but must not make an unrelated
    notice look relevant to the user's topic.
    """
    text = text or ""
    text = re.sub(r"\s*(?:목록\s*)?(?:이전글|다음글)\s+.*$", "", text, flags=re.S)
    text = re.sub(r"\s*목록\s*$", "", text)
    return text.strip()


def _explicit_board_name(query: str) -> str | None:
    compact_query = re.sub(r"\s+", "", query or "")
    for name in BOARD_NAME_PATTERNS:
        if re.sub(r"\s+", "", name) in compact_query:
            return name
    return None


def _compact_korean(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "")


def _seed_matches_explicit_board(seed: dict[str, Any], explicit_board_name: str) -> bool:
    """Match user board names to heterogeneous department board labels."""
    board_key = _compact_korean(explicit_board_name)
    title = str(seed.get("title", ""))
    url = str(seed.get("url", "")).lower()
    title_key = _compact_korean(title)
    non_undergrad_markers = (
        "동아리", "학생회", "community/council", "council.do",
        "대학원", "/grad/", "grad/notice", "notice02", "notice03",
        "자료실", "서식", "faq", "movie.do", "past-board",
    )
    if board_key and board_key in title_key:
        if board_key in {"학부공지", "학사공지"} and any(marker in title_key or marker in url for marker in non_undergrad_markers):
            return False
        return True
    if board_key in {"학부공지", "학사공지"}:
        if any(marker in title_key or marker in url for marker in non_undergrad_markers):
            return False
        # Many department sites name the undergraduate/academic board simply
        # "공지사항" while the URL carries undergrad/notice.
        return (
            (("공지사항" in title or "공지" in title) and any(marker in url for marker in ("notice/notice", "/notice.do", "/bachelor", "notice01", "notice-02", "undergrad")))
            or "학부" in title
            or "학사" in title
            or "undergrad" in url
            or "/board/notice" in url
        )
    if board_key == "장학공지":
        return "장학" in title or "scholar" in url
    if board_key in {"대학원공지", "일반대학원"}:
        return "대학원" in title or "grad" in url
    return False


def _is_generic_notice_query(query: str) -> bool:
    """True when the user did not name a specific sub-board.

    In that case we should show recent posts from discovered notice boards
    instead of over-searching every unrelated page.
    """
    if _explicit_board_name(query) is not None:
        return False
    # If the question names a concrete topic, do relevance search across board
    # details instead of just returning the newest posts.
    topic_terms = [
        "장학", "장학금", "등록금", "수강", "졸업", "휴학", "복학", "기숙사",
        "학생생활관", "현장실습", "채용", "모집", "신청", "선발", "교환학생",
        "국가근로", "해외봉사", "비교과",
    ]
    return not any(term in (query or "") for term in topic_terms)


def _is_schoolwide_notice_query(query: str) -> bool:
    q = re.sub(r"\s+", "", query or "")
    school_terms = [
        "학교전체", "충남대전체", "전체공지", "학교공지", "대학교공지",
        "충남대공지", "백마광장", "대표홈페이지", "공통공지",
    ]
    return any(term in q for term in school_terms)


PUBLIC_CNU_HOSTS = {
    "plus.cnu.ac.kr",
    "www.cnu.ac.kr",
    "ipsi.cnu.ac.kr",
    "mobileadmin.cnu.ac.kr",
    "dorm.cnu.ac.kr",
}
SHARED_CNU_HOSTS = PUBLIC_CNU_HOSTS | {"homepage.cnu.ac.kr"}


def _department_url_slugs(url: str) -> set[str]:
    """Return URL tokens that identify a department-owned site.

    CNU department sites are inconsistent:
    - english.cnu.ac.kr/english/...
    - korean.cnu.ac.kr/korean/...
    - homepage.cnu.ac.kr/cnupsy/...

    The host and first path segment are both useful. Public/global hosts such
    as plus.cnu.ac.kr must not make a school-wide notice look like a department
    notice just because it was linked from a department home page.
    """
    parsed = urlparse(url or "")
    host = (parsed.hostname or "").lower()
    slugs: set[str] = set()
    if host.endswith(".cnu.ac.kr"):
        subdomain = host[: -len(".cnu.ac.kr")].split(".")[0]
        if subdomain and host not in SHARED_CNU_HOSTS and subdomain not in {"homepage"}:
            slugs.add(subdomain)
    parts = [part.lower() for part in (parsed.path or "").split("/") if part]
    if parts:
        first = parts[0]
        if first not in {"html", "kr", "_prog", "uadm", "food"}:
            slugs.add(first)
    return slugs


def _is_department_local_url(candidate_url: str, seed_url: str) -> bool:
    """True when candidate belongs to the same department site as seed_url."""
    candidate = urlparse(candidate_url or "")
    seed = urlparse(seed_url or "")
    candidate_host = (candidate.hostname or "").lower()
    seed_host = (seed.hostname or "").lower()
    if not candidate_host or not seed_host:
        return False
    if candidate_host == seed_host and candidate_host not in SHARED_CNU_HOSTS:
        return True
    if candidate_host in PUBLIC_CNU_HOSTS:
        return False
    return bool(_department_url_slugs(candidate_url) & _department_url_slugs(seed_url))


NOTICE_DATE_RE = re.compile(
    r"(?<!\d)((?:20)?\d{2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)"
)


def _extract_notice_date(value: str | None) -> str:
    """Extract and normalize CNU board dates.

    Many department boards show list dates as ``26.06.02`` while central
    boards use ``2026-06-02``.  Recent-notice filtering depends on this date,
    so normalize both forms to ISO ``YYYY-MM-DD``.
    """
    match = NOTICE_DATE_RE.search(value or "")
    if not match:
        return ""
    year = int(match.group(1))
    if year < 100:
        year += 2000
    month = int(match.group(2))
    day = int(match.group(3))
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


def _extract_last_notice_date(value: str | None) -> str:
    matches = list(NOTICE_DATE_RE.finditer(value or ""))
    for match in reversed(matches):
        normalized = _extract_notice_date(match.group(0))
        if normalized:
            return normalized
    return ""


def _date_key(value: str | None) -> tuple[int, int, int]:
    normalized = _extract_notice_date(value)
    if not normalized:
        return (0, 0, 0)
    y, m, d = normalized.split("-")
    return (int(y), int(m), int(d))


def _parse_notice_date(value: str | None) -> date | None:
    y, m, d = _date_key(value)
    if not y:
        return None
    try:
        return date(y, m, d)
    except ValueError:
        return None


def _tool_today() -> date:
    today_raw = os.getenv("CNU_TOOL_TODAY", "").strip()
    if today_raw:
        try:
            return datetime.strptime(today_raw, "%Y-%m-%d").date()
        except ValueError:
            pass
    return date.today()


def _target_notice_date(query: str) -> date | None:
    q = re.sub(r"\s+", "", query or "")
    today = _tool_today()
    if "오늘" in q or "금일" in q:
        return today
    if "어제" in q:
        return today - timedelta(days=1)
    return None


def _target_notice_label(query: str) -> str:
    q = re.sub(r"\s+", "", query or "")
    if "어제" in q:
        return "어제"
    if "오늘" in q or "금일" in q:
        return "오늘"
    return "해당 날짜"


def _is_recent_notice_query(query: str) -> bool:
    q = re.sub(r"\s+", "", query or "")
    recent_terms = [
        "최근공지", "최근학교공지", "최근수강신청공지", "최근장학금공지",
        "최근게시글", "최근글", "최신공지", "최신게시글", "최신글", "새공지", "새글",
        "최근올라온", "최근에올라온", "새로올라온", "방금올라온",
        "오늘올라온", "오늘공지", "금일공지",
        "최근1개월", "최근한달", "최근한달간",
    ]
    return any(term in q for term in recent_terms) or (
        ("최근" in q or "최신" in q or "새글" in q or "새공지" in q)
        and ("공지" in q or "글" in q or "게시" in q)
    ) or (_target_notice_date(query) is not None and ("공지" in q or "글" in q or "게시" in q))


def _recent_cutoff() -> date:
    # Tests/Colab may set CNU_TOOL_TODAY=YYYY-MM-DD for reproducibility.
    today = _tool_today()
    days = env_int("CNU_NOTICE_RECENT_DAYS", 31)
    return today - timedelta(days=max(days, 1))


def _filter_recent_notice_items(items: list[ToolResultItem]) -> list[ToolResultItem]:
    cutoff = _recent_cutoff()
    recent: list[ToolResultItem] = []
    for item in items:
        parsed = _parse_notice_date(item.date)
        if parsed is not None and parsed >= cutoff:
            recent.append(item)
    recent.sort(key=lambda item: (_date_key(item.date), item.score), reverse=True)
    return recent


def _required_topic_terms(query: str) -> list[str]:
    q = query or ""
    if "장학" in q or "장학금" in q:
        return ["장학", "근로장학", "국가근로", "scholar"]
    if "등록금" in q or "납부" in q:
        return ["등록금", "납부", "수강료", "분할납부", "환불"]
    if "수강신청" in q or "수강 신청" in q:
        return ["수강신청", "수강 신청", "예비수강", "수강료 납부", "계절학기 수강료"]
    if "수강" in q:
        return ["수강", "수강신청", "수강료", "계절학기"]
    if "졸업" in q:
        return ["졸업", "졸업요건", "졸업학점"]
    if "기숙사" in q or "생활관" in q:
        return ["기숙사", "생활관", "입주", "보운관"]
    if "채용" in q or "취업" in q:
        return ["채용", "취업", "상담회", "설명회"]
    return []


def _dedupe_preserve_order(items: list[ToolResultItem]) -> list[ToolResultItem]:
    seen: set[str] = set()
    out: list[ToolResultItem] = []
    for item in items:
        key = _notice_identity_key(item.url, item.title)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


DEPARTMENT_MATCH_PRIORITY = {
    "exact_department": 4,
    "alias_department": 3,
    "department_fallback": 2,
    "related_only": 1,
    "university_general_fallback": 0,
    None: 0,
}


def _rank_notice_items(items: list[ToolResultItem], *, department: str | None, prefer_recent: bool) -> list[ToolResultItem]:
    """Rank notices without letting newer school-wide posts hide department posts."""
    if department:
        def department_rank(item: ToolResultItem) -> int:
            if prefer_recent and item.match_type in {"exact_department", "alias_department"}:
                return DEPARTMENT_MATCH_PRIORITY["exact_department"]
            return DEPARTMENT_MATCH_PRIORITY.get(item.match_type, 0)

        return sorted(
            items,
            key=lambda item: (
                department_rank(item),
                _date_key(item.date) if prefer_recent else item.score,
                item.score,
                _date_key(item.date),
            ),
            reverse=True,
        )
    return sorted(items, key=lambda item: (_date_key(item.date), item.score), reverse=True)


def _dedupe_candidate_dicts(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for candidate in candidates:
        url = candidate.get("url", "")
        key = _notice_identity_key(url, candidate.get("title"))
        if not url or key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _department_notice_board_priority(candidate: dict[str, str], query: str) -> int:
    """Prefer the department's official notice board for latest-notice queries.

    Department homepages expose many board-like pages such as club posts,
    archives, news, graduate notices, and data rooms. For a plain
    "<department> recent notice" question, those should not outrank the
    undergraduate/academic notice board just because they have a newer date.
    Topic-specific questions still get their matching board.
    """
    text = _compact_korean(
        " ".join(
            [
                candidate.get("title", ""),
                candidate.get("source_title", ""),
                candidate.get("url", ""),
            ]
        )
    ).lower()
    q = _compact_korean(query).lower()
    non_undergrad_markers = (
        "동아리", "학생회", "community/council", "council.do",
        "자료실", "서식", "faq", "movie.do", "past-board",
        "대학원", "/grad/", "grad/notice", "notice02", "notice03",
    )
    official_notice_markers = (
        "학부공지", "학사공지", "학사정보", "공지사항",
        "notice/notice.do", "community/notice.do", "/notice.do",
        "/board/notice", "notice01", "notice-02", "undergrad/notice",
    )
    notice_like = "공지" in text or "notice" in text
    official_notice_like = any(marker in text for marker in official_notice_markers)
    # Academic/curriculum pages are useful for graduation requirements, but
    # they are not notice boards and must not outrank actual notice.do boards.
    non_notice_academic_page = any(
        marker in text
        for marker in (
            "/bachelor/calender", "/bachelor/calendar", "/bachelor/curriculum",
            "/bachelor/test", "/bachelor/course", "curriculum-under",
            "calender-under", "calendar-under", "졸업시험범위", "교육과정",
            "전공교과목", "교양교과목", "표준강의계획서",
        )
    ) and not official_notice_like

    if any(term in q for term in ("동아리", "학생회")):
        return 5 if any(term in text for term in ("동아리", "학생회", "community/council")) else 1
    if "자료실" in q:
        return 5 if any(term in text for term in ("자료실", "/data/", "data.do", "form.do")) else 1
    if "대학원" in q:
        return 5 if any(term in text for term in ("대학원", "grad", "notice02", "notice03")) else 1
    if any(term in q for term in ("취업", "채용", "인턴", "현장실습")):
        return 5 if any(term in text for term in ("취업", "채용", "인턴", "현장실습", "job.do", "/job")) else 2
    if any(term in q for term in ("장학", "장학금", "근로장학", "국가근로")):
        return 5 if any(term in text for term in ("장학", "근로", "scholar")) else 2
    if any(term in q for term in ("수강", "졸업", "등록금", "휴학", "복학", "시험", "성적", "학사")):
        if non_notice_academic_page and not ("공지" in q or "notice" in q):
            return 2
        if any(marker in text for marker in non_undergrad_markers):
            return 1
        return 5 if official_notice_like else (3 if notice_like else 2)

    # Plain latest department notices: prioritize official academic/undergrad
    # notice boards over club/news/data/graduate side boards.
    if non_notice_academic_page:
        return 1
    if any(term in text for term in ("동아리", "학생회", "자료실", "서식", "faq", "movie.do", "past-board")):
        return 0
    if any(term in text for term in ("대학원", "grad", "notice02", "notice03")):
        return 1
    if any(term in text for term in ("lecture.do", "news.do", "소식")) and not official_notice_like:
        return 2
    if official_notice_like:
        return 5
    if any(term in text for term in ("교내일반소식", "일반소식", "사업단소식", "알림마당", "news.do", "project.do")):
        return 2
    if notice_like:
        return 3
    return 1


def _prefer_department_notice_candidates(candidates: list[dict[str, str]], query: str) -> list[dict[str, str]]:
    if not candidates:
        return candidates
    scored = [(_department_notice_board_priority(candidate, query), candidate) for candidate in candidates]
    max_priority = max(score for score, _ in scored)
    if max_priority < 3:
        return candidates
    preferred = [candidate for score, candidate in scored if score == max_priority]
    return preferred or candidates


def _notice_identity_key(url: str | None, title: str | None = None) -> str:
    parsed = urlparse(url or "")
    if not parsed.scheme or not parsed.netloc:
        return title or url or ""
    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    query_map = dict(query_pairs)
    if query_map.get("articleNo"):
        return f"{parsed.netloc}:articleNo:{query_map['articleNo']}"
    if query_map.get("no"):
        return f"{parsed.netloc}:code:{query_map.get('code', '')}:no:{query_map['no']}"
    drop_params = {
        "article.offset", "articleOffset", "articleLimit", "limit", "page",
        "GotoPage", "row_count", "list_count",
    }
    query = [
        (key, value)
        for key, value in query_pairs
        if key not in drop_params
    ]
    normalized = urlunparse(parsed._replace(query=urlencode(query, doseq=True), fragment=""))
    return normalized.rstrip("/")


def _attachment_filename(url: str, content_type: str | None, link_title: str | None = None) -> str:
    filename = Path(url.split("?", 1)[0]).name or link_title or "attachment"
    suffix = Path(filename).suffix.lower()
    ctype = (content_type or "").lower()
    if suffix in {"", ".do", ".jsp"}:
        if "pdf" in ctype:
            filename += ".pdf"
        elif "word" in ctype or "officedocument.wordprocessingml" in ctype:
            filename += ".docx"
        elif "spreadsheet" in ctype or "excel" in ctype:
            filename += ".xlsx"
        elif "text" in ctype:
            filename += ".txt"
    return filename


def _attachment_links(html: str, base_url: str, domains: list[str]) -> list[dict[str, str]]:
    links = extract_links(html, base_url, domains)
    out: list[dict[str, str]] = []
    for link in links:
        title = link.get("title", "")
        url = link.get("url", "")
        low = f"{title} {url}".lower()
        if any(low.endswith(ext) or ext in low for ext in ATTACHMENT_EXTS) or any(h in low for h in ATTACHMENT_HINTS):
            out.append(link)
    return out[:5]


def _looks_like_weak_notice_title(title: str | None) -> bool:
    norm = _norm_title(title or "")
    if not norm:
        return True
    if norm.lower() in {t.lower() for t in GENERIC_LINK_TITLES}:
        return True
    if re.fullmatch(r"[A-Za-z0-9_-]+\.do", norm):
        return True
    if norm in {"공지", "공지사항", "게시판", "커뮤니티", "학과소식"}:
        return True
    return False


def _title_from_detail_content(content: str, fallback: str) -> str:
    if not _looks_like_weak_notice_title(fallback):
        return fallback
    for line in (content or "").splitlines():
        line = compact(line, 140)
        if not line or len(line) < 2:
            continue
        if any(token in line for token in ("작성자 |", "조회수 |", "등록일 |", "첨부 |", "목록", "이전글", "다음글")):
            continue
        return line
    return fallback or "공지"


def _read_attachments(html: str, page_url: str, domains: list[str]) -> list[dict[str, Any]]:
    if not env_bool("CNU_TOOL_INCLUDE_ATTACHMENTS", True):
        return []
    attachments: list[dict[str, Any]] = []
    for link in _attachment_links(html, page_url, domains):
        url = link.get("url", "")
        if not is_allowed_url(url, domains):
            continue
        fetched = fetch_url(url)
        filename = _attachment_filename(url, fetched.content_type, link.get("title"))
        if fetched.content:
            parsed = extract_attachment_text(fetched.content, filename, fetched.content_type)
        elif fetched.text:
            parsed = extract_attachment_text(fetched.text.encode("utf-8"), filename, fetched.content_type or "text/plain")
        else:
            parsed = {"filename": filename, "content_type": fetched.content_type, "success": False, "text": "", "error": fetched.error or "empty attachment"}
        parsed["url"] = url
        attachments.append(parsed)
    return attachments


def _page_url(seed_url: str, page: int) -> str:
    if page <= 1:
        return seed_url
    parsed = urlparse(seed_url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    # CNU Plus board pagination uses GotoPage, while many department boards use page.
    if "_prog/_board" in parsed.path or "GotoPage" in query or "code" in query:
        query["GotoPage"] = str(page)
        query.pop("mode", None)
        query.pop("no", None)
    else:
        query["page"] = str(page)
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def _paged_urls(seed_url: str, max_pages: int) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for page in range(1, max_pages + 1):
        url = _page_url(seed_url, page)
        if url not in seen:
            urls.append(url)
            seen.add(url)
    return urls


def _strip_html_fragment(value: str) -> str:
    value = re.sub(r"<script[^>]*>.*?</script>", " ", value or "", flags=re.S | re.I)
    value = re.sub(r"<style[^>]*>.*?</style>", " ", value, flags=re.S | re.I)
    value = re.sub(r"<[^>]+>", " ", value)
    return compact(html_lib.unescape(value), 200)


def _row_candidates_from_html(html: str, base_url: str, seed: dict[str, Any], query: str) -> list[dict[str, str]]:
    """Parse board rows with list-page dates before fetching detail pages.

    This is important for recent notice search: we can follow pagination until
    the first older-than-one-month row appears without downloading every detail.
    """
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", html or "", flags=re.S | re.I)
    out: list[dict[str, str]] = []
    for row in rows:
        a = re.search(r"<a\b[^>]*href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>", row, flags=re.S | re.I)
        if not a:
            continue
        title = _strip_html_fragment(a.group(2))
        if len(title) < 2:
            continue
        href = normalize_url(base_url, html_lib.unescape(a.group(1)))
        if _is_generic_link(title, href, base_url):
            continue
        row_text = _strip_html_fragment(row)
        # In list rows the title can contain future schedule dates. The
        # registration date is normally the last date-like cell in the row.
        date_value = _extract_last_notice_date(row_text)
        is_pinned = bool(re.search(r"<td[^>]+class=['\"][^'\"]*num[^'\"]*nt", row, flags=re.I)) or "공지" in row_text[:20]
        content_kind = classify_board_link(title, href)
        if seed.get("type") == "board" and content_kind != "board_detail" and not _is_detail_like(href):
            continue
        out.append({
            "title": title,
            "url": href,
            "source_title": str(seed.get("title", "")),
            "source_seed_url": str(seed.get("source_seed_url") or seed.get("url") or base_url),
            "seed_type": str(seed.get("type") or ""),
            "content_kind": content_kind,
            "date": date_value,
            "is_pinned": "1" if is_pinned else "0",
            "score": str(score_text(query, title=title, source_title=seed.get("title", ""))),
        })
    return out


def _list_candidates(
    seed: dict[str, Any],
    domains: list[str],
    query: str,
    max_pages: int,
    *,
    prefer_recent: bool = False,
    stop_when_older_than: date | None = None,
) -> list[dict[str, str]]:
    seed_url = seed.get("url", "")
    candidates: list[dict[str, str]] = []
    if seed.get("content_kind") == "board_detail" or _is_detail_like(seed_url):
        return [{
            "title": str(seed.get("title") or "공지"),
            "url": seed_url,
            "source_title": str(seed.get("source_title") or seed.get("title") or ""),
            "source_seed_url": str(seed.get("source_seed_url") or seed_url),
            "seed_type": str(seed.get("type") or ""),
            "content_kind": "board_detail",
            "score": str(score_text(query, title=str(seed.get("title") or ""), source_title=str(seed.get("source_title") or ""))),
        }]
    urls = _paged_urls(seed_url, max_pages)
    for url in urls:
        fetched = fetch_url(url)
        if not fetched.ok or not fetched.text:
            continue
        row_candidates = _row_candidates_from_html(fetched.text, url, seed, query)
        if row_candidates:
            candidates.extend(row_candidates)
            if stop_when_older_than is not None:
                parsed_dates = [
                    _parse_notice_date(c.get("date"))
                    for c in row_candidates
                    if c.get("is_pinned") != "1"
                ]
                # CNU board lists are newest-first. Ignore pinned "공지" rows,
                # because they can be old but still fixed at the top. Once a
                # normal row is older than the cutoff, the recent-month boundary
                # has been reached.
                if any(d is not None and d < stop_when_older_than for d in parsed_dates):
                    break
            continue
        for link in extract_links(fetched.text, url, domains):
            title = link.get("title", "").strip()
            href = link.get("url", "")
            if len(title) < 2 or _is_generic_link(title, href, url):
                continue
            content_kind = classify_board_link(title, href)
            if seed.get("type") == "board" and content_kind != "board_detail" and not _is_detail_like(href):
                continue
            s = score_text(query, title=title, source_title=seed.get("title", ""))
            # Root pages are discovery surfaces, not final evidence. Keep only
            # clearly relevant/detail links from them.
            if seed.get("type") in ROOT_SEED_TYPES and s <= 0 and not _is_detail_like(href):
                continue
            if s <= 0 and len(candidates) > 40:
                continue
            candidates.append({
                "title": title,
                "url": href,
                "source_title": seed.get("title", ""),
                "source_seed_url": str(seed.get("source_seed_url") or seed_url),
                "seed_type": str(seed.get("type") or ""),
                "content_kind": content_kind,
                "date": "",
                "score": str(s),
            })
    # Specific board queries should prioritize query relevance. Generic
    # "공지사항/새 글" queries should preserve list order because most CNU
    # board lists are already newest-first.
    if not prefer_recent:
        candidates.sort(key=lambda x: float(x.get("score") or 0), reverse=True)
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for candidate in candidates:
        url = candidate["url"]
        key = _notice_identity_key(url, candidate.get("title"))
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
        if len(out) >= 30:
            break
    return out


def _detail_item(
    candidate: dict[str, str],
    query: str,
    domains: list[str],
    include_attachments: bool,
    *,
    min_score: float = 0.5,
) -> ToolResultItem | None:
    # For notice search, final evidence should be a concrete notice/detail page.
    # Homepage and board-list pages are only used for link discovery.
    if not _is_detail_like(candidate["url"]):
        return None
    fetched = fetch_url(candidate["url"])
    if not fetched.ok or not fetched.text:
        return None
    content = _strip_board_neighbor_links(html_to_text(fetched.text))
    title = _title_from_detail_content(content, candidate.get("title") or "공지")
    if _looks_like_login_page(title, content):
        return None
    # The list row date is usually the post registration date.  Detail body
    # can contain unrelated schedule dates, so keep the list date first.
    date = candidate.get("date") or first_date(content) or None
    attachments = _read_attachments(fetched.text, candidate["url"], domains) if include_attachments else []
    attachment_text = "\n".join(a.get("text", "") for a in attachments if a.get("success") and a.get("text"))
    searchable = f"{title}\n{candidate.get('source_title', '')}\n{content}\n{attachment_text}"
    required_terms = _required_topic_terms(query)
    if required_terms and not any(term.lower() in searchable.lower() for term in required_terms):
        return None
    score = float(candidate.get("score") or 0) + score_text(query, title=title, content=f"{content}\n{attachment_text}", source_title=candidate.get("source_title", ""))
    if required_terms:
        title_source = f"{title}\n{candidate.get('source_title', '')}".lower()
        if any(term.lower() in title_source for term in required_terms):
            score += 20.0
        else:
            # Content-only matches are still useful, but weaker than actual
            # board/title matches because many notices mention scholarship-like
            # words in tables, previous/next links, or side context.
            score += 2.0
    if candidate.get("seed_type") in ROOT_SEED_TYPES and not _is_detail_like(candidate["url"]) and score < 1.5:
        return None
    if score < min_score:
        return None
    return ToolResultItem(
        title=compact(title, 140),
        url=candidate["url"],
        source_title=candidate.get("source_title"),
        content_kind="board_detail",
        date=date,
        snippet=compact(content, 350),
        content=compact(content, 900),
        attachments=attachments,
        score=score,
        confidence="medium",
        match_type="related_only",
    )


def _tag_department_items(items: list[ToolResultItem], department: str | None, *, direct: bool) -> list[ToolResultItem]:
    if not department:
        for item in items:
            if not item.confidence:
                item.confidence = "medium"
            if not item.match_type:
                item.match_type = "university_general"
        return items
    tagged: list[ToolResultItem] = []
    for item in items:
        if direct:
            joined = f"{item.title} {item.source_title} {item.url} {item.snippet} {item.content}"
        else:
            # School-wide pages often include footer links to every college and
            # department.  Do not tag a Plus/global notice as a department
            # notice just because its body/footer mentions the department list.
            joined = f"{item.title} {item.source_title} {item.url} {compact(item.snippet or '', 250)}"
        match = department_match_type(joined, department)
        if direct or match:
            item.match_type = match or "exact_department"
            item.confidence = "high"
            item.score += 12.0
        else:
            item.match_type = "university_general_fallback"
            item.confidence = "low"
            item.filter_reason = "department direct result not found; using university-wide notice fallback"
            item.score -= 8.0
        tagged.append(item)
    return tagged


def _filter_wrong_department_items(items: list[ToolResultItem], department: str | None) -> list[ToolResultItem]:
    if not department:
        return items
    out: list[ToolResultItem] = []
    for item in items:
        if item.match_type in {"exact_department", "alias_department"}:
            out.append(item)
        elif item.match_type == "university_general_fallback":
            out.append(item)
        elif text_matches_department(f"{item.title} {item.source_title} {item.url} {item.snippet} {item.content}", department):
            item.match_type = "alias_department"
            item.confidence = "high"
            out.append(item)
    return out


def crawl_notices(
    query: str,
    label: int = 1,
    department: str | None = None,
    max_pages: int = 1,
    top_k: int = 5,
    include_attachments: bool = False,
) -> ToolResult:
    tool_name = "notice_tool"
    try:
        config = load_source_config()
        domains = allowed_domains(config)
        global_seeds = seeds_for_label(1, config)
        direct_department_seeds = seeds_for_department(department, config)
        department_seeds = direct_department_seeds or discover_department_seeds(department)
        explicit_board_name = _explicit_board_name(query)
        generic_notice_query = _is_generic_notice_query(query)
        schoolwide_notice_query = _is_schoolwide_notice_query(query)
        recent_notice_query = _is_recent_notice_query(query)
        target_notice_date = _target_notice_date(query)
        if recent_notice_query:
            # 최근 공지는 고정 1~3페이지만 보는 대신, 게시판 페이지를 따라가며
            # 최근 1개월보다 오래된 게시글이 확인될 때까지 본다. 무한 탐색을
            # 막기 위해 상한만 둔다.
            max_pages = env_int("CNU_NOTICE_RECENT_MAX_PAGES", max(max_pages, 5))

        def _crawl_from_seeds(seed_group: list[dict[str, Any]], *, direct_department: bool = False) -> list[ToolResultItem]:
            expanded: list[dict[str, Any]] = []
            seen_seed_urls: set[str] = set()

            def add_board_seed(board: dict[str, Any], source_title: str = "", source_seed_url: str = "") -> None:
                board_url = board.get("url", "")
                if not board_url or board_url in seen_seed_urls:
                    return
                if direct_department and source_seed_url and not _is_department_local_url(board_url, source_seed_url):
                    return
                seen_seed_urls.add(board_url)
                expanded.append({
                    "title": board.get("title", "공지사항"),
                    "url": board_url,
                    "type": "board",
                    "content_kind": board.get("content_kind", "board_list"),
                    "source_title": source_title,
                    "source_seed_url": source_seed_url or board_url,
                })

            for seed in seed_group:
                url = seed.get("url", "")
                if not url or url in seen_seed_urls:
                    continue
                seen_seed_urls.add(url)
                # Home/root pages are used to discover boards and detail links.
                seed_copy = dict(seed)
                seed_copy.setdefault("source_seed_url", url)
                expanded.append(seed_copy)
                if seed.get("type") in {"department_home", "notice_root", "page", "site_root"}:
                    for board in discover_boards(url, domains):
                        add_board_seed(board, str(seed.get("title", "")), url)
            # Some sites expose a top-level "공지/공지사항/커뮤니티/소식"
            # container first. For generic notice queries, expand list-like
            # pages once too so we can return recent detail posts below them.
            for seed in list(expanded):
                if seed.get("content_kind") == "board_container":
                    for board in discover_boards(seed.get("url", ""), domains):
                        add_board_seed(board, str(seed.get("title", "")), str(seed.get("source_seed_url") or seed.get("url", "")))
            if explicit_board_name:
                matched = [
                    seed for seed in expanded
                    if _seed_matches_explicit_board(seed, explicit_board_name)
                ]
                # If a board is explicitly named (e.g. 학부공지), restrict the
                # search to that board. If no such board exists, keep the
                # broader seeds so the tool still degrades gracefully.
                if matched:
                    expanded = matched
            candidates: list[dict[str, str]] = []
            candidate_groups: list[list[dict[str, str]]] = []
            recent_per_board = env_int("CNU_NOTICE_RECENT_PER_BOARD", 5) if recent_notice_query else env_int("CNU_TOOL_RECENT_PER_BOARD", 6)
            for seed in expanded:
                seed_candidates = _list_candidates(
                    seed,
                    domains,
                    query,
                    max_pages=max_pages,
                    prefer_recent=generic_notice_query or recent_notice_query,
                    stop_when_older_than=_recent_cutoff() if recent_notice_query else None,
                )
                if direct_department:
                    seed_url = str(seed.get("source_seed_url") or seed.get("url") or "")
                    seed_candidates = [
                        c for c in seed_candidates
                        if _is_department_local_url(c.get("url", ""), str(c.get("source_seed_url") or seed_url))
                    ]
                if generic_notice_query and not recent_notice_query:
                    seed_candidates = [
                        c for c in seed_candidates
                        if c.get("content_kind") == "board_detail" or _is_detail_like(c.get("url", ""))
                    ][:recent_per_board]
                    if seed_candidates:
                        candidate_groups.append(seed_candidates)
                else:
                    candidates.extend(seed_candidates)
            if generic_notice_query and not recent_notice_query:
                # Round-robin across boards so one noisy board does not consume
                # all detail fetches before other sub-boards are considered.
                max_group_len = max((len(group) for group in candidate_groups), default=0)
                for idx in range(max_group_len):
                    for group in candidate_groups:
                        if idx < len(group):
                            candidates.append(group[idx])
                candidates = _dedupe_candidate_dicts(candidates)
                # For plain "공지사항/중요 공지" questions, the user normally
                # expects the latest visible posts across school boards.  Fetch
                # date-ranked candidates instead of the first board's first row.
                candidates.sort(key=lambda c: (_date_key(c.get("date")), float(c.get("score") or 0)), reverse=True)
            if direct_department and (generic_notice_query or recent_notice_query or explicit_board_name):
                candidates = _prefer_department_notice_candidates(candidates, query)
            using_recent_fallback_candidates = False
            latest_candidates_for_fallback: list[dict[str, str]] = []
            if recent_notice_query:
                cutoff_for_candidates = _recent_cutoff()
                latest_candidates = list(candidates)
                latest_candidates.sort(key=lambda c: (_date_key(c.get("date")), float(c.get("score") or 0)), reverse=True)
                latest_candidates_for_fallback = latest_candidates
                recent_candidates: list[dict[str, str]] = []
                unknown_date_candidates: list[dict[str, str]] = []
                saw_dated_candidate = False
                for candidate in candidates:
                    candidate_date = _parse_notice_date(candidate.get("date"))
                    if candidate_date is None:
                        unknown_date_candidates.append(candidate)
                        continue
                    saw_dated_candidate = True
                    if candidate_date is not None and candidate_date < cutoff_for_candidates:
                        if candidate.get("is_pinned") == "1":
                            continue
                        # Candidates are merged from multiple discovered boards
                        # (학부공지/대학원공지/교육대학원공지/...).  A normal old
                        # row from one board must not stop recent candidates
                        # from later boards.
                        continue
                    recent_candidates.append(candidate)
                if not recent_candidates and not saw_dated_candidate:
                    # Some department boards omit dates on the list page; in
                    # that case fetch a few details and let the detail date
                    # check decide whether they are recent.
                    recent_candidates = unknown_date_candidates
                terms = _required_topic_terms(query)
                if terms:
                    def _matches_topic(candidate: dict[str, str]) -> bool:
                        title_source = f"{candidate.get('title', '')} {candidate.get('source_title', '')}".lower()
                        return any(term.lower() in title_source for term in terms)
                    recent_candidates = [c for c in recent_candidates if _matches_topic(c)]
                recent_candidates.sort(key=lambda c: (_date_key(c.get("date")), float(c.get("score") or 0)), reverse=True)
                # We have already inspected list rows until the recent boundary.
                # Fetch only the most relevant recent details for answer context.
                detail_fetch_limit = env_int("CNU_NOTICE_RECENT_DETAIL_FETCH", 3)
                if recent_candidates:
                    candidates = recent_candidates[:detail_fetch_limit]
                elif direct_department:
                    candidates = []
                else:
                    candidates = latest_candidates[:detail_fetch_limit]
                    using_recent_fallback_candidates = bool(candidates)
            if recent_notice_query:
                detail_limit = len(candidates)
            elif generic_notice_query:
                detail_limit = (
                    env_int("CNU_TOOL_DEPT_GENERIC_DETAIL_LIMIT", 3)
                    if direct_department
                    else max(env_int("CNU_TOOL_GENERIC_DETAIL_LIMIT", 1), env_int("CNU_NOTICE_GENERIC_DETAIL_FETCH", 3))
                )
            else:
                detail_limit = env_int("CNU_TOOL_DETAIL_LIMIT", 2)
            found: list[ToolResultItem] = []
            old_seen = 0
            old_stop_count = env_int("CNU_NOTICE_RECENT_STOP_OLD_COUNT", 3)
            cutoff = _recent_cutoff() if recent_notice_query else None
            for candidate in candidates[:detail_limit]:
                if recent_notice_query and cutoff is not None and not using_recent_fallback_candidates:
                    candidate_date = _parse_notice_date(candidate.get("date"))
                    if candidate_date is not None and candidate_date < cutoff:
                        if candidate.get("is_pinned") == "1":
                            continue
                        break
                # Latest-post checks should be fast and should not download
                # large attachments unless the user asked a specific board/topic.
                item = _detail_item(
                    candidate,
                    query,
                    domains,
                    include_attachments=include_attachments and not (generic_notice_query or recent_notice_query),
                    min_score=0.0 if (generic_notice_query or recent_notice_query) else 0.5,
                )
                if item is None:
                    if direct_department and _is_detail_like(candidate.get("url", "")) and (generic_notice_query or recent_notice_query or explicit_board_name):
                        # Some department detail pages intermittently fail
                        # while the list row still contains title/date/link.
                        # For "latest/list" style questions, returning the
                        # list-row evidence is better than falling back to an
                        # unrelated school-wide notice.
                        found.append(
                            ToolResultItem(
                                title=compact(candidate.get("title", "공지"), 140),
                                url=candidate.get("url", ""),
                                source_title=candidate.get("source_title"),
                                content_kind="board_detail",
                                date=candidate.get("date") or None,
                                snippet="상세 본문을 가져오지 못해 목록 행의 제목/날짜/URL 기준으로 확인했습니다.",
                                content="",
                                attachments=[],
                                score=float(candidate.get("score") or 0),
                                confidence="medium",
                                match_type="exact_department",
                                filter_reason="detail fetch failed; list row fallback",
                            )
                        )
                    continue
                if recent_notice_query and cutoff is not None and not using_recent_fallback_candidates:
                    parsed_date = _parse_notice_date(item.date)
                    if parsed_date is not None and parsed_date < cutoff:
                        old_seen += 1
                        # Board lists are newest-first. After multiple older items
                        # appear, the recent-month boundary has been reached.
                        if old_seen >= old_stop_count:
                            break
                        continue
                if item is not None:
                    found.append(item)
            if recent_notice_query and not found and not using_recent_fallback_candidates and latest_candidates_for_fallback:
                fallback_limit = max(detail_limit, env_int("CNU_NOTICE_RECENT_DETAIL_FETCH", 3))
                for candidate in latest_candidates_for_fallback[:fallback_limit]:
                    item = _detail_item(
                        candidate,
                        query,
                        domains,
                        include_attachments=False,
                        min_score=0.0,
                    )
                    if item is None:
                        if direct_department and _is_detail_like(candidate.get("url", "")):
                            found.append(
                                ToolResultItem(
                                    title=compact(candidate.get("title", "공지"), 140),
                                    url=candidate.get("url", ""),
                                    source_title=candidate.get("source_title"),
                                    content_kind="board_detail",
                                    date=candidate.get("date") or None,
                                    snippet="상세 본문을 가져오지 못해 목록 행의 제목/날짜/URL 기준으로 확인했습니다.",
                                    content="",
                                    attachments=[],
                                    score=float(candidate.get("score") or 0),
                                    confidence="medium",
                                    match_type="exact_department",
                                    filter_reason="recent window empty; list row fallback",
                                )
                            )
                        continue
                    found.append(item)
                if direct_department:
                    for item in found:
                        item.filter_reason = item.filter_reason or "recent window empty; showing latest available notice"
            return found

        def _topic_narrowed_board_seeds(board_seeds: list[dict[str, Any]]) -> list[dict[str, Any]]:
            q_compact = _compact_korean(query)
            if any(term in q_compact for term in ["수강", "휴학", "복학", "졸업", "시험", "학사", "성적", "등록금", "납부"]):
                narrowed = [seed for seed in board_seeds if "학사" in str(seed.get("title", ""))]
                return narrowed or board_seeds
            if "장학" in q_compact:
                narrowed = [seed for seed in board_seeds if "장학" in str(seed.get("title", ""))]
                return narrowed or board_seeds
            return board_seeds

        def _board_link_fallback_items(seed_group: list[dict[str, Any]], *, direct_department: bool) -> list[ToolResultItem]:
            candidates: list[dict[str, str]] = []
            seen_urls: set[str] = set()

            def add_candidate(title: str, url: str, source_title: str = "", source_seed_url: str = "") -> None:
                if not url or url in seen_urls:
                    return
                if direct_department and source_seed_url and not _is_department_local_url(url, source_seed_url):
                    return
                seen_urls.add(url)
                candidates.append({
                    "title": title or "공지사항",
                    "url": url,
                    "source_title": source_title,
                    "source_seed_url": source_seed_url or url,
                })

            for seed in seed_group:
                seed_url = str(seed.get("url") or "")
                seed_title = str(seed.get("title") or "공지사항")
                seed_type = str(seed.get("type") or "")
                if not seed_url:
                    continue
                if seed_type == "board" or "공지" in seed_title:
                    add_candidate(seed_title, seed_url, seed_title, seed_url)
                if seed_type in {"department_home", "notice_root", "page", "site_root"}:
                    for board in discover_boards(seed_url, domains):
                        add_candidate(
                            str(board.get("title") or seed_title or "공지사항"),
                            str(board.get("url") or ""),
                            seed_title,
                            seed_url,
                        )

            candidates = _dedupe_candidate_dicts(candidates)
            if explicit_board_name:
                matched = [candidate for candidate in candidates if _seed_matches_explicit_board(candidate, explicit_board_name)]
                if matched:
                    candidates = matched
            if direct_department:
                candidates = _prefer_department_notice_candidates(candidates, query)
            if not candidates:
                for seed in seed_group:
                    seed_url = str(seed.get("url") or "")
                    if seed_url:
                        add_candidate(str(seed.get("title") or "학과 홈페이지"), seed_url, str(seed.get("title") or ""), seed_url)
                candidates = _dedupe_candidate_dicts(candidates)

            items: list[ToolResultItem] = []
            fallback_text = (
                "최근 조건에 맞는 공개 게시글 본문은 찾지 못했습니다. "
                "대신 공식 공지 게시판/학과 홈페이지 링크를 반환합니다."
            )
            match_type = "department_fallback" if direct_department and department else "university_general_fallback"
            for candidate in candidates[:top_k]:
                title = str(candidate.get("title") or "공지사항")
                if direct_department and department and department not in title:
                    title = f"{department} {title}"
                items.append(
                    ToolResultItem(
                        title=compact(title, 140),
                        url=str(candidate.get("url") or ""),
                        source_title=str(candidate.get("source_title") or "공지 fallback"),
                        content_kind="board_list",
                        date=None,
                        snippet=fallback_text,
                        content=fallback_text,
                        attachments=[],
                        score=0.1,
                        confidence="low",
                        match_type=match_type,
                        filter_reason="notice candidates not found; board link fallback",
                    )
                )
            return items

        def _crawl_global() -> list[ToolResultItem]:
            # Authoritative Plus board seeds should be used before noisy homepage
            # roots. Root pages contain NEWS/menus and are expensive to expand.
            direct_board_seeds = [seed for seed in global_seeds if seed.get("type") == "board"]
            direct_board_seeds = _topic_narrowed_board_seeds(direct_board_seeds)
            root_seeds = [seed for seed in global_seeds if seed.get("type") != "board"]
            if generic_notice_query or recent_notice_query:
                items = _crawl_from_seeds(direct_board_seeds)
                if not items:
                    items = _crawl_from_seeds(root_seeds)
                return items
            items = _crawl_from_seeds(direct_board_seeds)
            if not items:
                items = _crawl_from_seeds(root_seeds)
            return items

        dept_items: list[ToolResultItem] = _crawl_from_seeds(department_seeds, direct_department=True) if department and department_seeds else []
        dept_items = _tag_department_items(dept_items, department, direct=True)
        global_items: list[ToolResultItem] = []
        # 학과/전공/장학/수강/졸업성 공지는 학과 공지를 우선 보되, 학교
        # 공통 공지도 보조로 섞는다. "학교 전체/백마광장" 명시 시에는
        # 학교 공통 공지를 먼저 둔다.
        if schoolwide_notice_query:
            global_items = _tag_department_items(_crawl_global(), department, direct=False)
            if department and department_seeds:
                dept_items = dept_items or _tag_department_items(_crawl_from_seeds(department_seeds, direct_department=True), department, direct=True)
            items = global_items + dept_items
        else:
            if dept_items:
                if department and (generic_notice_query or recent_notice_query):
                    global_items = []
                else:
                    global_items = _tag_department_items(_crawl_global(), department, direct=False)
                items = dept_items + global_items
            else:
                # For department-specific generic/latest notice questions,
                # unrelated school-wide posts are more misleading than useful.
                # Topic-specific searches can still fall back to global notices.
                if department and (generic_notice_query or recent_notice_query):
                    items = []
                else:
                    items = _tag_department_items(_crawl_global(), department, direct=False)

        items = _filter_wrong_department_items(items, department)

        # Notice answers should not use seed/root page bodies as evidence; if no
        # relevant detail/list result is found, let the chatbot fallback to the
        # official source guidance instead of returning a noisy homepage.
        if recent_notice_query:
            ranked_all = _dedupe_preserve_order(
                _rank_notice_items(_filter_recent_notice_items(items), department=department, prefer_recent=True)
            )
            if target_notice_date is not None:
                target_ranked = [
                    item for item in ranked_all
                    if _parse_notice_date(item.date) == target_notice_date
                ][:top_k]
                if target_ranked:
                    ranked = target_ranked
                else:
                    fallback_ranked = ranked_all[:top_k] or _dedupe_preserve_order(
                        _rank_notice_items(items, department=department, prefer_recent=True)
                    )[:top_k]
                    label_text = _target_notice_label(query)
                    error = f"{label_text}({target_notice_date.isoformat()}) 등록된 공지는 찾지 못해 확인 가능한 최신 게시글을 대신 반환합니다."
                    if fallback_ranked:
                        for item in fallback_ranked:
                            item.filter_reason = item.filter_reason or "target date notice empty; showing latest available notice"
                        return ToolResult(
                            tool_name=tool_name,
                            label=label,
                            query=query,
                            success=True,
                            items=fallback_ranked,
                            error=error,
                            debug_info={
                                "extracted_department": department,
                                "department_seed_count": len(department_seeds),
                                "global_seed_count": len(global_seeds),
                                "ranked_count": len(fallback_ranked),
                                "match_types": [i.match_type for i in fallback_ranked],
                                "target_notice_date": target_notice_date.isoformat(),
                                "filter_reason": "target date notice fallback to latest available",
                            },
                        )
                    board_fallback = _board_link_fallback_items(department_seeds if department else global_seeds, direct_department=bool(department))
                    if board_fallback:
                        return ToolResult(
                            tool_name=tool_name,
                            label=label,
                            query=query,
                            success=True,
                            items=board_fallback,
                            error=error,
                            debug_info={
                                "extracted_department": department,
                                "selected_seeds": [s.get("url") for s in (department_seeds or global_seeds)],
                                "target_notice_date": target_notice_date.isoformat(),
                                "filter_reason": "target date notice board link fallback",
                            },
                        )
                    return ToolResult(
                        tool_name=tool_name,
                        label=label,
                        query=query,
                        success=False,
                        items=[],
                        error=error,
                        debug_info={
                            "extracted_department": department,
                            "selected_seeds": [s.get("url") for s in (department_seeds or global_seeds)],
                            "target_notice_date": target_notice_date.isoformat(),
                            "filter_reason": "target date notice candidates not found",
                        },
                    )
            else:
                ranked = ranked_all[:top_k]
            if not ranked:
                cutoff = _recent_cutoff().isoformat()
                fallback_ranked = _dedupe_preserve_order(
                    _rank_notice_items(items, department=department, prefer_recent=True)
                )[:top_k]
                if fallback_ranked:
                    error = (
                        f"{department} 게시판에서 최근 1개월({cutoff} 이후) 공지는 찾지 못해 확인 가능한 최신 게시글을 대신 반환합니다."
                        if department else f"최근 1개월({cutoff} 이후) 공지는 찾지 못해 확인 가능한 최신 게시글을 대신 반환합니다."
                    )
                    for item in fallback_ranked:
                        item.filter_reason = item.filter_reason or "recent window empty; showing latest available notice"
                    return ToolResult(
                        tool_name=tool_name,
                        label=label,
                        query=query,
                        success=True,
                        items=fallback_ranked,
                        error=error,
                        debug_info={
                            "extracted_department": department,
                            "department_seed_count": len(department_seeds),
                            "global_seed_count": len(global_seeds),
                            "ranked_count": len(fallback_ranked),
                            "match_types": [i.match_type for i in fallback_ranked],
                            "filter_reason": "recent notice fallback to latest available",
                        },
                    )
                board_fallback = _board_link_fallback_items(department_seeds if department else global_seeds, direct_department=bool(department))
                if board_fallback:
                    return ToolResult(
                        tool_name=tool_name,
                        label=label,
                        query=query,
                        success=True,
                        items=board_fallback,
                        error=(
                            f"{department} 게시판에서 최근 1개월({cutoff} 이후) 공지를 찾지 못해 공식 공지 게시판 링크를 대신 반환합니다."
                            if department else f"최근 1개월({cutoff} 이후) 공지를 찾지 못해 공식 공지 게시판 링크를 대신 반환합니다."
                        ),
                        debug_info={
                            "extracted_department": department,
                            "selected_seeds": [s.get("url") for s in (department_seeds or global_seeds)],
                            "filter_reason": "recent notice board link fallback",
                        },
                    )
                return ToolResult(
                    tool_name=tool_name,
                    label=label,
                    query=query,
                    success=False,
                    items=[],
                    error=(
                        f"{department} 게시판에서 최근 1개월({cutoff} 이후) 공지를 찾지 못했습니다."
                        if department else f"최근 1개월({cutoff} 이후) 공지에서 관련 게시글을 찾지 못했습니다."
                    ),
                    debug_info={"extracted_department": department, "selected_seeds": [s.get("url") for s in (department_seeds or global_seeds)], "filter_reason": "recent notice candidates not found"},
                )
        elif generic_notice_query:
            ranked = _dedupe_preserve_order(
                _rank_notice_items(items, department=department, prefer_recent=True)
            )[: min(3, top_k)]
        else:
            ranked = _dedupe_preserve_order(
                _rank_notice_items(dedupe_items(items), department=department, prefer_recent=False)
            )[:top_k]
        if not ranked and (generic_notice_query or department):
            board_fallback = _board_link_fallback_items(department_seeds if department else global_seeds, direct_department=bool(department))
            if board_fallback:
                return ToolResult(
                    tool_name=tool_name,
                    label=label,
                    query=query,
                    success=True,
                    items=board_fallback,
                    error=(
                        f"{department} 직접 공지 게시글을 찾지 못해 공식 공지 게시판 링크를 대신 반환합니다."
                        if department else "관련 공지 게시글을 찾지 못해 공식 공지 게시판 링크를 대신 반환합니다."
                    ),
                    debug_info={
                        "extracted_department": department,
                        "department_seed_count": len(department_seeds),
                        "global_seed_count": len(global_seeds),
                        "ranked_count": len(board_fallback),
                        "match_types": [i.match_type for i in board_fallback],
                        "filter_reason": "notice board link fallback",
                    },
                )
        err = None if ranked else (f"{department} 직접 공지 게시판에서 관련 게시글을 찾지 못했습니다." if department else "no relevant notice results")
        return ToolResult(tool_name=tool_name, label=label, query=query, success=bool(ranked), items=ranked, error=err, debug_info={"extracted_department": department, "department_seed_count": len(department_seeds), "global_seed_count": len(global_seeds), "ranked_count": len(ranked), "match_types": [i.match_type for i in ranked]})
    except Exception as exc:
        return tool_result_from_error(tool_name, label, query, str(exc))
