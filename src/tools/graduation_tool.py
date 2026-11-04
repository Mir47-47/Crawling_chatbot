from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.attachment_reader import extract_attachment_text
from src.department_discovery import discover_department_seeds
from src.department_match import aliases_for_department, department_match_type, text_matches_department
from src.tool_types import ToolResult, ToolResultItem, tool_result_from_error
from src.tools.common import (
    ATTACHMENT_EXTS,
    ATTACHMENT_HINTS,
    allowed_domains,
    compact,
    dedupe_items,
    env_int,
    extract_links,
    first_date,
    html_to_text,
    load_source_config,
    page_title,
    score_text,
    seeds_for_department,
    seeds_for_label,
)
from src.tools.notice_tool import crawl_notices
from src.web_fetcher import fetch_url
from src.url_utils import is_allowed_url, normalize_url

GRAD_HINTS = "졸업 졸업요건 졸업학점 전공필수 전공선택 교양필수 교양선택 졸업자가진단 졸업논문 졸업시험 영어인증 졸업인증 졸업사정 졸업프로젝트 졸업작품 이수학점 교과과정 교육과정".split()
STRONG_GRAD_HINTS = "졸업요건 졸업학점 졸업자가진단 졸업논문 졸업시험 영어인증 졸업인증 졸업사정 이수학점 전공필수 교양필수".split()
WEAK_NAV_HINTS = "주메뉴 바로가기 서브메뉴 바로가기 환영합니다 CNU포털 학사일정 취업정보 홈페이지".split()
DETAIL_GRADUATION_QUERY_HINTS = "졸업시험 시험범위 졸업논문 논문 졸업인증 영어인증 영어능력 졸업작품 졸업프로젝트 포트폴리오 비교과".split()
DIRECT_REQUIREMENT_HINTS = (
    "졸업요건", "졸업기준", "졸업학점", "졸업이수학점", "학부 졸업기준",
    "requirements", "requirement.do", "graduate01", "graduation.do", "credit.do",
)
CURRICULUM_HINTS = ("교육과정", "교과과정", "curriculum", "course")
UNDERGRADUATE_PROGRAM_HINTS = ("학부", "undergrad", "bachelor", "curriculum-under")
GRADUATE_PROGRAM_HINTS = ("대학원", "graduate", "curriculum-grad")
EXAM_OR_CERT_NOTICE_HINTS = (
    "졸업시험", "시험범위", "시험 장소", "시험장소", "시험 안내", "시험안내",
    "결과 안내", "결과안내", "응시", "졸업논문", "졸업인증제", "졸업인증",
)
OTHER_DEPARTMENT_MARKERS = [
    "수의과대학", "수의학과", "수의예과", "의과대학", "의학과", "간호대학", "간호학과",
    "약학대학", "약학과", "영어영문학과", "국어국문학과", "경영학부", "경제학과",
    "전자공학과", "기계공학부", "행정학부",
]


def _has_graduation_evidence(text: str) -> bool:
    text = text or ""
    return any(hint in text for hint in STRONG_GRAD_HINTS) or (
        "졸업" in text and any(hint in text for hint in ["학점", "요건", "논문", "시험", "인증", "사정", "교과과정", "교육과정"])
    )


def _is_detail_graduation_query(query: str) -> bool:
    q = re.sub(r"\s+", "", query or "")
    return any(re.sub(r"\s+", "", hint) in q for hint in DETAIL_GRADUATION_QUERY_HINTS)


def _is_broad_graduation_query(query: str) -> bool:
    q = re.sub(r"\s+", "", query or "")
    if _is_detail_graduation_query(query):
        return False
    return any(
        hint in q
        for hint in (
            "졸업요건", "졸업조건", "졸업기준", "졸업학점", "몇학점",
            "전공필수", "전필", "교양필수", "교필", "졸업까지", "졸업하려면",
        )
    ) or ("졸업" in q and any(term in q for term in ("알려", "어떻게", "뭐", "무엇", "필요", "확인")))


def _is_direct_requirement_text(text: str) -> bool:
    joined = (text or "").lower()
    return any(hint in joined for hint in DIRECT_REQUIREMENT_HINTS)


def _is_exam_or_cert_notice_text(text: str) -> bool:
    joined = text or ""
    if _is_direct_requirement_text(joined):
        return False
    return any(hint in joined for hint in EXAM_OR_CERT_NOTICE_HINTS)


def _required_graduation_terms(query: str) -> list[str]:
    q = query or ""
    groups = [
        (("비교과",), ["비교과"]),
        (("졸업자가진단", "자가진단"), ["졸업자가진단", "자가진단"]),
        (("졸업논문", "논문"), ["졸업논문", "논문"]),
        (("졸업시험",), ["졸업시험", "시험"]),
        (("영어", "영어인증", "영어능력"), ["영어", "영어능력", "영어인증"]),
        (("졸업인증",), ["졸업인증", "인증"]),
        (("전공필수", "전필"), ["전공필수", "전필"]),
        (("전공선택", "전선"), ["전공선택", "전선"]),
        (("교양필수", "교필"), ["교양필수", "교필"]),
        (("교양선택", "교선", "교양"), ["교양선택", "교선", "교양"]),
        (("부전공",), ["부전공"]),
        (("복수전공",), ["복수전공"]),
        (("편입", "편입생"), ["편입", "편입생"]),
        (("전과", "전과생"), ["전과", "전과생"]),
    ]
    required: list[str] = []
    for triggers, terms in groups:
        if any(trigger in q for trigger in triggers):
            required.extend(terms)
    return list(dict.fromkeys(required))


def _contains_required_graduation_topic(text: str, required_terms: list[str]) -> bool:
    if not required_terms:
        return True
    compacted = re.sub(r"\s+", "", text or "")
    return any(re.sub(r"\s+", "", term) in compacted for term in required_terms)


def _is_navigation_noise(text: str) -> bool:
    text = text or ""
    if not text.strip():
        return True
    weak_count = sum(1 for hint in WEAK_NAV_HINTS if hint in text)
    if weak_count >= 4 and len(text) < 180:
        return True
    return weak_count >= 3 and not _has_graduation_evidence(text)


def _looks_like_login_page(text: str) -> bool:
    markers = ["아이디저장", "비밀번호", "포털에서 비밀번호", "홈페이지 및 게시권한"]
    text = text or ""
    return ("로그인" in text and "비밀번호" in text) or sum(1 for marker in markers if marker in text) >= 2


def _department_aliases(department: str | None) -> list[str]:
    aliases = aliases_for_department(department)
    if department == "컴퓨터인공지능학부":
        aliases.append("computer.cnu.ac.kr")
    return list(dict.fromkeys(a for a in aliases if a))


def _mentions_target_department(text: str, department: str | None) -> bool:
    if not department:
        return False
    return text_matches_department(text, department) or any(alias and alias in (text or "") for alias in _department_aliases(department))

def _mentions_other_department(text: str, department: str | None) -> bool:
    joined = text or ""
    target_aliases = set(_department_aliases(department))
    for marker in OTHER_DEPARTMENT_MARKERS:
        if marker in target_aliases:
            continue
        if marker in joined and not any(alias and alias in joined for alias in target_aliases):
            return True
    return False




def _clean_irrelevant_department_text(text: str, query: str = "", department: str | None = None) -> str:
    """Remove other-department exception clauses from generic graduation evidence.

    Generic CNU graduation pages can include exceptions such as 수의예과 72학점.
    Those clauses are valid for that department but misleading for questions like
    "졸업자가진단" or "컴융 졸업요건". Keep target-department text and drop
    unrelated department-specific clauses before building snippets/prompts.
    """
    if not text:
        return ""
    target_aliases = set(_department_aliases(department))
    query_text = query or ""
    protected = {m for m in OTHER_DEPARTMENT_MARKERS if m in query_text or m in target_aliases}
    cleaned = text
    for marker in OTHER_DEPARTMENT_MARKERS:
        if marker in protected:
            continue
        # Common exception pattern: "다만, ... 수의예과 ... 한다."
        cleaned = re.sub(rf"\s*다만[,，]?[^.。\n]*{re.escape(marker)}[^.。\n]*(?:[.。]|한다\.?)?", "", cleaned)
        # Drop standalone lines/sentences that are clearly about another dept.
        lines = []
        for line in cleaned.splitlines():
            if marker in line and not any(alias and alias in line for alias in target_aliases):
                # Preserve non-department generic title-like lines if they also contain strong generic terms.
                if any(x in line for x in ["졸업요건", "졸업자가진단", "교과과정"]) and len(line) < 80:
                    lines.append(line)
                continue
            lines.append(line)
        cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _graduation_board_posts(html: str, base_url: str) -> list[dict[str, str]]:
    """Extract visible graduation board rows for answer summaries.

    Department graduation pages often expose the useful information as a board
    list with attachments. Even when we cannot parse the attached files, the
    row titles and detail URLs are useful evidence for students.
    """
    posts: list[dict[str, str]] = []
    try:
        from bs4 import BeautifulSoup
    except Exception:
        return posts
    soup = BeautifulSoup(html or "", "html.parser")
    for tr in soup.find_all("tr"):
        link = tr.find("a", href=True)
        if not link:
            continue
        title = re.sub(r"\s+", " ", link.get_text(" ", strip=True)).strip()
        if not title:
            continue
        row_text = re.sub(r"\s+", " ", tr.get_text(" ", strip=True)).strip()
        if not _has_graduation_evidence(f"{title} {row_text}"):
            continue
        date_match = re.search(r"(\d{2}\.\d{2}\.\d{2}|20\d{2}[.\-/]\d{1,2}[.\-/]\d{1,2})", row_text)
        url = normalize_url(base_url, link.get("href") or "")
        posts.append({
            "title": title,
            "url": url,
            "date": date_match.group(1) if date_match else "",
        })
    seen: set[str] = set()
    out: list[dict[str, str]] = []
    for post in posts:
        key = post.get("url") or post.get("title")
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(post)
    return out[:8]


def _is_detail_url(url: str) -> bool:
    return "mode=view" in (url or "") and ("articleNo=" in url or "no=" in url)


def _strip_board_neighbor_links(text: str) -> str:
    text = text or ""
    text = re.sub(r"\s*(?:목록\s*)?(?:이전글|다음글)\s+.*$", "", text, flags=re.S)
    text = re.sub(r"\s*목록\s*$", "", text)
    return text.strip()


def _attachment_filename(url: str, content_type: str | None, link_title: str | None = None) -> str:
    title = re.sub(r"\s+", " ", link_title or "").strip()
    filename = title or Path((url or "").split("?", 1)[0]).name or "attachment"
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


def _graduation_attachment_links(html: str, base_url: str, domains: list[str]) -> list[dict[str, str]]:
    links: list[dict[str, str]] = []
    try:
        from bs4 import BeautifulSoup
    except Exception:
        raw_links = extract_links(html, base_url, domains)
    else:
        soup = BeautifulSoup(html or "", "html.parser")
        raw_links = []
        for a in soup.find_all("a", href=True):
            href = a.get("href") or ""
            title = re.sub(r"\s+", " ", a.get_text(" ", strip=True) or a.get("title") or "").strip()
            classes = " ".join(str(c) for c in (a.get("class") or []))
            raw_links.append({"title": title, "url": normalize_url(base_url, href), "raw": f"{href} {classes}"})

    seen: set[str] = set()
    for link in raw_links:
        title = str(link.get("title") or "").strip()
        url = str(link.get("url") or "").strip()
        raw = str(link.get("raw") or url)
        low = f"{title} {url} {raw}".lower()
        if "/_common/flexer/view.jsp" in low:
            continue
        if not url or not is_allowed_url(url, domains):
            continue
        if (
            "mode=download" not in low
            and not any(ext in low for ext in ATTACHMENT_EXTS)
            and not any(hint in low for hint in ATTACHMENT_HINTS)
        ):
            continue
        if url in seen:
            continue
        seen.add(url)
        links.append({"title": title, "url": url})
    return links[:5]


def _read_graduation_attachments(html: str, page_url: str, domains: list[str]) -> list[dict[str, Any]]:
    attachments: list[dict[str, Any]] = []
    for link in _graduation_attachment_links(html, page_url, domains):
        url = link.get("url", "")
        fetched = fetch_url(url)
        filename = _attachment_filename(url, fetched.content_type, link.get("title"))
        if fetched.content:
            parsed = extract_attachment_text(fetched.content, filename, fetched.content_type)
        elif fetched.text:
            parsed = extract_attachment_text(fetched.text.encode("utf-8"), filename, fetched.content_type or "text/plain")
        else:
            parsed = {
                "filename": filename,
                "content_type": fetched.content_type,
                "success": False,
                "text": "",
                "error": fetched.error or "empty attachment",
            }
        parsed["url"] = url
        attachments.append(parsed)
    return attachments


def _graduation_evidence_excerpt(text: str, query: str = "", department: str | None = None, limit: int = 1600) -> str:
    text = _clean_irrelevant_department_text(text or "", query=query, department=department)
    text = text.replace("\x00", "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    anchors = [
        "졸업요건", "졸업 이수 학점", "졸업이수학점", "전공이수 졸업요건", "전공기초",
        "전공필수", "교양", "비교과", "졸업논문", "포트폴리오", "트랙", "영어능력",
        "글로벌의사소통", "TOEIC", "평점평균",
    ]
    windows: list[str] = []
    for anchor in anchors:
        start = text.find(anchor)
        if start < 0:
            continue
        before = max(0, start - 180)
        after = min(len(text), start + 850)
        windows.append(text[before:after].strip())
        if sum(len(w) for w in windows) >= limit * 1.2:
            break
    if not windows:
        windows = [text[:limit]]
    excerpt = " / ".join(dict.fromkeys(windows))
    return compact(excerpt, limit)


def _graduation_detail_items(
    posts: list[dict[str, str]],
    *,
    query: str,
    department: str | None,
    domains: list[str],
    include_attachments: bool,
    detail_limit: int,
) -> list[ToolResultItem]:
    if not posts or detail_limit <= 0:
        return []
    ranked_posts = sorted(
        posts,
        key=lambda post: _graduation_score(query, title=post.get("title", ""), content=post.get("date", "")),
        reverse=True,
    )
    items: list[ToolResultItem] = []
    seen: set[str] = set()
    for post in ranked_posts:
        url = post.get("url", "")
        if not url or url in seen or not _is_detail_url(url):
            continue
        seen.add(url)
        fetched = fetch_url(url)
        if not fetched.ok or not fetched.text:
            continue
        content = _strip_board_neighbor_links(html_to_text(fetched.text))
        if _looks_like_login_page(content):
            continue
        attachments = _read_graduation_attachments(fetched.text, url, domains) if include_attachments else []
        attachment_text = "\n".join(str(a.get("text") or "") for a in attachments if a.get("success") and a.get("text"))
        combined = "\n".join([post.get("title", ""), content, attachment_text])
        if not _has_graduation_evidence(combined):
            continue
        required_terms = _required_graduation_terms(query)
        if not _contains_required_graduation_topic(combined, required_terms):
            continue
        joined_for_dept = f"{post.get('title', '')} {url} {combined}"
        if department and _mentions_other_department(joined_for_dept, department):
            continue
        match_type = department_match_type(joined_for_dept, department) if department else "university_general"
        score = _graduation_score(query, title=post.get("title", ""), content=combined, source_title="졸업요건 게시글")
        if department and _mentions_target_department(joined_for_dept, department):
            score += 12.0
        excerpt_source = "\n".join([attachment_text, content, post.get("title", "")]) if attachment_text else combined
        excerpt = _graduation_evidence_excerpt(excerpt_source, query=query, department=department, limit=1800)
        items.append(
            ToolResultItem(
                title=post.get("title", "") or "졸업요건 게시글",
                url=url,
                source_title="졸업요건 게시글",
                content_kind="graduation_detail",
                date=post.get("date") or first_date(content),
                snippet=compact(excerpt, 900),
                content=compact(excerpt, 1800),
                attachments=attachments,
                score=score,
                confidence="high" if match_type else "medium",
                match_type=match_type or "related_only",
                metadata={
                    "detail_page": True,
                    "attachment_count": len(attachments),
                    "parsed_attachment_count": sum(1 for a in attachments if a.get("success") and a.get("text")),
                },
            )
        )
        if len(items) >= detail_limit:
            break
    return items


def _graduation_score(query: str, title: str = "", content: str = "", source_title: str = "") -> float:
    joined = f"{title}\n{content}"
    score = score_text(query, title=title, content=content, source_title=source_title)
    evidence_count = sum(1 for hint in GRAD_HINTS if hint in joined)
    strong_count = sum(1 for hint in STRONG_GRAD_HINTS if hint in joined)
    score += evidence_count * 0.6 + strong_count * 1.4
    if _has_graduation_evidence(joined):
        score += 4.0
    if _is_navigation_noise(content):
        score -= 8.0
    return score


def _is_undergraduate_curriculum_seed(seed: dict, title: str = "") -> bool:
    joined = f"{title} {seed.get('title', '')} {seed.get('source_title', '')} {seed.get('url', '')}".lower()
    if not any(hint in joined for hint in CURRICULUM_HINTS):
        return False
    if any(hint in joined for hint in GRADUATE_PROGRAM_HINTS):
        return False
    if re.search(r"(?<!under)/grad/", joined):
        return False
    if re.search(r"(?<!under)grad/curriculum", joined):
        return False
    if any(hint in joined for hint in UNDERGRADUATE_PROGRAM_HINTS):
        return True
    return True


def _curriculum_reference_excerpt(text: str, department: str | None, limit: int = 1200) -> str:
    lines = [re.sub(r"\s+", " ", line).strip() for line in (text or "").splitlines()]
    lines = [line for line in lines if line]
    course_names: list[str] = []
    for match in re.finditer(r"교과목명\s*:\s*([^|*\n]{2,40})", "\n".join(lines)):
        name = re.sub(r"\s+", " ", match.group(1)).strip(" :")
        if name and name not in course_names:
            course_names.append(name)
        if len(course_names) >= 4:
            break
    dept_text = f"{department} " if department else ""
    body = (
        f"{dept_text}학부 교육과정 페이지에서 학년/학기, 이수구분, 교과목명, 학점시수 형태의 전공 교과목표를 확인했습니다. "
        "이 공개 본문에서는 졸업학점, 교양필수, 졸업논문·시험 같은 전체 졸업요건 표가 직접 확인되지는 않았습니다. "
        "따라서 졸업학점과 필수 이수 기준은 충남대학교 공통 졸업이수학점 안내, 통합정보시스템 졸업자가진단, 학과 사무실 안내를 함께 확인해야 합니다."
    )
    if course_names:
        body += " 확인된 교과목 예: " + ", ".join(course_names[:4])
    return compact(body, limit)


def _curriculum_reference_item(
    *,
    query: str,
    department: str | None,
    seed: dict,
    title: str,
    text: str,
) -> ToolResultItem:
    item_title = title or seed.get("title") or "학부 교육과정"
    content = _curriculum_reference_excerpt(text, department)
    score = _graduation_score(query, title=item_title, content=content, source_title=seed.get("source_title", ""))
    score += 14.0
    if department and _mentions_target_department(f"{item_title} {seed.get('source_title', '')} {seed.get('url', '')}", department):
        score += 8.0
    return ToolResultItem(
        title=item_title,
        url=seed.get("url", ""),
        source_title=seed.get("source_title") or seed.get("title"),
        content_kind="department_curriculum_reference",
        date=first_date(text),
        snippet=compact(content, 700),
        content=compact(content, 1300),
        score=score,
        confidence="medium",
        match_type="department_curriculum_reference",
        filter_reason="direct graduation requirement table not found; using department curriculum page as supporting evidence",
        metadata={"supporting_evidence": "curriculum_page"},
    )


def _is_broad_requirement_primary_item(item: ToolResultItem) -> bool:
    joined = f"{item.title} {item.source_title} {item.url} {item.content} {item.snippet}"
    return (
        item.content_kind == "department_curriculum_reference"
        or _is_direct_requirement_text(joined)
        or item.match_type == "university_general_fallback"
    )


def _adjust_broad_requirement_items(items: list[ToolResultItem], query: str) -> list[ToolResultItem]:
    if not _is_broad_graduation_query(query):
        return items
    for item in items:
        joined = f"{item.title} {item.source_title} {item.url} {item.content} {item.snippet}"
        if item.content_kind == "department_curriculum_reference":
            item.score += 10.0
        elif _is_direct_requirement_text(joined):
            item.score += 12.0
        elif _is_exam_or_cert_notice_text(joined):
            item.score -= 30.0
            item.filter_reason = item.filter_reason or "broad graduation requirement query; exam/certification notice demoted"
    ranked = dedupe_items(items)
    primary = [item for item in ranked if _is_broad_requirement_primary_item(item)]
    if not primary:
        return ranked
    primary.sort(
        key=lambda item: (
            0 if item.content_kind != "department_curriculum_reference" and _is_direct_requirement_text(f"{item.title} {item.source_title} {item.url}") else 1,
            -float(item.score or 0),
        )
    )
    curriculum_primary = [item for item in primary if item.content_kind == "department_curriculum_reference"]
    direct_primary = [
        item
        for item in primary
        if item.content_kind != "department_curriculum_reference"
        and _is_direct_requirement_text(f"{item.title} {item.source_title} {item.url}")
    ]
    if curriculum_primary and not direct_primary:
        return curriculum_primary
    primary_urls = {item.url or item.title for item in primary}
    secondary = [
        item
        for item in ranked
        if (item.url or item.title) not in primary_urls
        and not _is_exam_or_cert_notice_text(f"{item.title} {item.source_title} {item.content} {item.snippet}")
    ]
    return primary + secondary


def _seed_windows(text: str, query: str = "", department: str | None = None) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    windows: list[str] = []
    for idx, line in enumerate(lines):
        if any(hint in line for hint in GRAD_HINTS):
            window = "\n".join(lines[max(0, idx - 3): min(len(lines), idx + 8)])
            window = _clean_irrelevant_department_text(window, query=query, department=department)
            if window and not _is_navigation_noise(window):
                windows.append(window)
    return "\n---\n".join(windows[:8])


def _is_homepage_seed(seed: dict) -> bool:
    url = (seed.get("url") or "").rstrip("/")
    seed_type = seed.get("type")
    if seed_type in {"department_home", "notice_root", "site_root"}:
        return True
    return url in {
        "https://plus.cnu.ac.kr/html/kr",
        "https://www.cnu.ac.kr",
    } or url.count("/") <= 2


def _discover_graduation_pages_from_seed(seed: dict, domains: list[str]) -> list[dict]:
    url = seed.get("url", "")
    fetched = fetch_url(url)
    if not fetched.ok or not fetched.text:
        return []
    found: list[dict] = []
    for link in extract_links(fetched.text, url, domains):
        title = link.get("title", "")
        link_url = link.get("url", "")
        low = f"{title} {link_url}".lower()
        if (
            any(hint in title for hint in GRAD_HINTS)
            or "requirements" in low
            or "graduation" in low
            or "curriculum" in low
            or "system" in low
        ):
            found.append({
                "title": title or seed.get("title", "졸업요건"),
                "url": link_url,
                "type": "page",
                "source_title": seed.get("title"),
            })
    # Deduplicate while preserving menu order.
    out: list[dict] = []
    seen: set[str] = set()
    for item in found:
        if item["url"] in seen:
            continue
        seen.add(item["url"])
        out.append(item)
    return out[:10]


def _fallback_item(query: str, department: str | None, url: str) -> ToolResultItem:
    title = f"{department} 졸업요건 확인 안내" if department else "충남대학교 졸업요건 확인 안내"
    text = (
        "수집된 공개 페이지에서 질문과 직접 관련된 졸업요건 본문을 찾지 못했습니다. "
        "학과별 졸업학점, 졸업논문/시험, 영어인증 등 세부 기준은 소속 학과 홈페이지의 학사공지·자료실 "
        "또는 충남대학교 학사안내/통합정보시스템 졸업자가진단에서 공식 확인이 필요합니다."
    )
    return ToolResultItem(
        title=title,
        url=url,
        source_title="졸업요건 fallback",
        content_kind="fallback_guidance",
        snippet=text,
        content=text,
        score=0.0,
        confidence="low",
        match_type="no_exact_match",
        filter_reason="no direct graduation evidence",
    )


def crawl_graduation_info(query: str, department: str | None = None, top_k: int = 5, include_attachments: bool = True) -> ToolResult:
    tool_name = "graduation_tool"
    try:
        config = load_source_config()
        domains = allowed_domains(config)
        items: list[ToolResultItem] = []
        required_terms = _required_graduation_terms(query)
        direct_department_seeds = seeds_for_department(department, config)
        department_seeds = direct_department_seeds or discover_department_seeds(department)
        # 학과명이 있는 질문은 학과 seed를 먼저 본다. 학교 공통 졸업요건은 fallback 성격으로만 사용한다.
        if department and department_seeds:
            seed_items = department_seeds
        elif department:
            seed_items = department_seeds + seeds_for_label(0, config)
        else:
            seed_items = seeds_for_label(0, config)
        expanded_seed_items: list[dict] = []
        for seed in seed_items:
            expanded_seed_items.append(seed)
            if _is_homepage_seed(seed):
                expanded_seed_items.extend(_discover_graduation_pages_from_seed(seed, domains))
        for seed in expanded_seed_items:
            if _is_homepage_seed(seed):
                continue
            fetched = fetch_url(seed.get("url", ""))
            if not fetched.ok or not fetched.text:
                continue
            title = page_title(fetched.text)
            text = html_to_text(fetched.text)
            if not text:
                continue
            board_posts = _graduation_board_posts(fetched.text or "", seed.get("url", "")) if fetched.text else []
            if board_posts:
                detail_limit = env_int("CNU_GRADUATION_DETAIL_LIMIT", max(3, top_k))
                items.extend(
                    _graduation_detail_items(
                        board_posts,
                        query=query,
                        department=department,
                        domains=domains,
                        include_attachments=include_attachments,
                        detail_limit=max(1, min(detail_limit, 5)),
                    )
                )
            if _looks_like_login_page(f"{title}\n{text}"):
                continue
            selected = _seed_windows(text, query=query, department=department)
            # Department homepages often contain only menus/news. Do not use
            # them as answer evidence unless they contain concrete graduation
            # requirement terms.
            if not selected or not _has_graduation_evidence(selected):
                joined_for_dept = f"{title} {seed.get('title', '')} {seed.get('source_title', '')} {seed.get('url', '')}"
                if (
                    department
                    and _is_broad_graduation_query(query)
                    and _is_undergraduate_curriculum_seed(seed, title)
                    and _mentions_target_department(joined_for_dept, department)
                ):
                    items.append(
                        _curriculum_reference_item(
                            query=query,
                            department=department,
                            seed=seed,
                            title=title,
                            text=text,
                        )
                    )
                continue
            item_title = title or seed.get("title", "졸업요건")
            joined_for_dept = f"{item_title} {seed.get('title', '')} {seed.get('url', '')} {selected}"
            if department and _mentions_other_department(joined_for_dept, department):
                continue
            if not _contains_required_graduation_topic(joined_for_dept, required_terms):
                continue
            score = _graduation_score(query, title=item_title, content=selected, source_title=seed.get("title", ""))
            if any(
                marker in f"{item_title} {seed.get('url', '')}"
                for marker in ("학부 졸업기준", "졸업요건", "졸업학점", "graduate01", "requirements")
            ):
                score += 10.0
            if department and _mentions_target_department(joined_for_dept, department):
                score += 8.0
            if score < 2.0:
                continue
            match_type = department_match_type(joined_for_dept, department) if department else "university_general_fallback"
            items.append(
                ToolResultItem(
                    title=item_title,
                    url=seed.get("url", ""),
                    source_title=seed.get("title"),
                    content_kind="graduation_page",
                    date=first_date(selected),
                    snippet=compact(selected, 450),
                    content=compact(selected, 1300),
                    score=score,
                    confidence="high" if match_type else "medium",
                    match_type=match_type or "related_only",
                    metadata={"graduation_posts": board_posts},
                )
            )

        # Department graduation requirements sometimes live in 학사공지/자료실.
        # Prefer direct "졸업요건/교과과정/이수체계도" pages when available;
        # crawling notice details is slower and often hits login-protected pages.
        if department and not items:
            targeted_query = (
                f"{department} 학사공지 졸업요건 졸업학점 졸업자가진단 졸업논문 졸업시험 "
                f"영어인증 졸업인증 이수학점 전공필수 교양필수 교육과정"
            )
            notice_result = crawl_notices(
                targeted_query,
                label=0,
                department=department,
                max_pages=2,
                top_k=max(top_k * 2, 8),
                include_attachments=include_attachments,
            )
            for item in notice_result.items:
                attachment_text = "\n".join(str(a.get("text") or "") for a in item.attachments if a.get("success"))
                combined = "\n".join([item.title or "", item.snippet or "", item.content or "", attachment_text])
                if not _has_graduation_evidence(combined):
                    continue
                if not _contains_required_graduation_topic(combined, required_terms):
                    continue
                item.score = _graduation_score(query, title=item.title, content=combined, source_title=item.source_title or "")
                if item.score >= 2.0:
                    items.append(item)

        ranked_all = dedupe_items(items)
        if department and ranked_all:
            filtered: list[ToolResultItem] = []
            for item in ranked_all:
                joined = f"{item.title} {item.source_title} {item.content} {item.url}"
                if _mentions_other_department(joined, department):
                    continue
                if _mentions_target_department(joined, department):
                    filtered.append(item)
                    continue
                # 학과별 직접 근거가 없으면 타 학과 세부요건 대신 안전한 fallback을 사용한다.
            if filtered:
                ranked_all = filtered
            else:
                ranked_all = []
        ranked_all = _adjust_broad_requirement_items(ranked_all, query)
        if any("requirements" in (item.url or "") for item in ranked_all) and "이수체계" not in query:
            ranked_all = [item for item in ranked_all if "system20" not in (item.url or "")]
        ranked = ranked_all[:top_k]
        if ranked:
            error = None
            if all(item.content_kind == "department_curriculum_reference" for item in ranked):
                error = "학과별 직접 졸업요건 표는 확인되지 않아 학부 교육과정 페이지를 보조 근거로 반환합니다."
            return ToolResult(tool_name=tool_name, label=0, query=query, success=True, items=ranked, error=error, debug_info={"extracted_department": department})

        fallback_url = seed_items[0].get("url", "https://plus.cnu.ac.kr/html/kr/") if seed_items else "https://plus.cnu.ac.kr/html/kr/"
        return ToolResult(
            tool_name=tool_name,
            label=0,
            query=query,
            success=False,
            items=[_fallback_item(query, department, fallback_url)],
            error="no direct graduation evidence",
            debug_info={"extracted_department": department, "filter_reason": "no direct graduation evidence"},
        )
    except Exception as exc:
        return tool_result_from_error(tool_name, 0, query, str(exc))
