from __future__ import annotations

import json
import os
import re
import html as html_lib
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.config import settings
from src.tool_types import ToolResult, ToolResultItem
from src.department_match import canonical_department
from src.url_utils import is_allowed_url, looks_like_placeholder, normalize_url
from src.web_fetcher import _repair_mojibake, fetch_url

ROOT = settings.project_root
SEED_CONFIG_PATH = ROOT / "config" / "source_seeds.json"
_SOURCE_CONFIG_CACHE: tuple[int, dict[str, Any]] | None = None
DATE_RE = re.compile(
    r"(20\d{2}\s*[.\-/]\s*\d{1,2}\s*[.\-/]\s*\d{1,2}|20\d{2}\s*년\s*\d{1,2}\s*월\s*\d{1,2}\s*일)"
)
ATTACHMENT_HINTS = ("download", "file", "atch", "attach", "down", "첨부", "다운")
ATTACHMENT_EXTS = (".pdf", ".docx", ".txt", ".csv", ".xlsx", ".xls", ".hwp", ".hwpx")
STOPWORDS = {"어디", "어떻게", "알려줘", "확인", "관련", "있어", "있나요", "언제", "뭐야", "무엇", "충남대", "충남대학교"}


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def load_source_config() -> dict[str, Any]:
    global _SOURCE_CONFIG_CACHE
    try:
        mtime_ns = SEED_CONFIG_PATH.stat().st_mtime_ns
        if _SOURCE_CONFIG_CACHE is not None and _SOURCE_CONFIG_CACHE[0] == mtime_ns:
            return _SOURCE_CONFIG_CACHE[1]
        config = json.loads(SEED_CONFIG_PATH.read_text(encoding="utf-8"))
        _SOURCE_CONFIG_CACHE = (mtime_ns, config)
        return config
    except Exception:
        return {"allowed_domains": ["cnu.ac.kr"], "category_seeds": {}, "department_seeds": {}}


def allowed_domains(config: dict[str, Any] | None = None) -> list[str]:
    config = config or load_source_config()
    domains = config.get("allowed_domains") or ["cnu.ac.kr"]
    return [str(d).strip() for d in domains if str(d).strip()]


def valid_seed(seed: dict[str, Any], domains: list[str]) -> bool:
    url = str(seed.get("url") or "").strip()
    return not looks_like_placeholder(url) and is_allowed_url(url, domains)


def seeds_for_label(label: int, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    config = config or load_source_config()
    domains = allowed_domains(config)
    seeds = config.get("category_seeds", {}).get(str(label), [])
    return [s for s in seeds if isinstance(s, dict) and valid_seed(s, domains)]


def seeds_for_department(department: str | None, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if not department:
        return []
    config = config or load_source_config()
    domains = allowed_domains(config)
    target = canonical_department(department)
    result: list[dict[str, Any]] = []
    for name, seeds in (config.get("department_seeds") or {}).items():
        if canonical_department(str(name)) == target:
            result.extend(s for s in seeds if isinstance(s, dict) and valid_seed(s, domains))
    return result


def html_to_text(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
    except Exception:
        text = re.sub(r"<(script|style|noscript|svg|header|footer|nav|aside)\b[^>]*>.*?</\1>", " ", html or "", flags=re.I | re.S)
        text = re.sub(r"<[^>]+>", " ", text)
        return clean_text(text)
    soup = BeautifulSoup(html or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav", "aside"]):
        tag.decompose()
    content_root = None
    for selector in (
        "#jwxe_main_content", "#contents", "#content", "main", "article",
        ".content-wrap", ".contents", ".content", ".sub-content", ".board-view",
        ".board_view", ".view_cont", ".fr-view", ".cms-content",
    ):
        content_root = soup.select_one(selector)
        if content_root and len(content_root.get_text(" ", strip=True)) >= 80:
            break
        content_root = None
    root = content_root or soup
    for table in root.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows.append(" | ".join(c for c in cells if c))
        if rows:
            table.replace_with("\n".join(rows))
    text = root.get_text("\n", strip=True)
    return clean_text(text)


def clean_text(text: str) -> str:
    text = html_lib.unescape(_repair_mojibake(text or ""))
    noise = [
        "본문 바로가기", "주요메뉴 바로가기", "팝업", "Popup zone", "슬라이드", "SNS", "URL 복사",
        "URL복사", "프린트", "print", "facebook", "카카오톡", "Naver", "로그인", "창닫기",
        "오늘 하루 보지않기", "오늘하루 열지 않기", "쿠키 설정", "주메뉴 바로가기", "서브메뉴 바로가기",
        "사이드메뉴 바로가기", "The Strong CNU", "CNU포털", "웹메일", "코러스시스템",
    ]
    js_markers = [
        "$(document)", ";(function", "function(){", "function ()", "function ", "const ", "var $",
        ".on('click'", ".ready(", "console.log", "$('", "});", "if ('", "if (", "frmSubmit", "window.open",
        "openWindow", "searchView",
    ]
    lines = []
    for line in (text or "").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        if re.fullmatch(r"[{}();\\s.]+", line):
            continue
        for marker in js_markers:
            if marker in line:
                line = line.split(marker, 1)[0].strip()
        if not line:
            continue
        for token in noise:
            line = line.replace(token, " ")
        line = re.sub(r"\s+", " ", line).strip(" >-|")
        if not line:
            continue
        if any(n in line for n in noise) and (len(line) < 120 or not any(k in line for k in ["식단", "공지", "일정", "버스", "졸업", "수강"])):
            continue
        lines.append(line)
    result = "\n".join(lines)
    result = re.sub(r"\s*\}\s*else\s*\{.*$", "", result, flags=re.S)
    return result


def page_title(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html or "", "html.parser")
        if soup.title and soup.title.get_text(strip=True):
            return soup.title.get_text(" ", strip=True)
        h1 = soup.find(["h1", "h2"])
        return h1.get_text(" ", strip=True) if h1 else ""
    except Exception:
        match = re.search(r"<title[^>]*>(.*?)</title>", html or "", flags=re.I | re.S)
        return clean_text(match.group(1)) if match else ""


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._href = dict(attrs).get("href") or ""
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((" ".join(" ".join(self._text).split()), self._href))
            self._href = None
            self._text = []


def extract_links(html: str, base_url: str, domains: list[str]) -> list[dict[str, str]]:
    try:
        from bs4 import BeautifulSoup
    except Exception:
        parser = _AnchorParser()
        try:
            parser.feed(html or "")
        except Exception:
            return []
        raw_links = parser.links
    else:
        soup = BeautifulSoup(html or "", "html.parser")
        raw_links = [(a.get_text(" ", strip=True), a.get("href") or "") for a in soup.find_all("a", href=True)]

    links: list[dict[str, str]] = []
    seen: set[str] = set()
    for title, href in raw_links:
        url = normalize_url(base_url, href)
        if not url or not is_allowed_url(url, domains) or url in seen:
            continue
        seen.add(url)
        title = title or urlparse(url).path.rsplit("/", 1)[-1] or url
        links.append({"title": title[:160], "url": url})
    return links


def query_terms(query: str) -> list[str]:
    terms = re.findall(r"[0-9A-Za-z가-힣]{2,}", query or "")
    out: list[str] = []
    for term in terms:
        low = term.lower()
        variants = [low]
        stripped = re.sub(r"(에서|으로|부터|까지|에게|한테|하고|이나|거나|에는|에도|은|는|이|가|을|를|에|의|도|만|요)$", "", low)
        if stripped and stripped != low:
            variants.append(stripped)
        for key in ["공지", "장학", "졸업", "학사", "수강", "등록", "식단", "셔틀", "버스", "휴학", "복학"]:
            if key in low:
                variants.append(key)
        for value in variants:
            if value and value not in STOPWORDS and value not in out:
                out.append(value)
    return out


def score_text(query: str, title: str = "", content: str = "", source_title: str = "") -> float:
    terms = query_terms(query)
    if not terms:
        return 0.1
    title_l = (title or "").lower()
    content_l = (content or "").lower()
    source_l = (source_title or "").lower()
    score = 0.0
    for term in terms:
        if term in title_l:
            score += 4.0
        if term in source_l:
            score += 1.5
        if term in content_l:
            score += min(3.0, content_l.count(term) * 0.8)
    if DATE_RE.search(content or ""):
        score += 0.2
    return score


def first_date(text: str) -> str | None:
    text = text or ""
    registered = re.search(r"등록일\s*(20\d{2}\s*[.\-/]\s*\d{1,2}\s*[.\-/]\s*\d{1,2})", text)
    if registered:
        return re.sub(r"\s+", "", registered.group(1))
    match = DATE_RE.search(text)
    return match.group(1) if match else None


def compact(text: str | None, limit: int = 700) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > limit:
        head = text[: limit - 1].rstrip()
        cut = max(head.rfind("다."), head.rfind("요."), head.rfind("니다."), head.rfind(". "), head.rfind(", "))
        if cut >= max(80, int(limit * 0.55)):
            head = head[: cut + 2].rstrip()
        return head + "…"
    return text


def compact_prompt_text(text: str | None, limit: int = 500) -> str:
    """Compact text for LLM/template context without nav/footer noise."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return ""
    noise_patterns = [
        r"홈\s+백마광장\s+",
        r"본문\s*바로가기",
        r"주요메뉴\s*바로가기",
        r"작성자\s+[^\s]{1,40}\s+등록일",
        r"조회수\s+\d+",
        r"파일\s+내용보기",
        r"게시판에 작성되는 본문 내용.*?주의하시기 바랍니다\.",
        r"유사종교.*?주의하시기 바랍니다\.",
    ]
    for pattern in noise_patterns:
        text = re.sub(pattern, " ", text, flags=re.I)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return compact(text, limit)


def dedupe_items(items: list[ToolResultItem]) -> list[ToolResultItem]:
    seen: set[str] = set()
    out: list[ToolResultItem] = []
    for item in sorted(items, key=lambda x: x.score, reverse=True):
        key = item.url or item.title
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def fetch_html_text(url: str) -> tuple[str, str, str | None, bool, str | None]:
    result = fetch_url(url)
    if not result.ok or not result.text:
        return "", "", result.error or "empty response", result.from_cache, result.content_type
    return page_title(result.text), html_to_text(result.text), None, result.from_cache, result.content_type



def compact_tool_context(
    tool_result: ToolResult | dict[str, Any] | None,
    max_items: int = 3,
    max_content_chars: int = 0,
    max_snippet_chars: int = 900,
) -> str:
    """Render a short, model-safe context from a ToolResult.

    This intentionally avoids full HTML/body dumps. It preserves match metadata
    so the LLM/template can avoid overclaiming low-confidence matches.
    """
    if tool_result is None:
        return "tool_result 없음"
    data = tool_result.to_dict() if hasattr(tool_result, "to_dict") else tool_result
    if not isinstance(data, dict):
        return f"tool_result 형식 오류: {type(tool_result).__name__}"
    lines = [
        f"tool_name: {data.get('tool_name')}",
        f"success: {data.get('success')}",
        f"error: {data.get('error')}",
    ]
    debug = data.get("debug_info") or {}
    if isinstance(debug, dict):
        for key in ("target_event", "target_date", "weekday", "operation_status", "route_terms", "matched_route_terms", "extracted_department"):
            if debug.get(key):
                lines.append(f"{key}: {debug.get(key)}")
    items = data.get("items") or []
    if not items:
        lines.append("items: []")
        return "\n".join(lines)
    for idx, item in enumerate(items[:max_items], start=1):
        if not isinstance(item, dict):
            continue
        attachments = item.get("attachments") or []
        attachment_text_limit = min(1200 if data.get("tool_name") == "graduation_tool" else 350, max_content_chars)
        att_summaries = []
        for att in attachments[:3]:
            if not isinstance(att, dict):
                continue
            att_text = compact_prompt_text(str(att.get("text") or ""), attachment_text_limit) if att.get("success") and max_content_chars else ""
            att_summaries.append(f"{att.get('filename')} success={att.get('success')} error={att.get('error')} text={att_text}")
        snippet = compact_prompt_text(str(item.get("snippet") or ""), max_snippet_chars)
        content = compact_prompt_text(str(item.get("content") or ""), max_content_chars) if max_content_chars else ""
        lines.extend([
            f"{idx}. title: {item.get('title')}",
            f"   date: {item.get('date')}",
            f"   source_title: {item.get('source_title')}",
            f"   content_kind: {item.get('content_kind')}",
            f"   confidence: {item.get('confidence')}",
            f"   match_type: {item.get('match_type')}",
            f"   filter_reason: {item.get('filter_reason')}",
            f"   snippet: {snippet}",
        ])
        if content and content != snippet:
            lines.append(f"   content_excerpt: {content}")
        if att_summaries:
            lines.append("   attachments: " + " / ".join(att_summaries))
    return "\n".join(lines)
