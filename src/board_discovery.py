from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any

from src.config import settings
from src.tools.common import allowed_domains, extract_links, load_source_config
from src.web_fetcher import fetch_url

BOARD_KEYWORDS = [
    "공지", "공지사항", "학사공지", "학부공지", "대학원공지", "장학", "자료실", "커뮤니티", "알림", "게시판",
    "소식", "사업단 소식", "notice", "board", "bbs",
]
CACHE_PATH = settings.cache_dir / "discovered_boards.json"
CACHE_VERSION = 4
DETAIL_MARKERS = ("mode=view", "mode=v", "articleno=", "article_no=", "ntt_no=", "upr_ntt_no=", "seq=", "idx=")
CONTAINER_TITLES = {"공지", "공지사항", "알림", "커뮤니티", "소식", "news"}
GENERIC_TITLES = {
    "본문 바로가기", "주요메뉴 바로가기", "사이드메뉴 바로가기", "홈", "로그인", "사이트맵", "url복사",
    "sns", "print", "facebook", "카카오톡", "naver",
}


def _load_cache() -> dict[str, Any]:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        return


def _looks_like_board(title: str, url: str) -> bool:
    text = f"{title} {url}".lower()
    return any(keyword.lower() in text for keyword in BOARD_KEYWORDS)


def _norm_title(title: str) -> str:
    return re.sub(r"\s+", " ", title or "").strip()


def _is_pagination_title(title: str) -> bool:
    norm = _norm_title(title).lower()
    if re.fullmatch(r"\d{1,4}", norm):
        return True
    return any(token in norm for token in ("페이지로 이동", "마지막 페이지", "처음 페이지", "이전 페이지", "다음 페이지", "전체목록"))


def is_detail_url(url: str) -> bool:
    low = (url or "").lower()
    return any(marker in low for marker in DETAIL_MARKERS)


def classify_board_link(title: str, url: str) -> str:
    """Classify a discovered link by its likely role in a board hierarchy."""
    title = _norm_title(title)
    low_title = title.lower()
    if is_detail_url(url):
        return "board_detail"
    if not title or title in GENERIC_TITLES or _is_pagination_title(title):
        return "unknown"
    if low_title in CONTAINER_TITLES:
        return "board_container"
    if _looks_like_board(title, url):
        return "board_list"
    return "unknown"


def discover_boards(seed_url: str, allowed_domains: list[str] | None = None) -> list[dict[str, str]]:
    config = load_source_config()
    domains = allowed_domains or globals()["allowed_domains"](config)
    cache = _load_cache()
    cached = cache.get(seed_url)
    if (
        isinstance(cached, dict)
        and cached.get("cache_version") == CACHE_VERSION
        and isinstance(cached.get("boards"), list)
        and cached.get("boards")
    ):
        return cached["boards"]

    fetched = fetch_url(seed_url)
    boards: list[dict[str, str]] = []
    if fetched.ok and fetched.text:
        for link in extract_links(fetched.text, seed_url, domains):
            title = link.get("title", "공지사항")
            url = link.get("url", "")
            if url.rstrip("/") == seed_url.rstrip("/"):
                continue
            content_kind = classify_board_link(title, url)
            if content_kind != "unknown":
                boards.append({"title": title, "url": url, "content_kind": content_kind})
    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for board in boards:
        url = board.get("url") or ""
        if url and url not in seen:
            seen.add(url)
            deduped.append(board)
    cache[seed_url] = {
        "cache_version": CACHE_VERSION,
        "seed_url": seed_url,
        "boards": deduped,
        "last_discovered": datetime.now(timezone.utc).isoformat(),
        "error": fetched.error,
    }
    _save_cache(cache)
    return deduped
