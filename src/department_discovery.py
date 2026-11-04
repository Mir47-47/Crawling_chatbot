from __future__ import annotations

import json
import os
import re
from collections import deque
from datetime import datetime, timezone
from typing import Any

from src.config import settings
from src.tools.common import allowed_domains, extract_links, load_source_config
from src.url_utils import is_allowed_url, normalize_url
from src.web_fetcher import fetch_url
from src.department_match import GENERIC_DEPARTMENT_CANDIDATES, NON_OFFICIAL_DEPARTMENT_NAMES

CACHE_PATH = settings.cache_dir / "discovered_departments.json"
DISCOVERY_HINTS = [
    "대학", "대학원", "학과", "학부", "전공", "인문", "사회", "자연", "공과", "농업", "생활", "예술", "수의", "약학", "의과", "간호",
    "college", "department", "dept", "major",
]
DEFAULT_DISCOVERY_SEEDS = [
    {"title": "충남대학교 대표 홈페이지", "url": "https://www.cnu.ac.kr/"},
    {"title": "충남대학교 Plus", "url": "https://plus.cnu.ac.kr/html/kr/"},
]
DEPARTMENT_NAME_RE = re.compile(r"([가-힣A-Za-z0-9().·\-]+(?:학과|학부|전공))(?:\(\d+\))?")
NON_DEPARTMENT_NAMES = set(GENERIC_DEPARTMENT_CANDIDATES) | set(NON_OFFICIAL_DEPARTMENT_NAMES) | {
    "총학생회학부", "학생회총학생회학부", "대학원총학생회",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text or "").lower()


def _contains_department(text: str, department: str) -> bool:
    """Return true when department appears as its own Korean/word unit.

    This avoids matching "경제학과" inside "농업경제학과" while still matching
    directory text such as "영어영문학과 홈페이지 바로가기".
    """
    if not department:
        return False
    pattern = rf"(?<![0-9A-Za-z가-힣]){re.escape(department)}(?![0-9A-Za-z가-힣])"
    return re.search(pattern, text or "") is not None


def _clean_department_name(name: str) -> str:
    name = re.sub(r"\(\d+\)", "", name or "")
    name = re.sub(r"^(학생회|총학생회)", "", name)
    return name.strip()


def _department_stem(name: str | None) -> str:
    name = _clean_department_name(name or "")
    return re.sub(r"(학과|학부|전공)$", "", name).strip()


def _directory_variant_matches(department: str, candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    """Match user wording such as 경영학과 to official directory 경영학부.

    The Plus directory is authoritative for the homepage URL, but users often say
    학과 even when the official unit is a 학부/전공. Only accept exact stem matches
    to avoid broad substring mistakes such as 경제학과 -> 농업경제학과.
    """
    stem = _department_stem(department)
    if not stem:
        return []
    matches: list[dict[str, str]] = []
    for item in candidates:
        name = str(item.get("department") or item.get("title") or "")
        if _department_stem(name) != stem:
            continue
        matches.append(
            {
                "title": item.get("title") or f"충남대학교 {name}",
                "url": item.get("url") or "",
                "type": item.get("type") or "department_home",
                "discovered_from": item.get("discovered_from") or "official_department_directory",
                "matched_department": item.get("department") or name,
                "match_type": "official_directory_stem_variant",
            }
        )
    return matches


def _is_valid_department_name(name: str) -> bool:
    if not name or name in NON_DEPARTMENT_NAMES:
        return False
    if not re.match(r"^[가-힣A-Za-z0-9]", name):
        return False
    if len(name) < 3:
        return False
    if name.startswith(("소속", "우리", "해당", "학과별", "모든", "전체", "타")):
        return False
    return bool(re.search(r"(학과|학부|전공)$", name))


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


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


def _seed_urls(config: dict[str, Any], domains: list[str]) -> list[dict[str, str]]:
    seeds: list[dict[str, str]] = []
    for seed in config.get("department_discovery_seeds", []) or []:
        if isinstance(seed, dict) and seed.get("url") and is_allowed_url(seed["url"], domains):
            seeds.append({"title": str(seed.get("title") or "학과 탐색 seed"), "url": str(seed["url"])})
    if not seeds:
        for seed in DEFAULT_DISCOVERY_SEEDS:
            if is_allowed_url(seed["url"], domains):
                seeds.append(seed)
    return seeds


def _is_promising_link(title: str, url: str, department: str) -> bool:
    text = _norm(f"{title} {url}")
    dept_norm = _norm(department)
    if dept_norm and dept_norm in text:
        return True
    return any(_norm(hint) in text for hint in DISCOVERY_HINTS)


def _result_title(department: str, link_title: str, context: str) -> str:
    """Return a useful seed title even when link text is generic.

    The CNU college directory often uses links whose visible text is just
    "홈페이지 바로가기 클릭☞"; the department name is in the surrounding card.
    """
    generic = {"홈페이지바로가기클릭☞", "홈페이지바로가기", "바로가기", "click"}
    if _norm(link_title) in generic or "바로가기" in link_title or link_title.strip().lower().startswith(("http://", "https://")):
        return f"충남대학교 {department}"
    return link_title or f"충남대학교 {department}"


def _is_non_target_department_link(link_title: str, department: str) -> bool:
    """Reject links visibly pointing to another department."""
    title = link_title or ""
    if not title or _contains_department(title, department):
        return False
    if "바로가기" in title or title.strip().lower().startswith(("http://", "https://")):
        return False
    return re.search(r"[가-힣A-Za-z]+(학과|학부|전공|대학원|대학)", title) is not None


def _extract_from_compact_units(
    html: str,
    base_url: str,
    domains: list[str],
    department: str,
) -> list[dict[str, str]]:
    """Extract links only when department and anchor share a compact row/card.

    This is intentionally stricter than generic parent-context matching.
    On the CNU directory page each department appears roughly as:

      <li><span class="txt">영어영문학과</span>
          <span class="link"><a href="...">홈페이지 바로가기</a></span></li>

    A broader parent `<div>` can contain many departments, so never use large
    blocks to assign every link to the requested department.
    """
    found: list[dict[str, str]] = []
    units = re.findall(r"<li\b[^>]*>.*?</li>|<tr\b[^>]*>.*?</tr>|<div\b[^>]*>.*?</div>", html or "", flags=re.I | re.S)
    for unit in units:
        context = re.sub(r"<[^>]+>", " ", unit)
        context = " ".join(context.split())
        if len(context) > 500 or not _contains_department(context, department):
            continue
        for href, title_html in re.findall(r"<a\b[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", unit, flags=re.I | re.S):
            url = normalize_url(base_url, href)
            if not url or not is_allowed_url(url, domains):
                continue
            title = " ".join(re.sub(r"<[^>]+>", " ", title_html).split())
            if _is_non_target_department_link(title, department):
                continue
            found.append({
                "title": _result_title(department, title, context),
                "url": url,
                "type": "department_home",
                "discovered_from": base_url,
            })
    return found


def _extract_department_links_from_html(
    html: str,
    base_url: str,
    domains: list[str],
    department: str,
) -> list[dict[str, str]]:
    """Extract department home links from directory/card-style pages.

    This handles pages such as
    https://plus.cnu.ac.kr/html/kr/sub02/sub02_020118.html where the URL is
    attached to a generic "홈페이지 바로가기" anchor and the department name lives
    in a nearby parent block.
    """
    if not department:
        return []
    # First use the exact row/card pattern used by the CNU college directory.
    # If this succeeds, do not apply looser parent-context logic.
    compact_found = _extract_from_compact_units(html, base_url, domains, department)
    if compact_found:
        return compact_found

    found: list[dict[str, str]] = []

    try:
        from bs4 import BeautifulSoup
    except Exception:
        return []

    soup = BeautifulSoup(html or "", "html.parser")
    for a in soup.find_all("a", href=True):
        url = normalize_url(base_url, a.get("href") or "")
        if not url or not is_allowed_url(url, domains):
            continue
        link_title = a.get_text(" ", strip=True)
        if _is_non_target_department_link(link_title, department):
            continue
        context = f"{link_title} {url}"
        node = a
        matched_context = ""
        for _ in range(6):
            node = node.parent
            if node is None:
                break
            tag_name = getattr(node, "name", "")
            if tag_name in {"body", "html"}:
                break
            text = node.get_text(" ", strip=True)
            # Avoid matching a whole menu/list where many departments appear.
            # The correct link should share a compact card/row/li with the target
            # department name.
            if text and len(text) <= 500 and _contains_department(text, department):
                matched_context = text
                break
        if _contains_department(context, department):
            matched_context = context
        if not matched_context:
            continue
        found.append({
            "title": _result_title(department, link_title, matched_context),
            "url": url,
            "type": "department_home",
            "discovered_from": base_url,
        })
    return found


def discover_department_seeds(department: str | None, max_pages: int | None = None, max_depth: int | None = None) -> list[dict[str, str]]:
    """Find a department home page by walking official CNU menu links.

    This is intentionally bounded and allowlist-only. It lets users ask for a
    department whose URL is not manually present in config/source_seeds.json.
    """
    if not department:
        return []
    config = load_source_config()
    domains = allowed_domains(config)
    max_pages = max_pages if max_pages is not None else _env_int("CNU_DEPT_DISCOVERY_MAX_PAGES", 12)
    max_depth = max_depth if max_depth is not None else _env_int("CNU_DEPT_DISCOVERY_DEPTH", 2)
    cache = _load_cache()
    cached = cache.get(department)
    if isinstance(cached, dict) and isinstance(cached.get("seeds"), list) and cached.get("seeds"):
        return cached["seeds"]
    if (
        _env_bool("CNU_DEPT_DISCOVERY_USE_EMPTY_CACHE", True)
        and isinstance(cached, dict)
        and isinstance(cached.get("seeds"), list)
        and not cached.get("seeds")
        and not _env_bool("CNU_REFRESH_DEPARTMENT_DISCOVERY", False)
    ):
        return []

    queue: deque[tuple[str, str, int]] = deque()
    for seed in _seed_urls(config, domains):
        queue.append((seed["url"], seed["title"], 0))
    visited: set[str] = set()
    found: list[dict[str, str]] = []
    errors: list[str] = []
    dept_norm = _norm(department)

    while queue and len(visited) < max_pages:
        url, source_title, depth = queue.popleft()
        if url in visited or not is_allowed_url(url, domains):
            continue
        visited.add(url)
        fetched = fetch_url(url)
        if not fetched.ok or not fetched.text:
            if fetched.error:
                errors.append(f"{url}: {fetched.error}")
            continue
        extracted = _extract_department_links_from_html(fetched.text, url, domains, department)
        for item in extracted:
            found.append(item)
        # The Plus college/department directory is authoritative for direct
        # department homepages. If it yields a result, do not continue into
        # college-level pages where a menu title may contain the department name
        # while the URL points to a college info page.
        if extracted and ("sub02_020118" in url or "단과대학/학과" in source_title):
            break
        links = extract_links(fetched.text, url, domains)
        for link in links:
            title = link.get("title", "")
            href = link.get("url", "")
            text = _norm(f"{title} {href}")
            if dept_norm and _contains_department(f"{title} {href}", department):
                found.append({"title": title or department, "url": href, "type": "department_home", "discovered_from": url})
            if depth + 1 <= max_depth and href not in visited and _is_promising_link(title, href, department):
                queue.append((href, title, depth + 1))
        if found:
            # Keep searching current breadth lightly, but don't crawl the whole site.
            if len(found) >= 5:
                break

    deduped: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in found:
        url = item.get("url") or ""
        if url and url not in seen and is_allowed_url(url, domains):
            seen.add(url)
            deduped.append(item)
    if not deduped:
        for item in _directory_variant_matches(department, discover_all_department_seeds()):
            url = item.get("url") or ""
            if url and url not in seen and is_allowed_url(url, domains):
                seen.add(url)
                deduped.append(item)

    cache[department] = {
        "department": department,
        "seeds": deduped,
        "visited_count": len(visited),
        "errors": errors[-10:],
        "last_discovered": datetime.now(timezone.utc).isoformat(),
    }
    _save_cache(cache)
    return deduped


def discover_all_department_seeds(max_items: int | None = None) -> list[dict[str, str]]:
    """Extract all department homepages from the official CNU directory.

    The result is still bounded to allowlisted CNU domains and is intended for
    building an offline fallback corpus, not for answering a single question.
    """
    config = load_source_config()
    domains = allowed_domains(config)
    seeds = _seed_urls(config, domains)
    found: list[dict[str, str]] = []
    seen: set[str] = set()
    for seed in seeds:
        url = seed["url"]
        fetched = fetch_url(url)
        if not fetched.ok or not fetched.text:
            continue
        try:
            from bs4 import BeautifulSoup
        except Exception:
            continue
        soup = BeautifulSoup(fetched.text or "", "html.parser")
        for tag in soup.find_all(["li", "tr", "p", "div"]):
            context = tag.get_text(" ", strip=True)
            if not context or len(context) > 240:
                continue
            names: list[str] = []
            for match in DEPARTMENT_NAME_RE.finditer(context):
                name = _clean_department_name(match.group(1))
                if _is_valid_department_name(name) and name not in names:
                    names.append(name)
            if len(names) != 1:
                continue
            links: list[str] = []
            for anchor in tag.find_all("a", href=True):
                href = normalize_url(url, anchor.get("href") or "")
                if href and href != url and is_allowed_url(href, domains):
                    links.append(href)
            unique_links = list(dict.fromkeys(links))
            if len(unique_links) != 1:
                continue
            name = names[0]
            key = f"{name}|{unique_links[0]}"
            if key in seen:
                continue
            seen.add(key)
            found.append(
                {
                    "title": f"충남대학교 {name}",
                    "department": name,
                    "url": unique_links[0],
                    "type": "department_home",
                    "discovered_from": url,
                }
            )
            if max_items and len(found) >= max_items:
                return found
        if found and "sub02_020118" in url:
            break
    return found
