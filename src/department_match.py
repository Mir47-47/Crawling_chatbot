from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from src.url_utils import is_allowed_url, normalize_url
from src.web_fetcher import fetch_url

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "source_seeds.json"
OFFICIAL_DIRECTORY_CACHE_PATH = ROOT / "cache" / "official_department_directory.json"
OFFICIAL_DIRECTORY_CACHE_VERSION = 1
OFFICIAL_DEPARTMENT_NAME_RE = re.compile(r"([가-힣A-Za-z0-9().·\-]+(?:학과|학부|전공))(?:\(\d+\))?")
_CONFIG_CACHE: tuple[int, dict[str, Any]] | None = None
_OFFICIAL_DIRECTORY_RECORDS: list[dict[str, str]] | None = None

# Canonical department -> explicit aliases. Keep ambiguous aliases conservative.
DEPARTMENT_ALIASES: dict[str, list[str]] = {
    "농업경제학과": ["농업경제학과", "농경"],
    "경제학과": ["경제학과"],
    "경영학부": ["경영학부", "경영학과", "경영"],
    "영어영문학과": ["영어영문학과", "영문과", "영어영문"],
    "국어국문학과": ["국어국문학과", "국문과", "국어국문"],
    "컴퓨터인공지능학부": ["컴퓨터인공지능학부", "컴퓨터인공지능학과", "컴퓨터융합학부", "컴퓨터융합", "컴융", "인공지능학과"],
    "컴퓨터공학과": ["컴퓨터공학과", "컴공"],
    "심리학과": ["심리학과"],
    "약학과": ["약학과", "약대"],
    "건축공학과": ["건축공학과"],
    "물리학과": ["물리학과"],
    "수의예과": ["수의예과"],
    "수의학과": ["수의학과"],
    "디자인창의학과": ["디자인창의학과"],
}

BASE_DEPARTMENTS = [
    "인공지능학과", "컴퓨터인공지능학부", "컴퓨터융합학부", "컴퓨터공학과", "전파정보통신공학과", "전자공학과",
    "기계공학부", "경영학부", "경제학과", "농업경제학과", "간호학과", "의학과", "수의학과", "수의예과",
    "약학과", "국어국문학과", "영어영문학과", "행정학부", "심리학과", "불어불문학과", "독어독문학과",
    "중어중문학과", "일어일문학과", "한문학과", "언어학과", "국사학과", "사학과", "철학과", "고고학과",
    "건축공학과", "디자인창의학과", "물리학과",
]

GENERIC_DEPARTMENT_CANDIDATES = {
    "소속학과", "우리학과", "해당학과", "학과공지", "학과사무실", "학과별",
    "모든학과", "전체학과", "타학과", "타전공", "소속전공", "우리전공", "해당전공",
    "복수전공", "부전공", "주전공", "다전공", "연계전공", "융합전공", "심화전공",
}
NON_OFFICIAL_DEPARTMENT_NAMES = {
    "총학생회(학부", "총학생회학부", "학생회총학생회학부", "대학원총학생회",
    "융복합창의전공", "복수전공", "부전공", "교직과정", "평생교육사", "마이크로디그리과정",
}
GENERIC_DEPARTMENT_PREFIXES = ("소속", "우리", "해당", "학과별", "모든", "전체", "타")


def _compact(text: str | None) -> str:
    return re.sub(r"\s+", "", text or "")


def _department_stem(name: str | None) -> str:
    return re.sub(r"(학과|학부|전공)$", "", re.sub(r"\(\d+\)", "", name or "").strip())


def _strip_school_terms(text: str) -> str:
    return re.sub(r"(충남대학교|충남대|cnu)", "", text or "", flags=re.I)


def _strip_department_query_noise(text: str | None) -> str:
    text = _strip_school_terms(text or "")
    patterns = [
        r"(?:19|20)\d{2}\s*(?:학번|학년도|년도|년\s*입학|입학년도)",
        r"\d{2}\s*학번",
        r"(?:이번|다음|지난|전)\s*학기",
        r"\d\s*학기",
        r"\d\s*학년",
        r"(?:신입생|편입생|재학생|휴학생|복학생|졸업예정자|학부생|대학원생)",
    ]
    for pattern in patterns:
        text = re.sub(pattern, " ", text, flags=re.I)
    return text


def _load_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    global _CONFIG_CACHE
    if config is not None:
        return config
    try:
        mtime_ns = CONFIG_PATH.stat().st_mtime_ns
        if _CONFIG_CACHE is not None and _CONFIG_CACHE[0] == mtime_ns:
            return _CONFIG_CACHE[1]
        loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        _CONFIG_CACHE = (mtime_ns, loaded)
        return loaded
    except Exception:
        return {}


def _allowed_domains(config: dict[str, Any] | None = None) -> list[str]:
    cfg = _load_config(config)
    domains = cfg.get("allowed_domains") or ["cnu.ac.kr"]
    return [str(domain).strip() for domain in domains if str(domain).strip()]


def _department_directory_seed_urls(config: dict[str, Any] | None = None) -> list[str]:
    cfg = _load_config(config)
    domains = _allowed_domains(cfg)
    urls: list[str] = []
    for seed in cfg.get("department_discovery_seeds", []) or []:
        if not isinstance(seed, dict):
            continue
        url = str(seed.get("url") or "").strip()
        seed_type = str(seed.get("type") or "")
        if url and (seed_type == "department_directory" or "sub02_020118" in url) and is_allowed_url(url, domains):
            urls.append(url)
    if not urls:
        urls.append("https://plus.cnu.ac.kr/html/kr/sub02/sub02_020118.html")
    return list(dict.fromkeys(urls))


def _valid_official_department_name(name: str) -> bool:
    if not name or name in GENERIC_DEPARTMENT_CANDIDATES or name in NON_OFFICIAL_DEPARTMENT_NAMES:
        return False
    if any(name.startswith(prefix) for prefix in GENERIC_DEPARTMENT_PREFIXES):
        return False
    if name.startswith(("총학생회", "학생회")):
        return False
    return bool(re.search(r"(학과|학부|전공)$", name)) and len(name) >= 3


def _extract_official_directory_records(html: str, base_url: str, domains: list[str]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    try:
        from bs4 import BeautifulSoup
    except Exception:
        units = re.findall(r"<li\b[^>]*>.*?</li>|<tr\b[^>]*>.*?</tr>", html or "", flags=re.I | re.S)
        for unit in units:
            text = re.sub(r"<[^>]+>", " ", unit)
            text = " ".join(text.split())
            names = [m.group(1).strip() for m in OFFICIAL_DEPARTMENT_NAME_RE.finditer(text)]
            names = [name for name in names if _valid_official_department_name(name)]
            hrefs = re.findall(r"<a\b[^>]*href=[\"']([^\"']+)[\"']", unit, flags=re.I)
            urls = [normalize_url(base_url, href) for href in hrefs]
            urls = [url for url in urls if url and is_allowed_url(url, domains)]
            if len(set(names)) == 1 and len(set(urls)) == 1:
                name = names[0]
                records.append({"department": name, "title": f"충남대학교 {name}", "url": urls[0], "type": "department_home"})
        return records

    soup = BeautifulSoup(html or "", "html.parser")
    seen: set[str] = set()
    for tag in soup.find_all(["li", "tr", "p", "div"]):
        context = tag.get_text(" ", strip=True)
        if not context or len(context) > 240:
            continue
        names: list[str] = []
        for match in OFFICIAL_DEPARTMENT_NAME_RE.finditer(context):
            name = re.sub(r"\(\d+\)", "", match.group(1)).strip()
            if _valid_official_department_name(name) and name not in names:
                names.append(name)
        if len(names) != 1:
            continue
        links: list[str] = []
        for anchor in tag.find_all("a", href=True):
            url = normalize_url(base_url, anchor.get("href") or "")
            if url and is_allowed_url(url, domains):
                links.append(url)
        links = list(dict.fromkeys(links))
        if len(links) != 1:
            continue
        name = names[0]
        key = f"{name}|{links[0]}"
        if key in seen:
            continue
        seen.add(key)
        records.append({"department": name, "title": f"충남대학교 {name}", "url": links[0], "type": "department_home"})
    return records


def _read_official_directory_cache() -> list[dict[str, str]]:
    try:
        data = json.loads(OFFICIAL_DIRECTORY_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    if data.get("cache_version") != OFFICIAL_DIRECTORY_CACHE_VERSION:
        return []
    records = data.get("records")
    if not isinstance(records, list):
        return []
    return [record for record in records if isinstance(record, dict) and record.get("department") and record.get("url")]


def _write_official_directory_cache(records: list[dict[str, str]]) -> None:
    try:
        OFFICIAL_DIRECTORY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        OFFICIAL_DIRECTORY_CACHE_PATH.write_text(
            json.dumps(
                {
                    "cache_version": OFFICIAL_DIRECTORY_CACHE_VERSION,
                    "records": records,
                    "saved_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        return


def official_department_records(config: dict[str, Any] | None = None, *, allow_fetch: bool = True) -> list[dict[str, str]]:
    """Return department homepage records from the official CNU directory.

    This keeps the matcher broad enough for all official departments without
    hardcoding each department into source code. If fetching is unavailable,
    cached records or the static fallback names below still keep the app usable.
    """
    global _OFFICIAL_DIRECTORY_RECORDS
    if _OFFICIAL_DIRECTORY_RECORDS is not None:
        return _OFFICIAL_DIRECTORY_RECORDS
    if os.getenv("CNU_ENABLE_OFFICIAL_DEPT_DIRECTORY", "1").lower() in {"0", "false", "no"}:
        _OFFICIAL_DIRECTORY_RECORDS = []
        return []

    cached = _read_official_directory_cache()
    if cached and os.getenv("CNU_REFRESH_OFFICIAL_DEPT_DIRECTORY", "0").lower() not in {"1", "true", "yes"}:
        _OFFICIAL_DIRECTORY_RECORDS = cached
        return cached
    if not allow_fetch:
        _OFFICIAL_DIRECTORY_RECORDS = cached
        return cached

    domains = _allowed_domains(config)
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for url in _department_directory_seed_urls(config):
        fetched = fetch_url(url)
        if not fetched.ok or not fetched.text:
            continue
        for record in _extract_official_directory_records(fetched.text, url, domains):
            key = f"{record.get('department')}|{record.get('url')}"
            if key in seen:
                continue
            seen.add(key)
            records.append(record)
    if records:
        _write_official_directory_cache(records)
        _OFFICIAL_DIRECTORY_RECORDS = records
        return records
    _OFFICIAL_DIRECTORY_RECORDS = cached
    return cached


def _contains_explicit_name(query_compact: str, name: str) -> bool:
    target = _compact(name)
    if not target:
        return False
    start = 0
    while True:
        idx = query_compact.find(target, start)
        if idx < 0:
            return False
        before = query_compact[idx - 1] if idx > 0 else ""
        # Prevent suffix matches such as "가상의학과" -> "의학과".
        if before and re.match(r"[0-9A-Za-z가-힣]", before):
            start = idx + 1
            continue
        return True


def _contains_explicit_name_in_text(query_text: str, name: str) -> bool:
    target = re.sub(r"\s+", "", name or "")
    if not target:
        return False
    flexible_target = r"\s*".join(re.escape(ch) for ch in target)
    pattern = rf"(?<![0-9A-Za-z가-힣]){flexible_target}"
    return re.search(pattern, query_text or "") is not None


def _literal_department_candidates(query: str) -> list[str]:
    """Extract explicit department-like names not yet present in config.

    Dynamic department discovery can find many CNU departments, but it needs a
    department string to search for. This fallback handles questions such as
    "수학과 공지" without hardcoding every department in this file.
    """
    q = _compact(_strip_department_query_noise(query))
    candidates: list[str] = []
    bad_prefixes = ("졸업", "공지", "학교", "전체", "최근", "최신", "이번", "오늘", "내일", "모레", "어제")
    bad_fragments = ("알려", "확인", "가능", "부족", "채웠", "말고", "홈페이지", "공지사항", "기준", "자료")
    for match in re.finditer(r"[0-9A-Za-z가-힣]{1,}?(?:학과|학부|전공)", q):
        candidate = match.group(0).strip()
        if candidate in GENERIC_DEPARTMENT_CANDIDATES:
            continue
        if any(candidate.startswith(prefix) for prefix in GENERIC_DEPARTMENT_PREFIXES):
            continue
        if any(candidate.startswith(prefix) for prefix in bad_prefixes):
            continue
        if any(fragment in candidate[:-2] for fragment in bad_fragments):
            continue
        if len(candidate) < 3:
            continue
        if candidate not in candidates:
            candidates.append(candidate)
    return sorted(candidates, key=len, reverse=True)


def load_config_department_names(config: dict[str, Any] | None = None) -> list[str]:
    config = _load_config(config)
    names = list((config.get("department_seeds") or {}).keys()) if isinstance(config, dict) else []
    return [str(n) for n in names if str(n).strip()]


def official_department_names(config: dict[str, Any] | None = None) -> list[str]:
    return [str(record.get("department")) for record in official_department_records(config) if str(record.get("department") or "").strip()]


def _official_canonical_department(name: str | None, config: dict[str, Any] | None = None) -> str | None:
    if not name:
        return None
    key = _compact(name)
    records = official_department_records(config)
    for record in records:
        dept = str(record.get("department") or "").strip()
        if key == _compact(dept):
            return dept
    stem = _department_stem(name)
    if not stem:
        return None
    matches = []
    for record in records:
        dept = str(record.get("department") or "").strip()
        if _department_stem(dept) == stem:
            matches.append(dept)
    matches = list(dict.fromkeys(matches))
    return matches[0] if len(matches) == 1 else None


def aliases_for_department(department: str | None) -> list[str]:
    if not department:
        return []
    canonical = canonical_department(department) or department
    aliases = [canonical, department]
    stem = _department_stem(canonical)
    if stem:
        aliases.extend([f"{stem}학과", f"{stem}학부", f"{stem}전공"])
    aliases.extend(DEPARTMENT_ALIASES.get(canonical, []))
    out: list[str] = []
    for alias in aliases:
        alias = alias.strip()
        if alias and alias not in out:
            out.append(alias)
    return out


def canonical_department(name: str | None) -> str | None:
    if not name:
        return None
    cleaned = _compact(_strip_department_query_noise(name))
    key = cleaned or _compact(name)
    official = _official_canonical_department(name)
    if official:
        if official in {"인공지능학과", "컴퓨터융합학부"}:
            return "컴퓨터인공지능학부"
        return official
    # Exact canonical first.
    for canonical in sorted(set(BASE_DEPARTMENTS) | set(DEPARTMENT_ALIASES), key=len, reverse=True):
        if key == _compact(canonical):
            if canonical in {"인공지능학과", "컴퓨터융합학부"}:
                return "컴퓨터인공지능학부"
            return canonical
    # Explicit alias only; do not use substring aliases here.
    for canonical, aliases in DEPARTMENT_ALIASES.items():
        if any(key == _compact(alias) for alias in aliases):
            return canonical
    return name.strip()


def extract_department(query: str, config: dict[str, Any] | None = None) -> str | None:
    query_text = _strip_department_query_noise(query)
    q = _compact(query_text)
    if not q:
        return None
    names = set(BASE_DEPARTMENTS) | set(DEPARTMENT_ALIASES) | set(load_config_department_names(config)) | set(official_department_names(config))
    # Long exact names first: prevents 농업경제학과 -> 경제학과.
    for name in sorted(names, key=lambda x: len(_compact(x)), reverse=True):
        if _contains_explicit_name_in_text(query_text, name) or _contains_explicit_name(q, name):
            return canonical_department(name)
    # Alias matching only after canonical names and only explicit aliases.
    alias_pairs: list[tuple[str, str]] = []
    for canonical, aliases in DEPARTMENT_ALIASES.items():
        for alias in aliases:
            alias_pairs.append((alias, canonical))
    for alias, canonical in sorted(alias_pairs, key=lambda x: len(_compact(x[0])), reverse=True):
        if _contains_explicit_name_in_text(query_text, alias) or _contains_explicit_name(q, alias):
            return canonical
    for candidate in _literal_department_candidates(query):
        return canonical_department(candidate)
    return None


def department_match_type(text: str, department: str | None) -> str | None:
    if not department:
        return None
    target = canonical_department(department)
    joined = _compact(text)
    if not joined:
        return None
    if _compact(target) in joined:
        return "exact_department"
    for alias in aliases_for_department(target):
        alias_c = _compact(alias)
        if alias_c and alias_c in joined:
            return "alias_department"
    return None


def text_matches_department(text: str, department: str | None) -> bool:
    return department_match_type(text, department) is not None
