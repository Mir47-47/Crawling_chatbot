from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import settings
from src.tool_runtime import register_fetch

CACHE_DIR = settings.cache_dir / "web"
USER_AGENT = "CNU-CampusChatBot/1.0 (+https://www.cnu.ac.kr/)"
CHARSET_RE = re.compile(br"charset=[\"']?([A-Za-z0-9._-]+)", re.I)
META_CHARSET_RE = re.compile(br"<meta[^>]+charset=[\"']?([A-Za-z0-9._-]+)", re.I)
HANGUL_RE = re.compile(r"[가-힣]")
MOJIBAKE_CHARS = set("ìíëêÂÃ¤°±²³´µ¶·¸¹º¼½¾¿Ðð�")


@dataclass
class FetchResult:
    url: str
    final_url: str | None = None
    status_code: int | None = None
    content_type: str | None = None
    text: str | None = None
    content: bytes | None = None
    error: str | None = None
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and self.status_code is not None and 200 <= self.status_code < 400

    @property
    def is_html(self) -> bool:
        ctype = (self.content_type or "").lower()
        return "html" in ctype or (self.text is not None and not self.content)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _cache_paths(url: str) -> tuple[Path, Path]:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.meta.json", CACHE_DIR / f"{digest}.body"


def _text_quality(text: str) -> int:
    if not text:
        return -10_000
    hangul = len(HANGUL_RE.findall(text))
    replacement = text.count("\ufffd")
    mojibake = sum(1 for ch in text if ch in MOJIBAKE_CHARS)
    # CNU pages should often contain Korean. Penalize classic UTF-8-as-latin1
    # artifacts heavily so UTF-8/CP949 candidates win even when headers lie.
    return hangul * 8 - replacement * 40 - mojibake * 3 + min(len(text), 2000) // 200


def _repair_mojibake(text: str) -> str:
    best = text
    best_score = _text_quality(text)
    for wrong_encoding in ("latin-1", "cp1252"):
        try:
            repaired = text.encode(wrong_encoding, errors="strict").decode("utf-8", errors="strict")
        except Exception:
            continue
        score = _text_quality(repaired)
        if score > best_score:
            best = repaired
            best_score = score
    return best


def _extract_declared_encoding(content_type: str | None, body: bytes) -> str | None:
    if content_type:
        match = CHARSET_RE.search(content_type.encode("ascii", errors="ignore"))
        if match:
            return match.group(1).decode("ascii", errors="ignore")
    head = body[:4096]
    match = META_CHARSET_RE.search(head)
    if match:
        return match.group(1).decode("ascii", errors="ignore")
    return None


def _decode_text_bytes(body: bytes, content_type: str | None = None, apparent_encoding: str | None = None) -> tuple[str, str]:
    candidates: list[str] = []
    for enc in (
        _extract_declared_encoding(content_type, body),
        apparent_encoding,
        "utf-8",
        "cp949",
        "euc-kr",
        "iso-8859-1",
    ):
        if enc and enc.lower() not in {c.lower() for c in candidates}:
            candidates.append(enc)

    best_text = ""
    best_encoding = "utf-8"
    best_score = -10_000
    for enc in candidates:
        try:
            decoded = body.decode(enc, errors="replace")
        except Exception:
            continue
        decoded = _repair_mojibake(decoded)
        score = _text_quality(decoded)
        if score > best_score:
            best_text = decoded
            best_encoding = enc
            best_score = score
    if not best_text:
        best_text = body.decode("utf-8", errors="replace")
        best_encoding = "utf-8"
    return best_text, best_encoding


def _read_cache(url: str, ttl: int, *, allow_stale: bool = False) -> FetchResult | None:
    meta_path, body_path = _cache_paths(url)
    if ttl <= 0 or not meta_path.exists() or not body_path.exists():
        if not allow_stale:
            return None
        if not meta_path.exists() or not body_path.exists():
            return None
    if not allow_stale and time.time() - meta_path.stat().st_mtime > ttl:
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        body = body_path.read_bytes()
        text = None
        content = body
        if meta.get("text_encoding"):
            text, _ = _decode_text_bytes(body, meta.get("content_type"), meta.get("text_encoding"))
            content = None
        return FetchResult(
            url=url,
            final_url=meta.get("final_url"),
            status_code=meta.get("status_code"),
            content_type=meta.get("content_type"),
            text=text,
            content=content,
            from_cache=True,
        )
    except Exception:
        return None


def _write_cache(url: str, result: FetchResult, body: bytes, encoding: str | None) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        meta_path, body_path = _cache_paths(url)
        body_path.write_bytes(body)
        meta_path.write_text(
            json.dumps(
                {
                    "url": url,
                    "final_url": result.final_url,
                    "status_code": result.status_code,
                    "content_type": result.content_type,
                    "text_encoding": encoding if result.text is not None else None,
                    "saved_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:
        return


def fetch_url(url: str, timeout: int | None = None, max_download_mb: int | None = None) -> FetchResult:
    timeout = timeout if timeout is not None else _env_int("CNU_TOOL_TIMEOUT", 8)
    max_download_mb = max_download_mb if max_download_mb is not None else _env_int("CNU_TOOL_MAX_DOWNLOAD_MB", 10)
    ttl = _env_int("CNU_TOOL_CACHE_TTL_SECONDS", 600)
    cached = _read_cache(url, ttl)
    if cached is not None:
        return cached
    budget_error = register_fetch(url)
    if budget_error:
        stale = _read_cache(url, ttl, allow_stale=True)
        if stale is not None:
            stale.from_cache = True
            return stale
        return FetchResult(url=url, error=budget_error)
    try:
        import requests
    except Exception as exc:
        return _fetch_url_urllib(url, timeout, max_download_mb, f"requests not installed: {exc}")

    try:
        with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout, stream=True, allow_redirects=True) as resp:
            content_type = resp.headers.get("content-type", "")
            response_encoding = resp.encoding
            max_bytes = max_download_mb * 1024 * 1024
            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    return FetchResult(
                        url=url,
                        final_url=str(resp.url),
                        status_code=resp.status_code,
                        content_type=content_type,
                        error=f"download too large > {max_download_mb}MB",
                    )
                chunks.append(chunk)
            body = b"".join(chunks)
            result = FetchResult(url=url, final_url=str(resp.url), status_code=resp.status_code, content_type=content_type)
            low_type = content_type.lower()
            if "text" in low_type or "html" in low_type or "json" in low_type or not low_type:
                # Do not call resp.apparent_encoding after streaming iter_content:
                # requests may raise "The content for this response was already
                # consumed". Our decoder already tries declared/meta/utf-8/cp949.
                result.text, encoding = _decode_text_bytes(body, content_type, response_encoding)
                _write_cache(url, result, body, encoding)
            else:
                result.content = body
                _write_cache(url, result, body, None)
            if not (200 <= resp.status_code < 400):
                result.error = f"http status {resp.status_code}"
                stale = _read_cache(url, ttl, allow_stale=True)
                if stale is not None:
                    stale.from_cache = True
                    return stale
            return result
    except Exception as exc:
        stale = _read_cache(url, ttl, allow_stale=True)
        if stale is not None:
            stale.from_cache = True
            return stale
        return FetchResult(url=url, error=str(exc))


def _fetch_url_urllib(url: str, timeout: int, max_download_mb: int, install_error: str) -> FetchResult:
    """Minimal stdlib fallback used before requirements are installed."""
    try:
        import urllib.request
    except Exception as exc:
        return FetchResult(url=url, error=f"{install_error}; urllib unavailable: {exc}")

    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("content-type", "")
            max_bytes = max_download_mb * 1024 * 1024
            body = resp.read(max_bytes + 1)
            status = getattr(resp, "status", None) or resp.getcode()
            final_url = resp.geturl()
            if len(body) > max_bytes:
                return FetchResult(
                    url=url,
                    final_url=final_url,
                    status_code=status,
                    content_type=content_type,
                    error=f"download too large > {max_download_mb}MB",
                )
            result = FetchResult(url=url, final_url=final_url, status_code=status, content_type=content_type)
            low_type = content_type.lower()
            if "text" in low_type or "html" in low_type or "json" in low_type or not low_type:
                result.text, encoding = _decode_text_bytes(body, content_type)
                _write_cache(url, result, body, encoding)
            else:
                result.content = body
                _write_cache(url, result, body, None)
            if not (200 <= int(status or 0) < 400):
                result.error = f"http status {status}"
                stale = _read_cache(url, _env_int("CNU_TOOL_CACHE_TTL_SECONDS", 600), allow_stale=True)
                if stale is not None:
                    stale.from_cache = True
                    return stale
            return result
    except Exception as exc:
        stale = _read_cache(url, _env_int("CNU_TOOL_CACHE_TTL_SECONDS", 600), allow_stale=True)
        if stale is not None:
            stale.from_cache = True
            return stale
        return FetchResult(url=url, error=f"{install_error}; urllib fallback failed: {exc}")
