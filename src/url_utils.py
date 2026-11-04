from __future__ import annotations

import posixpath
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

DISALLOWED_SCHEMES = {"javascript", "mailto", "tel", "data", "ftp", "file"}
TRACKING_QUERY_PREFIXES = ("utm_",)
TRACKING_QUERY_KEYS = {"fbclid", "gclid", "yclid", "_ga", "_gl"}


def same_or_subdomain(host: str | None, allowed_domain: str) -> bool:
    host = (host or "").strip().lower().rstrip(".")
    allowed = (allowed_domain or "").strip().lower().rstrip(".")
    if not host or not allowed:
        return False
    return host == allowed or host.endswith("." + allowed)


def normalize_url(base_url: str, href: str) -> str:
    href = (href or "").strip()
    if not href or href.startswith("#"):
        return ""
    parsed_href = urlparse(href)
    if parsed_href.scheme.lower() in DISALLOWED_SCHEMES:
        return ""
    url = urljoin(base_url, href)
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return ""
    host = parsed.netloc.lower()
    path = parsed.path or "/"
    path = posixpath.normpath(path)
    if parsed.path.endswith("/") and not path.endswith("/"):
        path += "/"
    if path == ".":
        path = "/"
    query_pairs = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        low = key.lower()
        if low in TRACKING_QUERY_KEYS or any(low.startswith(prefix) for prefix in TRACKING_QUERY_PREFIXES):
            continue
        query_pairs.append((key, value))
    return urlunparse((scheme, host, path, "", urlencode(query_pairs, doseq=True), ""))


def is_allowed_url(url: str, allowed_domains: list[str]) -> bool:
    parsed = urlparse(url or "")
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    return any(same_or_subdomain(parsed.hostname, domain) for domain in allowed_domains)


def looks_like_placeholder(url: str) -> bool:
    text = (url or "").strip().lower()
    return not text or "여기에" in text or "placeholder" in text or text in {"#", "-"}
