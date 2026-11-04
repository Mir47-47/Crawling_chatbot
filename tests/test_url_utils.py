import pytest

from src.url_utils import is_allowed_url, normalize_url, same_or_subdomain


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("cnu.ac.kr", True),
        ("plus.cnu.ac.kr", True),
        ("CNU.AC.KR.", True),
        ("notcnu.ac.kr", False),
        ("cnu.ac.kr.example.com", False),
        (None, False),
    ],
)
def test_same_or_subdomain(host: str | None, expected: bool) -> None:
    assert same_or_subdomain(host, "cnu.ac.kr") is expected


def test_normalize_url_removes_fragment_and_tracking_parameters() -> None:
    normalized = normalize_url(
        "https://www.cnu.ac.kr/community/",
        "../notice/?id=10&utm_source=test&fbclid=abc#section",
    )

    assert normalized == "https://www.cnu.ac.kr/notice/?id=10"


@pytest.mark.parametrize("href", ["javascript:alert(1)", "mailto:test@cnu.ac.kr", "#"])
def test_normalize_url_rejects_non_web_links(href: str) -> None:
    assert normalize_url("https://www.cnu.ac.kr/", href) == ""


def test_allowed_url_requires_an_official_domain() -> None:
    assert is_allowed_url("https://plus.cnu.ac.kr/html/kr/", ["cnu.ac.kr"])
    assert not is_allowed_url("https://example.com/cnu.ac.kr", ["cnu.ac.kr"])
