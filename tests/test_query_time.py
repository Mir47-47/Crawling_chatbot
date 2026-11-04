from datetime import datetime

import pytest

from src.query_time import SEOUL_TZ, parse_relative_date


NOW = datetime(2026, 11, 4, 10, 30, tzinfo=SEOUL_TZ)


@pytest.mark.parametrize(
    ("query", "target", "source"),
    [
        ("오늘 학식 알려줘", "2026-11-04", "relative_today"),
        ("내일 학식 알려줘", "2026-11-05", "relative_tomorrow"),
        ("모레 일정 알려줘", "2026-11-06", "relative_day_after_tomorrow"),
        ("2026년 12월 25일 일정", "2026-12-25", "explicit_date"),
        ("11월 10일 일정", "2026-11-10", "explicit_month_day"),
        ("다음 주 월요일 학식", "2026-11-09", "next_week_월"),
    ],
)
def test_parse_relative_date(query: str, target: str, source: str) -> None:
    result = parse_relative_date(query, NOW)

    assert result["target_date"] == target
    assert result["date_source"] == source
    assert result["today"] == "2026-11-04"


def test_parse_relative_date_does_not_treat_korean_syllables_as_weekdays() -> None:
    result = parse_relative_date("수강 신청 방법", NOW)

    assert result["target_date"] is None
    assert result["date_source"] is None
