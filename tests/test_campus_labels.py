import pytest

from src.campus_labels import keyword_classify, normalize_label, row_question


@pytest.mark.parametrize(
    ("question", "label"),
    [
        ("졸업 학점이 몇 점인가요?", 0),
        ("최근 학교 공지 알려줘", 1),
        ("수강신청 기간이 언제야?", 2),
        ("오늘 학생식당 메뉴", 3),
        ("유성온천역에서 학교 가는 버스", 4),
    ],
)
def test_keyword_classifier_covers_supported_categories(question: str, label: int) -> None:
    assert keyword_classify(question).label == label


def test_normalize_label_rejects_bool() -> None:
    with pytest.raises(ValueError, match="not bool"):
        normalize_label(True)


def test_row_question_accepts_legacy_input_keys() -> None:
    assert row_question({"input": "  학사 일정  "}) == "학사 일정"
