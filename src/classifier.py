from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

from src.config import settings

ROOT = settings.project_root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.campus_labels import LABELS, LABEL_MAPPING_CHECKSUM, Classification, keyword_classify, normalize_label, row_question

MODEL_PATH_DEFAULT = settings.classifier_model_path
REPORT_PATH_DEFAULT = settings.model_dir / "classifier_report.json"
VALID_OUTPUT_DEFAULT = settings.output_dir / "valid_pred.json"

_PREDICT_FAILURE_REPORTED_MODELS: set[int] = set()


def _installed_sklearn_version() -> str:
    try:
        return metadata.version("scikit-learn")
    except metadata.PackageNotFoundError:
        return "not-installed"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _progress_iter(rows: list[dict[str, Any]], *, desc: str):
    if not _env_bool("CNU_CLASSIFIER_PROGRESS", True):
        return rows
    try:
        from tqdm import tqdm

        return tqdm(rows, desc=desc, total=len(rows), unit="row")
    except Exception:
        return rows


def _guard_can_override(pred: Classification, target_label: int, *, strong: bool = False) -> bool:
    if pred.label == target_label:
        return True
    confidence = float(pred.confidence or 0.0)
    max_conf = _env_float("CNU_CLASSIFIER_GUARD_OVERRIDE_MAX_CONF", 0.72)
    strong_max_conf = _env_float("CNU_CLASSIFIER_STRONG_GUARD_OVERRIDE_MAX_CONF", 0.93)
    return confidence <= (strong_max_conf if strong else max_conf)


def _as_classification(value: Any, *, method: str = "coerced") -> Classification:
    if isinstance(value, Classification):
        return value
    label = normalize_label(value)
    return Classification(label=label, label_name=LABELS[label], confidence=0.0, method=method)


def _guarded_prediction(
    pred: Classification,
    target_label: int,
    guard_name: str,
    confidence_floor: float,
    *,
    strong: bool = False,
) -> Classification:
    if not _guard_can_override(pred, target_label, strong=strong):
        return pred
    suffix = "confirmed" if pred.label == target_label else "override"
    return Classification(
        label=target_label,
        label_name=LABELS[target_label],
        confidence=max(float(pred.confidence or 0.0), confidence_floor),
        method=f"{pred.method}+{guard_name}_{suffix}",
    )

SCHOLARSHIP_NOTICE_TERMS = (
    "장학",
    "장학금",
    "장학제도",
    "장학공지",
    "장학 공지",
    "국가장학",
    "국가장학금",
    "교내장학",
    "교내장학금",
    "교외장학",
    "교외장학금",
    "근로장학",
    "근로장학금",
    "장학생",
)

TRANSPORT_TERMS = (
    "버스",
    "셔틀",
    "통학",
    "노선",
    "정류장",
    "정류소",
    "승강장",
    "첫차",
    "막차",
    "배차",
    "유성온천",
    "유성온천역",
    "온천역",
    "현충원역",
    "대전역",
    "서대전역",
    "복합터미널",
    "정문",
    "서문",
    "동문",
    "보운캠퍼스",
    "도안동",
    "세종",
)

SCHOOL_BOUND_TRANSPORT_PHRASES = (
    "학교까지",
    "학교로",
    "학교가려면",
    "학교가는",
    "학교오려면",
    "학교오는",
    "학교까지가는",
    "충남대까지",
    "충남대로",
    "충남대가려면",
    "충남대가는",
    "충남대오려면",
    "충남대학교까지",
    "충남대학교로",
    "충남대학교가려면",
    "충남대학교가는",
    "충남대학교오려면",
    "충남대학교오는",
    "충대까지",
    "충대로",
    "충대가려면",
    "충대가는",
    "충대오려면",
    "충대오는",
)

TRANSPORT_ACTION_OR_ARRIVAL_TERMS = (
    "버스",
    "타야",
    "타면",
    "타고",
    "어떻게",
    "와",
    "오려면",
    "오는법",
    "오는방법",
    "가는법",
    "가는방법",
    "대중교통",
    "교통편",
    "도착",
    "몇시",
    "몇분",
    "언제와",
    "언제도착",
)

CAFETERIA_LOCATION_TERMS = (
    "제1학생회관",
    "1학생회관",
    "제2학생회관",
    "2학생회관",
    "제3학생회관",
    "3학생회관",
    "제4학생회관",
    "4학생회관",
    "제2후생관",
    "학생회관",
    "상록회관",
    "한누리회관",
    "생활관식당",
    "기숙사식당",
    "기숙사푸드코트",
    "푸드코트",
    "공대식당",
    "농대식당",
    "병원식당",
    "교직원식당",
    "대덕캠퍼스식당",
    "보운캠퍼스식당",
    "식당",
    "카페테리아",
)

CAFETERIA_DETAIL_TERMS = (
    "식단",
    "학식",
    "메뉴",
    "아침",
    "점심",
    "저녁",
    "조식",
    "중식",
    "석식",
    "특식",
    "간편식",
    "포장",
    "배식",
    "식사",
    "식권",
    "가격",
    "금액",
    "얼마",
    "운영",
    "영업",
)

ACADEMIC_EVENT_TERMS = (
    "학사일정",
    "수강신청",
    "수강정정",
    "수강취소",
    "수강철회",
    "시험기간",
    "중간고사",
    "기말고사",
    "개강",
    "개강일",
    "종강",
    "종강일",
    "휴강일",
    "보강",
    "보강일",
    "휴학",
    "복학",
    "등록금",
    "졸업식",
    "입학식",
    "수료식",
    "강의평가",
    "성적입력",
    "성적확인",
    "성적정정",
    "학사보고",
)

ACADEMIC_DATE_INTENT_TERMS = (
    "기간",
    "일정",
    "날짜",
    "일자",
    "언제",
    "언제부터",
    "언제까지",
    "시작",
    "마감",
    "종료",
    "몇일",
    "며칠",
)


def _compact(text: str) -> str:
    return "".join(str(text or "").lower().split())


def _compact_for_notice_detection(text: str) -> str:
    # "인공지능학과" 안의 "공지"를 공지사항 키워드로 오인하지 않는다.
    return _compact(text).replace("인공지능", "")


def _has_compact_term(q: str, terms: tuple[str, ...]) -> bool:
    return any(_compact(term) in q for term in terms)


def _looks_like_cafeteria_context(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    return _has_compact_term(q, CAFETERIA_LOCATION_TERMS) and _has_compact_term(q, CAFETERIA_DETAIL_TERMS)


def _looks_like_academic_schedule_date_intent(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if _looks_like_cafeteria_context(question) or _looks_like_transport_question(question):
        return False
    if _has_compact_term(q, ACADEMIC_EVENT_TERMS) and _has_compact_term(q, ACADEMIC_DATE_INTENT_TERMS):
        return True
    if _has_compact_term(q, ("개강일", "종강일", "휴강일", "보강일")):
        return True
    return False


def _looks_like_scholarship_notice(question: str) -> bool:
    q = _compact(question)
    if any(term in q for term in ("기간", "언제", "일정", "마감일", "시작일", "종료일", "언제부터", "언제까지")) and not any(
        term in q for term in ("공지", "공지사항", "선발", "종류", "금액", "평점", "조건", "대상", "제도")
    ):
        return False
    return any(_compact(term) in q for term in SCHOLARSHIP_NOTICE_TERMS)


def _looks_like_graduation_requirement(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if "졸업식" in q or "학위수여식" in q:
        return False
    if (
        "공지" in q
        and any(term in q for term in ("찾아", "최근", "최신", "올라온", "공지사항", "확인", "있나"))
        and not any(term in q for term in ("졸업요건", "졸업조건", "졸업기준", "졸업학점"))
    ):
        return False
    if "졸업사정" in q and any(term in q for term in ("결과", "확인", "알수", "안내", "찾아", "궁금", "기준", "요건", "조건")) and not any(
        term in q for term in ("기간", "날짜", "일정", "언제", "시작일", "마감일")
    ):
        return True
    direct_terms = (
        "졸업요건",
        "졸업조건",
        "졸업기준",
        "졸업학점",
        "졸업논문",
        "졸업시험",
        "졸업작품",
        "졸업프로젝트",
        "졸업인증",
        "졸업자가진단",
        "조기졸업",
        "졸업유예",
        "학사학위",
        "전공심화",
    )
    schedule_terms = (
        "학사일정",
        "수업일수",
        "수강신청",
        "수강정정",
        "수강취소",
        "수강철회",
        "시험기간",
        "중간고사",
        "기말고사",
        "개강",
        "종강",
        "휴학신청",
        "복학신청",
        "등록금납부",
        "신청기간",
        "신청마감",
        "마감일",
        "분할납부",
        "재입학",
        "교직신청",
        "입학식",
        "졸업식",
        "수료식",
        "졸업사정",
        "성적확인",
        "성적정정",
        "성적입력",
        "공휴일",
        "주요일정",
        "보강기간",
        "휴업일",
        "강의평가",
        "학사보고",
        "오리엔테이션",
    )
    if any(term in q for term in schedule_terms) and not any(term in q for term in direct_terms):
        return False
    if any(term in q for term in direct_terms):
        return True
    if "전공필수" in q and any(term in q for term in ("이수", "필수", "들어", "안들", "졸업", "요건", "조건")):
        return True
    if "졸업" in q and any(term in q for term in ("요건", "조건", "기준", "필수", "해야", "가능", "체크리스트", "학점", "전공필수", "교양")):
        return True
    if any(term in q for term in ("포트폴리오", "트랙이수")) and any(term in q for term in ("졸업", "컴퓨터", "인공지능")):
        return True
    if "비교과" in q and any(term in q for term in ("졸업", "이수조건", "이수기준", "필수")):
        return True
    return False


def _looks_like_notice_search(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if _looks_like_academic_schedule_date_intent(question):
        return False
    notice_terms = ("공지", "공지사항", "게시글", "최근글", "새글", "장학공지", "학사공지")
    search_terms = ("최근", "최신", "새", "찾아", "올라온", "어디", "공지사항")
    return any(term in q for term in notice_terms) and any(term in q for term in search_terms)


def _looks_like_school_announcement(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if any(term in q for term in ("식단", "학식", "메뉴", "식당", "버스", "셔틀", "통학", "정류장", "노선")):
        return False
    if any(term in q for term in ("학사일정", "수강신청", "개강", "종강", "시험기간")):
        return False
    return any(
        term in q
        for term in (
            "안내문",
            "안내한내용",
            "학교에서안내",
            "학생대상안내",
            "요즘학교",
            "학교소식",
            "새소식",
            "알림",
        )
    )


def _looks_like_cafeteria_question(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if any(term in q for term in ("버스", "셔틀", "통학", "정류장", "노선", "졸업요건", "졸업학점")):
        return False
    if any(term in q for term in ("입학식", "졸업식", "수료식", "학위수여식")):
        return False
    cafeteria_terms = (
        "식단",
        "학식",
        "학생식당",
        "생활관식당",
        "기숙사식당",
        "교직원식당",
        "교내식당",
        "식당운영시간",
        "식권",
        "메뉴가격",
        "카페테리아",
        "오늘밥",
        "점심메뉴",
        "저녁메뉴",
        "아침메뉴",
    )
    if any(term in q for term in cafeteria_terms):
        return True
    if _looks_like_cafeteria_context(question):
        return True
    if "학생생활관" in q and any(term in q for term in ("운영", "식당", "카페테리아", "배식", "식사")):
        return True
    if any(term in q for term in ("아침", "점심", "저녁", "조식", "중식", "석식")) and any(
        term in q for term in ("먹", "식당", "학생생활관", "생활관", "메뉴", "배식", "운영")
    ):
        return True
    if "식당" in q and any(term in q for term in ("운영시간", "시간표", "가격", "금액", "얼마", "메뉴")):
        return True
    if "밥" in q and any(term in q for term in ("오늘", "내일", "모레", "어제", "메뉴", "뭐")):
        return True
    return False


def _looks_like_school_bound_transport(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    target_terms = ("학교", "충남대", "충남대학교", "충대")
    route_patterns = (
        "어떻게가",
        "어떻게갈",
        "어떻게가는",
        "어떻게와",
        "어떻게오",
        "어떻게오는",
        "가는길",
        "가는법",
        "가는방법",
        "오는길",
        "오는법",
        "오는방법",
        "가려면",
        "오려면",
        "가면돼",
        "오면돼",
        "갈수있",
        "올수있",
    )
    if any(target in q for target in target_terms) and any(pattern in q for pattern in route_patterns):
        return True
    if not any(term in q for term in SCHOOL_BOUND_TRANSPORT_PHRASES):
        return False
    return any(term in q for term in TRANSPORT_ACTION_OR_ARRIVAL_TERMS)


def _looks_like_general_school_info(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if any(term in q for term in ("식당", "학식", "메뉴", "조식", "중식", "석식", "점심", "저녁", "아침")):
        return False
    if any(term in q for term in ("버스", "셔틀", "통학", "정류장", "정류소", "승강장", "노선", "배차", "첫차", "막차")):
        return False
    if any(term in q for term in ("졸업", "봉사활동")):
        return False
    if any(term in q for term in ("학생증", "증명서", "제증명", "포털", "비밀번호", "와이파이", "wifi", "lms")):
        return True
    if any(term in q for term in ("도서관", "열람실")) and any(term in q for term in ("이용시간", "운영시간", "좌석", "대출", "반납", "휴관")):
        return True
    if any(term in q for term in ("학과사무실", "사무실", "전화번호", "연락처", "문의처")):
        return True
    if any(term in q for term in ("취업지원센터", "장애학생지원센터", "학생상담센터", "보건진료소", "국제교류본부", "예비군")):
        return True
    if any(term in q for term in ("기숙사입사", "생활관입사")):
        return True
    if any(term in q for term in ("휴학", "복학")) and any(term in q for term in ("방법", "절차", "어떻게", "어디서")):
        return not any(term in q for term in ("기간", "언제", "날짜", "학사일정"))
    return False


def _looks_like_transport_question(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    if any(term in q for term in ("식당", "학식", "메뉴", "조식", "중식", "석식", "점심", "저녁", "아침")) and not any(
        term in q for term in ("버스", "셔틀", "통학", "정류장", "정류소", "승강장", "노선")
    ):
        return False
    if re.search(r"(?<![a-z0-9])(?:[a-z]?\d{1,4})번(?![a-z0-9])", q) and any(
        term in q for term in ("도착", "언제", "몇시", "몇분", "정류장", "정류소", "충남대", "충남대학교", "학교")
    ):
        return True
    if _looks_like_school_bound_transport(question):
        return True
    if not any(_compact(term) in q for term in TRANSPORT_TERMS):
        return False
    # "노선 변경 공지"처럼 공지/안내라는 표현이 있어도 과제 라벨상
    # 버스 노선/정류장/운행 변경은 통학/셔틀버스 유형으로 처리한다.
    if any(term in q for term in ("노선변경", "운행변경", "시간표", "정류장", "정류소", "승강장", "첫차", "막차", "배차")):
        return True
    if "공지" in q and any(term in q for term in ("노선", "운행", "버스", "셔틀", "통학", "역", "터미널")):
        return True
    if any(term in q for term in ("타야", "타면", "타고", "가는버스", "대중교통", "교통편")):
        return True
    if any(term in q for term in ("도착", "도착정보", "실시간", "몇분", "몇시도착", "언제와", "언제도착")):
        return True
    if any(term in q for term in ("탈수", "탑승", "이용", "운행", "운영", "요금", "교통카드", "카드", "환승")):
        return True
    return False


def _looks_like_academic_schedule(question: str) -> bool:
    q = _compact_for_notice_detection(question)
    schedule_notice_terms = (
        "학사일정", "수업일수", "수강신청", "수강정정", "수강취소", "수강철회",
        "시험기간", "중간고사", "기말고사", "개강", "종강", "공휴일", "보강일",
        "입학식", "졸업식", "수료식", "졸업사정", "강의평가", "성적입력", "학사보고",
    )
    if _looks_like_cafeteria_context(question):
        return False
    if _looks_like_academic_schedule_date_intent(question):
        return True
    if "공지" in q and "변경" in q and any(term in q for term in schedule_notice_terms):
        return True
    # 교통/식단/공지 탐색은 schedule guard에서 제외한다.
    if any(term in q for term in ("버스", "셔틀", "통학", "정류장", "노선", "식단", "학식", "메뉴", "카페테리아", "식당", "학생회관", "공지", "게시글")):
        return False
    direct_terms = (
        "학사일정", "학교일정", "오늘학사", "내일학사", "이번주학사", "이번달학사",
        "수강신청기간", "수강정정", "수강취소", "시험기간", "중간고사", "기말고사",
        "개강", "종강", "휴학신청기간", "복학신청기간", "등록금납부기간", "졸업식", "입학식", "보충수업", "보강기간",
        "수강철회", "성적확인", "성적정정", "성적이의신청", "공휴일", "주요일정",
        "복학원", "휴학원", "학사서류", "수업일수", "분할납부", "재입학", "교직신청", "졸업사정", "수료식",
        "신청기간", "강의평가", "성적입력", "학사보고", "오리엔테이션", "보강일",
    )
    if any(term in q for term in direct_terms):
        return True
    if "일정" in q and any(term in q for term in ("오늘", "내일", "이번주", "다음주", "학사", "학교", "수강", "시험", "휴학", "복학", "개강", "종강")):
        return True
    if "기간" in q and any(term in q for term in ("수강", "시험", "휴학", "복학", "등록금", "계절학기", "보충수업", "보강")):
        return True
    if ("마감" in q or "제출" in q) and any(term in q for term in ("학사", "수강", "시험", "휴학", "복학", "등록금", "계절학기", "보충수업", "보강", "성적")):
        return True
    return False


def _apply_high_signal_guards(question: str, pred: Classification) -> Classification:
    q = _compact_for_notice_detection(question)
    if _looks_like_graduation_requirement(question):
        strong = any(
            term in q
            for term in (
                "졸업요건", "졸업조건", "졸업기준", "졸업학점", "졸업자가진단",
                "졸업논문", "졸업시험", "졸업인증", "학사학위",
            )
        )
        return _guarded_prediction(pred, 0, "graduation_requirement_guard", 0.64, strong=strong)
    if _looks_like_cafeteria_question(question):
        strong = any(
            term in q
            for term in (
                "식단", "학식", "학생식당", "생활관식당", "기숙사식당", "교직원식당",
                "점심메뉴", "저녁메뉴", "아침메뉴", "오늘밥",
            )
        )
        return _guarded_prediction(pred, 3, "cafeteria_guard", 0.64, strong=strong)
    if pred.label != 2 and _looks_like_academic_schedule(question):
        strong = any(
            term in q
            for term in (
                "학사일정", "수강신청", "수강정정", "수강취소", "수강철회",
                "시험기간", "중간고사", "기말고사", "개강", "종강",
                "입학식", "졸업식", "수료식", "졸업사정", "수업일수",
                "학사서류", "마감일", "신청기간",
            )
        )
        return _guarded_prediction(pred, 2, "academic_schedule_guard", 0.62, strong=strong)
    if _looks_like_transport_question(question):
        strong = _looks_like_school_bound_transport(question) or bool(re.search(r"(?<![a-z0-9])(?:[a-z]?\d{1,4})번(?![a-z0-9])", q)) or any(
            term in q
            for term in (
                "셔틀버스", "통학버스", "순환버스", "버스시간표", "버스노선",
                "노선변경", "운행변경", "정류장", "정류소", "승강장", "대중교통", "시내버스",
            )
        )
        return _guarded_prediction(pred, 4, "transport_guard", 0.64, strong=strong)
    if pred.label != 1 and _looks_like_school_announcement(question):
        return _guarded_prediction(pred, 1, "school_announcement_guard", 0.58)
    if pred.label != 1 and _looks_like_general_school_info(question):
        return _guarded_prediction(pred, 1, "general_school_info_guard", 0.55)
    # "최근 수강신청 공지"처럼 학사 키워드가 있어도 공지/게시글 탐색을
    # 명시하면 label=1로 보내 notice tool이 게시글 날짜 기준으로 처리한다.
    if pred.label != 1 and _looks_like_notice_search(question):
        return _guarded_prediction(pred, 1, "notice_search_guard", 0.6)
    # 과제 라벨 체계에는 별도 장학금 라벨이 없고, 장학금/장학제도 질의는
    # 학교·학과 공지사항/안내 탐색(label=1)로 처리해야 한다.
    if pred.label != 1 and _looks_like_scholarship_notice(question):
        return _guarded_prediction(pred, 1, "scholarship_guard", 0.55, strong=True)
    return pred


def _rows_from_json_data(data: Any, path: Path) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        for key in ("data", "questions", "items", "rows"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"JSON은 list 형식이어야 합니다: {path}")
    rows = [r for r in data if isinstance(r, dict)]
    if len(rows) != len(data):
        raise ValueError(f"모든 row는 object여야 합니다: {path}")
    return rows


def _recover_json_rows(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped:
        return []

    # Common Colab copy/paste mistake: the file contains
    # `{...}, {...}` without the surrounding list brackets.
    if not stripped.startswith("["):
        wrapped_candidates = [f"[{stripped}]", f"[{stripped.rstrip(',')}]"]
        for candidate in wrapped_candidates:
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(data, list):
                return [row for row in data if isinstance(row, dict)]

    # JSONL or comma-suffixed JSONL.
    rows: list[dict[str, Any]] = []
    line_failed = False
    for raw_line in stripped.splitlines():
        line = raw_line.strip()
        if not line or line in {"[", "]"}:
            continue
        line = line.rstrip(",")
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            line_failed = True
            break
        if isinstance(obj, dict):
            rows.append(obj)
    if rows and not line_failed:
        return rows

    # Last resort: scan consecutive JSON objects from the text. This handles
    # pretty-printed object streams such as `{...},\n{...}`.
    decoder = json.JSONDecoder()
    rows = []
    i = 0
    while i < len(text):
        start = text.find("{", i)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            i = start + 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        i = start + end
    return rows


def load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        return _rows_from_json_data(data, path)
    except json.JSONDecodeError as exc:
        rows = _recover_json_rows(text)
        if rows:
            print(
                f"[classifier] warning: {path} is not a single valid JSON document; recovered {len(rows)} row objects",
                file=sys.stderr,
            )
            return rows
        raise ValueError(
            f"JSON 형식 오류: {path}. 파일은 JSON 배열([{{...}}, ...]) 또는 JSONL 형식이어야 합니다. 원인: {exc}"
        ) from exc


def save_json(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _labeled_examples(rows: list[dict[str, Any]]) -> tuple[list[str], list[int], int]:
    questions: list[str] = []
    labels: list[int] = []
    skipped = 0
    for row in _progress_iter(rows, desc="classifier train"):
        q = row_question(row)
        label_value = row.get("label", row.get("category_id", row.get("target")))
        if not q or label_value is None:
            skipped += 1
            continue
        try:
            label = normalize_label(label_value)
        except Exception:
            skipped += 1
            continue
        questions.append(q)
        labels.append(label)
    return questions, labels, skipped


def _valid_rows(valid_path: Path | None) -> list[dict[str, Any]]:
    if valid_path is None or not valid_path.exists():
        return []
    try:
        return load_json(valid_path)
    except Exception as exc:
        print(f"[classifier] valid file 사용 불가: {exc}", file=sys.stderr)
        return []


def _model_payload_current(payload: Any) -> bool:
    return (
        isinstance(payload, dict)
        and payload.get("label_mapping_checksum") == LABEL_MAPPING_CHECKSUM
        and payload.get("sklearn_version") == _installed_sklearn_version()
    )


def _metrics(gold: list[int], pred: list[int]) -> dict[str, Any]:
    total = len(gold)
    labels = sorted(LABELS)
    correct = sum(int(g == p) for g, p in zip(gold, pred))
    confusion = [[0 for _ in labels] for _ in labels]
    label_to_idx = {label: i for i, label in enumerate(labels)}
    for g, p in zip(gold, pred):
        confusion[label_to_idx[g]][label_to_idx[p]] += 1

    per_label: dict[str, Any] = {}
    f1s: list[float] = []
    for label in labels:
        i = label_to_idx[label]
        tp = confusion[i][i]
        fp = sum(confusion[r][i] for r in range(len(labels)) if r != i)
        fn = sum(confusion[i][c] for c in range(len(labels)) if c != i)
        support = sum(confusion[i])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1s.append(f1)
        per_label[str(label)] = {
            "name": LABELS[label],
            "support": support,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "confusion_matrix_labels": labels,
        "confusion_matrix": confusion,
        "per_label": per_label,
    }


def _evaluate_labeled_rows(rows: list[dict[str, Any]], model: Any | None, output_path: Path | None = None) -> dict[str, Any]:
    outputs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    gold: list[int] = []
    pred_labels: list[int] = []
    skipped = 0
    for row in _progress_iter(rows, desc="classifier valid"):
        question = row_question(row)
        label_value = row.get("label", row.get("category_id", row.get("target")))
        if not question or label_value is None:
            skipped += 1
            continue
        try:
            expected = normalize_label(label_value)
        except Exception:
            skipped += 1
            continue
        pred = classify(question, model)
        gold.append(expected)
        pred_labels.append(pred.label)
        outputs.append({
            "question": question,
            "gold_label": expected,
            "gold_label_name": LABELS[expected],
            "pred_label": int(pred.label),
            "pred_label_name": pred.label_name,
            "correct": bool(expected == pred.label),
            "confidence": pred.confidence,
            "method": pred.method,
        })
    if output_path is not None:
        save_json(outputs, output_path)
    report = _metrics(gold, pred_labels)
    report.update({"rows": len(outputs), "skipped_rows": skipped})
    return report


def _train_tfidf(
    train_rows: list[dict[str, Any]],
    model_path: Path,
    valid_rows: list[dict[str, Any]] | None = None,
    report_path: Path | None = None,
    valid_output_path: Path | None = None,
) -> bool:
    try:
        from joblib import dump
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
    except Exception as exc:
        print(f"[classifier] sklearn/joblib 사용 불가: {exc}; keyword fallback 사용", file=sys.stderr)
        return False

    questions, labels, skipped = _labeled_examples(train_rows)
    if len(set(labels)) < 2 or len(questions) < 5:
        print("[classifier] 학습 데이터가 부족해 keyword fallback 사용", file=sys.stderr)
        return False

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, sublinear_tf=True)),
        ("logreg", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    clf.fit(questions, labels)

    payload = {
        "backend": "tfidf_logreg",
        "model": clf,
        "labels": LABELS,
        "label_mapping_checksum": LABEL_MAPPING_CHECKSUM,
        "sklearn_version": _installed_sklearn_version(),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    dump(payload, model_path)

    report: dict[str, Any] = {
        "backend": "tfidf_logreg",
        "label_mapping_checksum": LABEL_MAPPING_CHECKSUM,
        "sklearn_version": _installed_sklearn_version(),
        "train_rows": len(questions),
        "train_skipped_rows": skipped,
        "train_label_distribution": {str(label): labels.count(label) for label in sorted(LABELS)},
        "labels": {str(k): v for k, v in LABELS.items()},
    }
    if valid_rows:
        valid_report = _evaluate_labeled_rows(valid_rows, clf, valid_output_path)
        report["valid"] = valid_report
        # compatibility fields for quick reading
        report["valid_rows"] = valid_report["rows"]
        report["valid_accuracy"] = valid_report["accuracy"]
        report["valid_macro_f1"] = valid_report["macro_f1"]

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[classifier] trained tfidf_logreg -> {model_path}")
    return True


def _saved_model_current(model_path: Path) -> bool:
    if not model_path.exists():
        return False
    try:
        from joblib import load
        try:
            from sklearn.exceptions import InconsistentVersionWarning
        except Exception:
            InconsistentVersionWarning = Warning  # type: ignore[assignment]
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            payload = load(model_path)
        return _model_payload_current(payload)
    except Exception:
        return False


def train_if_requested(
    train_path: Path,
    model_path: Path,
    force: bool = False,
    valid_path: Path | None = None,
    report_path: Path | None = REPORT_PATH_DEFAULT,
    valid_output_path: Path | None = VALID_OUTPUT_DEFAULT,
) -> bool:
    if model_path.exists() and not force and _saved_model_current(model_path):
        try:
            from src.semantic_classifier import semantic_enabled, semantic_model_path, semantic_payload_current, train_semantic_classifier

            if semantic_enabled() and not semantic_payload_current(semantic_model_path()) and train_path.exists():
                train_semantic_classifier(load_json(train_path), semantic_model_path())
        except Exception as exc:
            print(f"[classifier] semantic classifier 준비 실패: {exc}", file=sys.stderr)
        return True
    if not train_path.exists():
        print(f"[classifier] train file 없음: {train_path}; keyword fallback 사용", file=sys.stderr)
        return False
    rows = load_json(train_path)
    trained = _train_tfidf(
        rows,
        model_path,
        valid_rows=_valid_rows(valid_path),
        report_path=report_path,
        valid_output_path=valid_output_path,
    )
    if trained:
        try:
            from src.semantic_classifier import semantic_enabled, semantic_model_path, semantic_payload_current, train_semantic_classifier

            if semantic_enabled() and not semantic_payload_current(semantic_model_path()):
                train_semantic_classifier(rows, semantic_model_path())
        except Exception as exc:
            print(f"[classifier] semantic classifier 학습 실패: {exc}", file=sys.stderr)
    return trained


def load_model(model_path: Path):
    if not model_path.exists():
        return None
    try:
        from joblib import load
        try:
            from sklearn.exceptions import InconsistentVersionWarning
        except Exception:
            InconsistentVersionWarning = Warning  # type: ignore[assignment]
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            payload = load(model_path)
        if isinstance(payload, dict):
            if not _model_payload_current(payload):
                print("[classifier] 저장 모델 버전/라벨 매핑 불일치; 저장 모델 대신 fallback/재학습 사용", file=sys.stderr)
                return None
            return payload.get("model")
        return payload
    except Exception as exc:
        print(f"[classifier] model load 실패: {exc}; keyword fallback 사용", file=sys.stderr)
        return None


def classify(question: str, model: Any | None = None) -> Classification:
    question = str(question or "").strip()
    pred: Classification | None = None
    if model is not None:
        try:
            pred = model.predict([question])[0]
            label = normalize_label(pred)
            confidence = 0.0
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba([question])[0]
                confidence = float(max(prob))
            pred = Classification(label=label, label_name=LABELS[label], confidence=confidence, method="tfidf_logreg")
        except Exception as exc:
            pred = None
            model_id = id(model)
            if model_id not in _PREDICT_FAILURE_REPORTED_MODELS:
                _PREDICT_FAILURE_REPORTED_MODELS.add(model_id)
                print(
                    f"[classifier] predict 실패: {exc}; keyword fallback 사용 "
                    "(저장된 classifier.joblib와 현재 scikit-learn 버전 불일치 가능)",
                    file=sys.stderr,
                )
    if pred is None:
        pred = keyword_classify(question)
    else:
        pred = _as_classification(pred, method="model_coerced")
    try:
        from src.semantic_classifier import choose_semantic_prediction, predict_semantic, semantic_enabled

        if semantic_enabled():
            pred = choose_semantic_prediction(pred, predict_semantic(question))
    except Exception as exc:
        print(f"[classifier] semantic classifier 사용 실패: {exc}", file=sys.stderr)
    pred = _as_classification(pred, method="semantic_coerced")
    return _apply_high_signal_guards(question, pred)


def _row_gold_label(row: dict[str, Any]) -> int | None:
    label_value = row.get("label", row.get("gold_label", row.get("target", row.get("category_id"))))
    if label_value is None:
        return None
    try:
        return normalize_label(label_value)
    except Exception:
        return None


def _default_errors_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_errors{output_path.suffix or '.json'}")


def predict_file(
    test_path: Path,
    output_path: Path,
    model_path: Path,
    *,
    show_gold: bool = True,
    submit_format: bool = False,
    errors_output_path: Path | None = None,
) -> list[dict[str, Any]]:
    model = load_model(model_path)
    rows = load_json(test_path)
    outputs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    gold: list[int] = []
    pred_labels: list[int] = []
    has_any_gold = False
    if _env_bool("CNU_CLASSIFIER_PROGRESS", True):
        print(f"[classifier] predicting {len(rows)} rows: {test_path} -> {output_path}", flush=True)
    for row in _progress_iter(rows, desc="classifier predict"):
        question = row_question(row)
        if not question:
            continue
        pred = classify(question, model)
        gold_label = _row_gold_label(row)
        if submit_format or gold_label is None or not show_gold:
            item: dict[str, Any] = {"question": question, "label": int(pred.label)}
        else:
            has_any_gold = True
            gold.append(gold_label)
            pred_labels.append(pred.label)
            item = {
                "question": question,
                "gold_label": int(gold_label),
                "gold_label_name": LABELS[gold_label],
                "pred_label": int(pred.label),
                "pred_label_name": pred.label_name,
                "correct": bool(gold_label == pred.label),
                "confidence": pred.confidence,
                "method": pred.method,
            }
        outputs.append(item)
        if isinstance(item.get("correct"), bool) and not item["correct"]:
            errors.append(item)
    save_json(outputs, output_path)
    print(f"[classifier] wrote {output_path} ({len(outputs)} rows)")
    if has_any_gold:
        report = _metrics(gold, pred_labels)
        errors_path = errors_output_path or _default_errors_path(output_path)
        error_payload = {
            "error_count": len(errors),
            "total": len(outputs),
            "accuracy": report["accuracy"],
            "macro_f1": report["macro_f1"],
            "errors": errors,
        }
        save_json(error_payload, errors_path)
        print(f"[classifier] test accuracy={report['accuracy']:.4f} macro_f1={report['macro_f1']:.4f}")
        print(f"[classifier] wrote errors {errors_path} ({len(errors)} rows)")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="CNU campus chatbot 5-label question classifier")
    parser.add_argument("--train", default="data/train.json", help="train JSON path")
    parser.add_argument("--valid", default="data/valid.json", help="valid JSON path; optional")
    parser.add_argument("--test", default="data/test_cls.json", help="test_cls JSON path")
    parser.add_argument("--output", default="outputs/cls_output.json", help="classification output JSON path")
    parser.add_argument("--model", default=str(MODEL_PATH_DEFAULT), help="saved classifier path")
    parser.add_argument("--report", default=str(REPORT_PATH_DEFAULT), help="training report JSON path")
    parser.add_argument("--valid-output", default=str(VALID_OUTPUT_DEFAULT), help="valid prediction JSON path")
    parser.add_argument("--fit", action="store_true", help="train/update model from --train before prediction")
    parser.add_argument("--train-only", action="store_true", help="train and evaluate valid set without requiring --test")
    parser.add_argument("--submit-format", action="store_true", help="force official output format: question,label only")
    parser.add_argument("--no-gold", action="store_true", help="do not include gold/pred comparison even if test rows have labels")
    parser.add_argument("--errors-output", default=None, help="wrong-prediction summary JSON path; default: <output_stem>_errors.json")
    args = parser.parse_args()

    test_path = ROOT / args.test if not Path(args.test).is_absolute() else Path(args.test)
    output_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    model_path = ROOT / args.model if not Path(args.model).is_absolute() else Path(args.model)
    train_path = ROOT / args.train if not Path(args.train).is_absolute() else Path(args.train)
    valid_path = ROOT / args.valid if not Path(args.valid).is_absolute() else Path(args.valid)
    report_path = ROOT / args.report if not Path(args.report).is_absolute() else Path(args.report)
    valid_output_path = ROOT / args.valid_output if not Path(args.valid_output).is_absolute() else Path(args.valid_output)
    errors_output_path = None
    if args.errors_output:
        errors_output_path = ROOT / args.errors_output if not Path(args.errors_output).is_absolute() else Path(args.errors_output)

    should_force_train = args.fit or args.train_only
    trained_or_current = train_if_requested(
        train_path,
        model_path,
        force=should_force_train,
        valid_path=valid_path,
        report_path=report_path,
        valid_output_path=valid_output_path,
    )

    if args.train_only:
        if trained_or_current:
            if report_path.exists():
                print(f"[classifier] report -> {report_path}")
            if valid_output_path.exists():
                print(f"[classifier] valid predictions -> {valid_output_path}")
        else:
            print("[classifier] train failed or skipped; run `pip install -r requirements.txt` and retry if TF-IDF model is required", file=sys.stderr)
        return

    try:
        predict_file(
            test_path,
            output_path,
            model_path,
            show_gold=not args.no_gold,
            submit_format=args.submit_format,
            errors_output_path=errors_output_path,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("test JSON 파일을 준비한 뒤 --test 경로를 지정하세요.", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
