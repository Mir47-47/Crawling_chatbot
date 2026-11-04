from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LABEL_MAPPING_PATH = ROOT / "model" / "label_mapping.json"

DEFAULT_LABELS: dict[int, str] = {
    0: "졸업요건",
    1: "학교 공지사항",
    2: "학사일정",
    3: "식단 안내",
    4: "통학/셔틀버스",
}

DEFAULT_DESCRIPTIONS: dict[int, str] = {
    0: "졸업학점, 전공필수/전공선택 이수, 교양필수/교양선택 이수, 졸업자가진단, 졸업사정, 졸업논문, 졸업시험, 졸업인증, 영어인증, 학과별 졸업요건, 복수전공/부전공/전과/편입생 졸업 기준",
    1: "학교·학과 공지사항, 최신 공지, 일반공지, 학사공지, 장학공지, 모집공고, 행사 안내, 시스템 점검, 학생지원 안내, 등록금 안내 공지, 기숙사 공지, 도서관 공지, 공식 홈페이지/포털/학과 홈페이지 공지 확인",
    2: "학사일정, 개강, 종강, 수강신청, 수강정정, 수강취소, 중간고사, 기말고사, 시험기간, 성적조회, 성적이의신청, 휴학 신청, 복학 신청, 등록금 납부 기간, 계절학기, 졸업식, 입학식, 보강기간, 전과/재입학 신청 일정",
    3: "교내 식당, 학생식당, 생활관 식당, 기숙사 식당, 교직원 식당, 학식, 식단표, 오늘 메뉴, 내일 메뉴, 주간 식단, 조식/중식/석식, 아침/점심/저녁 메뉴, 식당 운영시간, 식권 가격, 메뉴 가격",
    4: "통학버스, 셔틀버스, 순환버스, 캠퍼스 버스, 버스 시간표, 버스 노선, 정류장, 탑승 장소, 하차 장소, 운행 여부, 운행 시간, 배차 간격, 첫차, 막차, 방학 중 운행, 주말 운행, 버스 요금, 예약, 신청 방법, 지연/결행/노선 변경 안내",
}

DEFAULT_RULES: dict[int, str] = {
    0: "졸업 가능 여부나 졸업을 위해 충족해야 하는 조건을 묻는 질문",
    1: "학교나 학과에서 올린 공지사항의 내용, 위치, 최신 게시물을 묻는 질문",
    2: "특정 학사 이벤트의 날짜, 기간, 일정을 묻는 질문",
    3: "교내 식당의 메뉴, 식단표, 식사 시간, 가격을 묻는 질문",
    4: "학교 셔틀/통학버스 또는 충남대학교로 오는 대중교통(시내버스·지하철·철도·터미널) 노선, 정류장, 운행 방법을 묻는 질문",
}

# Mapping description에서 빠지기 쉬운 학생 말투/축약어를 보강한다.
EXTRA_KEYWORDS: dict[int, tuple[str, ...]] = {
    0: (
        "졸업", "졸업요건", "졸업 요건", "졸업학점", "졸업 학점", "전공학점", "교양학점",
        "전필", "전선", "교필", "교선", "졸업자가진단", "자가진단", "졸업사정", "졸업논문",
        "졸업시험", "졸업인증", "영어인증", "학과별 졸업", "복수전공 졸업", "부전공 졸업", "편입생 졸업",
    ),
    1: (
        "공지", "공지사항", "학교 공지", "학과 공지", "최근 공지", "새 공지", "일반공지", "학사공지",
        "장학", "장학금", "장학제도", "장학공지", "장학 공지", "국가장학", "국가장학금",
        "교내장학", "교내장학금", "교외장학", "교외장학금", "근로장학", "근로장학금",
        "장학생", "장학 신청", "장학금 신청", "장학금 선발", "장학금 안내",
        "모집공고", "모집 공고", "행사 안내", "시스템 점검", "게시판", "알림", "홈페이지",
        "등록금 안내", "기숙사 공지", "도서관 공지",
    ),
    2: (
        "학사일정", "일정", "수강신청", "수강 신청", "수강정정", "수강 정정", "수강취소", "수강 취소",
        "중간고사", "기말고사", "시험기간", "개강", "종강", "방학", "휴학", "복학", "등록금 납부 기간",
        "계절학기", "졸업식", "입학식", "보강기간", "언제", "기간", "날짜",
    ),
    3: (
        "식단", "학식", "밥", "점심", "저녁", "아침", "메뉴", "학생식당", "교직원식당", "생활관 식당",
        "기숙사 식당", "식단표", "오늘 메뉴", "내일 메뉴", "주간 식단", "조식", "중식", "석식", "식권",
        "메뉴 가격", "운영시간", "오늘 뭐", "먹을",
    ),
    4: (
        "셔틀", "셔틀버스", "통학", "통학버스", "순환버스", "캠퍼스 버스", "버스 시간표", "버스 노선",
        "정류장", "승강장", "탑승 장소", "하차 장소", "운행", "배차", "첫차", "막차", "방학 중 운행",
        "주말 운행", "버스 요금", "버스 예약", "노선 변경", "지연", "결행", "보운", "대덕",
        "대중교통", "일반버스", "시내버스", "지하철", "도시철도", "유성온천역", "대전역", "서대전역", "복합터미널",
        "유성시외버스", "서부시외버스", "정부청사", "장대네거리", "목척교", "정문", "서문", "동문", "교통편", "찾아가는",
        "몇 번 버스", "몇번 버스", "몇번버스", "무슨 버스", "무슨버스", "어떤 버스", "어떤버스",
        "버스 번호", "버스번호", "버스타고", "버스 타고", "버스 타면", "버스타면",
        "학교 갈 때", "학교갈때", "학교 가는 버스", "학교가는버스", "학교까지", "충남대 가려면",
        "충남대가려면", "충남대 오려면", "충남대오려면", "충남대까지", "충남대 가는 버스", "충남대가는버스",
    ),
}


def _coerce_int_key_map(value: Any, fallback: dict[int, str]) -> dict[int, str]:
    if not isinstance(value, dict):
        return dict(fallback)
    out: dict[int, str] = {}
    for k, v in value.items():
        try:
            label = int(k)
        except Exception:
            continue
        if label in fallback and str(v).strip():
            out[label] = str(v).strip()
    merged = dict(fallback)
    merged.update(out)
    return merged


def _load_mapping() -> tuple[dict[int, str], dict[int, str], dict[int, str], str]:
    if not LABEL_MAPPING_PATH.exists():
        return dict(DEFAULT_LABELS), dict(DEFAULT_DESCRIPTIONS), dict(DEFAULT_RULES), "missing"
    raw = LABEL_MAPPING_PATH.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
    except Exception:
        return dict(DEFAULT_LABELS), dict(DEFAULT_DESCRIPTIONS), dict(DEFAULT_RULES), "invalid"
    checksum = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    labels = _coerce_int_key_map(payload.get("labels"), DEFAULT_LABELS)
    descriptions = _coerce_int_key_map(payload.get("descriptions"), DEFAULT_DESCRIPTIONS)
    rules = _coerce_int_key_map(payload.get("classification_rules"), DEFAULT_RULES)
    return labels, descriptions, rules, checksum


LABELS, LABEL_DESCRIPTIONS, CLASSIFICATION_RULES, LABEL_MAPPING_CHECKSUM = _load_mapping()


def _norm_name(text: str) -> str:
    return re.sub(r"\s+", "", str(text).strip())


LABEL_NAME_TO_ID: dict[str, int] = {v: k for k, v in LABELS.items()}
LABEL_NAME_TO_ID.update({_norm_name(v): k for k, v in LABELS.items()})


def _split_description_terms(text: str) -> list[str]:
    terms: list[str] = []
    for part in re.split(r"[,/·]|\n", text or ""):
        term = part.strip()
        # 한 글자 일반 토큰은 fallback 오탐을 키우므로 제외한다.
        if len(_norm_name(term)) >= 2:
            terms.append(term)
    return terms


def _build_keywords() -> dict[int, tuple[str, ...]]:
    result: dict[int, tuple[str, ...]] = {}
    for label in LABELS:
        terms: list[str] = []
        terms.extend(_split_description_terms(LABEL_DESCRIPTIONS.get(label, "")))
        terms.extend(_split_description_terms(CLASSIFICATION_RULES.get(label, "")))
        terms.extend(EXTRA_KEYWORDS.get(label, ()))
        # preserve order while removing duplicates by normalized spelling
        seen: set[str] = set()
        deduped: list[str] = []
        for term in terms:
            key = _norm_name(term).lower()
            if key and key not in seen:
                seen.add(key)
                deduped.append(term)
        result[label] = tuple(deduped)
    return result


KEYWORDS: dict[int, tuple[str, ...]] = _build_keywords()


@dataclass(frozen=True)
class Classification:
    label: int
    label_name: str
    confidence: float
    method: str


def normalize_label(value: object) -> int:
    if isinstance(value, bool):
        raise ValueError("label must be int 0..4, not bool")
    if isinstance(value, int):
        label = value
    else:
        text = str(value).strip()
        if text in LABEL_NAME_TO_ID:
            label = LABEL_NAME_TO_ID[text]
        elif _norm_name(text) in LABEL_NAME_TO_ID:
            label = LABEL_NAME_TO_ID[_norm_name(text)]
        else:
            label = int(text)
    if label not in LABELS:
        raise ValueError(f"label must be 0..4, got {value!r}")
    return label


def row_question(row: dict) -> str:
    for key in ("question", "user", "text", "input", "sentence", "query"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def keyword_classify(question: str) -> Classification:
    q = _norm_name((question or "").lower()).replace("인공지능", "")
    scores: dict[int, int] = {label: 0 for label in LABELS}
    for label, keywords in KEYWORDS.items():
        for kw in keywords:
            token = _norm_name(kw.lower())
            if token and token in q:
                # 긴 구/라벨 설명 키워드가 짧은 일반어보다 더 강하게 작동한다.
                scores[label] += 3 if len(token) >= 5 else 2 if len(token) >= 3 else 1
    best = max(scores, key=lambda k: (scores[k], -k))
    if scores[best] <= 0:
        # 모호한 캠퍼스 질문은 공식 공지 확인 쪽으로 안전하게 보낸다.
        best = 1
        confidence = 0.25
    else:
        total = sum(scores.values()) or 1
        confidence = min(0.95, max(0.35, scores[best] / total))
    return Classification(label=best, label_name=LABELS[best], confidence=confidence, method="keyword")
