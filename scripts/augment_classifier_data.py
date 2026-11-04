from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[1]
RANDOM_SEED = 20260610

LABEL_NAMES = {
    0: "졸업요건",
    1: "학교 공지사항",
    2: "학사일정",
    3: "식단 안내",
    4: "통학/셔틀버스",
}

DEPARTMENTS = [
    "컴퓨터융합학부",
    "인공지능학과",
    "경영학부",
    "경제학과",
    "무역학과",
    "정치외교학과",
    "행정학부",
    "사회학과",
    "심리학과",
    "문헌정보학과",
    "수학과",
    "정보통계학과",
    "물리학과",
    "화학과",
    "생물과학과",
    "천문우주과학과",
    "기계공학부",
    "메카트로닉스공학과",
    "전자공학과",
    "전파정보통신공학과",
    "건축학과",
    "토목공학과",
    "환경공학과",
    "신소재공학과",
    "응용화학공학과",
    "전기공학과",
    "식물자원학과",
    "원예학과",
    "산림환경자원학과",
    "식품공학과",
    "바이오시스템기계공학과",
    "지역환경토목학과",
    "영어영문학과",
    "국어국문학과",
    "독어독문학과",
    "불어불문학과",
    "중어중문학과",
    "일어일문학과",
    "사학과",
    "철학과",
    "고고학과",
    "교육학과",
    "체육교육과",
    "의류학과",
    "소비자학과",
    "식품영양학과",
    "간호학과",
    "수의학과",
    "약학과",
    "의학과",
    "자율운항시스템공학과",
    "스마트시티건축공학과",
]

COLLEGES = [
    "공과대학",
    "경상대학",
    "사회과학대학",
    "자연과학대학",
    "인문대학",
    "농업생명과학대학",
    "생활과학대학",
    "사범대학",
    "수의과대학",
    "약학대학",
]

ORGS = [
    "교무처",
    "학사지원과",
    "장학팀",
    "총학생회",
    "도서관",
    "정보화본부",
    "인재개발원",
    "국제교류본부",
    "교양교육센터",
    "학생생활관",
]

CAFETERIAS = [
    "제1학생회관",
    "제2학생회관",
    "제3학생회관",
    "제4학생회관",
    "제2후생관",
    "기숙사 식당",
    "생활관 식당",
    "공대 식당",
    "농대 식당",
    "병원 식당",
    "교직원 식당",
    "중앙도서관 근처 식당",
    "대덕캠퍼스 식당",
    "보운캠퍼스 식당",
    "상록회관",
    "한누리회관",
    "기숙사 푸드코트",
]

STOPS = [
    "경상대 앞",
    "사회대 앞",
    "공대 앞",
    "농대 앞",
    "인문대 앞",
    "도서관 앞",
    "중앙도서관",
    "정문",
    "서문",
    "동문",
    "제2학생회관 앞",
    "제3학생회관 앞",
    "기숙사 앞",
    "학생생활관 삼거리",
    "충대농대종점",
    "유성온천역",
    "구암역",
    "월평역",
    "현충원역",
    "정부청사역",
    "대전역",
    "서대전역",
    "복합터미널",
    "죽동",
    "궁동",
    "봉명동",
    "장대동",
    "탄방역",
    "반석역",
    "카이스트 앞",
]

BUS_NUMBERS = [
    "1",
    "48",
    "101",
    "102",
    "104",
    "105",
    "106",
    "113",
    "114",
    "117",
    "119",
    "121",
    "655",
    "704",
    "911",
    "912",
    "1002",
]

YEARS = ["2023학년도", "2024학년도", "2025학년도", "2026학년도", "2027학년도"]
TERMS = ["1학기", "2학기", "여름 계절학기", "겨울 계절학기", "하계 계절학기", "동계 계절학기"]
RELATIVE_TERMS = ["이번 학기", "다음 학기", "방학 중", "종강 후", "시험기간", "개강 첫날", "주말"]
DATE_TERMS = ["6월 11일", "이번 주 화요일", "다음 주 금요일", "오늘", "내일", "모레", "월요일", "수요일"]
MEALS = ["조식", "중식", "석식", "아침", "점심", "저녁", "특식", "정식 메뉴", "간편식"]
SCHEDULE_EVENTS = [
    "수강신청 기간",
    "수강정정 기간",
    "수강취소 기간",
    "중간고사 기간",
    "기말고사 기간",
    "성적 확인 기간",
    "성적 정정 기간",
    "강의평가 기간",
    "재학생 등록 기간",
    "휴학 신청 기간",
    "복학 신청 기간",
    "교직 신청 기간",
    "졸업유예 신청 기간",
    "졸업사정 기간",
    "수료 사정일",
    "보강일",
    "휴강일",
    "개강일",
    "종강일",
]

GRAD_REQUIREMENTS = [
    "교육과정 적용 연도",
    "필수과목 목록",
    "전공필수 이수 기준",
    "전공핵심 이수 기준",
    "전공심화 과정 기준",
    "교양 이수 기준",
    "졸업학점",
    "졸업사정 기준",
    "현장실습 인정 여부",
    "마이크로디그리 인정 여부",
    "전공 교과목표",
    "미래설계상담 이수 기준",
    "복수전공 졸업 기준",
    "부전공 졸업 기준",
    "편입생 졸업 기준",
]


def load_rows(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"JSON list expected: {path}")
    clean: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        question = str(row.get("question") or "").strip()
        if not question:
            continue
        label = row.get("label")
        if label is None:
            continue
        clean.append({"question": question, "label": int(label)})
    return clean


def save_rows(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def label_counts(rows: list[dict[str, object]]) -> dict[str, int]:
    counter = Counter(int(row["label"]) for row in rows)
    return {str(label): counter[label] for label in sorted(LABEL_NAMES)}


def pick(values: list[str], rng: random.Random) -> str:
    return values[rng.randrange(len(values))]


def school_term(rng: random.Random) -> str:
    return f"{pick(YEARS, rng)} {pick(TERMS, rng)}"


def maybe_prefix(question: str, rng: random.Random) -> str:
    prefixes = ["", "", "", "충남대 ", "학교 홈페이지 기준으로 ", "공식 안내 기준으로 ", "CNU 기준으로 "]
    variants = [
        question,
        question.replace("알려줘", "알려주세요").replace("확인해줘", "확인 부탁해"),
        question.replace("찾아줘", "찾아주세요").replace("정리해줘", "정리 부탁해"),
        question.replace("볼 수 있어?", "볼 수 있을까?").replace("어떻게 돼?", "어떻게 되는지 알려줘"),
    ]
    return f"{pick(prefixes, rng)}{pick(variants, rng)}"


def graduation_question(rng: random.Random) -> str:
    dept = pick(DEPARTMENTS, rng)
    college = pick(COLLEGES, rng)
    year = rng.randint(2015, 2027)
    req = pick(GRAD_REQUIREMENTS, rng)
    term = pick(TERMS + RELATIVE_TERMS, rng)
    templates = [
        f"{dept} {year}학번이면 {req}이 어떻게 돼?",
        f"{dept} {year}학번 {term} 기준 {req} 확인해줘",
        f"{college} 소속 {dept} 학생도 {req}이 일반 학생이랑 같아?",
        f"{dept} 전과생 {req} 기준표 찾아줘",
        f"{dept} 편입생 {req} 관련해서 통합정보시스템에서 확인할 수 있어?",
        f"{dept} 졸업예정자인데 {req} 충족 여부 확인 방법 알려줘",
        f"{year}년에 입학한 {dept} 학생 {req} 확인 가능해?",
        f"{dept} {school_term(rng)} 기준 {req} 안내 부탁해",
        f"{college} {dept} {year}학번 {req} 공식 자료 볼 수 있어?",
        f"{dept} 조기졸업 희망자인데 {req} 충족해야 해?",
    ]
    return maybe_prefix(pick(templates, rng), rng)


def notice_question(rng: random.Random) -> str:
    dept = pick(DEPARTMENTS, rng)
    org = pick(ORGS, rng)
    term = school_term(rng)
    templates = [
        f"{dept} {term} 강의실 변경 공지 새로 올라온 거 있어?",
        f"{dept} {term} 오리엔테이션 공지 정리해줘",
        f"{dept} 수강신청 안내 공지 제목과 링크 찾아줘",
        f"{dept} 졸업논문 제출 공지 최신 3개만 알려줘",
        f"{dept} 캡스톤디자인 공지 신청 방법 알려줘",
        f"{org} {term} 마감 임박 공지 새로 올라온 거 있어?",
        f"{org} 캡스톤디자인 공지 첨부파일 있는지 확인해줘",
        f"{org} 최근 장학공지 제목이랑 링크 알려줘",
        f"{dept} 해외탐방 공지 중 마감 안 지난 것만 알려줘",
        f"{dept} 졸업논문 제출 공지 마감일 확인해줘",
    ]
    return maybe_prefix(pick(templates, rng), rng)


def schedule_question(rng: random.Random) -> str:
    dept = pick(DEPARTMENTS, rng)
    event = pick(SCHEDULE_EVENTS, rng)
    term = school_term(rng)
    relative = pick(RELATIVE_TERMS, rng)
    templates = [
        f"{term} {event} 알려줘",
        f"{term} 학사일정 중 {event} 찾아줘",
        f"{dept} 학생 기준 {relative} {event} 언제인지 알려줘",
        f"{event} 기간이랑 관련 공지 링크 찾아줘",
        f"{event} 날짜랑 대상 같이 알려줘",
        f"{dept} 소속 학생도 {event} 일정이 같아?",
        f"{relative} {event} 어디에서 확인하나요?",
        f"교환학생이 확인할 수 있는 {event} 페이지 알려줘",
        f"{term} {event} 시작일과 종료일 정리해줘",
        f"이번 학년도 {event} 일정 확인해줘",
    ]
    return maybe_prefix(pick(templates, rng), rng)


def cafeteria_question(rng: random.Random) -> str:
    place = pick(CAFETERIAS, rng)
    meal = pick(MEALS, rng)
    term = school_term(rng)
    date = pick(DATE_TERMS + RELATIVE_TERMS, rng)
    templates = [
        f"{place} 식당 {term} {meal} 확인해줘",
        f"{place} {term} {meal} 메뉴표 알려줘",
        f"{place} {date} {meal} 먹을 수 있어?",
        f"{place} {date} 가격 알려줘",
        f"{place} {date} 운영시간 확인하고 싶어",
        f"{place} 시험기간 {meal} 메뉴 변경됐는지 확인해줘",
        f"{place} 종강일 {meal} 정리해줘",
        f"{place} {term} 천원의 아침밥 여부 알려줘",
        f"{place} {date} 포장 가능 여부 알려줘",
        f"{place} {term} 메뉴표 사진 말고 텍스트로 알려줘",
    ]
    return maybe_prefix(pick(templates, rng), rng)


def transport_question(rng: random.Random) -> str:
    stop = pick(STOPS, rng)
    stop2 = pick([s for s in STOPS if s != stop], rng)
    bus = pick(BUS_NUMBERS, rng)
    term = school_term(rng)
    relative = pick(RELATIVE_TERMS, rng)
    templates = [
        f"{term} {stop}에서 {bus}번 이용할 수 있어?",
        f"{term} {stop} {bus}번 소요 시간 알려줘",
        f"{term} {stop}에서 {bus}번 배차 간격 알려줘",
        f"{term} {stop} {bus}번 교내 진입 여부 알려줘",
        f"{term} {stop}에서 {bus}번 하교 시간표 알려줘",
        f"{relative} {stop}에서 {bus}번 이용할 수 있어?",
        f"{stop} {bus}번 소요 시간 알려줘",
        f"{stop}에서 {bus}번 배차 간격 알려줘",
        f"{stop} {bus}번 실시간 도착정보 조회해줘",
        f"{stop} {bus}번 교내 진입 여부 알려줘",
        f"{stop}에서 {bus}번 하교 시간표 알려줘",
        f"{stop}에서 학교까지 대중교통 경로 알려줘",
        f"{stop}에서 {stop2}까지 셔틀 이용 가능해?",
        f"{stop} {bus}번 회차 지점 알려줘",
    ]
    return maybe_prefix(pick(templates, rng), rng)


GENERATORS: dict[int, Callable[[random.Random], str]] = {
    0: graduation_question,
    1: notice_question,
    2: schedule_question,
    3: cafeteria_question,
    4: transport_question,
}


def dedupe_rows(rows: list[dict[str, object]], used: set[str] | None = None) -> list[dict[str, object]]:
    used = set() if used is None else used
    output: list[dict[str, object]] = []
    for row in rows:
        question = str(row.get("question") or "").strip()
        if not question or question in used:
            continue
        used.add(question)
        output.append({"question": question, "label": int(row["label"])})
    return output


def generate_for_label(
    label: int,
    count: int,
    rng: random.Random,
    used: set[str],
    avoid: set[str],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    attempts = 0
    max_attempts = max(10000, count * 5000)
    generator = GENERATORS[label]
    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        question = generator(rng).strip()
        if not question or question in used or question in avoid:
            continue
        used.add(question)
        rows.append({"question": question, "label": label})
    if len(rows) < count:
        raise RuntimeError(f"label {label} generated {len(rows)}/{count} rows")
    return rows


def extend_to_targets(
    base_rows: list[dict[str, object]],
    targets: dict[int, int],
    rng: random.Random,
    used: set[str],
    avoid: set[str],
) -> list[dict[str, object]]:
    rows = list(base_rows)
    for row in rows:
        used.add(str(row["question"]))
    counts = Counter(int(row["label"]) for row in rows)
    for label in sorted(targets):
        needed = max(0, targets[label] - counts[label])
        if needed:
            rows.extend(generate_for_label(label, needed, rng, used, avoid))
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment classifier train/valid/test data with hard boundary patterns.")
    parser.add_argument("--train-target-per-label", type=int, default=8000)
    parser.add_argument("--valid-target-per-label", type=int, default=1000)
    parser.add_argument("--test-target-per-label", type=int, default=1600)
    parser.add_argument("--test-cls-target-per-label", type=int, default=8000)
    parser.add_argument("--rewrite-test-cls", action="store_true", help="regenerate labeled data/test_cls.json")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    train_path = ROOT / "data" / "train.json"
    valid_path = ROOT / "data" / "valid.json"
    test_path = ROOT / "data" / "test.json"
    test_cls_path = ROOT / "data" / "test_cls.json"

    original_train = load_rows(train_path)
    original_valid = load_rows(valid_path)
    original_test = load_rows(test_path)
    test_cls = load_rows(test_cls_path) if test_cls_path.exists() else []
    test_cls_questions = {str(row["question"]) for row in test_cls}

    train_used: set[str] = set()
    train_base = dedupe_rows(original_train, train_used)

    # Keep validation/test clean: remove existing rows that overlap with train or
    # the large task test set, then augment with fresh variants.
    valid_base = dedupe_rows(
        [row for row in original_valid if row["question"] not in train_used and row["question"] not in test_cls_questions],
        set(train_used),
    )
    valid_questions = {str(row["question"]) for row in valid_base}
    test_base = dedupe_rows(
        [
            row
            for row in original_test
            if row["question"] not in train_used
            and row["question"] not in valid_questions
            and row["question"] not in test_cls_questions
        ],
        set(train_used) | valid_questions,
    )

    train_rows = extend_to_targets(
        train_base,
        {label: args.train_target_per_label for label in LABEL_NAMES},
        rng,
        train_used,
        test_cls_questions | valid_questions | {str(row["question"]) for row in test_base},
    )
    train_questions = {str(row["question"]) for row in train_rows}

    valid_used = set(train_questions)
    valid_rows = extend_to_targets(
        valid_base,
        {label: args.valid_target_per_label for label in LABEL_NAMES},
        rng,
        valid_used,
        test_cls_questions | {str(row["question"]) for row in test_base},
    )
    valid_questions = {str(row["question"]) for row in valid_rows}

    test_used = set(train_questions) | valid_questions
    test_rows = extend_to_targets(
        test_base,
        {label: args.test_target_per_label for label in LABEL_NAMES},
        rng,
        test_used,
        test_cls_questions,
    )
    test_questions = {str(row["question"]) for row in test_rows}

    new_test_cls = test_cls
    if args.rewrite_test_cls:
        test_cls_used = set(train_questions) | valid_questions | test_questions
        new_test_cls = []
        for label in sorted(LABEL_NAMES):
            new_test_cls.extend(
                generate_for_label(
                    label,
                    args.test_cls_target_per_label,
                    rng,
                    test_cls_used,
                    avoid=set(),
                )
            )
        rng.shuffle(new_test_cls)

    summary = {
        "seed": args.seed,
        "targets": {
            "train_per_label": args.train_target_per_label,
            "valid_per_label": args.valid_target_per_label,
            "test_per_label": args.test_target_per_label,
            "test_cls_per_label": args.test_cls_target_per_label,
        },
        "before": {
            "train_rows": len(original_train),
            "train_labels": label_counts(original_train),
            "valid_rows": len(original_valid),
            "valid_labels": label_counts(original_valid),
            "test_rows": len(original_test),
            "test_labels": label_counts(original_test),
            "test_cls_rows": len(test_cls),
            "test_cls_labels": label_counts(test_cls) if test_cls else {},
        },
        "after": {
            "train_rows": len(train_rows),
            "train_labels": label_counts(train_rows),
            "valid_rows": len(valid_rows),
            "valid_labels": label_counts(valid_rows),
            "test_rows": len(test_rows),
            "test_labels": label_counts(test_rows),
            "test_cls_rows": len(new_test_cls),
            "test_cls_labels": label_counts(new_test_cls) if new_test_cls else {},
        },
        "overlaps": {
            "train_valid": len({r["question"] for r in train_rows} & {r["question"] for r in valid_rows}),
            "train_test": len({r["question"] for r in train_rows} & {r["question"] for r in test_rows}),
            "valid_test": len({r["question"] for r in valid_rows} & {r["question"] for r in test_rows}),
            "train_test_cls": len({r["question"] for r in train_rows} & {r["question"] for r in new_test_cls}),
            "valid_test_cls": len({r["question"] for r in valid_rows} & {r["question"] for r in new_test_cls}),
            "test_test_cls": len({r["question"] for r in test_rows} & {r["question"] for r in new_test_cls}),
        },
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return

    save_rows(train_rows, train_path)
    save_rows(valid_rows, valid_path)
    save_rows(test_rows, test_path)
    if args.rewrite_test_cls:
        save_rows(new_test_cls, test_cls_path)
    save_rows([summary], ROOT / "outputs" / "classifier_data_augmentation_summary.json")


if __name__ == "__main__":
    main()
