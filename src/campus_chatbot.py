from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.campus_labels import CLASSIFICATION_RULES, LABELS, LABEL_DESCRIPTIONS, row_question
from src.classifier import MODEL_PATH_DEFAULT, classify, load_model, train_if_requested
from src.llama_cpp_llm import (
    DEFAULT_GGUF_MODEL_PATH,
    generate_llama_cpp_answer,
    get_generator as get_llama_cpp_generator,
)
from src.qwen_llm import _finalize_answer, requested_backend
from src.tool_router import run_tool_for_question, tools_enabled
from src.tool_types import ToolResult, ToolResultItem
from src.tools.common import compact_prompt_text
from src.department_match import extract_department

UNKNOWN_GUIDE = "공식 문서에서 확인이 필요합니다."
OFFICIAL_URL_NOT_FOUND = "공식 URL을 확인하지 못했습니다"
UNSUPPORTED_GUIDE = (
    "지원 범위 밖 질문입니다. 현재 답변은 충남대학교 졸업요건, 공지사항, 학사일정, 식단, "
    "통학/셔틀버스처럼 학교 공식 근거가 있는 정보에 맞춰져 있습니다. "
    "이 질문은 학교 공식 근거로 확인할 수 없어 관련 전문 서비스에서 확인해 주세요."
)

CATEGORY_SOURCES: dict[int, list[dict[str, str]]] = {
    0: [
        {"title": "충남대학교 Plus 학사 안내", "url": "https://plus.cnu.ac.kr/html/kr/"},
        {"title": "충남대학교 통합정보시스템", "url": "https://portal.cnu.ac.kr/"},
    ],
    1: [
        {"title": "충남대학교 대표 홈페이지", "url": "https://www.cnu.ac.kr/"},
        {"title": "충남대학교 Plus", "url": "https://plus.cnu.ac.kr/html/kr/"},
    ],
    2: [
        {"title": "충남대학교 학사일정", "url": "https://plus.cnu.ac.kr/html/kr/sub05/sub05_0501.html"},
    ],
    3: [
        {"title": "충남대학교 학생생활관", "url": "https://dorm.cnu.ac.kr/html/kr/"},
        {"title": "충남대학교 Plus 학생생활서비스", "url": "https://plus.cnu.ac.kr/html/kr/"},
    ],
    4: [
        {"title": "충남대학교 학교셔틀버스", "url": "https://plus.cnu.ac.kr/html/kr/sub05/sub05_050403.html"},
        {"title": "충남대학교 캠퍼스 안내", "url": "https://plus.cnu.ac.kr/html/kr/sub01/sub01_010801.html"},
    ],
}

def _category_policy(label: int) -> str:
    desc = LABEL_DESCRIPTIONS.get(label, "")
    rule = CLASSIFICATION_RULES.get(label, "")
    base = f"이 질문은 {LABELS.get(label, '학교 공지사항')} 유형으로 분류됩니다."
    if desc:
        base += f" 주요 확인 항목은 {desc}입니다."
    if rule:
        base += f" 분류 기준은 '{rule}'입니다."
    return base


CATEGORY_POLICY: dict[int, str] = {label: _category_policy(label) for label in LABELS}

URL_REQUEST_TERMS = (
    "링크",
    "url",
    "URL",
    "주소",
    "공식 페이지",
    "공식페이지",
    "게시판 URL",
    "게시판URL",
    "게시판 url",
    "게시판url",
    "바로가기",
)

CATEGORY_ACTION: dict[int, str] = {
    0: "졸업요건 질문에는 먼저 졸업학점, 전공필수/전공선택, 교양필수/교양선택, 학과별 졸업논문·졸업시험·작품·비교과, 영어능력인정/졸업인증, 통합정보시스템 졸업자가진단 항목을 설명하세요. 학과·입학연도별 구체 학점 수와 필수 교과목은 공식 근거가 있을 때만 단정하세요.",
    1: "최근 공지는 대표 홈페이지/Plus/소속 학과 공지사항에서 제목과 등록일을 기준으로 확인하세요. 장학제도·교내장학금 설명형 질문은 충남대학교 Plus 학생과 장학ㆍ학자금 안내의 교내장학금 페이지를 기준으로 장학금 종류, 금액, 선발기준, 평균평점 조건을 요약하세요.",
    2: "수강신청·시험·휴복학처럼 날짜가 바뀌는 항목은 학사일정의 해당 학기 공지를 최종 기준으로 보세요.",
    3: "오늘 또는 이번 주 식단은 학생식당/생활관 식당의 당일 식단표를 확인하세요.",
    4: "도구 결과에 운행 시간표, 노선, 정류장 정보가 있으면 먼저 직접 요약하고, 학기/방학/공휴일에 따라 달라질 수 있다는 점만 함께 안내하세요.",
}

GRADUATION_REQUIREMENT_GUIDE = (
    "졸업요건은 보통 총 졸업학점 충족, 전공필수/전공선택 이수, "
    "교양필수/교양선택(기초·균형·소양 등) 이수, 학과별 졸업논문·졸업시험·작품·캡스톤·비교과 기준, "
    "영어능력인정/졸업인증, 통합정보시스템 졸업자가진단의 미충족 항목 확인으로 나눠 봅니다. "
    "충남대학교 학사학위과정 졸업학점은 130학점을 원칙으로 하되, 학과 또는 전공별로 따로 정할 수 있습니다. "
    "학과, 입학연도, 전과/편입/복수전공/부전공 여부에 따라 실제 학점 수와 필수 교과목이 달라지므로 "
    "구체 숫자는 학과 교육과정과 졸업자가진단 결과를 최종 기준으로 확인해야 합니다."
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _tools_requested(use_rag: bool) -> bool:
    raw = os.getenv("CNU_ENABLE_TOOLS")
    if raw is not None:
        return tools_enabled()
    return bool(use_rag)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _looks_like_unsupported_question(question: str) -> bool:
    q = re.sub(r"\s+", "", str(question or "").lower())
    if not q:
        return True
    if any(term in q for term in ("날씨", "기온", "미세먼지", "강수확률")):
        return True
    if any(term in q for term in ("맛집", "카페추천", "술집", "놀거리")):
        return True
    if any(term in q for term in ("파이썬", "python", "코딩", "프로그래밍", "코드리뷰", "과제도와")):
        return True
    if any(term in q for term in ("ktx", "열차시간", "기차시간", "항공권")) and not any(term in q for term in ("충남대", "학교", "캠퍼스")):
        return True
    return False


def _compact(text: str, limit: int = 700) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text

    head = text[: max(0, limit - 1)].rstrip()
    # 문장 중간 절단을 줄인다. 한국어/영문 종결부호가 있으면 마지막 문장까지 보존한다.
    sentence_candidates = [head.rfind(mark) for mark in (". ", "? ", "! ", "다. ", "요. ", "니다. ")]
    cut = max(sentence_candidates)
    if cut >= max(80, int(limit * 0.55)):
        # Include the sentence-ending marker itself.
        end = cut + 1
        while end < len(head) and head[end].isspace():
            break
        return head[: end + 1].rstrip() + " …"

    # Fallback: cut at a word/phrase boundary when possible.
    boundary = max(head.rfind(" "), head.rfind(","), head.rfind("/"), head.rfind("·"))
    if boundary >= max(80, int(limit * 0.65)):
        head = head[:boundary].rstrip()
    return head + "…"


def _human_tool_error(error: str | None) -> str:
    err = str(error or "").strip()
    mapping = [
        ("target cafeteria operating hours not found", "운영시간은 도구 결과에 포함되지 않았습니다."),
        ("target cafeteria not found", "질문한 식당은 식단 결과에서 확인되지 않았습니다."),
        ("price not found", "가격 정보는 도구 결과에서 확인되지 않았습니다."),
        ("target event not found", "질문한 학사일정 항목은 도구 결과에서 확인되지 않았습니다."),
        ("target date not found", "질문한 날짜와 일치하는 학사일정은 확인되지 않았습니다."),
        ("target route term not found", "질문한 지역/정류장/노선은 도구 결과에서 확인되지 않았습니다."),
        ("target cafeteria/date/meal not found", "질문한 날짜/식당/식사 종류와 일치하는 식단은 확인되지 않았습니다."),
        ("no direct graduation evidence", "질문과 직접 일치하는 졸업요건 근거는 확인되지 않았습니다."),
        ("no relevant notice results", "질문과 관련된 공지 결과는 확인되지 않았습니다."),
        ("details fetched but no candidate matched department", "질문과 정확히 일치하는 학과/공지 결과는 확인되지 않았습니다."),
        ("질문한 세부 주제와 직접 일치하는 공지는 없어", "질문한 세부 주제와 직접 일치하는 공지는 확인되지 않아 관련 공지를 안내합니다."),
        ("직접 일치하는 공지 게시글은 없어 공식 학과 홈페이지", "직접 일치하는 공지 게시글은 확인되지 않아 공식 학과 홈페이지를 안내합니다."),
        ("학과별 직접 졸업요건 근거가 부족", "학과별 직접 졸업요건 근거가 부족해 학교 공통 졸업요건 근거를 함께 안내합니다."),
        ("학과 공지 항목은 fallback corpus에 없어서 공식 학과 홈페이지 링크를 반환했습니다.", "수집된 학과 공지 게시글은 없어서 공식 학과 홈페이지 링크를 안내합니다."),
    ]
    for key, msg in mapping:
        if key in err:
            return msg
    return err or "질문과 정확히 일치하는 도구 결과는 확인되지 않았습니다."


def _compact_key(text: str | None) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _asks_for_source_url(question: str | None) -> bool:
    text = str(question or "")
    compacted = _compact_key(text).lower()
    lowered = text.lower()
    return any(term.lower() in lowered or _compact_key(term).lower() in compacted for term in URL_REQUEST_TERMS)


def _is_http_url(url: Any) -> bool:
    return bool(re.match(r"https?://", str(url or "").strip()))


def _source_urls_from_tool_result(tool_result: ToolResult | None) -> list[str]:
    urls: list[str] = []
    if not tool_result:
        return urls
    for item in tool_result.items or []:
        if getattr(item, "content_kind", None) == "llm_answer_guidance":
            continue
        url = str(getattr(item, "url", "") or "").strip()
        if _is_http_url(url):
            urls.append(url)
        for attachment in getattr(item, "attachments", None) or []:
            if not isinstance(attachment, dict):
                continue
            attachment_url = str(attachment.get("url") or "").strip()
            if _is_http_url(attachment_url):
                urls.append(attachment_url)
    return list(dict.fromkeys(urls))


def _source_urls_from_sources(sources: list[dict[str, str]] | None) -> list[str]:
    urls = [str(source.get("url") or "").strip() for source in (sources or []) if isinstance(source, dict)]
    return list(dict.fromkeys(url for url in urls if _is_http_url(url)))


def _source_url_appendix(urls: list[str], *, limit: int = 5) -> str:
    clean_urls = list(dict.fromkeys(url.strip().rstrip(".,;:!?)") for url in urls if _is_http_url(url)))[:limit]
    if not clean_urls:
        return ""
    if len(clean_urls) == 1:
        return f"공식 URL: {clean_urls[0]}"
    return "공식 URL: " + " / ".join(clean_urls)


def _graduation_query_kind(query: str | None) -> str | None:
    q = _compact_key(query)
    if "졸업자가진단" in q or "자가진단" in q:
        return "self_check"
    if "졸업" in q and any(term in q for term in ("남았", "미충족", "부족", "가능하려면", "가능한지", "가능여부", "체크")):
        return "self_check"
    if "전과생" in q or "전과" in q:
        return "transfer"
    if "편입생" in q or "편입" in q:
        return "transfer_admission"
    if "전공심화" in q:
        return "major_depth"
    if "졸업인증" in q or "인증조건" in q or any(term in q for term in ("졸업논문", "졸업시험", "졸업작품", "졸업프로젝트")):
        return "certification"
    if any(term in q for term in ("전공필수", "전필", "필수과목", "졸업필수")):
        return "required_course"
    if "졸업학점" in q or ("졸업" in q and ("몇학점" in q or "학점" in q)):
        return "credit"
    if any(term in q for term in ("졸업요건", "졸업조건", "졸업기준")):
        return "general"
    if "졸업" in q and any(term in q for term in ("알려", "뭐", "무엇", "해야", "필요", "체크", "확인")):
        return "general"
    return None


def _has_direct_graduation_detail(tool_result: ToolResult | None) -> bool:
    if not tool_result or not tool_result.success or not tool_result.items:
        return False
    for item in tool_result.items:
        if getattr(item, "match_type", None) == "no_exact_match" or getattr(item, "confidence", None) == "low":
            continue
        metadata = getattr(item, "metadata", None) or {}
        if getattr(item, "content_kind", None) == "graduation_detail":
            return True
        if getattr(item, "content_kind", None) == "graduation_page":
            return True
        if isinstance(metadata, dict) and metadata.get("parsed_attachment_count"):
            return True
    return False


def _has_curriculum_reference(tool_result: ToolResult | None) -> bool:
    return bool(
        tool_result
        and tool_result.success
        and any(getattr(item, "content_kind", None) == "department_curriculum_reference" for item in tool_result.items)
    )


def _graduation_common_answer(label_name: str, kind: str) -> str:
    if kind == "self_check":
        return (
            f"[{label_name}] 졸업자가진단은 충남대학교 통합정보시스템(포털)에서 확인하는 항목입니다. "
            "포털 로그인 후 학사/졸업 관련 메뉴의 졸업자가진단에서 미충족 항목을 확인하고, "
            "학과 홈페이지의 졸업요건 자료와 대조하세요. 입학연도, 전과/편입/복수전공 여부에 따라 "
            "기준이 달라질 수 있으므로 졸업자가진단 결과와 소속 학과 안내를 함께 확인해야 합니다."
        )
    if kind == "transfer":
        return (
            f"[{label_name}] 전과생은 전과 후 소속 학과의 졸업요건을 기준으로 확인하되, "
            "적용 입학연도/교육과정과 전과 전 이수학점 인정 여부를 함께 확인해야 합니다. "
            "통합정보시스템 졸업자가진단의 미충족 항목, 학과 졸업요건 게시판, 학과 사무실 안내를 "
            "최종 기준으로 보세요."
        )
    if kind == "transfer_admission":
        return (
            f"[{label_name}] 편입생은 편입 후 소속 학과의 졸업요건을 기준으로 보되, "
            "전적대 인정학점, 적용 교육과정, 전공필수 대체인정 여부가 함께 반영됩니다. "
            "따라서 특정 학점을 근거 없이 단정하지 말고 통합정보시스템 졸업자가진단의 미충족 항목과 "
            "학과 졸업요건 자료를 최종 기준으로 확인해야 합니다."
        )
    if kind == "required_course":
        return (
            f"[{label_name}] 전공필수로 지정된 과목은 원칙적으로 졸업 전 이수 대상입니다. "
            "다만 입학연도, 전과/편입 여부, 교육과정 개편, 대체인정 기준에 따라 과목명이나 인정 방식이 달라질 수 있습니다. "
            "졸업자가진단에서 전공필수 미충족 항목을 먼저 확인하고, 소속 학과 교육과정표와 졸업요건 안내를 최종 기준으로 보세요."
        )
    if kind == "major_depth":
        return (
            f"[{label_name}] 전공심화 요건은 학과 교육과정에서 정한 심화전공/트랙/전공학점 기준을 확인해야 하는 항목입니다. "
            "학과와 입학연도별로 필요한 전공학점, 필수 과목, 트랙 또는 비교과 조건이 달라질 수 있으므로 "
            "졸업자가진단 결과와 학과 졸업요건 자료를 함께 확인해야 합니다."
        )
    if kind == "certification":
        return (
            f"[{label_name}] 졸업인증은 영어능력인정, 학과별 졸업논문·졸업시험·작품·캡스톤·비교과 조건처럼 "
            "학과와 입학연도에 따라 달라지는 졸업 심사 항목입니다. 통합정보시스템 졸업자가진단에서 미충족 항목을 확인하고, "
            "소속 학과의 졸업요건/졸업인증 안내를 최종 기준으로 확인하세요."
        )
    return (
        f"[{label_name}] 충남대학교 학사학위과정 졸업학점은 130학점을 원칙으로 하되, "
        "학과 또는 전공별로 별도 기준을 둘 수 있습니다. 실제 졸업학점, 전공필수/전공선택, "
        "교양 영역, 영어능력인정, 졸업논문/시험 조건은 학과·입학연도·전과/편입/복수전공 여부에 따라 "
        "달라질 수 있으므로 통합정보시스템 졸업자가진단과 학과 졸업요건 자료를 최종 기준으로 확인해야 합니다."
    )


def _should_force_graduation_template(question: str, tool_result: ToolResult | None) -> bool:
    kind = _graduation_query_kind(question)
    if kind == "certification" and _has_direct_graduation_detail(tool_result):
        return False
    if kind in {"self_check", "transfer", "transfer_admission", "required_course", "major_depth", "certification"}:
        return True
    if kind in {"credit", "general"} and not _has_direct_graduation_detail(tool_result) and not _has_curriculum_reference(tool_result):
        return True
    return False


def _is_shuttle_query(query: str | None) -> bool:
    q = _compact_key(query)
    return any(term in q for term in ("셔틀", "셔틀버스", "교내버스", "교내순환", "통학버스", "순환버스", "캠퍼스버스"))


def _should_force_bus_template(question: str, tool_result: ToolResult | None) -> bool:
    if not tool_result or not tool_result.items:
        return False
    q = _compact_key(question)
    kinds = {getattr(item, "content_kind", None) for item in tool_result.items}
    if "public_bus_station" in kinds:
        return True
    if "bus_reference_route" in kinds:
        return True
    if _is_shuttle_query(question) and any(term in q for term in ("지금", "현재", "오늘", "주말", "방학", "공휴일", "예약", "요금", "가격", "정문", "시간표", "운행", "운행노선", "노선", "정류장", "정류소", "정거장", "타려면", "탑승", "승차", "하차", "근처", "위치")):
        return True
    if "shuttle_bus" in kinds and any(term in q for term in ("운행노선", "시간표", "첫차", "막차")):
        return True
    return False


def _should_force_strict_tool_template(label: int, tool_result: ToolResult | None) -> bool:
    if not tool_result or tool_result.success:
        return False
    error = str(tool_result.error or "")
    if label == 2 and any(getattr(item, "content_kind", None) == "calendar_fallback" for item in tool_result.items):
        return True
    if label == 3 and any(
        term in error
        for term in (
            "target cafeteria operating hours not found",
            "target cafeteria not found",
            "target meal not found",
            "target cafeteria date not found",
            "price not found",
            "no cafeteria menu matched",
        )
    ):
        return True
    return False


def _item_phrase(item: Any) -> str:
    part = f"- {item.title}"
    if item.date:
        part += f" ({item.date})"
    confidence = getattr(item, "confidence", None)
    match_type = getattr(item, "match_type", None)
    reason = getattr(item, "filter_reason", None)
    if match_type == "university_general_fallback":
        part += " [학과 직접 공지가 아니라 학교 전체 공지 중 관련 가능성이 있는 항목]"
    elif match_type == "no_exact_match":
        part += " [정확히 일치하는 결과 아님]"
    snippet = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 360)
    if match_type == "date_operation_closed" and snippet:
        snippet = re.split(r"\s*\[(?:운영 기준|셔틀버스 운행 시간표|셔틀버스 운행 노선/정류장)\]", snippet, maxsplit=1)[0].strip()
    if snippet:
        part += f": {snippet}"
    if getattr(item, "attachments", None):
        names = [str(a.get("filename")) for a in item.attachments[:3] if isinstance(a, dict) and a.get("filename")]
        if names:
            part += f" 첨부파일: {', '.join(names)}"
    if getattr(item, "url", None) and _env_bool("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", False):
        part += f" 출처: {item.url}"
    return part


def _notice_item_phrase(item: Any) -> str:
    part = f"- {item.title}"
    if item.date:
        part += f" ({item.date})"
    source_title = getattr(item, "source_title", None)
    if source_title:
        part += f" [{source_title}]"
    if not _env_bool("CNU_NOTICE_INCLUDE_SNIPPET_IN_TEMPLATE", False):
        return part
    snippet = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 180)
    if source_title:
        snippet = re.sub(rf"^(?:{re.escape(str(source_title))}\s*)+", "", snippet).strip()
    title_text = str(getattr(item, "title", "") or "")
    if title_text and snippet.startswith(title_text):
        snippet = snippet[len(title_text):].strip(" :|-/")
    snippet = re.sub(r"\s*파일\s+.*$", "", snippet).strip()
    snippet = re.sub(r"\s*목록\s+.*$", "", snippet).strip()
    if snippet and len(snippet) >= 20:
        part += f": {snippet}"
    return part


def _graduation_requirement_summary_text(item: Any) -> str:
    if getattr(item, "content_kind", None) != "graduation_page":
        return ""
    title_url = f"{getattr(item, 'title', '') or ''} {getattr(item, 'url', '') or ''}"
    if not any(term in title_url for term in ("졸업기준", "졸업요건", "졸업학점", "graduate01", "requirements", "requirement.do", "graduation.do", "credit.do")):
        return ""
    text = re.sub(
        r"\s+",
        " ",
        f"{getattr(item, 'content', '') or ''} {getattr(item, 'snippet', '') or ''}",
    ).strip()
    if not text:
        return ""

    bits: list[str] = []
    years = re.findall(r"(?:20\d{2})(?:~(?:20)?\d{2})?", text)
    if years:
        bits.append("적용년도 " + "/".join(list(dict.fromkeys(years))[:4]) + " 기준 표 확인")

    total_match = re.search(r"총\s*이수학점\s*\|\s*(?:총\s*)?(\d+\s*학점\s*이상)", text)
    if not total_match:
        total_match = re.search(r"총\s*(\d+\s*학점\s*이상)", text)
    if total_match:
        bits.append(f"총 이수학점 {total_match.group(1).replace(' ', '')}")

    liberal_match = re.search(r"교양\s*총\s*(\d+\s*학점\s*이상)", text)
    if liberal_match:
        bits.append(f"교양 {liberal_match.group(1).replace(' ', '')}")

    major_match = re.search(r"전공\s*총\s*(\d+\s*학점\s*이상)", text)
    if major_match:
        bits.append(f"전공 {major_match.group(1).replace(' ', '')}")

    foundation_match = re.search(r"전공기초\s*(\d+\s*학점)", text)
    if foundation_match:
        bits.append(f"전공기초 {foundation_match.group(1).replace(' ', '')}")

    required_subjects = []
    for subject in ["기초글쓰기", "대학글쓰기", "대학영어", "글로벌의사소통", "AI리터러시", "대학생활과 진로설계", "취업과 창업"]:
        if subject in text:
            required_subjects.append(subject)
    if required_subjects:
        bits.append("교양/필수 과목 " + ", ".join(list(dict.fromkeys(required_subjects))[:5]) + " 등")

    if len(bits) == 1 and bits[0].startswith("적용년도 "):
        return ""
    return "; ".join(list(dict.fromkeys(bits))[:7])


def _is_graduation_board_list_item(item: Any) -> bool:
    if getattr(item, "content_kind", None) != "graduation_page":
        return False
    title = str(getattr(item, "title", "") or "")
    text = re.sub(
        r"\s+",
        " ",
        f"{getattr(item, 'content', '') or ''} {getattr(item, 'snippet', '') or ''}",
    )
    return "게시판목록" in title or bool(re.search(r"번호\s*\|\s*제목\s*\|\s*첨부", text))


def _graduation_item_phrase(item: Any) -> str:
    part = f"- {item.title}"
    if item.date:
        part += f" ({item.date})"
    match_type = getattr(item, "match_type", None)
    url = getattr(item, "url", None)
    include_url = _env_bool("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", False) or _env_bool("CNU_INCLUDE_GRADUATION_URL_IN_ANSWER", False)
    if match_type == "university_general_fallback":
        if include_url and url and re.match(r"https?://", url):
            part += f" [학교 전체 졸업요건 근거] 링크: {url}"
        else:
            part += " [학교 전체 졸업요건 근거]"
        return part
    if match_type == "department_curriculum_reference":
        part += " [학과 교육과정 참고 근거]"
    if include_url and url and re.match(r"https?://", url):
        part += f" 링크: {url}"
    posts = []
    metadata = getattr(item, "metadata", None) or {}
    if isinstance(metadata, dict):
        raw_posts = metadata.get("graduation_posts") or []
        if isinstance(raw_posts, list):
            posts = [p for p in raw_posts if isinstance(p, dict)]
    if posts and getattr(item, "content_kind", None) != "graduation_page":
        post_bits = []
        for post in posts[:4]:
            title = _safe_tool_text(str(post.get("title") or ""), 90)
            date = str(post.get("date") or "").strip()
            post_url = str(post.get("url") or "").strip()
            if not title:
                continue
            bit = title
            if date:
                bit += f" ({date})"
            if include_url and post_url:
                bit += f" {post_url}"
            post_bits.append(bit)
        if post_bits:
            part += " 주요 게시글: " + " / ".join(post_bits)
            return part
    requirement_summary = _graduation_requirement_summary_text(item)
    if requirement_summary:
        part += f": {requirement_summary}"
        return part
    snippet_limit = 520 if getattr(item, "content_kind", None) in {"graduation_detail", "graduation_page", "department_curriculum_reference"} else 180
    snippet = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", snippet_limit)
    if snippet:
        part += f": {snippet}"
    return part


def _graduation_detail_summary(item: Any) -> str:
    title = _safe_tool_text(getattr(item, "title", "") or "졸업요건 근거", 120)
    text_parts = [
        str(getattr(item, "snippet", "") or ""),
        str(getattr(item, "content", "") or ""),
    ]
    for att in getattr(item, "attachments", None) or []:
        if isinstance(att, dict) and att.get("success") and att.get("text"):
            text_parts.append(str(att.get("text") or ""))
    text = re.sub(r"\s+", " ", " ".join(text_parts)).replace("\x00", "")
    if not text.strip():
        return _graduation_item_phrase(item)

    bits: list[str] = []
    year_match = re.search(r"(20\d{2})학년도\s*입학생", f"{title} {text}")
    if year_match:
        bits.append(f"{year_match.group(1)}학년도 입학생 기준")

    liberal_bits = []
    if re.search(r"기초교양[^.]{0,120}?13학점\s*이상", text):
        liberal_bits.append("기초교양 13학점 이상")
    if re.search(r"균형교양[^.]{0,120}?15학점\s*이상", text):
        liberal_bits.append("균형교양 15학점 이상")
    if re.search(r"소양교양[^.]{0,120}?8학점\s*이상", text):
        liberal_bits.append("소양교양 8학점 이상")
    if liberal_bits:
        bits.append("교양: " + ", ".join(liberal_bits))

    english_bits = []
    if re.search(r"대학영어\s*1\s*,\s*2[^가-힣A-Za-z0-9]{0,40}", text) and "글로벌의사소통" in text:
        english_bits.append("대학영어1·2는 글로벌의사소통1(대학영어), 글로벌의사소통2 과목 중 이수")
    if re.search(r"글로벌의사소통\s*1\s*,\s*2\s*동시\s*수강\s*가능", text):
        english_bits.append("글로벌의사소통1·2 동시 수강 가능")
    if re.search(r"TOEIC[^.]{0,120}?800\s*이상", text):
        english_bits.append("TOEIC 800 이상 등 공인영어 기준 충족 시 글로벌의사소통1 영역 이수 인정")
    if english_bits:
        bits.append("대학영어/영어인정: " + ", ".join(list(dict.fromkeys(english_bits))[:3]))

    major_bits = []
    if re.search(r"전공기초[^.]{0,180}?21학점\s*이상", text):
        major_bits.append("전공기초 21학점 이상")
    if re.search(r"컴퓨터프로그래밍1[^.]{0,120}?컴퓨터프로그래밍2[^.]{0,120}?프로그래밍언어개론[^.]{0,80}?택\s*2", text):
        major_bits.append("컴퓨터프로그래밍1/2/프로그래밍언어개론 중 2과목")
    if re.search(r"미래설계상담[^.]{0,140}?4개\s*학기\s*이상", text):
        major_bits.append("미래설계상담 4개 학기 이상")
    if re.search(r"프로젝트교과목[^.]{0,220}?3개\s*교과목\s*이상", text):
        major_bits.append("프로젝트 교과목 3개 이상")
    if re.search(r"컴퓨터공학트랙[^.]{0,120}?인공지능트랙[^.]{0,120}?1개의\s*트랙", text):
        major_bits.append("컴퓨터공학/인공지능 트랙 중 1개 필수")
    if major_bits:
        bits.append("전공/비교과: " + ", ".join(major_bits))

    if re.search(r"졸업논문[^.]{0,80}?포트폴리오[^.]{0,40}?필수", text):
        bits.append("비교과: 졸업논문과 포트폴리오 필수")
    if re.search(r"평점평균[^.]{0,80}?1\.75", text):
        bits.append("성적: 전체 평점평균 1.75 이상")
    if not bits:
        part = f"- {title}: 공식 졸업요건/졸업인증 페이지에서 세부 기준을 확인하세요."
        return part

    part = f"- {title}: " + "; ".join(bits)
    return part


def _graduation_certification_item_phrase(item: Any) -> str:
    title = _safe_tool_text(getattr(item, "title", "") or "졸업인증 근거", 120)
    text = re.sub(
        r"\s+",
        " ",
        f"{getattr(item, 'snippet', '') or ''} {getattr(item, 'content', '') or ''}",
    ).strip()
    if "졸업시험범위" in f"{title} {text}":
        fields = [field for field in ["대수학", "위상학", "해석학", "응용수학"] if field in text]
        range_bits = []
        for field in fields:
            match = re.search(rf"{re.escape(field)}\s*범위\s*:\s*(.+)", text)
            if not match:
                continue
            value = re.split(r"\s*(?:---|참고자료|📄|[가-힣]+분야범위|수학과\s*\|)", match.group(1), maxsplit=1)[0]
            value = _safe_tool_text(value.strip(" :;,.-") or "", 60)
            if not value:
                continue
            bit = f"{field} 범위: {value}"
            if bit not in range_bits:
                range_bits.append(bit)
        details = []
        if fields:
            details.append("확인 가능한 분야: " + ", ".join(dict.fromkeys(fields)))
        if range_bits:
            details.extend(range_bits[:3])
        if "참고자료" in text:
            details.append("페이지에 졸업시험 참고자료가 함께 안내되어 있습니다")
        if details:
            return f"- {title}: " + "; ".join(details)
    return _graduation_item_phrase(item)


def _graduation_link_appendix(tool_result: ToolResult | None) -> str:
    if not tool_result or not tool_result.items:
        return ""
    lines = []
    for item in tool_result.items[:2]:
        url = getattr(item, "url", "") or ""
        title = _safe_tool_text(getattr(item, "title", "") or "졸업요건 근거", 90)
        if re.match(r"https?://", url):
            lines.append(f"{title}: {url}")
        metadata = getattr(item, "metadata", None) or {}
        posts = metadata.get("graduation_posts") if isinstance(metadata, dict) else None
        if isinstance(posts, list):
            for post in posts[:3]:
                if not isinstance(post, dict):
                    continue
                post_title = _safe_tool_text(str(post.get("title") or ""), 80)
                post_url = str(post.get("url") or "").strip()
                date = str(post.get("date") or "").strip()
                if post_title and re.match(r"https?://", post_url):
                    suffix = f" ({date})" if date else ""
                    lines.append(f"{post_title}{suffix}: {post_url}")
    if not lines:
        return ""
    deduped = list(dict.fromkeys(lines))[:5]
    return "확인 링크: " + " / ".join(deduped)


def _append_graduation_links(answer: str, tool_result: ToolResult | None) -> str:
    if not (
        _env_bool("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", False)
        or _env_bool("CNU_INCLUDE_GRADUATION_URL_IN_ANSWER", False)
    ):
        return answer
    appendix = _graduation_link_appendix(tool_result)
    if not appendix:
        return answer
    urls = re.findall(r"https?://\S+", appendix)
    if any(url.rstrip(".,)") in answer for url in urls):
        return answer
    return _join_answer_lines([answer, appendix])


def _transport_origin_from_query(query: str | None) -> str:
    text = re.sub(r"\s+", " ", str(query or "")).strip()
    if not text:
        return ""
    target = r"(?:충남대학교|충남대|충대|학교|캠퍼스)"
    patterns = (
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?={target})",
        rf"(.{{1,40}}?)(?:\s*(?:근처|쪽))?에서(?:는|부터)?\s*(?:{target})(?:행|까지|로)?",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        origin = match.group(1).strip(" ,./?~")
        origin = re.sub(r"^(?:오늘|내일|지금|현재|평일|주말|이번 주|이번주)\s+", "", origin).strip()
        if origin:
            return origin
    return ""


def _public_transport_homepage_answer(label_name: str, tool_result: ToolResult, limit: int) -> str:
    item = next((row for row in tool_result.items if getattr(row, "content_kind", None) == "public_transport"), None)
    if item is None:
        return ""
    text = f"{getattr(item, 'snippet', '') or ''} {getattr(item, 'content', '') or ''}"
    origin = _transport_origin_from_query(getattr(tool_result, "query", ""))
    lines = [f"[{label_name}] 충남대학교 홈페이지 교통편 안내 기준 시내버스 정보입니다."]
    if origin and _compact(origin, 80) not in _compact(text, 3000):
        lines.append(f"{origin} 출발 노선은 해당 안내에 직접 명시되어 있지 않아, 충남대 주변 정류소 기준 노선만 안내합니다.")
    lines.append("교내 진입은 48번, 108번을 확인하세요.")
    lines.append("정문 정류소는 101번, 102번, 105번, 106번, 113번, 114번, 115번, 121번, 704번이 안내되어 있습니다.")
    lines.append("서문은 704번, 912번, 동문(농업생명과학대학)은 105번, 115번이 안내되어 있습니다.")
    return _compact(" ".join(lines), limit=limit)


def _is_public_bus_api_result(tool_result: ToolResult | None) -> bool:
    return bool(
        tool_result
        and tool_result.items
        and all(getattr(item, "content_kind", None) == "public_bus_api" for item in tool_result.items)
    )


def _shuttle_status_text(tool_result: ToolResult | None) -> str:
    if not tool_result or not tool_result.items:
        return ""
    for item in tool_result.items:
        if getattr(item, "content_kind", None) != "shuttle_bus":
            continue
        text = f"{getattr(item, 'snippet', '') or ''}\n{getattr(item, 'content', '') or ''}"
        match = re.search(r"\[질문 날짜 운영 여부\]\s*(.+?)(?:\n\s*\n|\[셔틀버스|\Z)", text, flags=re.S)
        if match:
            return _safe_tool_text(match.group(1), 360)
        metadata = getattr(item, "metadata", None) or {}
        if not isinstance(metadata, dict):
            continue
        status = str(metadata.get("operation_status") or "")
        if status == "closed_academic_break":
            return "질문한 날짜는 공식 학사일정상 방학 기간으로 판단되어 셔틀버스가 미운영입니다."
        if status == "closed_weekend":
            return "질문한 날짜는 주말로 판단되어 셔틀버스가 미운영입니다."
        if status == "weekday_service_possible":
            return "질문한 날짜는 공식 운영기준상 학기 중 평일 주간 운영 대상입니다."
    return ""


def _shuttle_stop_hint(tool_result: ToolResult | None) -> str:
    if not tool_result or not tool_result.items:
        return ""
    for item in tool_result.items:
        if getattr(item, "content_kind", None) != "shuttle_bus":
            continue
        metadata = getattr(item, "metadata", None) or {}
        matches = metadata.get("matched_shuttle_stops") if isinstance(metadata, dict) else None
        if isinstance(matches, list) and matches:
            cleaned = [
                {
                    "stop": _safe_tool_text(str(match.get("stop") or ""), 80),
                    "matched": _safe_tool_text(str(match.get("matched") or ""), 80),
                }
                for match in matches
                if isinstance(match, dict) and match.get("stop")
            ]
            if len(cleaned) == 1:
                match = cleaned[0]
                matched = match["matched"] or "질문한 위치"
                return f"질문한 위치({matched})와 가장 가까운 공식 셔틀 정류장은 {match['stop']}입니다."
            if cleaned:
                stops = ", ".join(list(dict.fromkeys(match["stop"] for match in cleaned if match["stop"]))[:3])
                return f"질문한 위치와 비슷한 공식 셔틀 정류장은 {stops}입니다."
        text = f"{getattr(item, 'snippet', '') or ''}\n{getattr(item, 'content', '') or ''}"
        match = re.search(r"\[질문 위치와 가까운 셔틀 정류장\]\s*(.+?)(?:\n\s*\n|\[셔틀버스|\Z)", text, flags=re.S)
        if match:
            return _safe_tool_text(match.group(1), 260)
    return ""


def _with_llm_answer_guidance(
    tool_result: ToolResult | None,
    *,
    label: int,
    query: str,
    guidance: str,
    reason: str,
) -> ToolResult:
    """Attach deterministic guard text as LLM context, not as final answer."""
    guidance_item = ToolResultItem(
        title="답변 생성 지침",
        url="",
        source_title="Campus ChatBot 답변 안전 지침",
        content_kind="llm_answer_guidance",
        snippet=guidance,
        content=guidance,
        score=999.0,
        confidence="high",
        match_type=reason,
        metadata={"guard_reason": reason},
    )
    if tool_result is None:
        return ToolResult(
            tool_name="llm_answer_guidance",
            label=label,
            query=query,
            success=True,
            items=[guidance_item],
            error=None,
            used_cache=False,
            debug_info={"llm_answer_guidance": reason},
        )
    debug_info = dict(tool_result.debug_info or {})
    debug_info["llm_answer_guidance"] = reason
    return ToolResult(
        tool_name=tool_result.tool_name,
        label=tool_result.label,
        query=tool_result.query,
        success=tool_result.success,
        items=[guidance_item, *tool_result.items],
        error=tool_result.error,
        used_cache=tool_result.used_cache,
        debug_info=debug_info,
    )


def _is_template_backend(backend: str | None) -> bool:
    return _env_bool("CNU_ALLOW_TEMPLATE_BACKEND", False) and (backend or "").strip().lower() in {"template", "rule", "rules", "off", "none"}


def _bus_answer_label(label_name: str, tool_result: ToolResult | None) -> str:
    if label_name != LABELS.get(4) or not tool_result or not tool_result.items:
        return label_name
    kinds = {str(getattr(item, "content_kind", "") or "") for item in tool_result.items}
    if kinds & {"public_bus_api", "public_bus_station", "bus_reference_route", "public_transport"}:
        return "시내버스"
    if "shuttle_bus" in kinds:
        return "셔틀버스"
    return label_name


def _shuttle_summary_answer(label_name: str, tool_result: ToolResult | None, limit: int) -> str:
    if not tool_result or not tool_result.success or not tool_result.items:
        return ""
    if not any(getattr(item, "content_kind", None) == "shuttle_bus" for item in tool_result.items):
        return ""
    q = _compact_key(getattr(tool_result, "query", ""))
    wants_time = any(term in q for term in ("시간표", "시간", "첫차", "막차", "운행"))
    wants_route = any(term in q for term in ("노선", "정류장", "정류소", "정거장", "어디서", "어디에서", "타는곳", "타려면", "탑승", "승차", "하차", "근처", "위치"))
    status = _shuttle_status_text(tool_result)
    stop_hint = _shuttle_stop_hint(tool_result)
    if wants_time and wants_route:
        lines = [f"[{label_name}] 공식 셔틀버스 운행 기준, 시간표, 노선/정류장 안내입니다."]
        lines.append(status or "운영 기준은 학기 중 평일 주간이며, 주말·공휴일·방학에는 미운영입니다.")
        if stop_hint:
            lines.append(stop_hint)
        lines.append(
            "시간표는 교내 순환 08:20(월평역 등교), 08:30, 09:30, 09:40, 10:30, 11:30, "
            "13:30, 14:30, 15:30, 16:30, 17:30 기준입니다."
        )
        lines.append(
            "정류장은 정심화국제문화회관, 사회과학대학 입구, 서문, 음악2호관, 공동동물실험센터, 체육관, "
            "예술대학, 도서관, 학생생활관, 농업생명과학대학, 동문주차장 등을 순환합니다."
        )
        lines.append(
            "캠퍼스 순환은 골프연습장, 중앙도서관, 산학연교육연구관, 충남대학교입구 버스정류장, 월평역, 보운캠퍼스 등을 연결합니다."
        )
        return _compact(" ".join(lines), limit=limit)
    if wants_time and not wants_route:
        return _compact(
            f"[{label_name}] 공식 셔틀버스 시간표 기준입니다. "
            + (f"{status} " if status else "")
            + "교내 순환은 대덕캠퍼스 내에서 08:20(월평역 등교), 08:30, 09:30, 09:40, 10:30, 11:30, "
            "13:30, 14:30, 15:30, 16:30, 17:30에 운행합니다. "
            "대덕캠퍼스와 보운캠퍼스 간 캠퍼스 순환은 08:10 골프연습장 출발, 08:50 보운캠퍼스 회차가 안내되어 있습니다. "
            "운영 기준은 학기 중 평일 주간이며, 주말·공휴일·방학에는 미운영입니다.",
            limit=limit,
        )
    if wants_route:
        return _compact(
            f"[{label_name}] 공식 셔틀버스 노선/정류장 기준입니다. "
            + (f"{status} " if status else "")
            + (f"{stop_hint} " if stop_hint else "")
            + "교내 순환은 정심화국제문화회관을 기준으로 사회과학대학 입구, 서문, 음악2호관, 공동동물실험센터, "
            "체육관, 예술대학, 도서관, 학생생활관, 농업생명과학대학, 동문주차장 등을 순환합니다. "
            "캠퍼스 순환은 골프연습장, 중앙도서관, 산학연교육연구관, 충남대학교입구 버스정류장, 월평역, "
            "보운캠퍼스 등을 연결합니다. 운영 기준은 학기 중 평일 주간이며, 주말·공휴일·방학에는 미운영입니다.",
            limit=limit,
        )
    return ""


def _calendar_summary_answer(label_name: str, tool_result: ToolResult | None, limit: int) -> str:
    if not tool_result or not tool_result.success or not tool_result.items:
        return ""
    summary_item = next((item for item in tool_result.items if getattr(item, "content_kind", None) == "calendar_summary"), None)
    if summary_item is None:
        return ""
    q = _compact_key(getattr(tool_result, "query", ""))
    if not any(term in q for term in ("주요일정", "일정정리", "학기중", "학사일정")):
        return ""

    text = _safe_tool_text(
        getattr(summary_item, "content", None) or getattr(summary_item, "snippet", None) or "",
        3600,
    )
    matches = list(re.finditer(r"\d{2}\.\d{2}\([^)]+\)(?:\s*~\s*\d{2}\.\d{2}\([^)]+\))?", text))
    events: list[tuple[str, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        name = re.sub(r"\s+", " ", text[start:end]).strip(" ,")
        if name:
            events.append((match.group(0), name))

    def first_event(predicate) -> tuple[str, str] | None:
        return next(((date, name) for date, name in events if predicate(name)), None)

    selected: list[tuple[str, str]] = []
    predicates = [
        lambda name: "수강신청" in name and "예비" not in name and "확인" not in name and "취소" not in name,
        lambda name: "휴학 및 복학" in name,
        lambda name: "등록금" in name and "납부" in name,
        lambda name: "개강일" in name,
        lambda name: "수강신청 확인 및 변경" in name,
        lambda name: "수강신청 취소" in name,
        lambda name: "정기휴업일 수업결손 보충강의" in name,
        lambda name: "방학" in name,
    ]
    for predicate in predicates:
        hit = first_event(predicate)
        if hit and hit not in selected:
            selected.append(hit)
    if not selected:
        selected = events[:8]
    if not selected:
        return ""

    title = _safe_tool_text(getattr(summary_item, "title", None) or "학사일정", 80)
    bits = [f"{date} {name}" for date, name in selected[:8]]
    return _compact(
        f"[{label_name}] {title} 주요 일정입니다. " + " / ".join(bits) + " 공식 학사일정 기준이며 세부 일정은 변경될 수 있습니다.",
        limit=limit,
    )


def _safe_tool_text(text: str | None, limit: int = 360) -> str:
    """Tool/template answer용 짧은 본문.

    URL과 긴 원문은 sources/meta로 분리하고, 답변 본문에는 핵심 정보만 남긴다.
    """
    return compact_prompt_text(text or "", limit=limit)


def _ensure_terminal_punctuation(text: str) -> str:
    """Keep deterministic/tool answers from ending mid-phrase."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return text
    if not re.search(r"(?:[.!?。！？…]|다\.|요\.|니다\.|세요\.|습니다\.)\s*$", text):
        text += "."
    return text


def _join_answer_lines(lines: list[str]) -> str:
    return _ensure_terminal_punctuation(" ".join(line.strip() for line in lines if line and line.strip()))


def _template_answer(label_name: str, policy: str, action: str, tool_result: ToolResult | None = None) -> str:
    limit = _env_int("CNU_TEMPLATE_MAX_CHARS", 3200)
    answer_label_name = _bus_answer_label(label_name, tool_result)
    if label_name == LABELS.get(0):
        graduation_kind = _graduation_query_kind(getattr(tool_result, "query", "") if tool_result else "")
        if graduation_kind == "certification" and tool_result and tool_result.success and tool_result.items:
            useful_items = [
                item for item in tool_result.items
                if getattr(item, "match_type", None) != "no_exact_match" and getattr(item, "confidence", None) != "low"
                and getattr(item, "content_kind", None) != "llm_answer_guidance"
            ]
            if useful_items:
                lines = [f"[{label_name}] 확인된 졸업시험/졸업논문/졸업인증 관련 공식 근거입니다."]
                lines.extend(_graduation_certification_item_phrase(item) for item in useful_items[:1])
                lines.append("세부 적용 여부는 입학연도와 학과 졸업자가진단 결과에 따라 달라질 수 있습니다.")
                return _compact(" ".join(lines), limit=limit)
        if graduation_kind in {"self_check", "transfer", "transfer_admission", "required_course", "major_depth", "certification"}:
            return _compact(_graduation_common_answer(label_name, graduation_kind), limit=limit)
        if graduation_kind in {"credit", "general"} and not _has_direct_graduation_detail(tool_result) and not _has_curriculum_reference(tool_result):
            return _compact(_graduation_common_answer(label_name, graduation_kind), limit=limit)
        if tool_result and tool_result.success and tool_result.items:
            useful_items = [
                item for item in tool_result.items
                if getattr(item, "match_type", None) != "no_exact_match" and getattr(item, "confidence", None) != "low"
                and getattr(item, "content_kind", None) != "llm_answer_guidance"
            ]
            if useful_items:
                direct_items = [
                    item for item in useful_items
                    if getattr(item, "content_kind", None) == "graduation_detail"
                    or (getattr(item, "metadata", None) or {}).get("parsed_attachment_count")
                ]
                requirement_items = [
                    item for item in useful_items
                    if getattr(item, "content_kind", None) == "graduation_page"
                    and any(term in f"{getattr(item, 'title', '')} {getattr(item, 'url', '')}" for term in ("졸업기준", "졸업요건", "졸업학점", "graduate01", "requirements"))
                ]
                curriculum_items = [
                    item for item in useful_items
                    if getattr(item, "content_kind", None) == "department_curriculum_reference"
                ]
                if requirement_items:
                    detailed_requirement_items = [
                        item for item in requirement_items
                        if not _is_graduation_board_list_item(item)
                    ]
                    board_requirement_items = [
                        item for item in requirement_items
                        if _is_graduation_board_list_item(item)
                    ]
                    if not detailed_requirement_items and direct_items:
                        lines = [f"[{label_name}] 확인된 공식 졸업요건 상세 근거입니다."]
                        lines.extend(_graduation_detail_summary(item) for item in direct_items[:2])
                        if board_requirement_items:
                            lines.append("학과 졸업요건 게시판에서 관련 게시글 목록도 함께 확인되었습니다.")
                        lines.append("입학연도, 전과/편입/복수전공 여부가 다르면 같은 졸업요건 게시판의 해당 조건 자료와 졸업자가진단을 함께 확인해야 합니다.")
                        return _compact(" ".join(lines), limit=limit)
                    lines = [f"[{label_name}] 확인된 공식 학과 졸업기준 근거입니다."]
                    lines.extend(_graduation_item_phrase(item) for item in (detailed_requirement_items or requirement_items)[:2])
                    if direct_items:
                        lines.append("졸업논문/졸업인증 관련 근거도 함께 확인되었습니다.")
                        lines.extend(_graduation_detail_summary(item) for item in direct_items[:1])
                    lines.append("입학연도, 전과/편입/복수전공 여부가 다르면 같은 학과 졸업기준 페이지와 졸업자가진단을 함께 확인해야 합니다.")
                    return _compact(" ".join(lines), limit=limit)
                if direct_items:
                    lines = [f"[{label_name}] 확인된 공식 근거 기준입니다."]
                    lines.extend(_graduation_detail_summary(item) for item in direct_items[:2])
                    if graduation_kind == "credit":
                        lines.append("총 졸업학점은 충남대학교 학사학위과정 130학점 원칙이지만, 학과/입학연도별 표가 있으면 그 자료를 최종 기준으로 확인해야 합니다.")
                    lines.append("입학연도, 전과/편입/복수전공 여부가 다르면 같은 졸업요건 게시판의 해당 조건 자료를 기준으로 확인해야 합니다.")
                    return _compact(" ".join(lines), limit=limit)
                if curriculum_items:
                    lines = [f"[{label_name}] 학과 공개 페이지에서 졸업학점·교양필수·졸업논문/시험을 한 번에 정리한 직접 졸업요건표는 확인되지 않았습니다."]
                    lines.append("다만 학부 교육과정 페이지를 보조 근거로 확인했습니다.")
                    lines.extend(_graduation_item_phrase(item) for item in curriculum_items[:2])
                    lines.append("이 보조 근거만으로 졸업학점이나 필수 기준을 단정하지 않습니다.")
                    return _compact(" ".join(lines), limit=limit)
                lines = [f"[{label_name}] 확인된 관련 근거는 다음과 같습니다."]
                lines.extend(_graduation_item_phrase(item) for item in useful_items[:2])
            else:
                lines = [f"[{label_name}] {GRADUATION_REQUIREMENT_GUIDE}"]
                lines.append("학과별 세부 근거가 부족해 공통 졸업요건 확인 경로를 함께 안내합니다.")
                lines.extend(_graduation_item_phrase(item) for item in tool_result.items[:2])
        elif tool_result and not tool_result.success:
            lines = [f"[{label_name}] {GRADUATION_REQUIREMENT_GUIDE}"]
            lines.append(f"공개 페이지에서 질문과 직접 일치하는 세부 근거는 확인되지 않았습니다. {_human_tool_error(tool_result.error)}")
        else:
            lines = [f"[{label_name}] {GRADUATION_REQUIREMENT_GUIDE}"]
        return _compact(" ".join(lines), limit=limit)
    if (
        label_name == LABELS.get(4)
        and tool_result
        and _is_shuttle_query(getattr(tool_result, "query", ""))
    ):
        q = _compact_key(getattr(tool_result, "query", ""))
        if "예약" in q:
            return _compact(
                f"[{answer_label_name}] 공식 셔틀버스 안내에서 예약 필요 여부는 별도로 확인되지 않았습니다. "
                "확인된 공식 근거는 운행 기준, 시간표, 노선/정류장 안내입니다. "
                "실제 이용 전에는 충남대학교 셔틀버스 안내 페이지의 최신 시간표와 공지를 확인하세요.",
                limit=limit,
            )
        if any(term in q for term in ("요금", "가격", "비용")):
            return _compact(
                f"[{answer_label_name}] 공식 셔틀버스 안내에서 요금 정보는 별도로 확인되지 않았습니다. "
                "확인된 공식 근거는 운행 기준, 시간표, 노선/정류장 안내이므로 요금이나 결제 방식은 최신 공지에서 추가 확인이 필요합니다.",
                limit=limit,
            )
        if "정문" in q:
            return _compact(
                f"[{answer_label_name}] 공식 셔틀버스 노선/정류장 근거에서 정문 정류장은 직접 확인되지 않았습니다. "
                "셔틀은 공식 시간표의 노선/정류장 목록을 기준으로 확인하고, 정문 주변 시내버스는 충남대학교 교통편 안내의 정문 정류소 노선을 참고하세요.",
                limit=limit,
            )
        shuttle_summary = _shuttle_summary_answer(answer_label_name, tool_result, limit)
        if shuttle_summary:
            return shuttle_summary
    if label_name == LABELS.get(4) and tool_result:
        shuttle_summary = _shuttle_summary_answer(answer_label_name, tool_result, limit)
        if shuttle_summary:
            return shuttle_summary
    if (
        label_name == LABELS.get(4)
        and tool_result
        and tool_result.items
        and any(getattr(item, "content_kind", None) == "public_bus_station" for item in tool_result.items)
    ):
        lines = [f"[{answer_label_name}] 확인한 정류소 이름/ID 정보입니다."]
        for item in [row for row in tool_result.items if getattr(row, "content_kind", None) == "public_bus_station"][:2]:
            text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 1200)
            if text:
                lines.append(text)
        if tool_result.error:
            lines.append(f"확인 결과: {_human_tool_error(tool_result.error)}")
        return _compact(" ".join(lines), limit=limit)
    if (
        label_name == LABELS.get(4)
        and tool_result
        and tool_result.items
        and all(getattr(item, "content_kind", None) == "public_bus_api" for item in tool_result.items)
    ):
        if tool_result.success:
            first_metadata = getattr(tool_result.items[0], "metadata", None) or {}
            if isinstance(first_metadata, dict) and first_metadata.get("origin"):
                lines = [f"[{answer_label_name}] 확인한 학교행 버스 도착정보입니다."]
            else:
                lines = [f"[{answer_label_name}] 학교 주변 정류소 도착 예정 버스입니다."]
            for item in tool_result.items[:1]:
                text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 1600)
                if text:
                    lines.append(text)
            return _compact(" ".join(lines), limit=limit)
        lines = [f"[{answer_label_name}] 학교행 버스 도착정보를 확인하지 못했습니다."]
        if tool_result.items:
            item = tool_result.items[0]
            text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 1600)
            lines.append(text or _item_phrase(item))
        if tool_result.error and tool_result.error != "no public bus api items":
            lines.append(f"확인 결과: {_human_tool_error(tool_result.error)}")
        return _compact(" ".join(lines), limit=limit)
    if (
        label_name == LABELS.get(4)
        and tool_result
        and tool_result.success
        and tool_result.items
        and any(
            getattr(item, "content_kind", None) == "public_bus_api"
            and getattr(item, "confidence", None) != "low"
            for item in tool_result.items
        )
    ):
        lines = [f"[{answer_label_name}] 확인한 버스 도착정보입니다."]
        public_items = [
            item for item in tool_result.items
            if getattr(item, "content_kind", None) == "public_bus_api"
            and getattr(item, "confidence", None) != "low"
        ]
        for item in public_items[:2]:
            text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 1600)
            if text:
                lines.append(text)
        return _compact(" ".join(lines), limit=limit)
    if (
        label_name == LABELS.get(4)
        and tool_result
        and tool_result.success
        and tool_result.items
        and any(getattr(item, "content_kind", None) == "bus_reference_route" for item in tool_result.items)
    ):
        lines = [f"[{answer_label_name}] 충남대학교 공식 교통편 참고 안내입니다."]
        for item in [row for row in tool_result.items if getattr(row, "content_kind", None) == "bus_reference_route"][:2]:
            text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 1400)
            if text:
                lines.append(text)
        low_api = next((row for row in tool_result.items if getattr(row, "content_kind", None) == "public_bus_api" and getattr(row, "confidence", None) == "low"), None)
        if low_api is not None:
            text = _safe_tool_text(getattr(low_api, "snippet", None) or getattr(low_api, "content", None) or "", 500)
            lines.append(text or "현재 바로 연결되는 실시간 도착정보는 확인하지 못했습니다.")
        return _compact(" ".join(lines), limit=limit)
    if (
        label_name == LABELS.get(4)
        and tool_result
        and tool_result.success
        and tool_result.items
        and any(getattr(item, "content_kind", None) == "public_transport" for item in tool_result.items)
    ):
        answer = _public_transport_homepage_answer(answer_label_name, tool_result, limit)
        if answer:
            return answer
    if label_name == LABELS.get(2):
        calendar_summary = _calendar_summary_answer(label_name, tool_result, limit)
        if calendar_summary:
            return calendar_summary
    if (
        label_name == LABELS.get(3)
        and tool_result
        and tool_result.items
        and any(getattr(item, "content_kind", None) == "cafeteria_menu_unpublished" for item in tool_result.items)
    ):
        for item in tool_result.items[:1]:
            text = _safe_tool_text(getattr(item, "snippet", None) or getattr(item, "content", None) or "", 700)
            if text:
                return _compact(f"[{label_name}] {text}", limit=limit)
        return _compact(f"[{label_name}] 다음 주 식단은 아직 공식 식단 페이지에 올라오지 않았습니다.", limit=limit)
    if (
        label_name == LABELS.get(1)
        and tool_result
        and tool_result.tool_name == "scholarship_tool"
        and tool_result.items
    ):
        lines = ["[장학금] 충남대학교 Plus 교내장학금 안내 기준입니다."]
        for item in tool_result.items[:2]:
            text = _safe_tool_text(getattr(item, "content", None) or getattr(item, "snippet", None) or "", 1800)
            if text:
                lines.append(text)
        if tool_result.error:
            lines.append(_human_tool_error(tool_result.error))
        return _compact(" ".join(lines), limit=limit)
    if tool_result and not tool_result.success:
        human_error = _human_tool_error(tool_result.error)
        if label_name == LABELS.get(2) and any(getattr(item, "content_kind", None) == "calendar_fallback" for item in tool_result.items):
            return _compact(
                f"[{label_name}] {human_error} 질문한 일정과 다른 학사일정 날짜를 대신 답하지 않습니다. "
                "공식 학사일정 페이지에서 확인이 필요합니다.",
                limit=limit,
            )
        if tool_result.items:
            lines = [f"[{label_name}] 질문과 정확히 일치하는 세부 정보는 확인되지 않았습니다."]
            lines.extend(_item_phrase(item) for item in tool_result.items[:2])
            if tool_result.error:
                lines.append(f"확인 결과: {human_error}")
            return _compact(" ".join(lines), limit=limit)
        if tool_result.error and "최근 1개월" in tool_result.error:
            return _compact(f"[{label_name}] {human_error} 공식 공지 게시판을 다시 확인하거나 검색 범위를 넓혀 확인하세요.", limit=limit)
        if tool_result.error:
            return _compact(f"[{label_name}] 질문과 정확히 일치하는 세부 정보는 확인되지 않았습니다. {human_error} 공식 페이지에서 다시 확인해 주세요.", limit=limit)
    if tool_result and tool_result.success and tool_result.items:
        if tool_result.error and "최근 1개월" in tool_result.error:
            lines = [f"[{label_name}] {_human_tool_error(tool_result.error)}"]
        elif label_name == LABELS.get(1) and tool_result.error:
            lines = [f"[{label_name}] {_human_tool_error(tool_result.error)}"]
        elif tool_result.error and any(term in tool_result.error for term in ("직접 일치", "세부 주제", "공식 학과 홈페이지")):
            lines = [f"[{label_name}] {_human_tool_error(tool_result.error)}"]
        else:
            lines = [f"[{label_name}] 확인된 관련 정보입니다."]
        if label_name == LABELS.get(1):
            lines.extend(_notice_item_phrase(item) for item in tool_result.items[:3])
        else:
            lines.extend(_item_phrase(item) for item in tool_result.items[:3])
        return _compact(" ".join(lines), limit=limit)
    return _compact(
        f"[{label_name}] {policy} {action} "
        f"세부 날짜, 금액, 메뉴, 운행 여부처럼 변동되는 정보는 {UNKNOWN_GUIDE}",
        limit=limit,
    )

def _answer_payload(
    *,
    label: int,
    label_name: str,
    answer: str,
    sources: list[dict[str, str]],
    generator_backend: str,
    model_name: str | None = None,
    fallback_reason: str | None = None,
    tool_result: ToolResult | None = None,
    requested_source_urls: list[str] | None = None,
) -> dict[str, Any]:
    final_answer = _compact(_finalize_answer(answer), limit=_env_int("CNU_ANSWER_MAX_CHARS", 3600))
    if requested_source_urls is not None:
        source_appendix = _source_url_appendix(requested_source_urls)
        final_answer = (
            _compact(f"{final_answer}\n\n{source_appendix}", limit=_env_int("CNU_ANSWER_MAX_CHARS", 3600))
            if source_appendix
            else OFFICIAL_URL_NOT_FOUND
        )
    payload: dict[str, Any] = {
        "label": label,
        "label_name": label_name,
        "answer": final_answer,
        "sources": sources,
        "generator_backend": generator_backend,
    }
    if model_name:
        payload["model_name"] = model_name
    if fallback_reason:
        payload["fallback_reason"] = fallback_reason
    if tool_result is not None:
        payload["tool_used"] = True
        payload["tool_result"] = tool_result.to_dict()
        payload["tool_name"] = tool_result.tool_name
        payload["tool_success"] = tool_result.success
        payload["tool_error"] = tool_result.error
        payload["tool_used_cache"] = tool_result.used_cache
        payload["tool_items"] = [item.to_dict() for item in tool_result.items]
    else:
        payload["tool_used"] = False
    return payload

def generate_answer(
    question: str,
    label: int | None = None,
    *,
    use_rag: bool = True,
    use_llm: bool | None = None,
) -> dict[str, Any]:
    if label is None:
        label = classify(question, load_model(MODEL_PATH_DEFAULT)).label
    label = int(label)
    label_name = LABELS.get(label, "학교 공지사항")
    label_description = LABEL_DESCRIPTIONS.get(label, "")
    classification_rule = CLASSIFICATION_RULES.get(label, "")
    policy = CATEGORY_POLICY.get(label, CATEGORY_POLICY[1])
    action = CATEGORY_ACTION.get(label, CATEGORY_ACTION[1])
    sources = CATEGORY_SOURCES.get(label, CATEGORY_SOURCES[1])
    backend = requested_backend()
    template_backend = _is_template_backend(backend)
    llm_guidance: str | None = None
    llm_guard_reason: str | None = None
    fallback_reason: str | None = None
    tool_result: ToolResult | None = None
    source_url_requested = _asks_for_source_url(question)
    requested_source_urls: list[str] | None = None

    if _looks_like_unsupported_question(question):
        llm_guidance = f"[안내] {UNSUPPORTED_GUIDE}"
        llm_guard_reason = "unsupported_question"
        fallback_reason = "unsupported_question"
        sources = CATEGORY_SOURCES[1]
        tool_result = _with_llm_answer_guidance(
            None,
            label=label,
            query=question,
            guidance=llm_guidance,
            reason=llm_guard_reason,
        )
    else:
        graduation_kind = _graduation_query_kind(question) if label == 0 else None
        if graduation_kind in {
            "general",
            "credit",
            "self_check",
            "transfer",
            "transfer_admission",
            "required_course",
            "major_depth",
            "certification",
        } and not extract_department(question):
            llm_guidance = _graduation_common_answer(label_name, graduation_kind)
            llm_guard_reason = "graduation_direct_guard"
            tool_result = _with_llm_answer_guidance(
                None,
                label=label,
                query=question,
                guidance=llm_guidance,
                reason=llm_guard_reason,
            )
        else:
            tool_result = run_tool_for_question(question, label, use_tools=_tools_requested(use_rag))

    if tool_result and tool_result.items:
        tool_sources = [
            {"title": item.title or item.source_title or "도구 결과", "url": item.url}
            for item in tool_result.items
            if item.url
        ]
        # Tool sources first, static category sources as fallback.
        seen_urls = set()
        merged_sources = []
        for source in tool_sources + sources:
            url = source.get("url", "")
            if url in seen_urls:
                continue
            seen_urls.add(url)
            merged_sources.append(source)
        sources = merged_sources

    if source_url_requested:
        tool_source_urls = _source_urls_from_tool_result(tool_result)
        requested_source_urls = tool_source_urls or (
            [] if fallback_reason == "unsupported_question" else _source_urls_from_sources(sources)
        )
        if not requested_source_urls:
            return _answer_payload(
                label=label,
                label_name=label_name,
                answer=OFFICIAL_URL_NOT_FOUND,
                sources=[],
                generator_backend="source_url_guard",
                fallback_reason="source_url_not_found",
                tool_result=tool_result,
                requested_source_urls=[],
            )

    # `use_rag` is kept for compatibility with older wrappers. If
    # CNU_ENABLE_TOOLS is explicitly set, that environment value wins.
    _ = use_rag

    # Tool/template guard results are evidence for the generator, not a final
    # answer replacement. User-facing answers are produced by Qwen3.5 9B Q6_K
    # GGUF through llama.cpp.
    if label == 0 and _should_force_graduation_template(question, tool_result):
        llm_guidance = _template_answer(label_name, policy, action, tool_result)
        llm_guard_reason = "graduation_guard"
        tool_result = _with_llm_answer_guidance(
            tool_result,
            label=label,
            query=question,
            guidance=llm_guidance,
            reason=llm_guard_reason,
        )

    elif _should_force_strict_tool_template(label, tool_result):
        llm_guidance = _template_answer(label_name, policy, action, tool_result)
        llm_guard_reason = "strict_tool_guard"
        tool_result = _with_llm_answer_guidance(
            tool_result,
            label=label,
            query=question,
            guidance=llm_guidance,
            reason=llm_guard_reason,
        )

    # Public bus arrival API results are already short, volatile live values.
    # Keep the deterministic summary as LLM guidance so the final response still
    # goes through the selected model without losing precision.
    elif label == 4 and _is_public_bus_api_result(tool_result):
        llm_guidance = _template_answer(label_name, policy, action, tool_result)
        llm_guard_reason = "public_bus_api_guard"
        tool_result = _with_llm_answer_guidance(
            tool_result,
            label=label,
            query=question,
            guidance=llm_guidance,
            reason=llm_guard_reason,
        )

    elif label == 4 and _should_force_bus_template(question, tool_result):
        llm_guidance = _template_answer(label_name, policy, action, tool_result)
        llm_guard_reason = "bus_guard"
        tool_result = _with_llm_answer_guidance(
            tool_result,
            label=label,
            query=question,
            guidance=llm_guidance,
            reason=llm_guard_reason,
        )

    if template_backend:
        answer = llm_guidance or _template_answer(label_name, policy, action, tool_result)
        if label == 0:
            answer = _append_graduation_links(answer, tool_result)
        return _answer_payload(
            label=label,
            label_name=label_name,
            answer=answer,
            sources=sources,
            generator_backend="template_explicit",
            fallback_reason=fallback_reason,
            tool_result=tool_result,
            requested_source_urls=requested_source_urls,
        )

    try:
        answer = generate_llama_cpp_answer(
            question=question,
            label=label,
            label_name=label_name,
            label_description=label_description,
            classification_rule=classification_rule,
            action=action,
            sources=sources,
            tool_result=tool_result,
        )
        if not str(answer).strip():
            raise RuntimeError("llama.cpp returned empty response after post-processing")
        if label == 0:
            answer = _append_graduation_links(answer, tool_result)
        return _answer_payload(
            label=label,
            label_name=label_name,
            answer=answer,
            sources=sources,
            generator_backend="llama_cpp_gguf",
            model_name=get_llama_cpp_generator().model_name,
            fallback_reason=fallback_reason,
            tool_result=tool_result,
            requested_source_urls=requested_source_urls,
        )
    except Exception as exc:
        if not _env_bool("CNU_LLM_FALLBACK_ON_FAILURE", False):
            raise
        fallback = _template_answer(label_name, policy, action, tool_result)
        return _answer_payload(
            label=label,
            label_name=label_name,
            answer=fallback,
            sources=sources,
            generator_backend="template_fallback",
            model_name=os.getenv("CNU_GGUF_MODEL_PATH", DEFAULT_GGUF_MODEL_PATH),
            fallback_reason=str(exc),
            tool_result=tool_result,
            requested_source_urls=requested_source_urls,
        )

    answer = _template_answer(label_name, policy, action, tool_result)
    if label == 0:
        answer = _append_graduation_links(answer, tool_result)
    return _answer_payload(
        label=label,
        label_name=label_name,
        answer=answer,
        sources=sources,
        generator_backend="template",
        tool_result=tool_result,
        requested_source_urls=requested_source_urls,
    )

def load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("data", "questions", "items", "rows"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(f"JSON은 list 형식이어야 합니다: {path}")
    return [r for r in data if isinstance(r, dict)]


def save_json(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _progress_print(message: str) -> None:
    try:
        print(message, flush=True)
    except BrokenPipeError:
        # Progress output must never break JSON generation when stdout is piped.
        return


def run_chat_file(
    input_path: Path,
    output_path: Path,
    *,
    include_meta: bool = False,
    use_llm: bool | None = None,
) -> list[dict[str, Any]]:
    rows = load_json(input_path)
    train_if_requested(ROOT / "data" / "train.json", MODEL_PATH_DEFAULT, force=False)
    model = load_model(MODEL_PATH_DEFAULT)
    outputs: list[dict[str, Any]] = []
    total = len(rows)
    show_progress = os.getenv("CNU_CHAT_PROGRESS", "1").strip().lower() not in {"0", "false", "no", "off"}
    for idx, row in enumerate(rows, start=1):
        user = row_question(row)
        if not user:
            if show_progress:
                _progress_print(f"[chatbot] {idx}/{total} skipped empty question")
            continue
        pred = classify(user, model)
        if show_progress:
            _progress_print(f"[chatbot] {idx}/{total} label={pred.label}({pred.label_name}) question={user[:60]}")
        result = generate_answer(user, pred.label, use_llm=use_llm)
        item: dict[str, Any] = {"user": user, "model": result["answer"]}
        if include_meta:
            item.update(
                {
                    "label": result["label"],
                    "label_name": result["label_name"],
                    "sources": result["sources"],
                    "generator_backend": result.get("generator_backend"),
                    "model_name": result.get("model_name"),
                    "fallback_reason": result.get("fallback_reason"),
                    "tool_used": result.get("tool_used"),
                    "tool_name": result.get("tool_name"),
                    "tool_success": result.get("tool_success"),
                    "tool_error": result.get("tool_error"),
                    "tool_items": result.get("tool_items"),
                }
            )
        outputs.append(item)
    save_json(outputs, output_path)
    print(f"[chatbot] wrote {output_path} ({len(outputs)} rows)")
    return outputs


def answer(user: str) -> str:
    return generate_answer(user, use_rag=True)["answer"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CNU Campus ChatBot responses")
    parser.add_argument("--input", default="data/test_chat.json")
    parser.add_argument("--output", default="outputs/chat_output.json")
    parser.add_argument("--realtime-input", default=None)
    parser.add_argument("--realtime-output", default="outputs/realtime_output.json")
    parser.add_argument("--meta", action="store_true")
    parser.add_argument(
        "--backend",
        choices=["auto", "qwen", "qwen3", "llm", "llama_cpp", "llama-cpp", "llama", "gguf"],
        default=None,
        help="Answer generator backend. Default and qwen aliases use Qwen3.5 9B Q6_K GGUF via llama.cpp.",
    )
    args = parser.parse_args()
    if args.backend:
        os.environ["CNU_CHAT_BACKEND"] = args.backend
    in_path = ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input)
    out_path = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    try:
        use_llm = None
        run_chat_file(in_path, out_path, include_meta=args.meta, use_llm=use_llm)
        if args.realtime_input:
            realtime_in = ROOT / args.realtime_input if not Path(args.realtime_input).is_absolute() else Path(args.realtime_input)
            realtime_out = ROOT / args.realtime_output if not Path(args.realtime_output).is_absolute() else Path(args.realtime_output)
            if realtime_in.exists():
                run_chat_file(realtime_in, realtime_out, include_meta=args.meta, use_llm=use_llm)
            else:
                print(f"[chatbot] skip realtime: {realtime_in} 없음")
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print("data/test_chat.json 파일을 준비한 뒤 다시 실행하세요.", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
