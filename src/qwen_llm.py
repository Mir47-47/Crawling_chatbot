from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

DEFAULT_MODEL_ID = "unsloth/Qwen3.5-9B-GGUF"


@dataclass(frozen=True)
class QwenConfig:
    model_id: str = DEFAULT_MODEL_ID
    load_4bit: bool = True
    max_new_tokens: int = 768
    temperature: float = 0.0
    top_p: float = 0.9
    repetition_penalty: float = 1.08
    device_map: str = "auto"
    trust_remote_code: bool = True
    disable_thinking: bool = True


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return int(value)


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return float(value)


def load_config() -> QwenConfig:
    return QwenConfig(
        model_id=os.getenv("CNU_LLM_MODEL", DEFAULT_MODEL_ID),
        load_4bit=_env_bool("CNU_LLM_4BIT", True),
        max_new_tokens=_env_int("CNU_MAX_NEW_TOKENS", 768),
        temperature=_env_float("CNU_TEMPERATURE", 0.0),
        top_p=_env_float("CNU_TOP_P", 0.9),
        repetition_penalty=_env_float("CNU_REPETITION_PENALTY", 1.08),
        device_map=os.getenv("CNU_DEVICE_MAP", "auto"),
        trust_remote_code=_env_bool("CNU_TRUST_REMOTE_CODE", True),
        disable_thinking=_env_bool("CNU_DISABLE_THINKING", True),
    )


def requested_backend() -> str:
    backend = os.getenv("CNU_CHAT_BACKEND", "llama_cpp").strip().lower()
    if backend in {"qwen", "qwen3", "llm", "auto"}:
        return "llama_cpp"
    return backend


def should_use_qwen() -> bool:
    return False


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think[^>]*>.*?(?:</think>|$)", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"^\s*(assistant|답변)\s*[:：]\s*", "", text.strip(), flags=re.IGNORECASE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _trim_dangling_tail(text: str) -> str:
    """Remove clearly incomplete URL/markdown tails from generated answers."""
    text = (text or "").strip()
    # Markdown link opened but not closed: "자세한 내용은 [이곳](https://..."
    text = re.sub(r"\s*(?:자세한\s*내용은\s*)?\[[^\]]{0,80}\]\(https?://[^\s)]*$", "", text)
    # Bare URL that ended in a query fragment because generation stopped.
    text = re.sub(r"\s*https?://[^\s)]*(?:[?&=]|search|GotoPage=|20\d{2}-\d{1,2})$", "", text)
    text = re.sub(r"\s*(?:자세한\s*내용은|출처는)\s*(?:공식\s*)?(?:링크|URL|이곳)?\s*$", "", text)
    text = re.sub(r"[,·/\s]+$", "", text).strip()
    return text


def _strip_urls_from_answer(text: str) -> str:
    """Keep answer body submission-safe by removing URLs/Markdown links.

    Source URLs are returned in the JSON `sources`/meta fields. Letting the LLM
    see and repeat raw URLs has been the main cause of long, broken answers.
    """
    if os.getenv("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return text
    text = re.sub(r"\[([^\]]{1,120})\]\(https?://[^\s)]+\)", r"\1", text or "")
    text = re.sub(r"https?://[^\s)]+", "", text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return text


def _strip_source_appendix(text: str) -> str:
    """Remove generated source/link appendices from the answer body.

    The UI and meta output carry sources separately. In the plain `model`
    string, generated "확인 링크:" tails often become malformed after URL
    stripping, so keep the answer itself focused on the information.
    """
    if os.getenv("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", "0").strip().lower() in {"1", "true", "yes", "on"}:
        return text
    text = re.sub(r"\s*(?:확인\s*링크|출처\s*링크|참고\s*링크|source\s*url|url)\s*[:：]\s*.*$", "", text or "", flags=re.I)
    return text.strip()


def _has_short_fragment_tail(text: str) -> bool:
    tail = (text or "").strip()
    match = re.search(r"(?:^|\s)([가-힣]{1,4})\.\s*$", tail)
    if not match or re.search(r"(?:다|요)\.\s*$", tail):
        return False
    fragment = match.group(1)
    if fragment in {
        "없음", "가능", "불가", "필요", "운영", "미운영",
        "정류장", "정류소", "게시글", "공지", "학사일정", "식단",
    }:
        return False
    return len(tail[: match.start()].strip()) >= 20


def _looks_truncated_answer(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if _has_short_fragment_tail(t):
        return True
    if re.search(r"\[[^\]]{0,80}\]\(https?://[^\s)]*$", t):
        return True
    if re.search(r"https?://[^\s)]*(?:[?&=]|search|GotoPage=|20\d{2}-\d{1,2})$", t):
        return True
    if re.search(r"(,|\(|\[|\{|/|\b[0-9]{2,4},|약|정식\(\d+|\d+원?\(|은|는|이|가|을|를|에|에서|으로|와|과|및|또는|학기 중 평일)\s*$", t):
        return True
    if re.search(r"(납부\s*기간\s*및\s*고지|기간\s*및|조건\s*및|일정\s*및|내용\s*및|확인\s*및)\s*$", t):
        return True
    # Open parenthesis / bracket not closed near the end.
    tail = t[-80:]
    if tail.count("(") > tail.count(")") or tail.count("[") > tail.count("]"):
        return True
    return False


def _has_dangling_noun_phrase(text: str) -> bool:
    return bool(re.search(r"(납부\s*기간\s*및\s*고지|기간\s*및|조건\s*및|일정\s*및|내용\s*및|확인\s*및|고지|안내|확인)\s*$", (text or "").strip()))


def _drop_incomplete_last_sentence(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return text
    if _has_short_fragment_tail(text):
        end_positions = [m.end() for m in re.finditer(r"(?:다\.|요\.|니다\.|세요\.|습니다\.|[!?。！？])", text[:-2])]
        if end_positions:
            return text[: end_positions[-1]].strip()
        for sep in [". ", " - ", " · ", ";", ":", ","]:
            pos = text[:-2].rfind(sep)
            if pos >= 20:
                return text[:pos].strip()
    if not _looks_truncated_answer(text):
        return text
    # Split after common Korean/English sentence endings. If the final segment
    # looks incomplete, keep only completed earlier sentences.
    complete_sentence_re = re.compile(r".*?(?:다\.|요\.|니다\.|세요\.|습니다\.|[!?。！？])(?:\s+|$)")
    matches = list(complete_sentence_re.finditer(text))
    if matches:
        kept = " ".join(m.group(0).strip() for m in matches).strip()
        if len(kept) >= 20:
            return kept
    # If there was no completed sentence boundary, remove the dangling phrase
    # after the last obvious separator.
    for sep in [" - ", " · ", ";", ":", ","]:
        pos = text.rfind(sep)
        if pos >= 30:
            return text[:pos].strip()
    return text


_TERMINAL_RE = re.compile(r"(?:[.!?。！？…]|다\.|요\.|니다\.|세요\.|습니다\.)\s*$")


def _ensure_complete_terminal(text: str) -> str:
    """Make the saved answer end with a complete sentence marker.

    llama.cpp/Qwen sometimes stops after a noun phrase such as "납부 기간 및
    고지".  That is not a tool failure, but it makes the JSON answer look
    truncated.  Add a conservative closing sentence instead of leaving a broken
    tail in the submitted result.
    """
    text = (text or "").strip()
    if re.search(r"기준으로\s*하며\.?\s*$", text):
        text = re.sub(r"기준으로\s*하며\.?\s*$", "기준으로 합니다", text)
    elif re.search(r"하며\.?\s*$", text):
        text = re.sub(r"하며\.?\s*$", "합니다", text)
    elif re.search(r"이며\.?\s*$", text):
        text = re.sub(r"이며\.?\s*$", "입니다", text)
    elif re.search(r"에\s*따라\.?\s*$", text):
        text = re.sub(r"\.?\s*$", " 달라질 수 있습니다", text)
    if not text or _TERMINAL_RE.search(text):
        return text
    if re.search(r"(납부\s*기간\s*및\s*고지|기간\s*및|조건\s*및|일정\s*및|내용\s*및|확인\s*및|고지|안내|확인)\s*$", text):
        return text + " 관련 세부 내용은 공식 공지 원문에서 확인하세요."
    return text + "."


def _finalize_answer(text: str) -> str:
    raw = _strip_thinking(text)
    raw = _strip_urls_from_answer(raw)
    raw = _strip_source_appendix(raw)
    raw = re.sub(r"\s*최근\s*1개월[^.。!?]*없(?:습니다|다)[^.。!?]*", lambda m: "" if re.search(r"-\s*|\d{4}[-.]\d{1,2}[-.]\d{1,2}", raw[: m.start()]) else m.group(0), raw)
    was_truncated = _looks_truncated_answer(raw)
    dangling_noun_phrase = _has_dangling_noun_phrase(raw)
    text = _trim_dangling_tail(raw)
    # Remove an incomplete final sentence if it is short and lacks a valid ending.
    if _looks_truncated_answer(text) and not dangling_noun_phrase:
        text = _drop_incomplete_last_sentence(text)
    if (was_truncated or _looks_truncated_answer(text)) and not dangling_noun_phrase:
        text = _trim_dangling_tail(text)
        if not text:
            return "공식 출처에서 최신 내용을 확인하세요."
        text = _ensure_complete_terminal(text)
        if not re.search(r"(다|요|니다|세요|습니다|함|음|[.!?。！？…])\s*$", text):
            text += "."
        text += " 공식 출처에서 최신 내용을 확인하세요."
    return _ensure_complete_terminal(re.sub(r"\s+", " ", text).strip())


def finalize_answer_text(text: str) -> str:
    return _finalize_answer(text)


def build_messages(
    *,
    question: str,
    label: int,
    label_name: str,
    label_description: str,
    classification_rule: str,
    action: str,
    sources: list[dict[str, str]] | None = None,
    tool_result: Any | None = None,
) -> list[dict[str, str]]:
    try:
        from src.query_time import WEEKDAYS, seoul_now

        now = seoul_now()
        today_text = f"{now:%Y-%m-%d}({WEEKDAYS[now.weekday()]})"
    except Exception:
        today_text = "런타임 현재일"
    source_lines = []
    expose_url = os.getenv("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", "0").strip().lower() in {"1", "true", "yes", "on"}
    for source in (sources or [])[:3]:
        title = source.get("title", "공식 출처")
        url = source.get("url", "")
        source_lines.append(f"- {title}: {url}" if expose_url and url else f"- {title}")
    source_text = "\n".join(source_lines) if source_lines else "- 제공된 공식 출처 없음"
    tool_text = _format_tool_result(tool_result)

    system = (
        "너는 충남대학교 재학생을 위한 Campus ChatBot이다. "
        "질문은 이미 5개 유형 중 하나로 분류되어 제공된다. "
        "도구 결과가 있으면 반드시 도구 결과를 우선 근거로 답한다. "
        "도구 결과는 최종 답변 원문이 아니라 공식 근거 자료이므로, 그대로 복사하지 말고 질문에 맞게 요약·재구성한다. "
        "content_kind=llm_answer_guidance 항목이 있으면 정확성 보호를 위한 답변 초안/제약으로 반드시 반영하되, 해당 내부 이름은 답변에 쓰지 않는다. "
        "fallback corpus, cache, snapshot, tool_result, 크롤링, 도구 같은 내부 구현명은 사용자 답변에 쓰지 않는다. "
        "[정확성 규칙] tool_result에 없는 구체적인 날짜, 메뉴, 운행 여부, 공지 내용은 절대 지어내지 않는다. "
        "질문의 핵심 대상과 tool_result의 핵심 대상이 다르면 관련 결과가 없다고 답한다. "
        "학과명이 질문에 있으면 해당 학과 직접 결과를 우선하고, 학교 전체 공지는 학교 전체 공지라고 말한다. "
        "공지사항 질문은 제목, 등록일, 출처를 중심으로 답한다. 신청기간, 모집기간, 지원금, 지원자격은 tool_result 본문에 명확히 있는 값만 그대로 말하고, 불확실하면 덧붙이지 않는다. "
        "학사일정 질문에서는 질문한 event와 다른 event의 날짜를 대신 답하지 않는다. "
        "버스 질문에서는 질문한 지역/정류장/노선이 결과에 없으면 내부 순환버스 정보를 대신 답하지 않는다. "
        "버스 질문에서 match_type=date_operation_closed 또는 operation_status=closed_weekend이면 해당 날짜에는 셔틀버스가 미운영이라고 먼저 답하고, 시간표를 해당 날짜 운행 시간처럼 말하지 않는다. "
        "버스 질문에서 content_kind=public_bus_api이면 도구가 이미 조회한 시내버스 도착정보로 보고, 셔틀버스 운행 시간표와 섞어서 말하지 않는다. "
        "content_kind=public_bus_api인 학교행 버스 질문은 노선번호와 학교 주변 정류소 도착 예정 시각만 간단히 답하고, 승차 경로·정적 교통 안내·셔틀버스 시간표는 붙이지 않는다. "
        "content_kind=public_bus_api의 confidence=low 또는 match_type이 api_error/api_no_result/public_bus_api_origin_*_empty이면 조회 시각과 함께 실시간 도착정보를 현재 확인하지 못했다고만 답하고, 첫차·막차·셔틀 시간표·정적 노선 정보를 대신 붙이지 않는다. "
        "content_kind=public_bus_station이면 정류소명과 정류장 ID만 답하고 셔틀 정류장/셔틀 시간표로 바꾸지 않는다. "
        "대중교통/시내버스 질문에서 bus_reference_route와 public_bus_api가 함께 있으면 경로 안내와 함께 public_bus_api의 버스 도착 예정 시각 또는 도착정보 확인 실패 사실을 반드시 포함한다. "
        "버스 답변에서 사용자에게 공공데이터포털 API로 확인하라고 안내하지 말고, tool_result의 확인된 도착정보 또는 확인 실패 사실을 직접 답한다. "
        "버스 질문에 content_kind=llm_answer_guidance가 있으면 그 안의 운행 여부, 시간표, 노선/정류장, 가까운 정류장 안내 중 사용자가 요구한 항목을 누락하지 말고 모두 반영한다. "
        "셔틀버스 방학 여부는 tool_result의 [질문 날짜 운영 여부] 또는 operation_status만 따르고, 모델이 임의로 방학 기간을 추론하지 않는다. "
        "식단 질문에서는 질문한 날짜/식당/식사 종류가 결과에 없으면 다른 날짜나 다른 식당 메뉴를 대신 답하지 않는다. "
        "식단 질문에서 content_kind=cafeteria_menu_unpublished이면 다음 주 식단이 아직 올라오지 않았다고 답하고, 운영안함이나 휴무로 표현하지 않는다. "
        "식단 질문에서 content_kind=cafeteria_static_menu이면 날짜별 식단표가 아니라 제1학생회관 상시 메뉴/가격 근거로 보고, 질문한 코너 또는 전체 메뉴를 그 근거 안에서만 답한다. "
        "식당 운영 관련 질문에서 content_kind=cafeteria_hours가 있으면 운영 여부와 운영시간을 반드시 먼저 답한다. match_type=closed_weekend 또는 closed_holiday이면 해당일은 학생회관 식당이 운영하지 않는다고 먼저 답하고, 평일 시간표를 해당 날짜의 운영시간처럼 말하지 않는다. cafeteria_static_menu가 함께 있으면 주요 메뉴를 짧게 덧붙일 수 있다. 메뉴가 없다는 cafeteria_hours 결과이면 운영안함으로 답한다. "
        "졸업요건 질문에서는 구체 학점 수를 근거 없이 만들지 말고, 졸업학점, 전공필수/전공선택, 교양필수/교양선택, 학과별 논문·시험·작품·비교과, 영어능력인정/졸업인증, 졸업자가진단 항목을 먼저 안내한다. "
        "졸업요건 질문에서 content_kind=department_curriculum_reference이면 직접 졸업요건표가 아니라 학과 교육과정 참고 근거라고 말하고, 졸업학점·교양필수·졸업시험/논문 기준을 단정하지 않는다. "
        "오늘/내일/이번 주/다음 주 날짜는 tool_result의 date/target_date가 이미 확정한 값이므로 절대 다시 계산하지 않는다. "
        f"오늘 기준일은 {today_text}이다. 신청기간, 모집기간, 근무기간의 종료일이 오늘보다 지난 경우 진행 중이라고 말하지 말고 원문 기간만 안내한다. "
        "답변 날짜는 tool_result.date 또는 target_date와 동일해야 하며 다른 날짜를 새로 만들면 오답이다. "
        "운영시간 질문에 메뉴만 답하지 않고, 가격 질문에 가격이 없으면 확인되지 않았다고 답한다. "
        "confidence=low 또는 match_type=no_exact_match이면 구체 정보를 단정하지 않는다. "
        "졸업요건 질문에서 graduation_detail, 첨부파일 추출 내용, confidence=high 근거가 있으면 그 근거의 학점·필수과목·비교과·영어/졸업논문 기준을 먼저 직접 요약하고, '학과 규정에 따라 다르다' 또는 '공식 문서를 참고하라'는 말만 반복하지 않는다. "
        "졸업요건 답변에서 확인 링크, 출처 링크, URL 라벨을 임의로 만들지 않는다. "
        "도구 결과 error에 '최근 1개월'이 있어도 items가 있으면 최근 1개월 조건에는 없거나 제한이 있었다고 밝힌 뒤, items의 제목·등록일·출처를 확인 가능한 최신/관련 공지로 요약한다. "
        "도구 결과가 실패했고 items가 비어 있으며 error에 '최근 1개월'이 있으면 최근 1개월 공지에는 없다고 명확히 답한다. "
        "그 외 도구 결과가 비어 있거나 실패했으면 공식 문서 확인이 필요하다고 안내한다. "
        "첨부파일 추출 내용이 있으면 첨부파일 기준이라고 표현할 수 있다. "
        "답변은 2~5문장으로 간결하게 작성한다. "
        "본문에 URL이나 Markdown 링크를 쓰지 않는다. 출처 URL은 별도 sources/meta에서 제공된다. "
        "답변이 목록·URL·조사 중간에서 끝나지 않도록 완결된 문장으로 끝낸다. "
        "답변에 <think> 또는 사고 과정을 쓰지 않는다."
    )
    if os.getenv("CNU_INCLUDE_SOURCE_URL_IN_ANSWER", "0").strip().lower() in {"1", "true", "yes", "on"}:
        system += " 사용자가 URL을 명시적으로 요구한 경우에만 완전한 공식 URL 하나를 마지막에 포함한다."
    else:
        system += " 본문에는 URL/Markdown 링크를 절대 쓰지 않는다. 출처는 별도 sources/meta에 제공된다."

    user = f"""사용자 질문:
{question}

분류 결과:
- label: {label}
- label_name: {label_name}
- label_description: {label_description}
- classification_rule: {classification_rule}
- today: {today_text}

응답 정책:
{action}

공식 출처 후보:
{source_text}

[공식 근거 자료]
{tool_text}

위 정보만 사용해서 학생이 바로 이해할 수 있게 답변해라."""
    user += "\n/no_think\n사고 과정 없이 최종 답변만 출력해라."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _format_tool_result(tool_result: Any | None, max_items: int = 3, max_chars: int = 3200) -> str:
    try:
        from src.tools.common import compact_tool_context

        data = tool_result.to_dict() if hasattr(tool_result, "to_dict") else tool_result
        tool_name = str(data.get("tool_name") or "") if isinstance(data, dict) else ""
        query = str(data.get("query") or "") if isinstance(data, dict) else ""
        item_kinds = {
            str(item.get("content_kind") or "")
            for item in (data.get("items") or [])
            if isinstance(item, dict)
        } if isinstance(data, dict) else set()
        wants_bus_route = tool_name == "bus_tool" and any(
            token in query for token in ("정류장", "정류소", "노선", "타는곳", "타는 장소", "승강장", "어디서", "어디에서")
        )

        snippet_chars = _env_int("CNU_TOOL_SNIPPET_CHARS", 900)
        content_chars = _env_int("CNU_TOOL_CONTENT_CHARS", 700)
        if wants_bus_route:
            content_chars = max(content_chars, 1200)
            max_chars = max(max_chars, 4200)
        if tool_name == "graduation_tool":
            max_items = min(max_items, _env_int("CNU_GRADUATION_LLM_MAX_ITEMS", 2))
            snippet_chars = max(snippet_chars, 1000)
            content_chars = max(content_chars, 1200)
            max_chars = max(max_chars, 4200)
        if tool_name == "scholarship_tool":
            snippet_chars = max(snippet_chars, 1000)
            content_chars = max(content_chars, 1800)
            max_chars = max(max_chars, 4600)
        if tool_name == "menu_tool" and "cafeteria_static_menu" in item_kinds:
            snippet_chars = max(snippet_chars, 1800)
            content_chars = max(content_chars, 3600)
            max_chars = max(max_chars, 5400)
        if tool_name == "menu_tool" and "cafeteria_hours" in item_kinds:
            snippet_chars = max(snippet_chars, 1000)
            content_chars = max(content_chars, 1200)
            max_chars = max(max_chars, 3600)
        max_chars = _env_int("CNU_TOOL_CONTEXT_MAX_CHARS", max_chars)
        text = compact_tool_context(
            tool_result,
            max_items=max_items,
            max_content_chars=content_chars,
            max_snippet_chars=snippet_chars,
        )
        text = (
            text.replace("tool_name: fallback_corpus", "context_source: 저장된 공식 근거 자료")
            .replace("error: 실시간 크롤링 대신 fallback corpus에서 검색했습니다.", "note: 저장된 공식 근거 자료에서 검색했습니다.")
            .replace("filter_reason: fallback corpus result", "filter_reason: 공식 근거 검색 결과")
            .replace("fallback corpus", "저장된 공식 근거 자료")
        )
        return text[:max_chars]
    except Exception:
        if tool_result is None:
            return "tool_result 없음"
        if hasattr(tool_result, "to_dict"):
            data = tool_result.to_dict()
        elif isinstance(tool_result, dict):
            data = tool_result
        else:
            return f"tool_result 형식 오류: {type(tool_result).__name__}"
        return str(data)[:max_chars]


class QwenGenerator:
    def __init__(self, config: QwenConfig | None = None) -> None:
        self.config = config or load_config()
        self._tokenizer: Any | None = None
        self._model: Any | None = None

    @property
    def model_name(self) -> str:
        return self.config.model_id

    def load(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        if _env_bool("CNU_LLM_DRY_RUN", False):
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict[str, Any] = {
            "device_map": self.config.device_map,
            "trust_remote_code": self.config.trust_remote_code,
        }
        if self.config.load_4bit:
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as exc:
                raise RuntimeError("4-bit quantization requires transformers BitsAndBytesConfig and bitsandbytes") from exc
        else:
            kwargs["torch_dtype"] = torch.float16

        tokenizer = AutoTokenizer.from_pretrained(self.config.model_id, trust_remote_code=self.config.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(self.config.model_id, **kwargs)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        self._tokenizer = tokenizer
        self._model = model

    def _apply_chat_template(self, messages: list[dict[str, str]]):
        assert self._tokenizer is not None
        tokenizer = self._tokenizer
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=not self.config.disable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")

    def generate(self, messages: list[dict[str, str]]) -> str:
        if _env_bool("CNU_LLM_DRY_RUN", False):
            label_line = next((line for line in messages[-1]["content"].splitlines() if line.startswith("- label_name:")), "")
            return f"[DRY-RUN Qwen3.5 9B Q6_K GGUF] {label_line.replace('- label_name:', '').strip()} 유형 질문으로 분류되었습니다. 실제 답변은 CNU_LLM_DRY_RUN=0에서 llama.cpp GGUF 모델로 생성됩니다."

        self.load()
        assert self._model is not None and self._tokenizer is not None
        model = self._model
        tokenizer = self._tokenizer

        device = getattr(model, "device", None)
        if device is None:
            device = next(model.parameters()).device
        input_ids = self._apply_chat_template(messages).to(device)
        input_len = input_ids.shape[-1]
        do_sample = self.config.temperature > 0
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": self.config.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": self.config.repetition_penalty,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        }
        if do_sample:
            generate_kwargs.update({"temperature": self.config.temperature, "top_p": self.config.top_p})

        outputs = model.generate(input_ids, **generate_kwargs)
        new_tokens = outputs[0][input_len:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        return _finalize_answer(text)


_GENERATOR: QwenGenerator | None = None


def get_generator() -> QwenGenerator:
    global _GENERATOR
    if _GENERATOR is None:
        _GENERATOR = QwenGenerator()
    return _GENERATOR


def generate_qwen_answer(**kwargs: Any) -> str:
    raise RuntimeError("Transformers Qwen backend is disabled; use Qwen3.5 9B Q6_K GGUF via llama.cpp.")
