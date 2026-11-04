from __future__ import annotations

import argparse
import inspect
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.campus_chatbot import generate_answer
from src.classifier import MODEL_PATH_DEFAULT, classify, load_model

# UI는 과제 데모에서 실시간 tool 결과를 보여주는 것이 목적이므로 기본 활성화.
# 예전 빠른 화면 확인 명령(CNU_ENABLE_TOOLS=0 ...)이 셸에 남아 있으면
# 공지/졸업요건 크롤링이 꺼져 보인다. UI에서 도구를 끄고 싶을 때만
# CNU_UI_ENABLE_TOOLS=0을 명시한다.
os.environ["CNU_ENABLE_TOOLS"] = os.getenv("CNU_UI_ENABLE_TOOLS", "1")
os.environ["CNU_ENABLE_FALLBACK_CORPUS"] = os.getenv("CNU_ENABLE_FALLBACK_CORPUS", "1")
os.environ["CNU_PREFER_FALLBACK_CORPUS"] = os.getenv("CNU_PREFER_FALLBACK_CORPUS", "0")
os.environ["CNU_PREFER_CRAWL_SNAPSHOT"] = os.getenv("CNU_PREFER_CRAWL_SNAPSHOT", "0")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("GRADIO_SSR_MODE", "False")

_model = None

EXAMPLE_QUESTIONS = [
    "졸업요건",
    "학교 공지사항",
    "학사일정",
    "식단 안내",
    "통학/셔틀 버스",
]

INITIAL_ASSISTANT_MESSAGE = (
    "안녕하세요! 충남대학교 챗봇입니다.\n\n"
    "무엇을 도와드릴까요? 👋"
)


def _initial_history() -> list[dict[str, str]]:
    return [{"role": "assistant", "content": INITIAL_ASSISTANT_MESSAGE}]

LABEL_BADGES = {
    0: "졸업요건",
    1: "학교 공지사항",
    2: "학사일정",
    3: "식단 안내",
    4: "통학/셔틀버스",
}

TOOL_DISPLAY_NAMES = {
    "calendar_tool": "학사일정 검색",
    "menu_tool": "식단 검색",
    "notice_tool": "공지사항 검색",
    "graduation_tool": "졸업요건 검색",
    "bus_tool": "버스 정보 검색",
    "bus_realtime_tool": "버스 정보 검색",
    "fallback_corpus": "저장된 공식 근거 검색",
    "crawl_snapshot": "저장된 수집 근거 검색",
    "tool_router": "질문 처리",
}

BACKEND_DISPLAY_NAMES = {
    "llama_cpp_gguf": "GGUF LLM",
    "qwen3_4bit": "Qwen LLM",
    "template": "기본 답변",
    "template_fallback": "기본 답변",
    "template_public_bus_api": "버스 API 답변",
    "template_unsupported": "안내 답변",
}

CSS = """
:root {
  --bg: #f8fafc;
  --panel: rgba(255, 255, 255, 0.88);
  --panel-solid: #ffffff;
  --line: #e7ebf0;
  --text: #111827;
  --muted: #6b7280;
  --muted-strong: #334155;
  --accent: #4f8df7;
  --accent-dark: #2f6fe4;
  --accent-soft: #eff6ff;
  --shadow: 0 26px 70px rgba(15, 23, 42, 0.10);
}

body,
.main,
.gradio-container {
  min-height: 100vh;
  background:
    radial-gradient(circle at 50% 0%, rgba(79, 141, 247, 0.10), transparent 34%),
    linear-gradient(180deg, #ffffff 0%, #f8fafc 55%, #f4f7fb 100%) !important;
}

.gradio-container {
  width: 100% !important;
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding: 30px 22px 24px !important;
  color: var(--text) !important;
  font-family: Inter, Pretendard, -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", system-ui, sans-serif !important;
}

.gradio-container > div,
#app-shell,
#chat-column,
#chat-panel,
#composer-panel {
  box-sizing: border-box !important;
  min-width: 0 !important;
}

footer,
.block-label,
span[data-testid="block-label"],
#chatbot .block-label,
#question-box .block-label {
  display: none !important;
}

#app-shell {
  width: min(100%, 1040px) !important;
  max-width: 1040px !important;
  margin: 0 auto !important;
  align-self: center !important;
}

.cnu-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 0 8px 18px;
  border: 0;
  background: transparent;
  box-shadow: none;
}

.brand-row,
.header-actions {
  display: flex;
  align-items: center;
}

.brand-row {
  gap: 12px;
}

.header-actions {
  gap: 8px;
}

.brand-mark {
  display: grid;
  place-items: center;
  width: 42px;
  height: 42px;
  border: 1px solid #d7e8ff;
  border-radius: 14px;
  background: linear-gradient(180deg, #eaf3ff, #dcecff);
  color: var(--accent-dark);
  font-size: 16px;
  font-weight: 800;
  box-shadow: 0 10px 24px rgba(79, 141, 247, 0.14);
}

.cnu-title {
  margin: 0;
  color: var(--text);
  font-size: 27px;
  font-weight: 780;
  line-height: 1.15;
  letter-spacing: 0;
}

.cnu-subtitle {
  margin: 7px 0 0;
  color: var(--muted-strong);
  font-size: 14px;
  line-height: 1.5;
}

.cnu-badge {
  display: inline-flex;
  align-items: center;
  min-height: 32px;
  padding: 0 13px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.82);
  color: var(--accent);
  font-size: 12px;
  font-weight: 700;
  white-space: nowrap;
  box-shadow: 0 8px 18px rgba(59, 130, 246, 0.08);
}

#chat-column {
  width: 100% !important;
  margin: 0 auto !important;
}

#chat-panel {
  display: flex !important;
  flex-direction: column !important;
  width: 100% !important;
  min-height: 720px !important;
  padding: 0 !important;
  gap: 0 !important;
  overflow: hidden !important;
  border: 1px solid rgba(229, 231, 235, 0.92) !important;
  border-radius: 28px !important;
  background: var(--panel) !important;
  box-shadow: var(--shadow) !important;
  backdrop-filter: blur(22px);
}

#chatbot {
  width: 100% !important;
  height: 566px !important;
  min-height: 566px !important;
  border: 0 !important;
  border-radius: 0 !important;
  background: linear-gradient(180deg, rgba(251, 253, 255, 0.96), rgba(248, 251, 254, 0.92)) !important;
  box-shadow: none !important;
}

#chatbot > div {
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
  padding-left: 10px !important;
  padding-right: 10px !important;
}

#chatbot .message-wrap,
#chatbot .message-row,
#chatbot .bubble-wrap,
#chatbot .bubble,
#chatbot [class*="message-wrap"],
#chatbot [class*="message-row"],
#chatbot [class*="bubble-wrap"] {
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}

#chatbot .message-wrap,
#chatbot .message-row,
#chatbot [class*="message-wrap"],
#chatbot [class*="message-row"] {
  width: 100% !important;
  padding: 0 !important;
  margin: 12px 0 !important;
}

#chatbot .message {
  display: inline-block !important;
  width: auto !important;
  inline-size: fit-content !important;
  min-width: 42px !important;
  max-width: min(78%, 700px) !important;
  padding: 14px 18px !important;
  border-radius: 22px !important;
  line-height: 1.62 !important;
  overflow-wrap: anywhere !important;
  word-break: keep-all !important;
  white-space: normal !important;
  box-shadow: 0 10px 24px rgba(15, 23, 42, 0.045) !important;
}

#chatbot .message > div,
#chatbot .message .prose,
#chatbot .message .md {
  width: auto !important;
  max-width: 100% !important;
  border: 0 !important;
  background: transparent !important;
  box-shadow: none !important;
}

#chatbot .message.bot {
  position: relative !important;
  margin-left: 68px !important;
  margin-right: auto !important;
  border: 1px solid rgba(226, 232, 240, 0.95) !important;
  background: rgba(255, 255, 255, 0.98) !important;
  color: var(--text) !important;
}

#chatbot .message.bot::before {
  content: "C";
  position: absolute;
  left: -44px;
  top: 2px;
  display: grid;
  place-items: center;
  width: 30px;
  height: 30px;
  border: 1px solid #d7e8ff;
  border-radius: 999px;
  background: linear-gradient(180deg, #eaf3ff, #dcecff);
  color: var(--accent-dark);
  font-size: 12px;
  font-weight: 780;
  box-shadow: 0 8px 18px rgba(47, 111, 228, 0.12);
}

#chatbot .message.user {
  max-width: min(72%, 660px) !important;
  margin-left: auto !important;
  margin-right: 0 !important;
  border: 1px solid #d7e8ff !important;
  background: linear-gradient(180deg, #edf6ff, #e6f1ff) !important;
  color: #123b6d !important;
}

#chatbot .message.user,
#chatbot .message.user * {
  text-align: left !important;
}

#chatbot .message p,
#chatbot .message ul,
#chatbot .message ol {
  margin-top: 0 !important;
  margin-bottom: 6px !important;
  padding: 0 !important;
  white-space: normal !important;
}

#chatbot .message p:last-child,
#chatbot .message ul:last-child,
#chatbot .message ol:last-child,
#chatbot .message *:last-child {
  margin-bottom: 0 !important;
}

#chatbot .message a {
  display: inline-flex !important;
  align-items: center !important;
  min-height: 30px !important;
  margin: 8px 6px 0 0 !important;
  padding: 0 12px !important;
  border: 1px solid #d7e8ff !important;
  border-radius: 999px !important;
  background: #f8fbff !important;
  color: var(--accent-dark) !important;
  font-size: 12px !important;
  font-weight: 700 !important;
  text-decoration: none !important;
}

#chatbot .message a:hover {
  border-color: #bfdbfe !important;
  background: var(--accent-soft) !important;
}

#chatbot button[aria-label*="clear" i],
#chatbot button[title*="clear" i],
#chatbot button[aria-label*="delete" i],
#chatbot button[title*="delete" i],
#chatbot button[aria-label*="삭제"],
#chatbot button[title*="삭제"],
#chatbot [data-testid*="clear" i],
#chatbot [data-testid*="delete" i],
#chatbot [class*="clear" i],
#chatbot [class*="delete" i],
#chatbot [class*="trash" i] {
  display: none !important;
}

#composer-panel {
  width: 100% !important;
  margin-top: 0 !important;
  padding: 16px 18px 18px !important;
  border: 0 !important;
  border-top: 1px solid rgba(229, 231, 235, 0.78) !important;
  border-radius: 0 !important;
  background: rgba(255, 255, 255, 0.92) !important;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.98) !important;
  backdrop-filter: blur(18px);
}

.examples-label {
  margin: 0 4px 10px;
  color: var(--muted);
  font-size: 12px;
  font-weight: 700;
}

#example-row {
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
  margin-top: 2px !important;
}

#example-row > div {
  flex: 0 0 auto !important;
  width: auto !important;
  min-width: 0 !important;
}

#example-row button {
  width: auto !important;
  min-height: 36px !important;
  padding: 0 13px !important;
  border: 1px solid rgba(226, 232, 240, 0.94) !important;
  border-radius: 999px !important;
  background: rgba(255, 255, 255, 0.90) !important;
  color: var(--muted-strong) !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  box-shadow: 0 6px 14px rgba(15, 23, 42, 0.035) !important;
  transition: transform 140ms ease, background 140ms ease, border-color 140ms ease, color 140ms ease !important;
}

#example-row button:hover {
  border-color: var(--accent) !important;
  background: var(--accent-soft) !important;
  color: var(--accent) !important;
  transform: translateY(-1px);
}

#input-row {
  display: flex !important;
  align-items: stretch !important;
  width: 100% !important;
  gap: 10px !important;
  margin-top: 12px !important;
}

#question-box {
  flex: 1 1 auto !important;
  min-width: 0 !important;
}

#question-box textarea,
#question-box input {
  visibility: visible !important;
  opacity: 1 !important;
  pointer-events: auto !important;
}

#question-box textarea {
  min-height: 52px !important;
  padding-left: 18px !important;
  border-color: #dfe6ef !important;
  border-radius: 999px !important;
  background: var(--panel-solid) !important;
  color: var(--text) !important;
  font-size: 15px !important;
  line-height: 1.55 !important;
  box-shadow: 0 10px 24px rgba(40, 86, 140, 0.06) !important;
}

#question-box textarea:focus {
  border-color: rgba(47, 128, 237, 0.58) !important;
  box-shadow: 0 0 0 3px rgba(47, 128, 237, 0.12) !important;
}

#send-button,
#send-button button,
button#send-button {
  flex: 0 0 56px !important;
  width: 56px !important;
  min-width: 56px !important;
  max-width: 56px !important;
  min-height: 52px !important;
  padding: 0 !important;
  border-color: var(--accent) !important;
  border-radius: 999px !important;
  background: var(--accent) !important;
  color: #ffffff !important;
  font-size: 18px !important;
  font-weight: 650 !important;
  box-shadow: 0 10px 22px rgba(79, 141, 247, 0.24) !important;
}

#send-button:hover,
#send-button button:hover,
button#send-button:hover {
  border-color: var(--accent-dark) !important;
  background: var(--accent-dark) !important;
  color: #ffffff !important;
  box-shadow: 0 12px 26px rgba(31, 111, 212, 0.24) !important;
}

#reset-row {
  display: flex !important;
  justify-content: center !important;
  width: 100% !important;
  margin-top: 10px !important;
}

#reset-button,
#reset-button button,
button#reset-button {
  width: auto !important;
  min-height: 34px !important;
  padding: 0 14px !important;
  border: 1px solid rgba(226, 232, 240, 0.96) !important;
  border-radius: 999px !important;
  background: rgba(255, 255, 255, 0.88) !important;
  color: var(--muted-strong) !important;
  font-size: 12px !important;
  font-weight: 700 !important;
  box-shadow: 0 6px 14px rgba(15, 23, 42, 0.035) !important;
}

#reset-button:hover,
#reset-button button:hover,
button#reset-button:hover {
  border-color: #bfdbfe !important;
  background: var(--accent-soft) !important;
  color: var(--accent-dark) !important;
}

.chat-disclaimer {
  margin: 11px 8px 0;
  color: #9ca3af;
  font-size: 12px;
  line-height: 1.45;
  text-align: center;
}

@media (max-width: 760px) {
  .gradio-container {
    padding: 18px 12px !important;
  }

  .cnu-header {
    display: block;
    padding-bottom: 14px;
  }

  .header-actions {
    margin-top: 10px;
  }

  .cnu-badge {
    width: fit-content;
  }

  #app-shell {
    width: 100% !important;
    max-width: 100% !important;
  }

  #chat-panel {
    min-height: 0 !important;
    border-radius: 24px !important;
  }

  #chatbot {
    height: 560px !important;
    min-height: 560px !important;
  }

  #chatbot > div {
    padding-left: 4px !important;
    padding-right: 4px !important;
  }

  #chatbot .message.bot {
    margin-left: 48px !important;
  }

  #chatbot .message {
    max-width: 90% !important;
  }

  #composer-panel {
    padding: 12px !important;
  }

  #input-row {
    gap: 8px !important;
  }
}
"""

RAW_URL_RE = re.compile(r"(?<!\]\()https?://[^\s<>\]]+")


def _get_model():
    global _model
    if _model is None:
        _model = load_model(MODEL_PATH_DEFAULT)
    return _model


def _clean_text(text: Any, limit: int | None = None) -> str:
    value = re.sub(r"\s+", " ", str(text or "")).strip()
    if limit and len(value) > limit:
        return value[: max(0, limit - 1)].rstrip() + "…"
    return value


def _linkify_urls(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        url = match.group(0)
        trailing = ""
        while url and url[-1] in ".,;:!?":
            trailing = url[-1] + trailing
            url = url[:-1]
        if not url:
            return match.group(0)
        return f"[{url}]({url}){trailing}"

    return RAW_URL_RE.sub(repl, text or "")


def _source_markdown(sources: list[dict[str, Any]]) -> str:
    if not sources:
        return "아직 표시할 공식 출처가 없습니다."
    lines = []
    seen: set[str] = set()
    for source in sources[:5]:
        title = _clean_text(source.get("title") or "공식 출처", 90)
        url = _clean_text(source.get("url") or "")
        key = url or title
        if key in seen:
            continue
        seen.add(key)
        if url:
            lines.append(f"- [{title}]({url})")
        else:
            lines.append(f"- {title}")
    return "\n".join(lines) if lines else "공식 근거가 아직 없습니다."


def _clean_link_label(text: Any, limit: int = 32) -> str:
    label = _clean_text(text or "원문 보기", limit)
    label = re.sub(r"[\[\]\(\)]", "", label).strip()
    return label or "원문 보기"


def _source_action_links(result: dict[str, Any] | None, limit: int = 4) -> str:
    if not result:
        return ""

    links: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_link(title: Any, url: Any) -> None:
        clean_url = str(url or "").strip().rstrip(".,;:!?)")
        if not re.match(r"https?://", clean_url) or clean_url in seen:
            return
        seen.add(clean_url)
        links.append((_clean_link_label(title), clean_url))

    for item in result.get("tool_items") or []:
        if not isinstance(item, dict):
            continue
        add_link(item.get("title") or item.get("source_title") or "원문 보기", item.get("url"))
        for attachment in item.get("attachments") or []:
            if isinstance(attachment, dict):
                add_link(attachment.get("title") or "첨부파일", attachment.get("url"))
        if len(links) >= limit:
            break

    if not links:
        for source in result.get("sources") or []:
            if isinstance(source, dict):
                add_link(source.get("title") or "공식 출처", source.get("url"))
            if len(links) >= limit:
                break

    if not links:
        return ""

    buttons = " ".join(f"[{label}]({url})" for label, url in links[:limit])
    return f"\n\n관련 링크\n{buttons}"


def _safe_label(result: dict[str, Any]) -> tuple[int | None, str]:
    raw = result.get("label")
    label: int | None = None
    try:
        label = int(raw)
    except (TypeError, ValueError):
        label = None
    label_name = str(result.get("label_name") or (LABEL_BADGES.get(label, "") if label is not None else "") or "미분류")
    return label, LABEL_BADGES.get(label, label_name) if label is not None else label_name


def _friendly_tool_name(tool_name: str | None) -> str:
    if not tool_name:
        return "사용 안 함"
    return TOOL_DISPLAY_NAMES.get(str(tool_name), str(tool_name).replace("_", " "))


def _friendly_backend_name(backend: str | None) -> str:
    if not backend:
        return "기본 답변"
    return BACKEND_DISPLAY_NAMES.get(str(backend), str(backend).replace("_", " "))


def _is_realtime_result(result: dict[str, Any]) -> bool:
    for item in result.get("tool_items") or []:
        if isinstance(item, dict) and item.get("content_kind") == "public_bus_api":
            return True
    return False


def _uses_fallback(result: dict[str, Any]) -> bool:
    tool_name = str(result.get("tool_name") or "")
    backend = str(result.get("generator_backend") or "")
    return bool(result.get("tool_used_cache") or result.get("fallback_reason") or tool_name in {"fallback_corpus", "crawl_snapshot"} or backend == "template_fallback")


def _evidence_badges(result: dict[str, Any]) -> list[tuple[str, str]]:
    if not result:
        return [("대기 중", "")]
    if result.get("ui_error"):
        return [("추가 확인 필요", "bad")]
    badges: list[tuple[str, str]] = []
    if _is_realtime_result(result):
        badges.append(("실시간 정보 조회", "live"))
    if result.get("tool_success") is True:
        badges.append(("공식 근거 확인됨", "ok"))
    elif result.get("tool_used"):
        badges.append(("추가 확인 필요", "warn"))
    else:
        badges.append(("기본 답변", "warn"))
    if _uses_fallback(result):
        badges.append(("fallback 답변", "warn"))
    return badges


def _html_escape(text: Any) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _status_html(result: dict[str, Any], elapsed: float | None = None) -> str:
    if not result:
        return """
        <div class="status-wrap">
          <div class="status-main"><span class="status-badge">대기 중</span></div>
          <div class="status-grid">
            <div class="status-row"><span class="status-label">질문 유형</span><span class="status-value">-</span></div>
            <div class="status-row"><span class="status-label">검색 도구</span><span class="status-value">-</span></div>
            <div class="status-row"><span class="status-label">근거 상태</span><span class="status-value">질문을 입력해 주세요</span></div>
          </div>
        </div>
        """
    _, label_name = _safe_label(result)
    tool_name = _friendly_tool_name(result.get("tool_name"))
    backend = _friendly_backend_name(result.get("generator_backend"))
    tool_success = result.get("tool_success")
    tool_items = result.get("tool_items") or []
    sources = result.get("sources") or []
    if tool_success is True:
        evidence_state = "확인됨"
    elif result.get("tool_used"):
        evidence_state = "추가 확인 필요"
    else:
        evidence_state = "도구 미사용"
    fallback_text = "사용" if _uses_fallback(result) else "미사용"
    evidence_count = max(len(sources), len(tool_items))
    badges = "".join(
        f'<span class="status-badge {klass}">{_html_escape(text)}</span>'
        for text, klass in _evidence_badges(result)
    )
    elapsed_text = f"{elapsed:.1f}s" if elapsed is not None else "-"
    return f"""
    <div class="status-wrap">
      <div class="status-main">{badges}</div>
      <div class="status-grid">
        <div class="status-row"><span class="status-label">질문 유형</span><span class="status-value">{_html_escape(label_name)}</span></div>
        <div class="status-row"><span class="status-label">검색 도구</span><span class="status-value">{_html_escape(tool_name)}</span></div>
        <div class="status-row"><span class="status-label">도구 상태</span><span class="status-value">{_html_escape(evidence_state)}</span></div>
        <div class="status-row"><span class="status-label">fallback</span><span class="status-value">{_html_escape(fallback_text)}</span></div>
        <div class="status-row"><span class="status-label">생성 방식</span><span class="status-value">{_html_escape(backend)}</span></div>
        <div class="status-row"><span class="status-label">근거 수</span><span class="status-value">{evidence_count}개</span></div>
        <div class="status-row"><span class="status-label">처리 시간</span><span class="status-value">{_html_escape(elapsed_text)}</span></div>
      </div>
    </div>
    """


def _detail_markdown(result: dict[str, Any], elapsed: float) -> str:
    if not result:
        return ""
    label, label_name = _safe_label(result)
    backend = _friendly_backend_name(result.get("generator_backend"))
    model_name = result.get("model_name") or "-"
    tool_name = _friendly_tool_name(result.get("tool_name"))
    tool_success = result.get("tool_success")
    tool_used_cache = result.get("tool_used_cache")
    tool_error = result.get("tool_error")
    fallback = result.get("fallback_reason")

    lines = [
        "### 처리 세부",
        f"- **질문 유형**: {LABEL_BADGES.get(label, label_name) if label is not None else label_name}",
        f"- **검색 도구**: {tool_name}",
        f"- **도구 상태**: {'성공' if tool_success is True else '추가 확인 필요' if result.get('tool_used') else '사용 안 함'}",
        f"- **저장 근거 사용**: {'예' if tool_used_cache or _uses_fallback(result) else '아니오'}",
        f"- **생성 방식**: {backend}",
        f"- **모델**: `{_clean_text(model_name, 140)}`",
        f"- **처리 시간**: `{elapsed:.1f}s`",
    ]
    if tool_error:
        lines.append(f"- **확인 한계**: {_clean_text(tool_error, 180)}")
    if fallback:
        lines.append(f"- **fallback 사유**: {_clean_text(fallback, 180)}")

    items = result.get("tool_items") or []
    if not items:
        lines.append("")
        lines.append("도구 후보가 없습니다.")
        return "\n".join(lines)
    lines.append("")
    lines.append("### 근거 후보")
    for idx, item in enumerate(items[:5], start=1):
        title = _clean_text(item.get("title") or "제목 없음", 120)
        date = _clean_text(item.get("date") or "")
        confidence = _clean_text(item.get("confidence") or "")
        snippet = _clean_text(item.get("snippet") or item.get("content") or "", 280)
        url = _clean_text(item.get("url") or "")
        header_bits = [f"**{idx}. {title}**"]
        if date:
            header_bits.append(f"`{date}`")
        if confidence:
            header_bits.append(f"`{confidence}`")
        lines.append(" ".join(header_bits))
        if snippet:
            lines.append(f"> {snippet}")
        if url:
            lines.append(f"[원문 보기]({url})")
        lines.append("")
    return "\n".join(lines).strip()


def _header_html() -> str:
    return f"""
    <header class="cnu-header">
      <div class="brand-row">
        <div class="brand-mark">C</div>
        <div>
          <h1 class="cnu-title">충남대 챗봇</h1>
          <p class="cnu-subtitle">학사정보를 빠르게 찾는 스마트 도우미</p>
        </div>
      </div>
      <div class="header-actions">
        <span class="cnu-badge">실시간 정보 기반</span>
      </div>
    </header>
    """


def _answer_once(message: str) -> tuple[str, str, str, dict[str, Any]]:
    message = (message or "").strip()
    if not message:
        return "질문을 입력해 주세요.", _status_html({}, None), "", {}
    start = time.perf_counter()
    pred = None
    try:
        pred = classify(message, _get_model())
        # 현재 질문만 전달한다. UI history는 화면 표시용이며 backend context에는 넣지 않는다.
        result = generate_answer(message, pred.label, use_rag=True)
        elapsed = time.perf_counter() - start
        answer = _linkify_urls(_clean_text(result.get("answer") or "응답을 생성하지 못했습니다."))
        return answer, _status_html(result, elapsed), _detail_markdown(result, elapsed), result
    except Exception as exc:
        elapsed = time.perf_counter() - start
        label = getattr(pred, "label", None)
        label_name = getattr(pred, "label_name", None)
        result = {
            "label": label,
            "label_name": label_name or (LABEL_BADGES.get(label, "미분류") if label is not None else "미분류"),
            "tool_used": False,
            "tool_success": False,
            "tool_items": [],
            "sources": [],
            "generator_backend": os.getenv("CNU_CHAT_BACKEND", "llama_cpp"),
            "fallback_reason": str(exc),
            "ui_error": True,
        }
        answer = "답변을 생성하는 중 문제가 발생했습니다. 잠시 후 다시 시도하거나 질문을 조금 더 구체적으로 입력해 주세요."
        return answer, _status_html(result, elapsed), _detail_markdown(result, elapsed), result


def submit_message(message: str, history: list | None):
    history = list(history or [])
    answer, _, _, result = _answer_once(message)
    if (message or "").strip():
        # UI history는 화면 표시용이며 backend에는 현재 질문 하나만 전달한다.
        history.append({"role": "user", "content": message.strip()})
        history.append({"role": "assistant", "content": answer + _source_action_links(result)})
    return "", history


def reset_conversation():
    return "", _initial_history()


def respond(message: str, history: list | None = None) -> str:
    """Backward-compatible ChatInterface-style single response."""
    answer, status_md, detail_md, result = _answer_once(message)
    sources_md = _source_markdown(result.get("sources") or []) if result else ""
    return f"{answer}\n\n### 상태\n{status_md}\n\n### 근거\n{sources_md}\n\n{detail_md}"


def _supports_parameter(callable_obj: Any, name: str) -> bool:
    try:
        return name in inspect.signature(callable_obj).parameters
    except (TypeError, ValueError):
        return False


def _accepts_css_on_blocks(gr: Any) -> bool:
    try:
        params = inspect.signature(gr.Blocks.__init__).parameters
    except (TypeError, ValueError):
        return False
    return "css" in params or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


def _build_theme(gr: Any) -> Any | None:
    try:
        return gr.themes.Base(
            font=["-apple-system", "BlinkMacSystemFont", "Segoe UI", "system-ui", "sans-serif"],
            font_mono=["ui-monospace", "Consolas", "monospace"],
        )
    except Exception:
        return None


def build_demo():
    try:
        import gradio as gr
    except Exception as exc:
        raise RuntimeError("gradio가 설치되어 있지 않습니다. pip install gradio 후 다시 실행하세요.") from exc

    blocks_kwargs = {"title": "CNU Campus ChatBot"}
    theme = _build_theme(gr)
    if theme is not None and _supports_parameter(gr.Blocks.__init__, "theme"):
        blocks_kwargs["theme"] = theme
    if _supports_parameter(gr.Blocks.__init__, "analytics_enabled"):
        blocks_kwargs["analytics_enabled"] = False
    if not _supports_parameter(gr.Blocks.launch, "css") and _accepts_css_on_blocks(gr):
        blocks_kwargs["css"] = CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        with gr.Column(elem_id="app-shell"):
            gr.HTML(_header_html(), padding=False)
            with gr.Column(elem_id="chat-column"):
                with gr.Column(elem_id="chat-panel"):
                    chatbot_kwargs = {
                        "label": None,
                        "value": _initial_history(),
                        "height": 566,
                        "render_markdown": True,
                        "elem_id": "chatbot",
                    }
                    if _supports_parameter(gr.Chatbot.__init__, "show_label"):
                        chatbot_kwargs["show_label"] = False
                    if _supports_parameter(gr.Chatbot.__init__, "placeholder"):
                        chatbot_kwargs["placeholder"] = ""
                    if _supports_parameter(gr.Chatbot.__init__, "type"):
                        chatbot_kwargs["type"] = "messages"
                    if _supports_parameter(gr.Chatbot.__init__, "layout"):
                        chatbot_kwargs["layout"] = "bubble"
                    if _supports_parameter(gr.Chatbot.__init__, "sanitize_html"):
                        chatbot_kwargs["sanitize_html"] = True
                    chatbot = gr.Chatbot(**chatbot_kwargs)

                    with gr.Column(elem_id="composer-panel"):
                        gr.HTML(
                            '<div class="examples-label">궁금한 내용을 입력하거나 아래의 추천 주제를 선택해보세요.</div>',
                            padding=False,
                        )
                        with gr.Row(elem_id="example-row"):
                            example_buttons = [gr.Button(example, size="sm", variant="secondary") for example in EXAMPLE_QUESTIONS]

                        with gr.Row(elem_id="input-row"):
                            textbox_kwargs = {
                                "label": None,
                                "placeholder": "질문을 입력하세요",
                                "lines": 1,
                                "max_lines": 1,
                                "interactive": True,
                                "scale": 8,
                                "elem_id": "question-box",
                            }
                            if _supports_parameter(gr.Textbox.__init__, "show_label"):
                                textbox_kwargs["show_label"] = False
                            question = gr.Textbox(**textbox_kwargs)
                            send = gr.Button("↗", variant="primary", scale=0, min_width=56, elem_id="send-button")
                        with gr.Row(elem_id="reset-row"):
                            reset = gr.Button("새로운 대화", variant="secondary", size="sm", elem_id="reset-button")
                        gr.HTML(
                            '<p class="chat-disclaimer">챗봇은 AI 기술을 기반으로 제공되며, 부정확한 정보가 포함될 수 있습니다.</p>',
                            padding=False,
                        )

        send.click(
            fn=submit_message,
            inputs=[question, chatbot],
            outputs=[question, chatbot],
        )
        question.submit(
            fn=submit_message,
            inputs=[question, chatbot],
            outputs=[question, chatbot],
        )
        reset.click(
            fn=reset_conversation,
            inputs=None,
            outputs=[question, chatbot],
        )
        for button, example in zip(example_buttons, EXAMPLE_QUESTIONS):
            button.click(fn=lambda value=example: value, inputs=None, outputs=question)
    return demo


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def main() -> None:
    import gradio as gr

    parser = argparse.ArgumentParser(description="Launch CNU Campus ChatBot Gradio UI")
    parser.add_argument("--share", action="store_true", help="create a public Gradio share URL")
    parser.add_argument("--server-name", default=os.getenv("CNU_GRADIO_SERVER_NAME", "0.0.0.0"))
    parser.add_argument("--server-port", type=int, default=int(os.getenv("CNU_GRADIO_SERVER_PORT", "7860")))
    args = parser.parse_args()
    demo = build_demo()
    share = args.share or _env_bool("CNU_GRADIO_SHARE", False) or bool(os.getenv("COLAB_RELEASE_TAG"))
    launch_kwargs = {
        "share": share,
        "server_name": args.server_name,
        "server_port": args.server_port,
    }
    if _supports_parameter(demo.launch, "show_error"):
        launch_kwargs["show_error"] = True
    if _supports_parameter(demo.launch, "ssr_mode"):
        launch_kwargs["ssr_mode"] = False
    if _supports_parameter(demo.launch, "strict_cors"):
        launch_kwargs["strict_cors"] = False
    theme = _build_theme(gr)
    if theme is not None and _supports_parameter(demo.launch, "theme"):
        launch_kwargs["theme"] = theme
    if _supports_parameter(demo.launch, "css"):
        launch_kwargs["css"] = CSS
    display_host = "127.0.0.1" if args.server_name in {"0.0.0.0", "::"} else args.server_name
    print(f"[chatbot_ui] launching http://{display_host}:{args.server_port}", flush=True)
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
