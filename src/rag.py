from __future__ import annotations

from functools import lru_cache
from typing import Any

from src.campus_chatbot import generate_answer
from src.classifier import classify, load_model, MODEL_PATH_DEFAULT

@lru_cache(maxsize=1)
def _model() -> Any:
    """Load the classifier once for every process."""

    return load_model(MODEL_PATH_DEFAULT)


def answer(question: str) -> dict[str, Any]:
    """Compatibility adapter for the old RAG API.

    The term-project submission path is the 5-label Campus ChatBot.  This
    function keeps existing thin wrappers safe while routing to the new compact
    implementation.
    """
    question = (question or "").strip()
    if not question:
        return {"answer": "질문을 입력해 주세요.", "sources": [], "label": 1, "label_name": "학교 공지사항"}
    pred = classify(question, _model())
    result = generate_answer(question, pred.label, use_rag=True)
    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "label": result["label"],
        "label_name": result["label_name"],
        "generator_backend": result.get("generator_backend"),
        "model_name": result.get("model_name"),
        "fallback_reason": result.get("fallback_reason"),
        "tool_used": result.get("tool_used"),
        "tool_name": result.get("tool_name"),
        "tool_success": result.get("tool_success"),
        "tool_error": result.get("tool_error"),
        "tool_items": result.get("tool_items"),
    }
