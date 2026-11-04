from __future__ import annotations

from typing import Any

from src.campus_chatbot import generate_answer
from src.classifier import MODEL_PATH_DEFAULT, classify, load_model


def answer_question(user_question: str, realtime: bool = False, include_meta: bool = False) -> dict[str, Any]:
    """Term-project agent entry point.

    This is a thin compatibility wrapper. The actual implementation remains in
    `src.campus_chatbot` so UI, shell evaluation, and legacy wrappers all share
    the same classifier/tool/Qwen path.
    """
    model = load_model(MODEL_PATH_DEFAULT)
    pred = classify(user_question, model)
    result = generate_answer(user_question, pred.label, use_rag=True)
    row: dict[str, Any] = {"user": user_question, "model": result["answer"]}
    if include_meta:
        row.update(result)
        row["realtime"] = realtime
    return row
