from __future__ import annotations

from typing import Any

from src.rag import answer


def answer_question(user_question: str, realtime: bool = False, include_meta: bool = False) -> dict[str, Any]:
    """Term-project agent entry point.

    This is a thin compatibility wrapper. The actual implementation remains in
    `src.campus_chatbot` so UI, shell evaluation, and legacy wrappers all share
    the same classifier/tool/Qwen path.
    """
    question = (user_question or "").strip()
    result = answer(question)
    row: dict[str, Any] = {"user": question, "model": result["answer"]}
    if include_meta:
        row.update(result)
        row["realtime"] = realtime
    return row
