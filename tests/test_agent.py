from typing import Any

import src.agent as agent


def test_agent_delegates_to_shared_rag_entry_point(monkeypatch: Any) -> None:
    captured: list[str] = []

    def fake_answer(question: str) -> dict[str, Any]:
        captured.append(question)
        return {"answer": "테스트 답변", "label": 1, "sources": []}

    monkeypatch.setattr(agent, "answer", fake_answer)

    result = agent.answer_question("  공지 알려줘  ", realtime=True, include_meta=True)

    assert captured == ["공지 알려줘"]
    assert result["user"] == "공지 알려줘"
    assert result["model"] == "테스트 답변"
    assert result["realtime"] is True
