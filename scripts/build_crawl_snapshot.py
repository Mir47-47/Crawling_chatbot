#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classifier import MODEL_PATH_DEFAULT, classify, load_model, train_if_requested
from src.crawl_snapshot import SNAPSHOT_VERSION, snapshot_entry
from src.department_match import extract_department
from src.tool_router import run_tool_for_question

DEFAULT_QUESTIONS = [
    "컴퓨터인공지능학과 공지사항 알려줘",
    "컴퓨터인공지능학과 최근 공지 알려줘",
    "영어영문학과 공지사항 알려줘",
    "영어영문학과 최근 공지 알려줘",
    "국어국문학과 공지사항 알려줘",
    "수학과 공지사항 알려줘",
    "화학과 공지사항 알려줘",
    "사회학과 공지사항 알려줘",
    "생화학과 공지사항 알려줘",
    "심리학과 공지사항 알려줘",
    "심리학과 최근 공지 알려줘",
    "농업경제학과 공지사항 알려줘",
    "농업경제학과 최근 공지 알려줘",
    "경제학과 공지사항 알려줘",
    "물리학과 공지사항 알려줘",
    "약학과 공지사항 알려줘",
    "컴퓨터인공지능학과 졸업요건 알려줘",
    "영어영문학과 졸업요건 알려줘",
    "수학과 졸업요건 알려줘",
    "이번 학기 종강일 언제야?",
    "방학 날짜 알려줘",
    "오늘 학생식당 메뉴 뭐야?",
    "셔틀버스 정류장 어디야?",
    "통학버스 노선 알려줘",
]


def _load_questions(path: Path | None) -> list[str]:
    if path is None:
        return list(DEFAULT_QUESTIONS)
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = data.get("questions") or data.get("items") or data.get("data") or []
    else:
        rows = []
    questions: list[str] = []
    for row in rows:
        if isinstance(row, str):
            q = row.strip()
        elif isinstance(row, dict):
            q = str(row.get("question") or row.get("user") or row.get("input") or "").strip()
        else:
            q = ""
        if q:
            questions.append(q)
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Build official crawl snapshot fallback data")
    parser.add_argument("--output", default="data/crawl_fallback.json")
    parser.add_argument("--questions", default=None, help="optional JSON list/path with extra snapshot questions")
    parser.add_argument("--timeout", type=int, default=int(os.getenv("CNU_TOOL_TIMEOUT", "8")))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("CNU_TOOL_TOP_K", "3")))
    args = parser.parse_args()

    os.environ["CNU_ENABLE_TOOLS"] = "1"
    os.environ["CNU_PREFER_CRAWL_SNAPSHOT"] = "0"
    os.environ["CNU_ENABLE_CRAWL_SNAPSHOT_FALLBACK"] = "0"
    os.environ["CNU_CHAT_BACKEND"] = "template"
    os.environ["CNU_TOOL_TIMEOUT"] = str(args.timeout)
    os.environ["CNU_TOOL_TOP_K"] = str(args.top_k)
    os.environ["CNU_TOOL_INCLUDE_ATTACHMENTS"] = os.getenv("CNU_TOOL_INCLUDE_ATTACHMENTS", "0")
    os.environ["CNU_TOOL_MAX_PAGES"] = os.getenv("CNU_TOOL_MAX_PAGES", "1")

    questions = _load_questions(Path(args.questions) if args.questions else None)
    train_if_requested(ROOT / "data" / "train.json", MODEL_PATH_DEFAULT, force=False)
    model = load_model(MODEL_PATH_DEFAULT)

    entries = []
    seen_keys: set[str] = set()
    for idx, question in enumerate(questions, start=1):
        pred = classify(question, model)
        department = extract_department(question)
        print(f"[snapshot] {idx}/{len(questions)} label={pred.label} dept={department or '-'} q={question}", flush=True)
        result = run_tool_for_question(question, pred.label, use_tools=True)
        if result is None or not result.items:
            print(f"[snapshot] skip empty result: {question}", flush=True)
            continue
        entry = snapshot_entry(question, pred.label, result, department=department)
        if entry["key"] in seen_keys:
            continue
        seen_keys.add(entry["key"])
        entries.append(entry)

    output = ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": SNAPSHOT_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "entry_count": len(entries),
        "entries": entries,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[snapshot] wrote {output} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
