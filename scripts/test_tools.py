#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.campus_labels import LABELS
from src.classifier import MODEL_PATH_DEFAULT, classify, load_model, train_if_requested
from src.tool_router import run_tool_for_question, tools_enabled


def _clear_cache() -> None:
    for path in [ROOT / "cache" / "web", ROOT / "cache" / "discovered_boards.json", ROOT / "cache" / "discovered_departments.json"]:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            try:
                path.unlink()
            except OSError:
                pass


def _item_payload(item: Any) -> dict[str, Any]:
    data = item.to_dict() if hasattr(item, "to_dict") else dict(item)
    return {
        "title": data.get("title"),
        "url": data.get("url"),
        "source_title": data.get("source_title"),
        "content_kind": data.get("content_kind"),
        "date": data.get("date"),
        "snippet": data.get("snippet"),
        "content": data.get("content"),
        "attachments": data.get("attachments") or [],
        "score": data.get("score"),
        "confidence": data.get("confidence"),
        "match_type": data.get("match_type"),
        "filter_reason": data.get("filter_reason"),
        "metadata": data.get("metadata") or {},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Campus ChatBot crawler/tool routing for one question")
    parser.add_argument("--question", "-q", required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("CNU_ENABLE_TOOLS", "1")

    if args.refresh_cache:
        _clear_cache()
        os.environ["CNU_TOOL_CACHE_TTL_SECONDS"] = "0"

    train_if_requested(ROOT / "data" / "train.json", MODEL_PATH_DEFAULT, force=False)
    pred = classify(args.question, load_model(MODEL_PATH_DEFAULT))
    result = run_tool_for_question(args.question, pred.label, use_tools=True)
    payload: dict[str, Any] = {
        "question": args.question,
        "predicted_label": pred.label,
        "predicted_label_name": LABELS.get(pred.label),
        "tools_enabled": tools_enabled(),
        "selected_tool": result.tool_name if result else None,
        "success": result.success if result else False,
        "error": result.error if result else ("CNU_ENABLE_TOOLS=0" if not tools_enabled() else "no tool result"),
        "item_count": len(result.items) if result else 0,
        "tool_confidence": None,
        "match_types": [],
        "filter_reasons": [],
        "items": [],
    }
    if result:
        payload["items"] = [_item_payload(item) for item in result.items]
        payload["match_types"] = [item.get("match_type") for item in payload["items"] if item.get("match_type")]
        payload["filter_reasons"] = [item.get("filter_reason") for item in payload["items"] if item.get("filter_reason")]
        if not payload["filter_reasons"] and result.debug_info:
            debug_reasons = result.debug_info.get("filter_reasons")
            if isinstance(debug_reasons, list):
                payload["filter_reasons"] = [str(x) for x in debug_reasons if x]
            elif result.debug_info.get("filter_reason"):
                payload["filter_reasons"] = [str(result.debug_info.get("filter_reason"))]
        confidences = [item.get("confidence") for item in payload["items"] if item.get("confidence")]
        payload["tool_confidence"] = confidences[0] if confidences else None
        if args.debug:
            payload["debug_info"] = result.debug_info

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"question={payload['question']}")
        print(f"label={payload['predicted_label']}({payload['predicted_label_name']}) tool={payload['selected_tool']} success={payload['success']} error={payload['error']}")
        for item in payload["items"][:5]:
            print(f"- {item['title']} [{item.get('confidence')}/{item.get('match_type')}] {item.get('date') or ''}")
            print(f"  {item.get('snippet') or ''}")


if __name__ == "__main__":
    main()
