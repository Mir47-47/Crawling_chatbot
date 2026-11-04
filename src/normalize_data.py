from __future__ import annotations

import argparse
import json
from collections import Counter
from json import JSONDecoder
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_label_names() -> dict[str, int]:
    mapping_path = ROOT / "model" / "label_mapping.json"
    labels = json.loads(mapping_path.read_text(encoding="utf-8")).get("labels", {})
    out: dict[str, int] = {}
    for key, name in labels.items():
        label = int(key)
        out[str(name).strip()] = label
        out[str(name).replace(" ", "").strip()] = label
    return out


def _question(row: dict[str, Any]) -> str:
    for key in ("question", "user", "text", "input", "sentence", "query"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return " ".join(str(value).split())
    return ""


def _read_rows_tolerant(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("data", "questions", "items", "rows"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
    except json.JSONDecodeError:
        pass

    decoder = JSONDecoder()
    rows: list[dict[str, Any]] = []
    i = 0
    while i < len(text):
        start = text.find("{", i)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            i = start + 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
        i = start + end
    return rows


def _normalize_label(value: Any, name_to_id: dict[str, int]) -> int:
    if isinstance(value, bool):
        raise ValueError("label must not be bool")
    if isinstance(value, int):
        label = value
    else:
        text = str(value).strip()
        label = name_to_id.get(text, name_to_id.get(text.replace(" ", ""), None))
        if label is None:
            label = int(text)
    if not 0 <= label <= 4:
        raise ValueError(f"label out of range: {value!r}")
    return label


def normalize_labeled(path: Path) -> tuple[int, int, Counter[int]]:
    name_to_id = _load_label_names()
    rows = _read_rows_tolerant(path)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    dropped = 0
    for row in rows:
        q = _question(row)
        label_value = row.get("label", row.get("category_id", row.get("target")))
        if not q or label_value is None:
            dropped += 1
            continue
        try:
            label = _normalize_label(label_value, name_to_id)
        except Exception:
            dropped += 1
            continue
        key = (q, label)
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        out.append({"question": q, "label": label})
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(out), dropped, Counter(row["label"] for row in out)


def normalize_unlabeled(path: Path, field: str) -> tuple[int, int]:
    rows = _read_rows_tolerant(path)
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    dropped = 0
    for row in rows:
        q = _question(row)
        if not q or q in seen:
            dropped += 1
            continue
        seen.add(q)
        out.append({field: q})
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(out), dropped


def _has_label_values(path: Path) -> bool:
    rows = _read_rows_tolerant(path)
    return any(
        isinstance(row, dict)
        and row.get("label", row.get("category_id", row.get("target"))) is not None
        for row in rows
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize term-project JSON data files")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    data_dir = ROOT / args.data_dir if not Path(args.data_dir).is_absolute() else Path(args.data_dir)

    for name in ("train.json", "valid.json"):
        path = data_dir / name
        if path.exists():
            n, dropped, labels = normalize_labeled(path)
            print(f"{path}: rows={n} dropped={dropped} labels={dict(sorted(labels.items()))}")
    test_cls_path = data_dir / "test_cls.json"
    if test_cls_path.exists():
        if _has_label_values(test_cls_path):
            n, dropped, labels = normalize_labeled(test_cls_path)
            print(f"{test_cls_path}: rows={n} dropped={dropped} labels={dict(sorted(labels.items()))}")
        else:
            n, dropped = normalize_unlabeled(test_cls_path, "question")
            print(f"{test_cls_path}: rows={n} dropped={dropped} field=question")
    for name, field in (("test_chat.json", "user"), ("test_realtime.json", "user")):
        path = data_dir / name
        if path.exists():
            n, dropped = normalize_unlabeled(path, field)
            print(f"{path}: rows={n} dropped={dropped} field={field}")


if __name__ == "__main__":
    main()
