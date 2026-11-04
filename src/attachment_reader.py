from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Any

MAX_TEXT_CHARS = 5000


def _limit(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    text = "\n".join(line.strip() for line in (text or "").splitlines() if line.strip())
    return text[:limit]


def _result(filename: str, content_type: str | None, success: bool, text: str = "", error: str | None = None) -> dict[str, Any]:
    return {
        "filename": filename,
        "content_type": content_type,
        "success": success,
        "text": _limit(text),
        "error": error,
    }


def _extract_txt(file_bytes: bytes) -> str:
    for enc in ("utf-8", "cp949", "euc-kr", "latin-1"):
        try:
            return file_bytes.decode(enc)
        except Exception:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def _extract_csv(file_bytes: bytes) -> str:
    text = _extract_txt(file_bytes)
    out: list[str] = []
    for row in csv.reader(io.StringIO(text)):
        out.append(" | ".join(cell.strip() for cell in row if cell.strip()))
        if sum(len(x) for x in out) > MAX_TEXT_CHARS:
            break
    return "\n".join(x for x in out if x)


def _extract_pdf(file_bytes: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception as exc:
        raise RuntimeError(f"pypdf not installed: {exc}") from exc
    reader = PdfReader(io.BytesIO(file_bytes))
    pages: list[str] = []
    for page in reader.pages[:10]:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(pages)


def _extract_docx(file_bytes: bytes) -> str:
    try:
        import docx
    except Exception as exc:
        raise RuntimeError(f"python-docx not installed: {exc}") from exc
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs if p.text.strip())


def _extract_xlsx(file_bytes: bytes) -> str:
    try:
        import openpyxl
    except Exception as exc:
        raise RuntimeError(f"openpyxl not installed: {exc}") from exc
    wb = openpyxl.load_workbook(io.BytesIO(file_bytes), read_only=True, data_only=True)
    lines: list[str] = []
    for ws in wb.worksheets[:3]:
        lines.append(f"[{ws.title}]")
        for row in ws.iter_rows(max_row=80, values_only=True):
            cells = [str(v).strip() for v in row if v is not None and str(v).strip()]
            if cells:
                lines.append(" | ".join(cells))
            if sum(len(x) for x in lines) > MAX_TEXT_CHARS:
                return "\n".join(lines)
    return "\n".join(lines)


def _extract_hwpx(file_bytes: bytes) -> str:
    # HWPX is a zip container with XML files. This lightweight parser avoids a
    # mandatory HWP dependency and extracts visible text best-effort.
    try:
        import re
        import xml.etree.ElementTree as ET

        texts: list[str] = []
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".xml") and ("section" in n.lower() or "contents" in n.lower())]
            for name in names[:20]:
                xml = zf.read(name)
                root = ET.fromstring(xml)
                for elem in root.iter():
                    if elem.text and elem.text.strip():
                        texts.append(elem.text.strip())
        return re.sub(r"\s+", " ", "\n".join(texts))
    except Exception as exc:
        raise RuntimeError(f"hwpx lightweight extraction failed: {exc}") from exc


def extract_attachment_text(file_bytes: bytes, filename: str, content_type: str | None = None) -> dict[str, Any]:
    filename = filename or "attachment"
    suffix = Path(filename.split("?", 1)[0]).suffix.lower()
    try:
        if suffix in {".txt", ".log"}:
            text = _extract_txt(file_bytes)
        elif suffix == ".csv":
            text = _extract_csv(file_bytes)
        elif suffix == ".pdf":
            text = _extract_pdf(file_bytes)
        elif suffix == ".docx":
            text = _extract_docx(file_bytes)
        elif suffix in {".xlsx", ".xlsm", ".xltx"}:
            text = _extract_xlsx(file_bytes)
        elif suffix == ".hwpx":
            text = _extract_hwpx(file_bytes)
        elif suffix == ".hwp":
            return _result(filename, content_type, False, error="hwp parser is not installed; attachment detected but not parsed")
        else:
            low_type = (content_type or "").lower()
            if "text" in low_type:
                text = _extract_txt(file_bytes)
            else:
                return _result(filename, content_type, False, error=f"unsupported attachment type: {suffix or content_type}")
        return _result(filename, content_type, True, text=text, error=None)
    except Exception as exc:
        return _result(filename, content_type, False, error=str(exc))
