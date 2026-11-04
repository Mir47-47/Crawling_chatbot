from __future__ import annotations

import os
import re
import builtins
import importlib.util
import warnings
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from src.campus_labels import LABELS, LABEL_MAPPING_CHECKSUM, Classification, normalize_label, row_question

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEMANTIC_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_SEMANTIC_MODEL_PATH = ROOT / "model" / "semantic_classifier.joblib"
SEMANTIC_PAYLOAD_VERSION = 1
DEFAULT_SEMANTIC_DEVICE = "auto"

_ENCODER_CACHE: dict[str, Any] = {}
_SEMANTIC_PAYLOAD_CACHE: dict[Path, dict[str, Any] | None] = {}
_SEMANTIC_FAILURE_REPORTED = False
_SEMANTIC_PREDICT_FAILURE_REPORTED = False
_TEXT_UNUSED_OPTIONAL_DEPS = {"torchcodec", "torchaudio", "torchvision"}


def _prepare_text_embedding_env() -> None:
    # Keep transformers on the PyTorch text path. This avoids TensorFlow startup
    # logs and prevents optional media backends from being considered necessary.
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@contextmanager
def _text_embedding_import_scope():
    """Hide broken optional media deps while loading text-only embeddings."""
    original_find_spec = importlib.util.find_spec
    original_import = builtins.__import__

    def blocked(name: str) -> bool:
        return str(name or "").split(".", 1)[0] in _TEXT_UNUSED_OPTIONAL_DEPS

    def find_spec(name: str, *args: Any, **kwargs: Any):
        if blocked(name):
            return None
        return original_find_spec(name, *args, **kwargs)

    def guarded_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        if level == 0 and blocked(name):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return original_import(name, globals, locals, fromlist, level)

    importlib.util.find_spec = find_spec
    builtins.__import__ = guarded_import
    try:
        yield
    finally:
        importlib.util.find_spec = original_find_spec
        builtins.__import__ = original_import


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def semantic_enabled() -> bool:
    return env_bool("CNU_ENABLE_SEMANTIC_CLASSIFIER", True)


def semantic_model_id() -> str:
    return os.getenv("CNU_SEMANTIC_CLASSIFIER_MODEL", DEFAULT_SEMANTIC_MODEL_ID).strip() or DEFAULT_SEMANTIC_MODEL_ID


def _auto_semantic_device() -> str:
    try:
        import torch  # type: ignore

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.cuda.*")
            warnings.filterwarnings("ignore", message=r"[\s\S]*not compatible with the current PyTorch installation[\s\S]*")
            if not torch.cuda.is_available():
                return "cpu"
            try:
                major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
                current_arch = f"sm_{major}{minor}"
                supported_arches = set(torch.cuda.get_arch_list() or [])
                if supported_arches and current_arch not in supported_arches:
                    return "cpu"
            except Exception:
                return "cpu"
        return "cuda"
    except Exception:
        return "cpu"


def semantic_device() -> str:
    raw = os.getenv("CNU_SEMANTIC_DEVICE", DEFAULT_SEMANTIC_DEVICE).strip() or DEFAULT_SEMANTIC_DEVICE
    return _auto_semantic_device() if raw.lower() == "auto" else raw


def semantic_model_path() -> Path:
    raw = os.getenv("CNU_SEMANTIC_CLASSIFIER_PATH", str(DEFAULT_SEMANTIC_MODEL_PATH)).strip()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def _version_tuple(version: str) -> tuple[int, int, int]:
    parts = re.findall(r"\d+", version or "")[:3]
    nums = [int(part) for part in parts]
    while len(nums) < 3:
        nums.append(0)
    return tuple(nums[:3])  # type: ignore[return-value]


def _check_huggingface_hub_version() -> None:
    try:
        version = metadata.version("huggingface-hub")
    except metadata.PackageNotFoundError:
        return
    parsed = _version_tuple(version)
    if not ((0, 34, 0) <= parsed < (1, 0, 0)):
        raise RuntimeError(
            "sentence-transformers/transformers 호환을 위해 "
            f"huggingface-hub>=0.34,<1.0 이 필요하지만 현재 {version}입니다. "
            "pip install 'huggingface-hub>=0.34,<1.0' 로 맞추세요."
        )


def _encoder(model_id: str | None = None) -> Any:
    global _SEMANTIC_FAILURE_REPORTED
    model_id = model_id or semantic_model_id()
    device = semantic_device()
    cache_key = f"{model_id}::{device.lower()}"
    if cache_key in _ENCODER_CACHE:
        return _ENCODER_CACHE[cache_key]
    try:
        _prepare_text_embedding_env()
        _check_huggingface_hub_version()
        with _text_embedding_import_scope():
            from sentence_transformers import SentenceTransformer

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\.cuda.*")
                warnings.filterwarnings("ignore", message=r"[\s\S]*not compatible with the current PyTorch installation[\s\S]*")
                model = SentenceTransformer(model_id, device=device) if device.lower() != "auto" else SentenceTransformer(model_id)
        _ENCODER_CACHE[cache_key] = model
        return model
    except Exception as exc:
        if not _SEMANTIC_FAILURE_REPORTED:
            _SEMANTIC_FAILURE_REPORTED = True
            print(f"[semantic_classifier] embedding model load 실패: {exc}", flush=True)
        raise


def _labeled_rows(rows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    questions: list[str] = []
    labels: list[int] = []
    for row in rows:
        question = row_question(row)
        label_value = row.get("label", row.get("category_id", row.get("target")))
        if not question or label_value is None:
            continue
        try:
            label = normalize_label(label_value)
        except Exception:
            continue
        questions.append(question)
        labels.append(label)
    return questions, np.asarray(labels, dtype=np.int64)


def _maybe_cap_rows(questions: list[str], labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    max_per_label = env_int("CNU_SEMANTIC_MAX_ROWS_PER_LABEL", 0)
    if max_per_label <= 0:
        return questions, labels
    kept_questions: list[str] = []
    kept_labels: list[int] = []
    counts: dict[int, int] = {}
    for question, label in zip(questions, labels.tolist()):
        count = counts.get(label, 0)
        if count >= max_per_label:
            continue
        counts[label] = count + 1
        kept_questions.append(question)
        kept_labels.append(label)
    return kept_questions, np.asarray(kept_labels, dtype=np.int64)


def train_semantic_classifier(rows: list[dict[str, Any]], output_path: Path | None = None) -> bool:
    if not semantic_enabled():
        return False
    output_path = output_path or semantic_model_path()
    questions, labels = _labeled_rows(rows)
    questions, labels = _maybe_cap_rows(questions, labels)
    if len(questions) < 5 or len(set(labels.tolist())) < 2:
        print("[semantic_classifier] 학습 데이터가 부족해 semantic classifier 생성을 건너뜁니다.", flush=True)
        return False
    try:
        from joblib import dump

        model_id = semantic_model_id()
        model = _encoder(model_id)
        batch_size = env_int("CNU_SEMANTIC_BATCH_SIZE", 64)
        embeddings = model.encode(
            questions,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        payload = {
            "version": SEMANTIC_PAYLOAD_VERSION,
            "backend": "sentence_transformers_knn",
            "model_id": model_id,
            "label_mapping_checksum": LABEL_MAPPING_CHECKSUM,
            "labels_map": LABELS,
            "questions": questions,
            "labels": labels,
            "embeddings": embeddings,
            "train_rows": len(questions),
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dump(payload, output_path)
        _SEMANTIC_PAYLOAD_CACHE[output_path] = payload
        print(f"[semantic_classifier] trained semantic knn -> {output_path} ({len(questions)} rows)")
        return True
    except Exception as exc:
        print(f"[semantic_classifier] semantic classifier 생성 실패: {exc}", flush=True)
        return False


def semantic_payload_current(path: Path | None = None) -> bool:
    payload = load_semantic_payload(path)
    return bool(payload)


def load_semantic_payload(path: Path | None = None) -> dict[str, Any] | None:
    path = path or semantic_model_path()
    if path in _SEMANTIC_PAYLOAD_CACHE:
        return _SEMANTIC_PAYLOAD_CACHE[path]
    if not path.exists():
        _SEMANTIC_PAYLOAD_CACHE[path] = None
        return None
    try:
        from joblib import load

        payload = load(path)
        if not isinstance(payload, dict):
            _SEMANTIC_PAYLOAD_CACHE[path] = None
            return None
        if payload.get("version") != SEMANTIC_PAYLOAD_VERSION:
            _SEMANTIC_PAYLOAD_CACHE[path] = None
            return None
        if payload.get("label_mapping_checksum") != LABEL_MAPPING_CHECKSUM:
            _SEMANTIC_PAYLOAD_CACHE[path] = None
            return None
        embeddings = payload.get("embeddings")
        labels = payload.get("labels")
        if not isinstance(embeddings, np.ndarray) or not isinstance(labels, np.ndarray):
            _SEMANTIC_PAYLOAD_CACHE[path] = None
            return None
        if len(embeddings) != len(labels) or len(labels) == 0:
            _SEMANTIC_PAYLOAD_CACHE[path] = None
            return None
        _SEMANTIC_PAYLOAD_CACHE[path] = payload
        return payload
    except Exception as exc:
        print(f"[semantic_classifier] semantic payload load 실패: {exc}", flush=True)
        _SEMANTIC_PAYLOAD_CACHE[path] = None
        return None


def predict_semantic(question: str, path: Path | None = None) -> Classification | None:
    global _SEMANTIC_PREDICT_FAILURE_REPORTED
    if not semantic_enabled():
        return None
    payload = load_semantic_payload(path)
    if not payload:
        return None
    try:
        model = _encoder(str(payload.get("model_id") or semantic_model_id()))
        query_embedding = model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")[0]
        embeddings = payload["embeddings"]
        labels = payload["labels"]
        sims = embeddings @ query_embedding
        k = max(1, min(env_int("CNU_SEMANTIC_K", 15), len(sims)))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        label_scores = {label: 0.0 for label in LABELS}
        for idx in top_idx:
            score = max(float(sims[idx]), 0.0)
            label_scores[int(labels[idx])] = label_scores.get(int(labels[idx]), 0.0) + score
        total = sum(label_scores.values()) or 1.0
        ranked = sorted(label_scores.items(), key=lambda pair: pair[1], reverse=True)
        label, raw_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        vote = raw_score / total
        margin = (raw_score - second_score) / total
        top_similarity = float(sims[top_idx[0]]) if len(top_idx) else 0.0

        min_sim = env_float("CNU_SEMANTIC_MIN_SIM", 0.42)
        min_vote = env_float("CNU_SEMANTIC_MIN_VOTE", 0.42)
        min_margin = env_float("CNU_SEMANTIC_MIN_MARGIN", 0.04)
        if top_similarity < min_sim or vote < min_vote or margin < min_margin:
            return None
        confidence = max(0.0, min(1.0, (vote + top_similarity) / 2.0))
        return Classification(
            label=int(label),
            label_name=LABELS[int(label)],
            confidence=confidence,
            method="semantic_knn",
        )
    except Exception as exc:
        if not _SEMANTIC_PREDICT_FAILURE_REPORTED:
            _SEMANTIC_PREDICT_FAILURE_REPORTED = True
            print(f"[semantic_classifier] semantic predict 실패: {exc}", flush=True)
        return None


def choose_semantic_prediction(base: Classification, semantic: Classification | None) -> Classification:
    if semantic is None:
        return base
    if base.label == semantic.label:
        return Classification(
            label=base.label,
            label_name=base.label_name,
            confidence=max(float(base.confidence or 0.0), float(semantic.confidence or 0.0)),
            method=f"{base.method}+semantic_confirmed",
        )
    override_below = env_float("CNU_SEMANTIC_OVERRIDE_TFIDF_BELOW", 0.6)
    # Embeddings are a semantic safety net, not a replacement for a confident
    # supervised classifier. Only override when the base model is uncertain.
    if float(base.confidence or 0.0) <= override_below:
        return Classification(
            label=semantic.label,
            label_name=semantic.label_name,
            confidence=max(float(semantic.confidence or 0.0), float(base.confidence or 0.0)),
            method=f"{base.method}+semantic_override",
        )
    return base
