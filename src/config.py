from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Minimal term-project settings."""

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    model_dir: Path = Path("model")
    train_path: Path = Path("data/train.json")
    valid_path: Path = Path("data/valid.json")
    test_cls_path: Path = Path("data/test_cls.json")
    test_chat_path: Path = Path("data/test_chat.json")
    test_realtime_path: Path = Path("data/test_realtime.json")
    cls_output_path: Path = Path("outputs/cls_output.json")
    chat_output_path: Path = Path("outputs/chat_output.json")
    realtime_output_path: Path = Path("outputs/realtime_output.json")
    classifier_model_path: Path = Path("model/classifier.joblib")


settings = Settings()
