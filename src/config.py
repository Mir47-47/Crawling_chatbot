from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:
    # The core modules remain importable for lightweight tooling and tests.
    # Full runtime installs python-dotenv through requirements.txt.
    pass


@dataclass(frozen=True)
class Settings:
    """Repository paths shared by command-line, notebook, and UI entry points.

    Paths are anchored to the repository instead of the process working
    directory.  This keeps imports and command-line entry points predictable
    when they are launched from Colab, an IDE, or another directory.
    """

    project_root: Path = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def output_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def model_dir(self) -> Path:
        return self.project_root / "model"

    @property
    def cache_dir(self) -> Path:
        return self.project_root / "cache"

    @property
    def train_path(self) -> Path:
        return self.data_dir / "train.json"

    @property
    def valid_path(self) -> Path:
        return self.data_dir / "valid.json"

    @property
    def test_cls_path(self) -> Path:
        return self.data_dir / "test_cls.json"

    @property
    def test_chat_path(self) -> Path:
        return self.data_dir / "test_chat.json"

    @property
    def test_realtime_path(self) -> Path:
        return self.data_dir / "test_realtime.json"

    @property
    def cls_output_path(self) -> Path:
        return self.output_dir / "cls_output.json"

    @property
    def chat_output_path(self) -> Path:
        return self.output_dir / "chat_output.json"

    @property
    def realtime_output_path(self) -> Path:
        return self.output_dir / "realtime_output.json"

    @property
    def classifier_model_path(self) -> Path:
        return self.model_dir / "classifier.joblib"

    def ensure_runtime_dirs(self) -> None:
        """Create local artifact directories without creating tracked data."""

        for directory in (self.data_dir, self.output_dir, self.model_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings()
