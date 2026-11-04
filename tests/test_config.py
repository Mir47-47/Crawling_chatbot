from pathlib import Path

from src.config import PROJECT_ROOT, Settings, settings


def test_default_paths_are_anchored_to_project_root() -> None:
    assert settings.project_root == PROJECT_ROOT
    assert settings.train_path == PROJECT_ROOT / "data" / "train.json"
    assert settings.classifier_model_path == PROJECT_ROOT / "model" / "classifier.joblib"


def test_runtime_directories_can_be_prepared_in_an_explicit_root(tmp_path: Path) -> None:
    local_settings = Settings(project_root=tmp_path)

    local_settings.ensure_runtime_dirs()

    assert all(
        directory.is_dir()
        for directory in (
            local_settings.data_dir,
            local_settings.output_dir,
            local_settings.model_dir,
            local_settings.cache_dir,
        )
    )
