from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import settings
from backend.services.model_cache import resolve_dinov2_model


def test_dinov2_uses_local_cache_when_available(tmp_path: Path, monkeypatch) -> None:
    model_dir = tmp_path / "dinov2-base"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(settings, "dinov2_local_dir", str(model_dir))
    monkeypatch.setattr(settings, "dinov2_local_files_only", True)

    model_source, local_files_only = resolve_dinov2_model()

    assert model_source == str(model_dir)
    assert local_files_only is True


def test_dinov2_local_only_fails_fast_when_cache_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "dinov2_local_dir", str(tmp_path / "missing"))
    monkeypatch.setattr(settings, "dinov2_local_files_only", True)

    with pytest.raises(RuntimeError, match="download_dinov2.py"):
        resolve_dinov2_model()
