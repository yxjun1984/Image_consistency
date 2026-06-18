"""Helpers for loading locally cached ML models."""

from __future__ import annotations

from pathlib import Path

from backend.config import settings


def resolve_dinov2_model() -> tuple[str, bool]:
    """Return the DINOv2 model source and whether loading must stay local."""
    local_dir = Path(settings.dinov2_local_dir)
    if local_dir.exists() and any(local_dir.iterdir()):
        return str(local_dir), True
    if settings.dinov2_local_files_only:
        raise RuntimeError(
            "DINOv2 local model cache is missing. Run "
            "`python scripts/download_dinov2.py` once, or set "
            "DINOV2_LOCAL_FILES_ONLY=false to allow online loading."
        )
    return settings.dinov2_model_name, False
