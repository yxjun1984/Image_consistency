"""Download DINOv2 assets for offline analysis and verification."""

from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import settings


def main() -> None:
    target = Path(settings.dinov2_local_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=settings.dinov2_model_name,
        local_dir=str(target),
    )
    print(f"DINOv2 model cached at: {path}")


if __name__ == "__main__":
    main()
