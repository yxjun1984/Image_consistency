"""Download strict diffusion assets for offline local generation."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import settings


DEFAULT_REPO_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
DEFAULT_LOCAL_DIR = ROOT / "storage" / "models" / "sdxl-inpainting"


def main() -> None:
    repo_id = os.getenv("STRICT_DIFFUSION_REPO_ID", DEFAULT_REPO_ID)
    configured = Path(settings.strict_diffusion_model_id)
    target = (
        configured
        if configured.is_absolute() or configured.parts[:2] != ("diffusers",)
        else DEFAULT_LOCAL_DIR
    )
    target.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        ignore_patterns=["*.msgpack", "*.onnx", "*.bin"],
    )
    print(f"Strict diffusion model cached at: {path}")
    print(f"Set STRICT_DIFFUSION_MODEL_ID={Path(path).resolve()}")


if __name__ == "__main__":
    main()
