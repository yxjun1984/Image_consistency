"""Download ControlNet and IP-Adapter assets for strict local generation."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "storage" / "models"

ASSETS = [
    (
        "diffusers/controlnet-canny-sdxl-1.0",
        MODEL_ROOT / "controlnet-canny-sdxl",
        ["*.msgpack", "*.onnx", "*.bin"],
    ),
    (
        "diffusers/controlnet-depth-sdxl-1.0",
        MODEL_ROOT / "controlnet-depth-sdxl",
        ["*.msgpack", "*.onnx", "*.bin"],
    ),
    (
        "h94/IP-Adapter",
        MODEL_ROOT / "ip-adapter",
        [
            "*.msgpack",
            "*.onnx",
            "*.bin",
            "models/*",
            "sdxl_models/*vit-G*",
            "sdxl_models/*plus*",
            "sdxl_models/*face*",
        ],
    ),
]


def main() -> None:
    MODEL_ROOT.mkdir(parents=True, exist_ok=True)
    for repo_id, target, ignore_patterns in ASSETS:
        target.mkdir(parents=True, exist_ok=True)
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=str(target),
            ignore_patterns=ignore_patterns,
        )
        print(f"{repo_id} cached at: {Path(path).resolve()}")

    print()
    print("Set these environment variables:")
    print(f"STRICT_CONTROLNET_CANNY={MODEL_ROOT / 'controlnet-canny-sdxl'}")
    print(f"STRICT_CONTROLNET_DEPTH={MODEL_ROOT / 'controlnet-depth-sdxl'}")
    print(f"STRICT_IP_ADAPTER_PATH={MODEL_ROOT / 'ip-adapter'}")
    print("STRICT_IP_ADAPTER_SUBFOLDER=sdxl_models")
    print("STRICT_IP_ADAPTER_WEIGHT_NAME=ip-adapter_sdxl.safetensors")


if __name__ == "__main__":
    main()
