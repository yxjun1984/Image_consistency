"""Client for physical-grade product generation model services.

The local project can preserve product pixels during final compositing, but the
design's strict path requires real model conditioning during denoising:
SAM2/GroundingDINO masks, ControlNet control maps, IP-Adapter identity tokens,
Reference ControlNet appearance lock, and masked diffusion.

This client defines the HTTP contract used by that strict path. The service
behind it can be ComfyUI, a custom Diffusers app, or any model server that
implements the same JSON schema.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from backend.config import settings


def _is_retryable_physical_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class PhysicalPipelineConfigurationError(RuntimeError):
    """Raised when strict physical mode is requested without a model service."""


class PhysicalPipelineResponseError(RuntimeError):
    """Raised when the model service response is incomplete or invalid."""


class PhysicalModelPipelineClient:
    """HTTP client for segmentation, control preprocessing, and generation."""

    def __init__(self) -> None:
        self.base_url = settings.physical_pipeline_base_url.rstrip("/")
        self.api_key = settings.physical_pipeline_api_key
        self._client: httpx.AsyncClient | None = None

    def ensure_configured(self, operation: str) -> None:
        """Fail early when strict mode has no physical model service."""
        if not self.base_url:
            raise PhysicalPipelineConfigurationError(
                "Physical pipeline is required for "
                f"{operation}, but PHYSICAL_PIPELINE_BASE_URL is not set."
            )

    async def _get_client(self) -> httpx.AsyncClient:
        self.ensure_configured("model inference")
        if self._client is None:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=settings.physical_pipeline_timeout_s,
                headers=headers,
            )
        return self._client

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def segment(self, image_path: str, job_id: str) -> dict[str, Any]:
        """Run physical SAM2/GroundingDINO segmentation."""
        client = await self._get_client()
        payload = {
            "job_id": job_id,
            "image": self._encode_image_file(image_path),
            "required_outputs": ["product", "background", "parts", "materials"],
            "models": {
                "segmenter": settings.physical_segmenter_model,
                "requires_precise_product_mask": True,
                "requires_part_masks": True,
                "requires_material_masks": True,
            },
        }
        response = await client.post(settings.physical_segment_endpoint, json=payload)
        response.raise_for_status()
        data = response.json()

        masks = data.get("masks", data)
        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        product_path = self._save_image_payload(
            masks.get("product"), mask_dir / "product_mask.png", "product mask"
        )
        background_path = self._save_image_payload(
            masks.get("background"),
            mask_dir / "background_mask.png",
            "background mask",
        )
        part_paths = self._save_named_image_group(
            masks.get("parts"), mask_dir, "part", "part masks"
        )
        material_paths = self._save_named_image_group(
            masks.get("materials"), mask_dir, "material", "material masks"
        )

        return {
            "product": product_path,
            "background": background_path,
            "parts": part_paths,
            "materials": material_paths,
            "provider": "physical",
            "models": data.get("models", payload["models"]),
        }

    async def build_control_signals(
        self,
        image_path: str,
        product_mask_path: str,
        job_id: str,
        material_map_paths: dict[str, str] | None = None,
        part_mask_paths: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Build Canny/depth/normal/soft-edge/tile controls with model service."""
        client = await self._get_client()
        payload = {
            "job_id": job_id,
            "image": self._encode_image_file(image_path),
            "product_mask": self._encode_image_file(product_mask_path),
            "material_maps": self._encode_named_files(material_map_paths or {}),
            "part_masks": self._encode_named_files(part_mask_paths or {}),
            "required_outputs": ["canny", "depth", "normal", "softedge", "tile"],
            "models": {
                "depth": settings.physical_depth_model,
                "normal": settings.physical_normal_model,
                "control_preprocessor": "controlnet-aux",
            },
        }
        response = await client.post(settings.physical_controls_endpoint, json=payload)
        response.raise_for_status()
        data = response.json()

        controls = data.get("controls", data)
        control_dir = Path(settings.storage_dir) / "controls" / job_id
        control_dir.mkdir(parents=True, exist_ok=True)

        paths: dict[str, str] = {}
        for name in ("canny", "depth", "normal", "softedge", "tile"):
            value = controls.get(name)
            if value is None and name in ("softedge", "tile"):
                continue
            paths[name] = self._save_image_payload(
                value, control_dir / f"{name}.png", f"{name} control"
            )

        missing = [name for name in ("canny", "depth", "normal") if name not in paths]
        if missing:
            raise PhysicalPipelineResponseError(
                "Physical control service did not return required controls: "
                + ", ".join(missing)
            )
        return paths

    async def generate(
        self,
        *,
        prompt: str,
        size: str,
        reference_image_path: str,
        product_mask_path: str,
        product_layer_path: str,
        control_signal_paths: dict[str, str],
        material_map_paths: dict[str, str],
        part_relations: list[dict[str, Any]],
        quality: str = "standard",
        style: str = "vivid",
    ) -> bytes:
        """Generate scene/background with physical identity-lock constraints."""
        return await self._generate_with_retry(
            prompt=prompt,
            size=size,
            reference_image_path=reference_image_path,
            product_mask_path=product_mask_path,
            product_layer_path=product_layer_path,
            control_signal_paths=control_signal_paths,
            material_map_paths=material_map_paths,
            part_relations=part_relations,
            quality=quality,
            style=style,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception(_is_retryable_physical_error),
    )
    async def _generate_with_retry(
        self,
        *,
        prompt: str,
        size: str,
        reference_image_path: str,
        product_mask_path: str,
        product_layer_path: str,
        control_signal_paths: dict[str, str],
        material_map_paths: dict[str, str],
        part_relations: list[dict[str, Any]],
        quality: str,
        style: str,
    ) -> bytes:
        client = await self._get_client()
        width, height = self._parse_size(size)
        payload = {
            "model": settings.physical_generation_model,
            "prompt": prompt,
            "size": {"width": width, "height": height},
            "quality": quality,
            "style": style,
            "reference_image": self._encode_image_file(reference_image_path),
            "product_mask": self._encode_image_file(product_mask_path),
            "product_layer": self._encode_image_file(product_layer_path),
            "controls": self._encode_named_files(control_signal_paths),
            "material_maps": self._encode_named_files(material_map_paths),
            "part_relations": part_relations,
            "constraints": {
                "ip_adapter": {
                    "enabled": True,
                    "weight": 1.0,
                    "color_preserve": True,
                    "reference": "reference_image",
                },
                "reference_controlnet": {
                    "enabled": True,
                    "weight": 1.0,
                    "reference": "reference_image",
                },
                "controlnets": {
                    "canny": {"enabled": "canny" in control_signal_paths, "weight": 1.0},
                    "depth": {"enabled": "depth" in control_signal_paths, "weight": 0.5},
                    "normal": {"enabled": "normal" in control_signal_paths, "weight": 0.5},
                    "tile": {"enabled": "tile" in control_signal_paths, "weight": 1.0},
                    "softedge": {
                        "enabled": "softedge" in control_signal_paths,
                        "weight": 0.6,
                    },
                },
                "masked_diffusion": {
                    "enabled": True,
                    "locked_region": "product_mask",
                    "editable_region": "inverse_product_mask",
                    "source_pixels": "product_layer",
                    "preserve_product_latents_each_step": True,
                    "restore_product_latents_after_each_step": True,
                    "denoise_locked_region": False,
                    "allow_background_regeneration": True,
                },
                "background_exclusion": {
                    "enabled": True,
                    "allowed_product_instances": 1,
                    "forbid_duplicate_products": True,
                    "forbid_product_like_props": True,
                    "forbid_packaging_or_accessories": True,
                    "forbid_reflections_or_alternate_views": True,
                    "clean_product_placement_halo": True,
                },
                "post_composite_pixel_lock": False,
            },
        }
        response = await client.post(
            settings.physical_generate_endpoint,
            json=payload,
            timeout=settings.physical_generation_timeout_s,
        )
        response.raise_for_status()
        data = response.json()
        return self._extract_generated_bytes(data)

    @staticmethod
    def _parse_size(size: str) -> tuple[int, int]:
        try:
            width_s, height_s = size.lower().split("x", 1)
            return int(width_s), int(height_s)
        except Exception as exc:
            raise ValueError(f"Invalid generation size: {size}") from exc

    @staticmethod
    def _encode_image_file(path: str) -> dict[str, str]:
        img = Image.open(path)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return {
            "mime_type": "image/png",
            "data": base64.b64encode(buf.getvalue()).decode("utf-8"),
        }

    def _encode_named_files(self, paths: dict[str, str]) -> dict[str, dict[str, str]]:
        return {name: self._encode_image_file(path) for name, path in paths.items()}

    def _save_named_image_group(
        self,
        values: Any,
        output_dir: Path,
        filename_prefix: str,
        label: str,
    ) -> dict[str, str]:
        if not isinstance(values, dict):
            raise PhysicalPipelineResponseError(
                f"Physical segmentation service did not return {label}."
            )

        paths: dict[str, str] = {}
        for raw_name, value in values.items():
            safe_name = self._safe_filename(str(raw_name))
            filename = f"{filename_prefix}_{safe_name}.png"
            paths[str(raw_name)] = self._save_image_payload(
                value, output_dir / filename, f"{label}.{raw_name}"
            )
        return paths

    @staticmethod
    def _safe_filename(value: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
        return safe[:80] or "unnamed"

    def _save_image_payload(self, value: Any, path: Path, label: str) -> str:
        image_bytes = self._decode_image_payload(value, label)
        Image.open(io.BytesIO(image_bytes)).save(path)
        return str(path)

    def _decode_image_payload(self, value: Any, label: str) -> bytes:
        if value is None:
            raise PhysicalPipelineResponseError(f"Missing {label} in model response.")
        if isinstance(value, dict):
            value = (
                value.get("data")
                or value.get("base64")
                or value.get("b64")
                or value.get("b64_json")
                or value.get("data_uri")
            )
        if not isinstance(value, str) or not value:
            raise PhysicalPipelineResponseError(f"Invalid {label} in model response.")

        if value.startswith("data:"):
            _header, value = value.split(",", 1)
        try:
            return base64.b64decode(value)
        except Exception as exc:
            raise PhysicalPipelineResponseError(
                f"Invalid base64 payload for {label}."
            ) from exc

    def _extract_generated_bytes(self, data: dict[str, Any]) -> bytes:
        if "image" in data:
            return self._decode_image_payload(data["image"], "generated image")
        if "b64_json" in data:
            return self._decode_image_payload(data["b64_json"], "generated image")
        if "data" in data and isinstance(data["data"], list) and data["data"]:
            item = data["data"][0]
            if isinstance(item, dict):
                return self._decode_image_payload(
                    item.get("image") or item.get("b64_json") or item.get("data"),
                    "generated image",
                )
        raise PhysicalPipelineResponseError(
            "Physical generation service did not return a generated image."
        )
