"""gpt-image-2 generation client via Mouxihub API.

Layer 6: Sends prompts to gpt-image-2 and returns generated images.
Since gpt-image-2 is a closed API (OpenAI format), we adopt a
compositing-first strategy: the API generates background/scene,
and the product region is always composited from the original.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.config import settings
from backend.services.physical_pipeline import PhysicalModelPipelineClient


class GenerationClient:
    """Client for gpt-image-2 image generation via Mouxihub."""

    def __init__(
        self, physical_client: PhysicalModelPipelineClient | None = None
    ) -> None:
        self.base_url = settings.mouxihub_base_url.rstrip("/")
        self.api_key = settings.mouxihub_api_key
        self.model = settings.gen_model_name
        self._client: httpx.AsyncClient | None = None
        self._physical_client = physical_client or PhysicalModelPipelineClient()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=180.0,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
    )
    async def generate(
        self,
        prompt: str,
        size: str = "1024x1024",
        quality: str = "standard",
        style: str = "vivid",
        reference_image_path: str | None = None,
        product_mask_path: str | None = None,
        product_layer_path: str | None = None,
        control_signal_paths: dict[str, str] | None = None,
        material_map_paths: dict[str, str] | None = None,
        part_relations: list[dict] | None = None,
        force_physical: bool = False,
        force_mouxihub: bool = False,
    ) -> bytes:
        """Generate an image via gpt-image-2.

        Args:
            prompt: Full 4-layer prompt text.
            size: Image size (e.g., "1024x1024", "1792x1024").
            quality: "standard" or "hd".
            style: "vivid" or "natural".
            reference_image_path: Optional path to reference image.

        Returns:
            Raw PNG bytes of the generated image.

        Raises:
            httpx.HTTPStatusError: If API call fails after retries.
        """
        if (
            force_physical
            or (
                not force_mouxihub
                and (
                    settings.generation_backend == "physical"
                    or settings.physical_pipeline_required
                )
            )
        ):
            missing = []
            if not reference_image_path:
                missing.append("reference_image_path")
            if not product_mask_path:
                missing.append("product_mask_path")
            if not product_layer_path:
                missing.append("product_layer_path")
            if missing:
                raise ValueError(
                    "Physical generation requires: " + ", ".join(missing)
                )
            return await self._physical_client.generate(
                prompt=prompt,
                size=size,
                quality=quality,
                style=style,
                reference_image_path=reference_image_path,
                product_mask_path=product_mask_path,
                product_layer_path=product_layer_path,
                control_signal_paths=control_signal_paths or {},
                material_map_paths=material_map_paths or {},
                part_relations=part_relations or [],
            )

        client = await self._get_client()

        payload: dict = {
            "model": self.model,
            "prompt": prompt,
            "n": 1,
            "size": size,
            "quality": quality,
            "style": style,
        }

        # If reference image provided, include it as input
        if reference_image_path:
            img = Image.open(reference_image_path).convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            payload["image"] = f"data:image/png;base64,{b64}"

        response = await client.post("/v1/images/generations", json=payload)
        response.raise_for_status()
        data = response.json()

        # Get image data — handle both url and b64_json response formats
        item = data["data"][0]
        if "b64_json" in item and item["b64_json"]:
            return base64.b64decode(item["b64_json"])
        elif "url" in item and item["url"]:
            # Download from URL
            img_resp = await client.get(item["url"])
            img_resp.raise_for_status()
            return img_resp.content
        else:
            raise ValueError(
                f"Unexpected gpt-image-2 response format: {list(item.keys())}"
            )

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
        await self._physical_client.close()
