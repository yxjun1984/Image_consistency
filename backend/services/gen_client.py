"""gpt-image-2 generation client via Mouxihub API.

Layer 6: Prefer masked image editing for Mouxihub so the remote model fills the
scene around a fixed product canvas instead of repainting the product. The edit
return image is verified directly; local paste-back is not a success path.
"""

from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path

import httpx
from PIL import Image
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from backend.config import settings
from backend.services.physical_pipeline import PhysicalModelPipelineClient


def _is_retryable_generation_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


class GenerationClient:
    """Client for gpt-image-2 image generation via Mouxihub."""

    def __init__(
        self, physical_client: PhysicalModelPipelineClient | None = None
    ) -> None:
        self.base_url = self._normalize_base_url(settings.mouxihub_base_url)
        self.api_key = settings.mouxihub_api_key
        self.model = settings.gen_model_name
        self._client: httpx.AsyncClient | None = None
        self._physical_client = physical_client or PhysicalModelPipelineClient()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=httpx.Timeout(
                    settings.mouxihub_timeout_s,
                    connect=min(30.0, settings.mouxihub_timeout_s),
                ),
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception(_is_retryable_generation_error),
    )
    async def generate(
        self,
        prompt: str,
        size: str = "1024x1024",
        quality: str = "standard",
        style: str = "vivid",
        reference_image_path: str | None = None,
        additional_reference_paths: list[str] | None = None,
        product_mask_path: str | None = None,
        product_layer_path: str | None = None,
        control_signal_paths: dict[str, str] | None = None,
        material_map_paths: dict[str, str] | None = None,
        part_relations: list[dict] | None = None,
        identity_embedding_path: str | None = None,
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
        if product_mask_path and product_layer_path:
            return await self._edit_with_mouxihub(
                client=client,
                prompt=prompt,
                size=size,
                quality=quality,
                style=style,
                reference_image_path=reference_image_path,
                additional_reference_paths=additional_reference_paths or [],
                product_mask_path=product_mask_path,
                product_layer_path=product_layer_path,
                control_signal_paths=control_signal_paths or {},
                material_map_paths=material_map_paths or {},
                part_relations=part_relations or [],
                identity_embedding_path=identity_embedding_path,
            )

        payload: dict = {
            "model": self.model,
            "prompt": self._append_mouxihub_grounding_manifest(
                prompt=prompt,
                reference_image_path=reference_image_path,
                product_mask_path=product_mask_path,
                product_layer_path=product_layer_path,
                control_signal_paths=control_signal_paths or {},
                material_map_paths=material_map_paths or {},
                part_relations=part_relations or [],
                identity_embedding_path=identity_embedding_path,
            ),
            "n": 3,
            "size": size,
            "quality": quality,
            "style": style,
        }

        if reference_image_path:
            encoded = self._encode_image_data_uri(
                reference_image_path,
                role="reference_image",
            )
            payload["image"] = encoded

        response = await client.post("v1/images/generations", json=payload)
        self._print_mouxihub_response(
            endpoint="/v1/images/generations",
            response=response,
        )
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

    async def _edit_with_mouxihub(
        self,
        *,
        client: httpx.AsyncClient,
        prompt: str,
        size: str,
        quality: str,
        style: str,
        reference_image_path: str | None,
        additional_reference_paths: list[str] | None = None,
        product_mask_path: str,
        product_layer_path: str,
        control_signal_paths: dict[str, str],
        material_map_paths: dict[str, str],
        part_relations: list[dict],
        identity_embedding_path: str | None,
    ) -> bytes:
        """Generate via Mouxihub edits API.

        Scheme A: the canvas sent to Mouxihub has the product region filled
        with a neutral color. Mouxihub paints the scene into the whole canvas
        (the edit mask allows editing everywhere). The local compositor then
        pastes the reference product back — product identity is guaranteed
        locally.

        The mask is inverted from the old approach: now the entire canvas is
        editable. The product layer on the canvas provides positional context
        (so the model knows where to place shadows/surfaces) but the product
        is painted over with a neutral fill to prevent the model from trying
        to "preserve" it.
        """
        import cv2
        import numpy as np

        mode = getattr(settings, "remote_edit_mode", "protect")
        if mode == "protect":
            # Product-visible canvas + protect mask: the model SEES the real
            # product and generates a prompt-faithful scene around a protected
            # region. Identity is carried by the model + prompt and verified —
            # not pasted. (No paste-back on this path.)
            image_png, mask_png, inverted_png = self._build_mouxihub_edit_assets(
                product_layer_path=product_layer_path,
                product_mask_path=product_mask_path,
            )
            remote_masked_edit = True
            self._save_edit_assets_locally(image_png, mask_png, inverted_png)
        else:
            # Legacy scheme-A: gray placeholder + edit-everywhere.
            layer = Image.open(product_layer_path).convert("RGBA")
            mask = Image.open(product_mask_path).convert("L").resize(
                layer.size, Image.Resampling.LANCZOS
            )
            product_alpha = mask.point(lambda value: 255 if value > 24 else 0)
            scene_canvas = Image.new("RGBA", layer.size, (255, 255, 255, 255))
            product_mask_arr = np.array(product_alpha, dtype=np.uint8)
            product_bool = product_mask_arr > 127
            gray_layer = np.full(
                (layer.size[1], layer.size[0], 4), (128, 128, 128, 255), dtype=np.uint8
            )
            scene_canvas_arr = np.array(scene_canvas)
            scene_canvas_arr[product_bool] = gray_layer[product_bool]
            feathered = cv2.GaussianBlur(
                product_mask_arr.astype(np.float32), (5, 5), sigmaX=1.5
            )
            feathered_bool = feathered > 20
            scene_canvas_arr[feathered_bool] = gray_layer[feathered_bool]
            scene_canvas = Image.fromarray(scene_canvas_arr, "RGBA")
            edit_mask = Image.new("RGBA", layer.size, (255, 255, 255, 0))
            canvas_buf = io.BytesIO()
            mask_buf = io.BytesIO()
            scene_canvas.save(canvas_buf, format="PNG", optimize=True, compress_level=9)
            edit_mask.save(mask_buf, format="PNG", optimize=True, compress_level=9)
            image_png = canvas_buf.getvalue()
            mask_png = mask_buf.getvalue()
            remote_masked_edit = False
            self._save_edit_assets_locally(image_png, mask_png, mask_png)

        data = {
            "model": self.model,
            "prompt": self._append_mouxihub_grounding_manifest(
                prompt=prompt,
                reference_image_path=reference_image_path,
                product_mask_path=product_mask_path,
                product_layer_path=product_layer_path,
                control_signal_paths=control_signal_paths,
                material_map_paths=material_map_paths,
                part_relations=part_relations,
                identity_embedding_path=identity_embedding_path,
                remote_masked_edit=remote_masked_edit,
            ),
            "size": size,
            "quality": quality,
            "style": style,
        }
        files = {
            "image": ("scene_canvas.png", image_png, "image/png"),
            "mask": ("editable_mask.png", mask_png, "image/png"),
        }
        if reference_image_path:
            files["reference_image"] = (
                "product_reference.png",
                self._image_file_bytes(reference_image_path, role="reference_image"),
                "image/png",
            )
        # Send at most 1 additional product view alongside the anchor reference
        # to keep the upload payload lean and avoid Mouxihub timeouts.
        ref_paths = (additional_reference_paths or [])[:1]
        for idx, ref_path in enumerate(ref_paths, start=1):
            ext = ref_path.rsplit(".", 1)[-1] if "." in ref_path else "png"
            files[f"reference_{idx}"] = (
                f"product_reference_{idx}.{ext}",
                self._image_file_bytes(ref_path, role="reference_image"),
                "image/png",
            )

        response = await client.post("v1/images/edits", data=data, files=files)
        self._print_mouxihub_response(
            endpoint="/v1/images/edits",
            response=response,
        )
        response.raise_for_status()
        return await self._image_bytes_from_response(client, response)

    @staticmethod
    def _save_edit_assets_locally(
        image_png: bytes, mask_png: bytes, inverted_mask_png: bytes,
    ) -> None:
        """Persist canvas + masks for post-failure inspection."""
        try:
            trace_dir = Path(settings.storage_dir) / "edit_assets"
            trace_dir.mkdir(parents=True, exist_ok=True)
            ts_str = time.strftime("%Y%m%d_%H%M%S")
            (trace_dir / f"canvas_{ts_str}.png").write_bytes(image_png)
            (trace_dir / f"mask_{ts_str}.png").write_bytes(mask_png)
            (trace_dir / f"mask_inverted_{ts_str}.png").write_bytes(inverted_mask_png)
        except Exception:
            # Non-critical: failures here should never block generation.
            pass

    @staticmethod
    def _normalize_base_url(raw_url: str) -> str:
        url = httpx.URL((raw_url or "").rstrip("/") or "https://apicn.mouxihub.com")
        base = f"{url.scheme}://{url.host}"
        if url.port is not None:
            base = f"{base}:{url.port}"
        return base

    @staticmethod
    def _append_mouxihub_grounding_manifest(
        *,
        prompt: str,
        reference_image_path: str | None,
        product_mask_path: str | None,
        product_layer_path: str | None,
        control_signal_paths: dict[str, str],
        material_map_paths: dict[str, str],
        part_relations: list[dict],
        identity_embedding_path: str | None,
        remote_masked_edit: bool = False,
    ) -> str:
        controls = ", ".join(sorted(control_signal_paths)) or "none"
        materials = ", ".join(sorted(material_map_paths)) or "none"
        part_count = len(part_relations)
        remote_mode = (
            "Remote masked image editing is active: the image field contains the "
            "locked product canvas and the mask permits editing only outside the "
            "product region. THE RETURNED IMAGE ITSELF must contain the exact "
            "reference product pixels inside the product region. No post-processing "
            "will fix drift. Do not redraw, reshape, recolor, retouch, replace, "
            "or cover any protected product pixels."
            if remote_masked_edit
            else (
                "The remote image API receives a vendor-compatible product "
                "reference contact sheet in the scalar image field."
            )
        )
        manifest = (
            "\n\n# LOCAL GROUNDING MANIFEST\n"
            f"{remote_mode} "
            "Product mask, product cutout layer, control maps, material maps, "
            "part relations, and identity embedding are sent as multi-modal "
            "reference assets to guide product preservation.\n"
            f"- reference_image_provided: {bool(reference_image_path)}\n"
            f"- product_mask_available_locally: {bool(product_mask_path)}\n"
            f"- product_layer_available_locally: {bool(product_layer_path)}\n"
            f"- remote_masked_edit: {remote_masked_edit}\n"
            f"- control_maps_available_locally: {controls}\n"
            f"- material_maps_available_locally: {materials}\n"
            f"- part_relation_count: {part_count}\n"
            f"- identity_embedding_available_locally: {bool(identity_embedding_path)}"
        )
        return f"{prompt}{manifest}"

    @staticmethod
    def _encode_image_data_uri(
        path: str,
        *,
        role: str = "image",
        max_side_override: int | None = None,
    ) -> str:
        img = Image.open(path)
        # Product reference images get much higher resolution so the model
        # can see fine details (texture, edges, logos) that drive identity.
        if max_side_override is not None:
            max_side = max_side_override
        elif "reference_image" in role:
            max_side = max(256, int(settings.mouxihub_grounding_max_side_product))
        else:
            max_side = max(256, int(settings.mouxihub_grounding_max_side))
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        prefer_png = any(
            marker in role
            for marker in ("mask", "material", "reference_image")
        )
        buf = io.BytesIO()
        if prefer_png:
            if img.mode not in ("L", "RGB", "RGBA"):
                img = img.convert("RGB")
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
            # PNG can be huge; if over 2MB, re-encode as high-quality JPEG
            if buf.tell() > 2_000_000:
                buf.seek(0)
                buf.truncate()
                if img.mode in ("RGBA", "LA", "P"):
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    background.paste(
                        img.convert("RGBA"),
                        mask=img.convert("RGBA").getchannel("A"),
                    )
                    img = background
                else:
                    img = img.convert("RGB")
                img.save(buf, format="JPEG", quality=90, optimize=True)
                mime = "image/jpeg"
        else:
            if img.mode in ("RGBA", "P", "LA"):
                img = img.convert("RGBA")
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.getchannel("A"))
                img = background
            else:
                img = img.convert("RGB")
            quality = _adaptive_jpeg_quality(buf_size_hint=img.size[0] * img.size[1])
            img.save(buf, format="JPEG", quality=quality, optimize=True)
            mime = "image/jpeg"
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _build_mouxihub_edit_assets(
        *,
        product_layer_path: str,
        product_mask_path: str,
    ) -> tuple[bytes, bytes, bytes]:
        import cv2
        import numpy as np

        layer = Image.open(product_layer_path).convert("RGBA")
        mask = Image.open(product_mask_path).convert("L").resize(
            layer.size,
            Image.Resampling.LANCZOS,
        )
        product_alpha = mask.point(lambda value: 255 if value > 24 else 0)

        # Feather the mask edge (3px Gaussian blur) for a natural blend
        mask_np = np.array(product_alpha, dtype=np.float32)
        feathered = cv2.GaussianBlur(mask_np, (5, 5), sigmaX=1.5)
        protected_alpha = Image.fromarray(feathered.astype(np.uint8))

        image = Image.new("RGBA", layer.size, (255, 255, 255, 255))
        image.paste(layer, (0, 0), product_alpha)

        edit_mask = Image.new("RGBA", layer.size, (255, 255, 255, 0))
        preserve = Image.new("RGBA", layer.size, (0, 0, 0, 255))
        edit_mask.paste(preserve, (0, 0), protected_alpha)

        # --- Mask validity assertion ---
        # The Mouxihub edits API uses mask alpha to decide what to preserve:
        #   - alpha=255 (opaque) → protected, must be left unchanged
        #   - alpha=0   (transparent) → editable, scene is generated here
        # Guard against a degenerate mask where the protected region is < 1% of
        # the canvas, which means the model has effectively no product to lock.
        mask_arr = np.array(edit_mask)
        protected_pixels = int((mask_arr[:, :, 3] > 127).sum())
        total_pixels = mask_arr.shape[0] * mask_arr.shape[1]
        protected_ratio = protected_pixels / total_pixels if total_pixels else 0.0
        if protected_ratio < 0.01:
            raise ValueError(
                f"Edit mask has no meaningful protected region "
                f"({protected_pixels}/{total_pixels} = {protected_ratio:.4f})"
            )

        image_buf = io.BytesIO()
        mask_buf = io.BytesIO()
        image.save(image_buf, format="PNG", optimize=True, compress_level=9)
        edit_mask.save(mask_buf, format="PNG", optimize=True, compress_level=9)

        # Build an inverted mask for debugging mask-semantic issues.
        flattened = list(edit_mask.getdata())
        inverted = Image.new("RGBA", layer.size)
        inverted.putdata(list(tuple((255 - r, 255 - g, 255 - b, a)) for r, g, b, a in flattened))
        inverted_buf = io.BytesIO()
        inverted.save(inverted_buf, format="PNG", optimize=True, compress_level=9)

        return image_buf.getvalue(), mask_buf.getvalue(), inverted_buf.getvalue()

    @staticmethod
    def _image_file_bytes(path: str, *, role: str = "image") -> bytes:
        """Read image file bytes directly, avoiding encode-decode round-trip.

        Applies adaptive JPEG compression for large files to keep the upload
        payload within Mouxihub's practical limits.
        """
        img = Image.open(path)
        if "reference_image" in role:
            max_side = max(256, int(settings.mouxihub_grounding_max_side_product))
        elif "image" in role:
            max_side = max(256, int(settings.mouxihub_grounding_max_side))
        else:
            max_side = max(256, int(settings.mouxihub_grounding_max_side))
        if max(img.size) > max_side:
            img = img.copy()
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        prefer_png = any(
            marker in role
            for marker in ("mask", "material", "reference_image")
        )
        buf = io.BytesIO()
        if prefer_png:
            if img.mode not in ("L", "RGB", "RGBA"):
                img = img.convert("RGB")
            img.save(buf, format="PNG", optimize=True)
            # PNG can be huge; if over 2MB, re-encode as high-quality JPEG
            if buf.tell() > 2_000_000:
                buf.seek(0)
                buf.truncate()
                if img.mode in ("RGBA", "LA", "P"):
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    background.paste(
                        img.convert("RGBA"),
                        mask=img.convert("RGBA").getchannel("A"),
                    )
                    img = background
                else:
                    img = img.convert("RGB")
                img.save(buf, format="JPEG", quality=90, optimize=True)
        else:
            if img.mode in ("RGBA", "P", "LA"):
                img = img.convert("RGBA")
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.getchannel("A"))
                img = background
            else:
                img = img.convert("RGB")
            quality = _adaptive_jpeg_quality(buf_size_hint=img.size[0] * img.size[1])
            img.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    @staticmethod
    async def _image_bytes_from_response(
        client: httpx.AsyncClient,
        response: httpx.Response,
    ) -> bytes:
        data = response.json()
        item = data["data"][0]
        if "b64_json" in item and item["b64_json"]:
            return base64.b64decode(item["b64_json"])
        if "url" in item and item["url"]:
            img_resp = await client.get(item["url"])
            img_resp.raise_for_status()
            return img_resp.content
        raise ValueError(
            f"Unexpected gpt-image-2 response format: {list(item.keys())}"
        )

    @staticmethod
    def _print_mouxihub_response(
        *,
        endpoint: str,
        response: httpx.Response,
    ) -> None:
        if not settings.mouxihub_debug_print:
            return

        status_code = getattr(response, "status_code", "unknown")
        print(f"[Mouxihub] endpoint={endpoint} status={status_code}")
        try:
            payload = response.json()
        except Exception:
            text = response.text.replace("\n", "\\n")
            print(f"[Mouxihub] response_text={text[:2000]}")
            return

        if not isinstance(payload, dict):
            print(f"[Mouxihub] response_type={type(payload).__name__}")
            return

        print(f"[Mouxihub] response_keys={sorted(payload.keys())}")
        if "error" in payload:
            print(f"[Mouxihub] error={payload['error']}")
        data = payload.get("data")
        if isinstance(data, list):
            print(f"[Mouxihub] data_count={len(data)}")
            for index, item in enumerate(data[:3]):
                if not isinstance(item, dict):
                    print(f"[Mouxihub] data[{index}]={type(item).__name__}")
                    continue
                summary = {
                    key: value
                    for key, value in item.items()
                    if key not in ("b64_json", "image", "images", "url")
                }
                print(f"[Mouxihub] data[{index}]={summary}")


def _adaptive_jpeg_quality(buf_size_hint: int) -> int:
    """Choose JPEG quality based on image pixel count to keep files small.

    Images with >1M pixels get quality 70, 500k-1M get 80, smaller get 90.
    This keeps base64 payloads within practical limits for the Mouxihub API.
    """
    if buf_size_hint > 1_000_000:
        return 70
    if buf_size_hint > 500_000:
        return 80
    return 90
