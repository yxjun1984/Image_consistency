"""Standalone strict Diffusers model service.

Run separately from the product API:

    uvicorn backend.strict_diffusion_service:app --host 127.0.0.1 --port 9001

This service implements the HTTP contract used by PhysicalModelPipelineClient.
Segmentation/control endpoints provide deterministic local preprocessing. The
generation endpoint requires a real Diffusers SDXL inpaint deployment and uses
per-step product-mask latent restoration plus final product pixel lock.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
from dotenv import load_dotenv


load_dotenv()

app = FastAPI(title="ProductGen Strict Diffusers Service", version="0.1.0")


def _looks_like_local_path(value: str) -> bool:
    path = Path(value)
    return (
        path.is_absolute()
        or value.startswith(".")
        or "\\" in value
        or len(path.parts) > 2
    )


class ImagePayload(BaseModel):
    mime_type: str = "image/png"
    data: str


class SegmentRequest(BaseModel):
    job_id: str
    image: ImagePayload
    required_outputs: list[str] = []
    models: dict[str, Any] = {}


class ControlsRequest(BaseModel):
    job_id: str
    image: ImagePayload
    product_mask: ImagePayload
    material_maps: dict[str, ImagePayload] = {}
    part_masks: dict[str, ImagePayload] = {}
    required_outputs: list[str] = []
    models: dict[str, Any] = {}


class GenerateRequest(BaseModel):
    model: str
    prompt: str
    size: dict[str, int]
    reference_image: ImagePayload
    product_mask: ImagePayload
    product_layer: ImagePayload
    controls: dict[str, ImagePayload] = {}
    material_maps: dict[str, ImagePayload] = {}
    part_relations: list[dict[str, Any]] = []
    constraints: dict[str, Any] = {}
    quality: str = "standard"
    style: str = "vivid"


def _decode_image(payload: ImagePayload) -> Image.Image:
    data = payload.data
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")


def _encode_image(image: Image.Image) -> dict[str, str]:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return {
        "mime_type": "image/png",
        "data": base64.b64encode(buf.getvalue()).decode("utf-8"),
    }


def _mask_payload(mask: np.ndarray) -> dict[str, str]:
    return _encode_image(Image.fromarray(mask.astype(np.uint8)))


@app.post("/v1/product/segment")
async def segment(req: SegmentRequest) -> dict[str, Any]:
    image = _decode_image(req.image)
    img_np = np.array(image)
    try:
        from rembg import new_session, remove

        session = new_session("u2net")
        result = remove(
            image,
            session=session,
            only_mask=True,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
        product_mask = np.array(result.convert("L"))
    except Exception:
        # Explicitly basic fallback: non-white foreground.
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        product_mask = np.where(gray < 245, 255, 0).astype(np.uint8)

    product_bool = product_mask > 127
    background = np.where(product_bool, 0, 255).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        product_bool.astype(np.uint8),
        connectivity=8,
    )
    parts: dict[str, dict[str, str]] = {}
    for label in range(1, min(num_labels, 9)):
        if stats[label, cv2.CC_STAT_AREA] > max(16, product_bool.sum() * 0.01):
            parts[f"part_{label}"] = _mask_payload((labels == label) * 255)

    materials = _material_masks(img_np, product_bool)
    if not parts and product_bool.any():
        parts["part_1"] = _mask_payload(product_mask)
    if not materials and product_bool.any():
        materials["material_1"] = _mask_payload(product_mask)

    return {
        "masks": {
            "product": _mask_payload(product_mask),
            "background": _mask_payload(background),
            "parts": parts,
            "materials": materials,
        },
        "models": {
            "segmenter": req.models.get("segmenter", "rembg-u2net"),
            "strict_generation_note": "Replace this endpoint with SAM2/GroundingDINO for production masks.",
        },
    }


def _material_masks(img_np: np.ndarray, product_bool: np.ndarray) -> dict[str, dict[str, str]]:
    pixels = img_np[product_bool]
    if len(pixels) == 0:
        return {}
    k = max(1, min(4, len(pixels) // 200 + 1))
    sample = pixels.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _compactness, labels, centers = cv2.kmeans(
        sample,
        k,
        None,
        criteria,
        3,
        cv2.KMEANS_PP_CENTERS,
    )
    full_labels = np.full(product_bool.shape, -1, dtype=np.int32)
    full_labels[product_bool] = labels.flatten()
    order = np.argsort(-np.bincount(labels.flatten(), minlength=k))
    materials: dict[str, dict[str, str]] = {}
    for rank, cluster_id in enumerate(order, start=1):
        mat_mask = np.where(full_labels == int(cluster_id), 255, 0).astype(np.uint8)
        if mat_mask.sum() == 0:
            continue
        r, g, b = centers[int(cluster_id)].astype(int).tolist()
        materials[f"material_{rank}_{r:02x}{g:02x}{b:02x}"] = _mask_payload(mat_mask)
    return materials


@app.post("/v1/product/controls")
async def controls(req: ControlsRequest) -> dict[str, Any]:
    image = _decode_image(req.image)
    img_np = np.array(image)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 80, 160)
    softedge = cv2.GaussianBlur(canny, (0, 0), sigmaX=2)

    # These are deterministic placeholders. Production deployments should swap
    # in ZoeDepth/DSINE or equivalent model preprocessors behind this API.
    depth = cv2.normalize(255 - gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    normal = np.dstack(
        [
            cv2.normalize(dx, None, 0, 255, cv2.NORM_MINMAX),
            cv2.normalize(dy, None, 0, 255, cv2.NORM_MINMAX),
            np.full_like(gray, 255),
        ]
    ).astype(np.uint8)

    return {
        "controls": {
            "canny": _mask_payload(canny),
            "depth": _mask_payload(depth),
            "normal": _encode_image(Image.fromarray(normal)),
            "softedge": _mask_payload(softedge),
            "tile": _encode_image(image),
        },
        "models": {
            "control_preprocessor": "opencv-basic",
            "strict_generation_note": "Use real depth/normal preprocessors for production lighting and geometry.",
        },
    }


@app.post("/v1/product/generate")
async def generate(req: GenerateRequest) -> dict[str, Any]:
    try:
        engine = StrictDiffusionEngine.from_env(req.model)
        output = engine.generate(req)
    except StrictDiffusionUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"image": _encode_image(output)}


@app.get("/v1/health")
async def health() -> dict[str, Any]:
    payload = StrictDiffusionEngine.from_env(
        os.getenv("PHYSICAL_GENERATION_MODEL", "sdxl-controlnet-ipadapter-inpaint")
    ).health()
    payload["runtime"] = _runtime_diagnostics()
    return payload


def _runtime_diagnostics() -> dict[str, Any]:
    data: dict[str, Any] = {
        "python_executable": sys.executable,
        "cwd": str(Path.cwd()),
        "diffusers_importable": importlib.util.find_spec("diffusers") is not None,
        "accelerate_importable": importlib.util.find_spec("accelerate") is not None,
        "safetensors_importable": importlib.util.find_spec("safetensors") is not None,
    }
    try:
        import torch

        data.update(
            {
                "torch_version": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "torch_cuda_available": bool(torch.cuda.is_available()),
                "torch_device": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else ""
                ),
            }
        )
    except Exception as exc:
        data["torch_error"] = str(exc)
    return data


class StrictDiffusionUnavailable(RuntimeError):
    """Raised when the strict Diffusers runtime is not installed/configured."""


@dataclass
class StrictDiffusionEngine:
    model_id: str
    controlnet_ids: dict[str, str]
    ip_adapter_path: str
    device: str = "cuda"

    @classmethod
    def from_env(cls, requested_model: str) -> "StrictDiffusionEngine":
        model_id = os.getenv("STRICT_DIFFUSION_MODEL_ID", requested_model)
        if not model_id:
            raise StrictDiffusionUnavailable("STRICT_DIFFUSION_MODEL_ID is not set.")
        return cls(
            model_id=model_id,
            controlnet_ids={
                "canny": os.getenv("STRICT_CONTROLNET_CANNY", ""),
                "depth": os.getenv("STRICT_CONTROLNET_DEPTH", ""),
                "normal": os.getenv("STRICT_CONTROLNET_NORMAL", ""),
            },
            ip_adapter_path=os.getenv("STRICT_IP_ADAPTER_PATH", ""),
            device=os.getenv("STRICT_DIFFUSION_DEVICE", "cuda"),
        )

    def generate(self, req: GenerateRequest) -> Image.Image:
        import torch

        self.ensure_available(torch_mod=torch)
        from diffusers import StableDiffusionXLInpaintPipeline

        width = int(req.size.get("width", 1024))
        height = int(req.size.get("height", 1024))
        reference = _decode_image(req.reference_image).resize((width, height))
        product_layer = _decode_image(req.product_layer).resize((width, height))
        mask = _decode_image(req.product_mask).convert("L").resize((width, height))
        mask_np = (np.array(mask) > 127).astype(np.uint8) * 255
        inpaint_base = self._make_product_anchored_inpaint_base(product_layer, mask_np)

        pipe = StableDiffusionXLInpaintPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
            use_safetensors=True,
            local_files_only=True,
        ).to(self.device)

        if self.ip_adapter_path:
            pipe.load_ip_adapter(self.ip_adapter_path)
            pipe.set_ip_adapter_scale(1.0)

        product_latents = self._encode_latents(pipe, product_layer)
        latent_mask = self._latent_mask(mask_np, product_latents, torch)

        def lock_product_latents(pipe_ref, step_index, timestep, callback_kwargs):
            latents = callback_kwargs["latents"]
            noise = torch.randn_like(product_latents)
            timestep_batch = torch.tensor([timestep], device=self.device).long()
            locked = pipe_ref.scheduler.add_noise(product_latents, noise, timestep_batch)
            callback_kwargs["latents"] = latent_mask * locked + (1.0 - latent_mask) * latents
            return callback_kwargs

        result = pipe(
            prompt=self._scene_integrated_prompt(req.prompt),
            image=inpaint_base,
            mask_image=Image.fromarray(np.where(mask_np > 0, 0, 255).astype(np.uint8)),
            ip_adapter_image=reference if self.ip_adapter_path else None,
            width=width,
            height=height,
            num_inference_steps=int(os.getenv("STRICT_DIFFUSION_STEPS", "30")),
            guidance_scale=float(os.getenv("STRICT_DIFFUSION_GUIDANCE", "6.0")),
            callback_on_step_end=lock_product_latents,
            callback_on_step_end_tensor_inputs=["latents"],
        )

        generated = result.images[0].convert("RGB")
        return self._post_pixel_lock_with_scene_integration(generated, product_layer, mask_np)

    def health(self) -> dict[str, Any]:
        checks = self._availability_checks()
        return {
            "status": "ok" if all(item["ok"] for item in checks.values()) else "unavailable",
            "model_id": self.model_id,
            "device": self.device,
            "checks": checks,
        }

    def ensure_available(self, torch_mod: Any | None = None) -> None:
        checks = self._availability_checks(torch_mod=torch_mod)
        failed = [name for name, item in checks.items() if not item["ok"]]
        if failed:
            details = "; ".join(checks[name]["detail"] for name in failed)
            raise StrictDiffusionUnavailable(details)

    def _availability_checks(self, torch_mod: Any | None = None) -> dict[str, dict[str, Any]]:
        checks: dict[str, dict[str, Any]] = {}
        try:
            import diffusers  # noqa: F401
            import safetensors  # noqa: F401

            checks["dependencies"] = {
                "ok": True,
                "detail": "diffusers and safetensors are importable",
            }
        except Exception as exc:
            checks["dependencies"] = {
                "ok": False,
                "detail": (
                    "Install strict generation dependencies: diffusers, accelerate, "
                    f"safetensors. Import error: {exc}"
                ),
            }

        if torch_mod is None:
            try:
                import torch as torch_mod
            except Exception as exc:
                checks["torch"] = {"ok": False, "detail": f"Install torch: {exc}"}
                torch_mod = None
        if torch_mod is not None:
            checks["torch"] = {"ok": True, "detail": "torch is importable"}
            cuda_required = self.device == "cuda"
            cuda_available = bool(torch_mod.cuda.is_available())
            checks["cuda"] = {
                "ok": (not cuda_required) or cuda_available,
                "detail": (
                    "CUDA is available"
                    if cuda_available
                    else "CUDA is required for strict diffusion generation; set STRICT_DIFFUSION_DEVICE=cpu only for local debugging."
                ),
            }

        model_path = Path(self.model_id)
        local_model = model_path.exists()
        looks_local_path = _looks_like_local_path(self.model_id)
        looks_remote_id = "/" in self.model_id and not local_model and not looks_local_path
        checks["model_cache"] = {
            "ok": local_model,
            "detail": (
                f"Using local model path: {model_path}"
                if local_model
                else (
                    f"STRICT_DIFFUSION_MODEL_ID points to a local path that does not exist: {model_path}. Run python scripts/download_strict_diffusion.py."
                    if looks_local_path
                    else (
                    "STRICT_DIFFUSION_MODEL_ID points to a Hub id, but generation "
                    "loads with local_files_only=True. Download the model locally or "
                    "set STRICT_DIFFUSION_MODEL_ID to an existing local directory."
                    if looks_remote_id
                    else f"Using model id/path: {self.model_id}"
                    )
                )
            ),
        }
        return checks

    def _encode_latents(self, pipe: Any, image: Image.Image) -> Any:
        import torch

        arr = np.array(image).astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.to(dtype=pipe.vae.dtype)
        with torch.no_grad():
            latents = pipe.vae.encode(tensor).latent_dist.sample()
        return latents * pipe.vae.config.scaling_factor

    def _latent_mask(self, mask_np: np.ndarray, product_latents: Any, torch_mod: Any) -> Any:
        mask = torch_mod.from_numpy(mask_np.astype(np.float32) / 255.0)
        mask = mask.unsqueeze(0).unsqueeze(0).to(self.device)
        mask = torch_mod.nn.functional.interpolate(
            mask,
            size=product_latents.shape[-2:],
            mode="nearest",
        )
        return mask.to(dtype=product_latents.dtype)

    @staticmethod
    def _scene_integrated_prompt(prompt: str) -> str:
        return (
            f"{prompt}\n\n"
            "Scene integration requirements: generate the environment around the fixed product "
            "as if the product is physically present in the scene. Add natural contact shadow, "
            "ambient occlusion, surface grounding, perspective-consistent floor or support plane, "
            "and coherent light direction. Do not draw, repaint, duplicate, cover, deform, recolor, "
            "or relight the product pixels inside the product mask. The final image must contain "
            "exactly one product instance: the locked reference product. Do not generate extra "
            "products, alternate product views, packaging, accessories, loose parts, reflections, "
            "labels, product-like props, or hallucinated product details in the background."
        )

    @staticmethod
    def _make_product_anchored_inpaint_base(
        product_layer: Image.Image,
        mask_np: np.ndarray,
        background_rgb: tuple[int, int, int] = (128, 128, 128),
    ) -> Image.Image:
        """Build the inpaint init image in the same coordinates as final output.

        The previous implementation used the uploaded reference image resized to
        the target canvas, while the final product was centered/scaled in a
        separate product layer. That mismatch made the model generate a scene in
        one coordinate system and then receive a hard product paste in another.
        """
        product_np = np.array(product_layer)
        base = np.full_like(product_np, background_rgb, dtype=np.uint8)
        mask = mask_np > 127
        base[mask] = product_np[mask]
        return Image.fromarray(base)

    @staticmethod
    def _post_pixel_lock(generated: Image.Image, product_layer: Image.Image, mask_np: np.ndarray) -> Image.Image:
        gen_np = np.array(generated).copy()
        product_np = np.array(product_layer)
        mask = mask_np > 127
        gen_np[mask] = product_np[mask]
        return Image.fromarray(gen_np)

    @classmethod
    def _post_pixel_lock_with_scene_integration(
        cls,
        generated: Image.Image,
        product_layer: Image.Image,
        mask_np: np.ndarray,
    ) -> Image.Image:
        """Preserve product pixels while adding outside-mask grounding cues."""
        gen_np = np.array(generated).copy()
        mask = mask_np > 127

        gen_np = cls._suppress_product_halo_artifacts(gen_np, mask_np)

        shadow = cls._contact_shadow(mask_np)
        if shadow.max() > 0:
            shadow_3 = shadow[..., None]
            gen_np = (
                gen_np.astype(np.float32) * (1.0 - 0.32 * shadow_3)
            ).clip(0, 255).astype(np.uint8)

        return cls._post_pixel_lock(Image.fromarray(gen_np), product_layer, mask_np)

    @staticmethod
    def _suppress_product_halo_artifacts(generated_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
        mask = (mask_np > 127).astype(np.uint8)
        if mask.sum() == 0:
            return generated_np.copy()

        h, w = mask.shape[:2]
        halo_px = max(3, min(18, min(h, w) // 6))
        kernel_size = halo_px * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        cleanup = cv2.dilate(mask, kernel, iterations=1).astype(bool)
        out = generated_np.copy()
        allowed = ~cleanup
        if allowed.sum() < max(1, cleanup.size // 20):
            fill = (
                np.median(out[allowed], axis=0).astype(np.uint8)
                if allowed.any()
                else np.array([128, 128, 128], dtype=np.uint8)
            )
            out[cleanup] = fill
            return out
        try:
            inpaint_mask = (cleanup.astype(np.uint8) * 255)
            return cv2.inpaint(out, inpaint_mask, 7, cv2.INPAINT_TELEA)
        except Exception:
            fill = (
                np.median(out[allowed], axis=0).astype(np.uint8)
                if allowed.any()
                else np.array([128, 128, 128], dtype=np.uint8)
            )
            out[cleanup] = fill
            return out

    @staticmethod
    def _contact_shadow(mask_np: np.ndarray) -> np.ndarray:
        """Create a soft contact shadow outside the locked product mask."""
        mask = (mask_np > 127).astype(np.uint8)
        if mask.sum() == 0:
            return np.zeros_like(mask_np, dtype=np.float32)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 15))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        outside_band = np.clip(dilated - mask, 0, 1).astype(np.float32)

        ys, _xs = np.where(mask > 0)
        bottom = int(ys.max())
        vertical = np.zeros_like(outside_band, dtype=np.float32)
        h = vertical.shape[0]
        y0 = max(0, bottom - 8)
        y1 = min(h, bottom + max(18, h // 18))
        vertical[y0:y1, :] = 1.0

        shadow = outside_band * vertical
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=8, sigmaY=4)
        if shadow.max() > 0:
            shadow = shadow / shadow.max()
        shadow[mask > 0] = 0.0
        return shadow.astype(np.float32)
