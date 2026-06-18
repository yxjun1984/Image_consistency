"""Product-background compositing engine.

Layer 6 (continued): Composites the original product region onto generated images,
preserving pixel-level product identity while allowing background creativity.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.config import settings
from backend.services.image_io import safe_grayread, safe_imread


class Compositor:
    """Composite original product region onto generated/background images."""

    @staticmethod
    def parse_resolution(
        resolution: str | None,
        default: tuple[int, int] = (1024, 1024),
    ) -> tuple[int, int]:
        """Parse platform resolution strings like 800x800 or multiplication separators."""
        if not resolution:
            return default
        normalized = (
            resolution.lower()
            .replace("×", "x")
            .replace("＊", "x")
            .replace("*", "x")
        )
        try:
            width_s, height_s = normalized.split("x", 1)
            return int(width_s.strip()), int(height_s.strip())
        except Exception:
            return default

    def prepare_product_layer(
        self,
        product_image_path: str,
        product_mask_path: str,
        target_size: tuple[int, int],
        product_size_percent: int = 80,
    ) -> dict[str, np.ndarray | tuple[int, int, int, int]]:
        """Place the source product cutout on a target canvas.

        Returns RGB product_layer, float mask_layer, and bbox (x, y, w, h).
        The product pixels are copied from the source image and only scaled as a
        whole cutout to satisfy the platform composition requirement.
        """
        target_w, target_h = target_size
        product = cv2.cvtColor(safe_imread(product_image_path), cv2.COLOR_BGR2RGB)
        mask = safe_grayread(product_mask_path) / 255.0
        mask_bool = mask > 0.5

        if not mask_bool.any():
            raise ValueError("Product mask is empty")

        ys, xs = np.where(mask_bool)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1

        product_crop = product[y1:y2, x1:x2]
        mask_crop = mask[y1:y2, x1:x2]
        crop_h, crop_w = product_crop.shape[:2]

        max_w = max(1, int(target_w * max(product_size_percent, 1) / 100))
        max_h = max(1, int(target_h * max(product_size_percent, 1) / 100))
        scale = min(max_w / crop_w, max_h / crop_h)
        placed_w = max(1, int(round(crop_w * scale)))
        placed_h = max(1, int(round(crop_h * scale)))

        resized_product = cv2.resize(
            product_crop,
            (placed_w, placed_h),
            interpolation=cv2.INTER_LANCZOS4,
        )
        resized_mask = cv2.resize(
            mask_crop,
            (placed_w, placed_h),
            interpolation=cv2.INTER_LINEAR,
        )
        resized_mask = np.clip(resized_mask, 0.0, 1.0)

        x = (target_w - placed_w) // 2
        y = (target_h - placed_h) // 2
        product_layer = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        mask_layer = np.zeros((target_h, target_w), dtype=np.float32)
        product_layer[y : y + placed_h, x : x + placed_w] = resized_product
        mask_layer[y : y + placed_h, x : x + placed_w] = resized_mask

        return {
            "product_layer": product_layer,
            "mask_layer": mask_layer,
            "bbox": (x, y, placed_w, placed_h),
        }

    @staticmethod
    def _product_priority_alpha(mask: np.ndarray, feather_px: int) -> np.ndarray:
        """Build alpha that keeps product pixels exact and blends only outside.

        ProductGen's design requires product-mask pixels to be pixel locked. A
        normal blurred alpha modifies pixels on both sides of the mask edge.
        Because this compositor has no generated product pixels outside the
        source cutout, returning the hard mask is the only zero-distortion path;
        boundary inpainting can be layered around (not inside) this mask later.
        """
        return (mask > 0.5).astype(np.float32)

    def composite_onto_background(
        self,
        product_image_path: str,
        product_mask_path: str,
        background: np.ndarray | None = None,
        background_color: tuple[int, int, int] = (255, 255, 255),
        feather_px: int = 5,
        target_size: tuple[int, int] | None = None,
        product_size_percent: int = 80,
    ) -> np.ndarray:
        """Composite product onto a solid background (for white_bg template)."""
        if background is not None:
            bg = background.copy()
            target_size = (bg.shape[1], bg.shape[0])
        else:
            if target_size is None:
                product = safe_imread(product_image_path)
                h, w = product.shape[:2]
                target_size = (w, h)
            target_w, target_h = target_size
            bg = np.full((target_h, target_w, 3), background_color, dtype=np.uint8)

        prepared = self.prepare_product_layer(
            product_image_path=product_image_path,
            product_mask_path=product_mask_path,
            target_size=target_size,
            product_size_percent=product_size_percent,
        )
        product_layer = prepared["product_layer"]
        mask_layer = prepared["mask_layer"]

        soft_mask = self._product_priority_alpha(mask_layer, feather_px)

        for c in range(3):
            bg[:, :, c] = (
                soft_mask * product_layer[:, :, c]
                + (1 - soft_mask) * bg[:, :, c]
            ).astype(np.uint8)

        return bg

    def composite_with_priority(
        self,
        original_path: str,
        generated: np.ndarray,
        product_mask_path: str,
        feather_px: int = 5,
        product_size_percent: int = 80,
    ) -> np.ndarray:
        """Replace generated product region with original pixel-for-pixel.

        This is the core product-grounding operation:
        the product region ALWAYS comes from the original image.
        """
        prepared = self.prepare_product_layer(
            product_image_path=original_path,
            product_mask_path=product_mask_path,
            target_size=(generated.shape[1], generated.shape[0]),
            product_size_percent=product_size_percent,
        )
        original_rgb = prepared["product_layer"]
        mask = prepared["mask_layer"]

        output = self.suppress_generated_product_artifacts(
            generated,
            mask,
            original_rgb,
            preserve_interaction_band=True,
        )
        if feather_px > 0:
            soft_mask = self._product_priority_alpha(mask, feather_px)
            soft_mask_3ch = np.stack([soft_mask] * 3, axis=-1)
            output = (
                soft_mask_3ch * original_rgb.astype(np.float32)
                + (1 - soft_mask_3ch) * output.astype(np.float32)
            ).astype(np.uint8)
            hard_mask_3ch = np.stack([mask > 0.5] * 3, axis=-1)
            output[hard_mask_3ch] = original_rgb[hard_mask_3ch]
        else:
            mask_3ch = np.stack([mask > 0.5] * 3, axis=-1)
            output[mask_3ch] = original_rgb[mask_3ch]

        return output

    @staticmethod
    def suppress_generated_product_artifacts(
        generated: np.ndarray,
        product_mask: np.ndarray,
        product_layer: np.ndarray | None = None,
        dilate_px: int = 18,
        preserve_interaction_band: bool = False,
    ) -> np.ndarray:
        """Remove model-invented product pixels before source-product compositing.

        Image generators often draw a second product silhouette, packaging, or
        stray parts in the product placement area. The source product is pasted
        back afterward, so generated pixels in the product mask and its immediate
        halo are not useful scene content. Clearing that area first prevents
        ghost parts from surviving around the locked product.
        """
        mask_bool = product_mask > 0.5
        if not mask_bool.any():
            return generated.copy()

        mask_u8 = mask_bool.astype(np.uint8)
        h, w = mask_u8.shape[:2]
        halo_px = max(3, min(int(dilate_px), min(h, w) // 6))
        kernel_size = halo_px * 2 + 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (kernel_size, kernel_size),
        )
        forbidden = cv2.dilate(mask_u8, kernel, iterations=1).astype(bool)
        cleanup = forbidden.copy()
        if preserve_interaction_band:
            core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            core = cv2.erode(mask_u8, core_kernel, iterations=1).astype(bool)
            contact_px = max(1, min(2, min(h, w) // 64))
            contact_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (contact_px * 2 + 1, contact_px * 2 + 1),
            )
            contact_band = cv2.dilate(
                mask_u8,
                contact_kernel,
                iterations=1,
            ).astype(bool) & ~core
            cleanup = forbidden & ~contact_band

        if product_layer is not None:
            product_pixels = np.any(product_layer > 0, axis=-1)
            cleanup &= product_pixels | forbidden

        background = generated.copy()
        if preserve_interaction_band:
            fill = Compositor._median_background_fill(generated, cleanup)
        else:
            fill = Compositor._local_background_fill(generated, cleanup)
        background[cleanup] = fill[cleanup]
        return background

    @staticmethod
    def _median_background_fill(image: np.ndarray, forbidden: np.ndarray) -> np.ndarray:
        allowed = ~forbidden
        if allowed.any():
            median_color = np.median(image[allowed], axis=0).astype(np.uint8)
        else:
            median_color = np.array([240, 240, 240], dtype=np.uint8)

        fill = np.empty_like(image)
        fill[:, :] = median_color
        return fill

    @staticmethod
    def _local_background_fill(image: np.ndarray, forbidden: np.ndarray) -> np.ndarray:
        fill = Compositor._median_background_fill(image, forbidden)
        try:
            mask = (forbidden.astype(np.uint8) * 255)
            return cv2.inpaint(image, mask, 7, cv2.INPAINT_TELEA)
        except Exception:
            return fill

    def prepare_inpaint_mask(
        self, mask: np.ndarray, dilate_px: int = 5
    ) -> np.ndarray:
        """Prepare a boundary-only mask for inpainting."""
        from backend.services.mask_utils import extract_boundary

        return extract_boundary(mask, width=dilate_px)

    @staticmethod
    def save_output(
        image: np.ndarray, job_id: str, filename: str = "output.png"
    ) -> str:
        """Save composited image to storage and return path."""
        out_dir = Path(settings.storage_dir) / "outputs" / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        path = str(out_dir / filename)
        Image.fromarray(image).save(path)
        return path

