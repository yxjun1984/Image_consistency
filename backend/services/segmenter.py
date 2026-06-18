"""Image segmentation service using rembg (RMBG-2.0) for product mask extraction.

Falls back to rembg for CPU-friendly foreground/background separation.
For finer component-level masks, SAM2 can be added as an optional upgrade.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import settings
from backend.services.physical_pipeline import PhysicalModelPipelineClient


class Segmenter:
    """Segment product images into foreground/background masks."""

    def __init__(
        self, physical_client: PhysicalModelPipelineClient | None = None
    ) -> None:
        self._session = None
        self._physical_client = physical_client or PhysicalModelPipelineClient()

    def _get_session(self):
        """Lazy-load rembg session."""
        if self._session is None:
            try:
                from rembg import new_session
            except SystemExit as exc:
                raise RuntimeError(
                    "rembg is installed without an ONNX Runtime backend. "
                    'Install CPU support with: pip install "rembg[cpu]"'
                ) from exc

            self._session = new_session("u2net")
        return self._session

    async def segment(self, image_path: str, job_id: str) -> dict[str, str]:
        """Segment a product image, saving masks to storage.

        Args:
            image_path: Absolute path to the input image.
            job_id: Current job ID for storage path.

        Returns:
            Dict with product/background masks plus lightweight part/material masks.
        """
        import asyncio

        if settings.segmentation_backend == "physical" or settings.physical_pipeline_required:
            masks = await self._physical_client.segment(image_path, job_id)
            self._validate_physical_masks(masks)
            return masks

        mask_dir = Path(settings.storage_dir) / "masks" / job_id
        mask_dir.mkdir(parents=True, exist_ok=True)

        img = Image.open(image_path).convert("RGB")
        img_np = np.array(img)

        # Run rembg in a thread to avoid blocking the event loop
        loop = asyncio.get_event_loop()
        mask_np = await loop.run_in_executor(None, self._predict_mask, img_np)

        # Save product mask
        mask_img = Image.fromarray((mask_np * 255).astype(np.uint8))
        mask_path = str(mask_dir / "product_mask.png")
        mask_img.save(mask_path)

        bg_path = str(mask_dir / "background_mask.png")
        Image.fromarray(((1.0 - mask_np) * 255).astype(np.uint8)).save(bg_path)

        part_paths = self._save_part_masks(mask_np, mask_dir)
        material_paths = self._save_material_masks(img_np, mask_np, mask_dir)

        return {
            "product": mask_path,
            "background": bg_path,
            "parts": part_paths,
            "materials": material_paths,
        }

    @staticmethod
    def _validate_physical_masks(masks: dict) -> None:
        """Require design-level segmentation outputs in strict mode."""
        missing: list[str] = []
        if not masks.get("product"):
            missing.append("product mask")
        if not masks.get("background"):
            missing.append("background mask")
        if not isinstance(masks.get("parts"), dict) or not masks["parts"]:
            missing.append("part masks")
        if not isinstance(masks.get("materials"), dict) or not masks["materials"]:
            missing.append("material masks")
        if missing:
            raise ValueError(
                "Physical segmentation response is incomplete: " + ", ".join(missing)
            )

    def _predict_mask(self, img_np: np.ndarray) -> np.ndarray:
        """Run rembg inference and return binary mask."""
        session = self._get_session()
        from rembg import remove

        result = remove(
            Image.fromarray(img_np),
            session=session,
            only_mask=True,
            alpha_matting=True,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
        )
        mask = np.array(result.convert("L")) / 255.0
        return (mask > 0.5).astype(np.float32)

    def _save_part_masks(self, mask_np: np.ndarray, mask_dir: Path) -> dict[str, str]:
        """Save connected-component part masks as a SAM2/Grounding-DINO stand-in.

        The design calls for product/part/material masks. In the lightweight local
        pipeline we keep the exact product mask and decompose visible connected
        product regions into deterministic part masks so later layers can trace
        placement/proportion metadata even when SAM2 is not installed.
        """
        import cv2

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            (mask_np > 0.5).astype(np.uint8), connectivity=8
        )
        total_area = float((mask_np > 0.5).sum())
        components: list[tuple[int, int]] = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if total_area and area / total_area >= 0.01:
                components.append((label, area))

        components.sort(key=lambda item: item[1], reverse=True)
        if not components and total_area:
            components = [(1, int(total_area))]

        paths: dict[str, str] = {}
        for idx, (label, _) in enumerate(components[:8], start=1):
            part_mask = (labels == label).astype(np.uint8) * 255
            path = str(mask_dir / f"part_{idx}_mask.png")
            Image.fromarray(part_mask).save(path)
            paths[f"part_{idx}"] = path
        return paths

    def _save_material_masks(
        self, img_np: np.ndarray, mask_np: np.ndarray, mask_dir: Path
    ) -> dict[str, str]:
        """Save color/material region masks from product pixels.

        This is a deterministic material-map approximation for the local path:
        dominant color clusters inside the product mask become material regions
        consumed by prompt/index/trace layers.
        """
        import cv2

        product_mask = mask_np > 0.5
        pixels = img_np[product_mask]
        if len(pixels) == 0:
            return {}

        k = max(1, min(4, len(pixels) // 200 + 1))
        sample = pixels.astype(np.float32)
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            20,
            1.0,
        )
        _compactness, labels, centers = cv2.kmeans(
            sample,
            k,
            None,
            criteria,
            3,
            cv2.KMEANS_PP_CENTERS,
        )

        full_labels = np.full(mask_np.shape, -1, dtype=np.int32)
        full_labels[product_mask] = labels.flatten()
        order = np.argsort(-np.bincount(labels.flatten(), minlength=k))

        paths: dict[str, str] = {}
        for rank, cluster_id in enumerate(order, start=1):
            mat_mask = (full_labels == int(cluster_id)).astype(np.uint8) * 255
            if mat_mask.sum() == 0:
                continue
            r, g, b = centers[int(cluster_id)].astype(int).tolist()
            path = str(mask_dir / f"material_{rank}_{r:02x}{g:02x}{b:02x}.png")
            Image.fromarray(mat_mask).save(path)
            paths[f"material_{rank}"] = path
        return paths

    async def close(self) -> None:
        self._session = None
        await self._physical_client.close()
