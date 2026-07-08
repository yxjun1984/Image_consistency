"""Reference asset preparation for vendor-compatible image grounding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
from PIL import Image

from backend.config import settings


@dataclass(frozen=True)
class ProductReferenceAssets:
    cutout_paths: list[str]
    contact_sheet_path: str | None
    anchor_image_path: str
    anchor_mask_path: str
    anchor_source_index: int
    anchor_failure_reason: str = ""
    anchor_quality_report: dict | None = None
    mask_dilated_path: str = ""

    def __iter__(self) -> Iterator[object]:
        yield self.cutout_paths
        yield self.contact_sheet_path


class ReferenceAssetBuilder:
    """Build product cutouts and one contact sheet from uploaded references.

    Anchor selection is now driven by pure computer-vision quality signals
    (mask coverage, edge sharpness, part/material visibility) so it can run
    immediately after segmentation, before the VLM response arrives.

    When SAM2 segmentation fails (coverage < _COVERAGE_MIN or zero sharpness),
    a three-tier fallback is engaged:
      Tier 1: Normal SAM2 segmentation (unchanged)
      Tier 2: VLM bbox crop → SAM2 retry on cropped region
      Tier 3: VLM bbox crop → rembg retry on cropped region
    Tiers 2/3 produce a dilated mask for Mouxihub protection while the
    original (undilated) mask is preserved for Verification.
    """

    # Ideal mask coverage range (fraction of image area)
    _COVERAGE_MIN = 0.05
    _COVERAGE_MAX = 0.85
    _COVERAGE_IDEAL = 0.40
    # Minimum fraction of the mask boundary that must sit on real image edges
    # for the mask to be trusted. Low floor so genuinely soft-edged products
    # (fuzzy / transparent) are not falsely rejected — only egregiously
    # misaligned masks fall below it and trigger the fallback.
    _ALIGN_FLOOR = 0.12

    async def build_product_references(
        self,
        *,
        image_paths: list[str],
        mask_groups: list[dict],
        job_id: str,
        product_profile: object | None = None,
    ) -> ProductReferenceAssets:
        import logging

        _logger = logging.getLogger(__name__)
        output_dir = Path(settings.storage_dir) / "outputs" / job_id / "references"
        output_dir.mkdir(parents=True, exist_ok=True)

        anchor_index, quality_report = self._select_anchor_index(
            image_paths=image_paths,
            mask_groups=mask_groups,
        )
        anchor_failure_reason = ""
        mask_dilated_path = ""

        best_coverage = quality_report.get("best_coverage")
        best_quality_pass = quality_report.get("best_quality_pass", True)

        # Tier 1: normal SAM2 segmentation passed quality checks
        if best_quality_pass and isinstance(best_coverage, (int, float)) and best_coverage > 0.0:
            pass  # masks are usable as-is
        else:
            # Tier 2: SAM2 failed → try VLM bbox crop + SAM2 retry
            bbox = self._get_vlm_bbox(product_profile, anchor_index, image_paths, mask_groups)
            if bbox is not None:
                _logger.info(
                    "Tier 1 failed (coverage=%.3f), attempting Tier 2: VLM bbox crop + SAM2 retry for job %s",
                    best_coverage if isinstance(best_coverage, (int, float)) else 0.0,
                    job_id,
                )
                retry_masks = await self._retry_segment_with_crop(
                    image_paths=image_paths,
                    mask_groups=mask_groups,
                    job_id=job_id,
                    bbox=bbox,
                    anchor_index=anchor_index,
                    backend="physical",
                )
                if retry_masks is not None:
                    mask_groups = retry_masks
                    anchor_index, quality_report = self._select_anchor_index(
                        image_paths=image_paths,
                        mask_groups=mask_groups,
                    )
                    anchor_masks = mask_groups[anchor_index] if anchor_index < len(mask_groups) else {}
                    mask_dilated_path = str(anchor_masks.get("mask_dilated", ""))
                    best_coverage = quality_report.get("best_coverage")

            # Tier 3: VLM bbox + SAM2 also failed → try rembg with crop
            if (not isinstance(best_coverage, (int, float)) or best_coverage <= 0.0) and bbox is not None:
                _logger.info(
                    "Tier 2 failed, attempting Tier 3: VLM bbox crop + rembg retry for job %s",
                    job_id,
                )
                retry_masks = await self._retry_segment_with_crop(
                    image_paths=image_paths,
                    mask_groups=mask_groups,
                    job_id=job_id,
                    bbox=bbox,
                    anchor_index=anchor_index,
                    backend="rembg",
                )
                if retry_masks is not None:
                    mask_groups = retry_masks
                    anchor_index, quality_report = self._select_anchor_index(
                        image_paths=image_paths,
                        mask_groups=mask_groups,
                    )
                    anchor_masks = mask_groups[anchor_index] if anchor_index < len(mask_groups) else {}
                    mask_dilated_path = str(anchor_masks.get("mask_dilated", ""))

        # Anchor fails only when no image has any product mask at all
        if quality_report.get("best_coverage", 0) <= 0.0:
            anchor_failure_reason = "no_product_mask_in_any_image"
        elif (
            not image_paths
            or anchor_index >= len(image_paths)
            or anchor_index >= len(mask_groups)
        ):
            anchor_failure_reason = "clean_product_anchor_required"

        anchor_image_path = image_paths[anchor_index] if image_paths else ""
        anchor_mask_path = ""
        if mask_groups and anchor_index < len(mask_groups):
            anchor_mask_path = str(mask_groups[anchor_index].get("product", ""))

        cutout_paths: list[str] = []
        for index, (image_path, masks) in enumerate(zip(image_paths, mask_groups), start=1):
            product_mask = masks.get("product") if isinstance(masks, dict) else None
            if not product_mask:
                continue
            cutout_path = output_dir / f"product_cutout_{index}.png"
            self._save_cutout(image_path, product_mask, cutout_path)
            cutout_paths.append(str(cutout_path))

        if not cutout_paths:
            return ProductReferenceAssets(
                cutout_paths=[],
                contact_sheet_path=None,
                anchor_image_path=anchor_image_path,
                anchor_mask_path=anchor_mask_path,
                anchor_source_index=anchor_index,
                anchor_failure_reason=anchor_failure_reason,
                anchor_quality_report=quality_report,
                mask_dilated_path=mask_dilated_path,
            )

        contact_sheet_path = output_dir / "product_reference_contact_sheet.jpg"
        self._save_contact_sheet(cutout_paths, contact_sheet_path)
        return ProductReferenceAssets(
            cutout_paths=cutout_paths,
            contact_sheet_path=str(contact_sheet_path),
            anchor_image_path=anchor_image_path,
            anchor_mask_path=anchor_mask_path,
            anchor_source_index=anchor_index,
            anchor_failure_reason=anchor_failure_reason,
            anchor_quality_report=quality_report,
            mask_dilated_path=mask_dilated_path,
        )

    # ---- VLM bbox extraction ----

    @staticmethod
    def _get_vlm_bbox(
        product_profile: object | None,
        anchor_index: int,
        image_paths: list[str],
        mask_groups: list[dict],
    ) -> tuple[int, int, int, int] | None:
        """Extract VLM-predicted bbox for the anchor image and convert to pixel coords."""
        if product_profile is None:
            return None
        summaries = getattr(product_profile, "image_summaries", None)
        if not isinstance(summaries, list) or anchor_index >= len(summaries):
            return None
        bbox = getattr(summaries[anchor_index], "product_bbox", None)
        if bbox is None:
            return None
        img_path = image_paths[anchor_index] if anchor_index < len(image_paths) else None
        if not img_path:
            return None
        img = Image.open(img_path)
        w, h = img.size
        x1, y1, x2, y2 = bbox
        # Add 10% padding
        bw, bh = x2 - x1, y2 - y1
        px1 = max(0, int((x1 - bw * 0.10) * w))
        py1 = max(0, int((y1 - bh * 0.10) * h))
        px2 = min(w, int((x2 + bw * 0.10) * w))
        py2 = min(h, int((y2 + bh * 0.10) * h))
        if px2 <= px1 or py2 <= py1:
            return None
        return (px1, py1, px2, py2)

    # ---- Tier 2/3 crop+retry ----

    async def _retry_segment_with_crop(
        self,
        *,
        image_paths: list[str],
        mask_groups: list[dict],
        job_id: str,
        bbox: tuple[int, int, int, int],
        anchor_index: int,
        backend: str,
    ) -> list[dict] | None:
        """Retry segmentation on the anchor image with bbox crop.

        Returns updated mask_groups with the retried anchor mask replacing the
        original, or None if the retry produced no usable product mask.
        """
        from backend.services.segmenter import Segmenter
        from backend.config import settings as cfg

        # Only retry the anchor image
        if anchor_index >= len(image_paths):
            return None

        anchor_image = image_paths[anchor_index]
        segmenter = Segmenter()

        # Temporarily override backend if needed
        orig_backend = cfg.segmentation_backend
        orig_required = cfg.physical_pipeline_required
        try:
            if backend == "rembg":
                cfg.segmentation_backend = "rembg"
                cfg.physical_pipeline_required = False

            retry_mask = await segmenter.segment(
                anchor_image,
                f"{job_id}_crop_retry",
                crop_bbox=bbox,
            )
        finally:
            if backend == "rembg":
                cfg.segmentation_backend = orig_backend
                cfg.physical_pipeline_required = orig_required

        if not retry_mask.get("product"):
            return None

        # Replace the anchor entry in mask_groups
        new_groups = list(mask_groups)
        while len(new_groups) <= anchor_index:
            new_groups.append({})
        new_groups[anchor_index] = dict(new_groups[anchor_index], **retry_mask)
        return new_groups

    @classmethod
    def _select_anchor_index(
        cls,
        *,
        image_paths: list[str],
        mask_groups: list[dict],
    ) -> tuple[int, dict]:
        """Score every image by pure-CV mask quality; return best index + report.

        Scoring dimensions (0–1 each):
        - coverage_score: how close the mask area ratio is to ideal (bell curve
          centred at 40%; penalises below 15% and above 85%).
        - edge_sharpness: mean gradient magnitude along the mask contour —
          higher → cleaner cutout.
        - part_visibility: normalised count of part + material masks.

        Final = coverage * 0.25 + sharpness * 0.35 + part_vis * 0.40
        (part visibility weighted highest because structured products need
        clear component topology; edge sharpness next to prefer clean cutouts;
        coverage a secondary tie-breaker.)
        """
        if not image_paths or not mask_groups:
            return 0, {
                "best_coverage": 0.0,
                "best_sharpness": 0.0,
                "best_part_visibility": 0.0,
                "best_score": 0.0,
                "per_image": [],
            }

        per_image: list[dict] = []
        best_index = 0
        best_score = -1.0

        for index in range(len(image_paths)):
            masks = (
                mask_groups[index]
                if index < len(mask_groups)
                else {}
            )
            product_mask_path = str(masks.get("product", ""))
            if not product_mask_path or not Path(product_mask_path).exists():
                per_image.append({
                    "index": index,
                    "coverage_score": 0.0,
                    "edge_sharpness": 0.0,
                    "edge_alignment": 0.0,
                    "part_visibility": 0.0,
                    "total_score": -1.0,
                })
                continue

            coverage = cls._mask_coverage_score(product_mask_path)
            sharpness = cls._mask_edge_sharpness(product_mask_path)
            alignment = cls._mask_edge_alignment(
                image_paths[index] if index < len(image_paths) else "",
                product_mask_path,
            )
            part_count = cls._count_part_and_material_masks(masks)
            part_vis = min(1.0, part_count / 6.0)

            # edge_alignment (mask-vs-image gradient) is the real correctness
            # signal and carries the most weight; edge_sharpness (mask-only) is
            # kept as a minor tie-breaker.
            total = (
                coverage * 0.20
                + alignment * 0.35
                + sharpness * 0.15
                + part_vis * 0.30
            )
            per_image.append({
                "index": index,
                "coverage_score": round(coverage, 4),
                "edge_sharpness": round(sharpness, 4),
                "edge_alignment": round(alignment, 4),
                "part_visibility": round(part_vis, 4),
                "total_score": round(total, 4),
            })

            # Tie-breaking: if within 10% of best, prefer higher coverage
            if total > best_score + 0.10:
                best_score = total
                best_index = index
            elif abs(total - best_score) <= 0.10 and coverage > per_image[best_index]["coverage_score"]:
                best_score = total
                best_index = index

        return best_index, {
            "best_coverage": per_image[best_index]["coverage_score"] if per_image else 0.0,
            "best_sharpness": per_image[best_index]["edge_sharpness"] if per_image else 0.0,
            "best_alignment": per_image[best_index]["edge_alignment"] if per_image else 0.0,
            "best_part_visibility": per_image[best_index]["part_visibility"] if per_image else 0.0,
            "best_score": best_score,
            # Gate on the real correctness signal: coverage present AND the mask
            # boundary actually follows the product's image edges. A smooth but
            # misplaced mask now fails here and triggers the Tier 2/3 fallback.
            "best_quality_pass": bool(
                per_image
                and per_image[best_index]["coverage_score"] > 0.0
                and per_image[best_index]["edge_alignment"] > cls._ALIGN_FLOOR
            ),
            "per_image": per_image,
        }

    @staticmethod
    def _mask_coverage_score(mask_path: str) -> float:
        """Score mask coverage — ideal around 40%, penalise extremes.

        Returns 0..1 where 1.0 means mask occupies ~40% of the image.
        Returns 0.0 when below _COVERAGE_MIN (0.05) or above _COVERAGE_MAX (0.85).
        """
        _COVERAGE_MIN = 0.05
        _COVERAGE_MAX = 0.85
        mask = np.array(Image.open(mask_path).convert("L")) > 127
        if mask.size == 0:
            return 0.0
        ratio = float(mask.mean())
        if ratio < _COVERAGE_MIN or ratio > _COVERAGE_MAX:
            return 0.0
        # Bell centred at 0.40, sigma ~0.25
        return float(np.exp(-((ratio - 0.40) ** 2) / (2 * 0.25**2)))

    @staticmethod
    def _mask_edge_sharpness(mask_path: str) -> float:
        """Score mask edge quality — higher gradient = cleaner cutout contour.

        Returns 0..1 normalised sharpness.
        """
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.size == 0:
            return 0.0
        edges = cv2.Canny(mask, 50, 150)
        # Mean gradient along the detected mask boundary
        contour_area = max(1, float(edges.sum()))
        # Normalise by contour length proxy (sqrt of edge pixel count)
        score = min(1.0, contour_area / (max(1, mask.size) * 0.02))
        return score

    @staticmethod
    def _mask_edge_alignment(image_path: str, mask_path: str) -> float:
        """Fraction of the mask boundary that sits on a strong IMAGE gradient.

        Unlike _mask_edge_sharpness (Canny on the mask itself, which cannot tell
        a smooth-but-misplaced mask from a correct one), this checks whether the
        mask boundary coincides with real edges in the source image. Low
        alignment ⇒ the outline does not follow the product ⇒ the cutout is
        likely wrong. Returns 0..1.
        """
        if not image_path or not Path(image_path).exists():
            return 0.0
        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or mask.size == 0:
            return 0.0
        if img.shape[:2] != mask.shape[:2]:
            img = cv2.resize(
                img, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_LINEAR
            )
        mask_bin = (mask > 127).astype(np.uint8)
        if int(mask_bin.sum()) == 0:
            return 0.0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        boundary = cv2.morphologyEx(mask_bin, cv2.MORPH_GRADIENT, kernel).astype(bool)
        n_boundary = int(boundary.sum())
        if n_boundary == 0:
            return 0.0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = cv2.magnitude(gx, gy)
        thresh = float(np.percentile(grad, 80))
        if thresh <= 1e-6:
            return 0.0
        strong = (grad > thresh).astype(np.uint8)
        strong_d = cv2.dilate(strong, kernel, iterations=1).astype(bool)
        hit = int((boundary & strong_d).sum())
        return float(hit / n_boundary)

    @staticmethod
    def _count_part_and_material_masks(masks: dict) -> int:
        """Count non-trivial part and material masks available."""
        total = 0
        parts = masks.get("parts")
        if isinstance(parts, dict):
            for path in parts.values():
                if path and Path(path).exists():
                    mask_arr = np.array(Image.open(path).convert("L"))
                    if (mask_arr > 127).sum() >= 32:
                        total += 1
        materials = masks.get("materials")
        if isinstance(materials, dict):
            for path in materials.values():
                if path and Path(path).exists():
                    mask_arr = np.array(Image.open(path).convert("L"))
                    if (mask_arr > 127).sum() >= 32:
                        total += 1
        return total

    @staticmethod
    def _save_cutout(image_path: str, mask_path: str, output_path: Path) -> None:
        image = Image.open(image_path).convert("RGBA")
        mask = Image.open(mask_path).convert("L").resize(image.size, Image.Resampling.LANCZOS)
        image.putalpha(mask)

        bbox = mask.getbbox()
        if bbox:
            image = image.crop(bbox)
        image.save(output_path)

    @staticmethod
    def _save_contact_sheet(cutout_paths: list[str], output_path: Path) -> None:
        max_tile = 320
        padding = 20
        columns = min(3, max(1, len(cutout_paths)))
        rows = (len(cutout_paths) + columns - 1) // columns
        tile = max_tile + padding * 2

        sheet = Image.new("RGB", (columns * tile, rows * tile), (246, 246, 246))
        for index, cutout_path in enumerate(cutout_paths):
            cutout = Image.open(cutout_path).convert("RGBA")
            cutout.thumbnail((max_tile, max_tile), Image.Resampling.LANCZOS)

            cell_x = (index % columns) * tile
            cell_y = (index // columns) * tile
            x = cell_x + (tile - cutout.width) // 2
            y = cell_y + (tile - cutout.height) // 2
            sheet.paste(cutout, (x, y), cutout.getchannel("A"))

        sheet.save(output_path, format="JPEG", quality=75, optimize=True)
