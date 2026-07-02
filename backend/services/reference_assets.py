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

    def __iter__(self) -> Iterator[object]:
        yield self.cutout_paths
        yield self.contact_sheet_path


class ReferenceAssetBuilder:
    """Build product cutouts and one contact sheet from uploaded references.

    Anchor selection is now driven by pure computer-vision quality signals
    (mask coverage, edge sharpness, part/material visibility) so it can run
    immediately after segmentation, before the VLM response arrives.
    """

    # Ideal mask coverage range (fraction of image area)
    _COVERAGE_MIN = 0.15
    _COVERAGE_MAX = 0.85
    _COVERAGE_IDEAL = 0.40

    def build_product_references(
        self,
        *,
        image_paths: list[str],
        mask_groups: list[dict],
        job_id: str,
        product_profile: object | None = None,
    ) -> ProductReferenceAssets:
        output_dir = Path(settings.storage_dir) / "outputs" / job_id / "references"
        output_dir.mkdir(parents=True, exist_ok=True)

        anchor_index, quality_report = self._select_anchor_index(
            image_paths=image_paths,
            mask_groups=mask_groups,
        )
        anchor_failure_reason = ""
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
        )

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
                    "part_visibility": 0.0,
                    "total_score": -1.0,
                })
                continue

            coverage = cls._mask_coverage_score(product_mask_path)
            sharpness = cls._mask_edge_sharpness(product_mask_path)
            part_count = cls._count_part_and_material_masks(masks)
            part_vis = min(1.0, part_count / 6.0)

            total = coverage * 0.25 + sharpness * 0.35 + part_vis * 0.40
            per_image.append({
                "index": index,
                "coverage_score": round(coverage, 4),
                "edge_sharpness": round(sharpness, 4),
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
            "best_part_visibility": per_image[best_index]["part_visibility"] if per_image else 0.0,
            "best_score": best_score,
            "per_image": per_image,
        }

    @staticmethod
    def _mask_coverage_score(mask_path: str) -> float:
        """Score mask coverage — ideal around 40%, penalise extremes.

        Returns 0..1 where 1.0 means mask occupies ~40% of the image.
        """
        mask = np.array(Image.open(mask_path).convert("L")) > 127
        if mask.size == 0:
            return 0.0
        ratio = float(mask.mean())
        if ratio < 0.15 or ratio > 0.85:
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
