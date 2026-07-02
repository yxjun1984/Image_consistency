"""Canvas quality pre-send check — validates product canvas + mask before API call.

Runs locally (zero token cost) to catch common issues that would waste
a Mouxihub API call: resolution too low, mask/canvas size mismatch,
excessive jagged edges, or abnormal product-alpha holes.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


_MIN_SIDE_PX = 512
_MAX_JAGGED_SCORE = 0.15  # perimeter / sqrt(area) above this is suspicious
_MAX_HOLE_RATIO = 0.05     # hole area / total mask area


class CanvasQualityError(ValueError):
    """Raised when the canvas fails pre-send quality checks."""


def check_canvas_quality(
    *,
    product_layer_path: str,
    product_mask_path: str,
) -> dict:
    """Run pre-generation canvas quality checks.

    Returns a dict with keys:
    - passed: bool
    - reasons: list[str] (empty if passed)
    - metrics: dict with raw quality signals
    """
    reasons: list[str] = []
    metrics: dict = {}

    # 1. Resolution check
    layer_img = Image.open(product_layer_path)
    w, h = layer_img.size
    metrics["width"] = w
    metrics["height"] = h
    if min(w, h) < _MIN_SIDE_PX:
        reasons.append(
            f"canvas_too_small: {w}x{h} — minimum side is {_MIN_SIDE_PX}px"
        )

    # 2. Mask-canvas alignment
    mask_img = Image.open(product_mask_path)
    if mask_img.size != (w, h):
        reasons.append(
            f"mask_size_mismatch: mask {mask_img.size} vs canvas {(w, h)}"
        )
    metrics["mask_size_ok"] = mask_img.size == (w, h)

    # 3. Alpha channel integrity
    if layer_img.mode == "RGBA":
        alpha = np.array(layer_img.getchannel("A"))
        binary_alpha = alpha > 24
        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            binary_alpha.astype(np.uint8), connectivity=8
        )
        if num_labels > 2:
            # Primary (largest after background) should be >= 95% of total
            areas = [
                int(stats[label, cv2.CC_STAT_AREA])
                for label in range(1, num_labels)
            ]
            total_alpha = max(1, int(binary_alpha.sum()))
            largest_area = max(areas) if areas else 0
            hole_ratio = 1.0 - (largest_area / total_alpha)
            metrics["hole_ratio"] = round(hole_ratio, 4)
            if hole_ratio > _MAX_HOLE_RATIO:
                reasons.append(
                    f"alpha_has_holes: {hole_ratio:.2%} of product alpha is fragmented"
                )

    # 4. Mask edge quality (jaggedness)
    mask_np = np.array(mask_img.convert("L"))
    contours, _ = cv2.findContours(
        (mask_np > 127).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if contours:
        total_perimeter = sum(
            cv2.arcLength(cnt, closed=True) for cnt in contours
        )
        total_area = max(1, float((mask_np > 127).sum()))
        jagged_score = total_perimeter / np.sqrt(total_area)
        metrics["jagged_score"] = round(jagged_score, 2)
        if jagged_score > _MAX_JAGGED_SCORE:
            reasons.append(
                f"mask_too_jagged: perimeter/sqrt(area)={jagged_score:.1f} > {_MAX_JAGGED_SCORE}"
            )

    metrics["passed"] = len(reasons) == 0
    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "metrics": metrics,
    }


def enforce_canvas_quality(
    *,
    product_layer_path: str,
    product_mask_path: str,
) -> None:
    """Validate canvas quality; raise CanvasQualityError on failure."""
    result = check_canvas_quality(
        product_layer_path=product_layer_path,
        product_mask_path=product_mask_path,
    )
    if not result["passed"]:
        raise CanvasQualityError(
            "Canvas pre-send quality check failed: " + "; ".join(result["reasons"])
        )
