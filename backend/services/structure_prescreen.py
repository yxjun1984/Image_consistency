"""Canny edge structural pre-screen — fast product-shape consistency gate.

Runs BEFORE the full Verifier (SSIM/LPIPS/DINOv2).  Compares Canny edge
maps of reference vs generated product regions via IoU.  Low IoU means
the product silhouette or internal structure shifted enough that expensive
perceptual metrics are unlikely to pass — trigger early retry instead.

~10x faster than DINOv2 forward pass.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


_IOU_STRUCTURAL_THRESHOLD = 0.70
_CANNY_LOW = 80
_CANNY_HIGH = 200


def structure_prescreen(
    *,
    reference_image_path: str,
    reference_mask_path: str,
    generated_image_path: str,
) -> dict:
    """Compare Canny edges on the product region between reference and generated.

    Returns:
        dict with:
        - passed: bool — True if structural similarity is acceptable
        - edge_iou: float — Canny edge pixel IoU within product mask
        - reason: str — explanation when not passed
    """
    ref_img = cv2.imread(reference_image_path)
    gen_img = cv2.imread(generated_image_path)
    mask = cv2.imread(reference_mask_path, cv2.IMREAD_GRAYSCALE)

    if ref_img is None or gen_img is None or mask is None:
        return {
            "passed": True,
            "edge_iou": 1.0,
            "reason": "missing_input_image",
        }

    # Resize to common dimensions
    h, w = ref_img.shape[:2]
    if gen_img.shape[:2] != (h, w):
        gen_img = cv2.resize(gen_img, (w, h), interpolation=cv2.INTER_LANCZOS4)
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_bool = mask > 127
    if not mask_bool.any():
        return {
            "passed": True,
            "edge_iou": 1.0,
            "reason": "empty_mask",
        }

    # Extract edges
    ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    gen_gray = cv2.cvtColor(gen_img, cv2.COLOR_BGR2GRAY)

    ref_edges = cv2.Canny(ref_gray, _CANNY_LOW, _CANNY_HIGH)
    gen_edges = cv2.Canny(gen_gray, _CANNY_LOW, _CANNY_HIGH)

    # Constrain to product region
    ref_edges_masked = ref_edges & mask_bool
    gen_edges_masked = gen_edges & mask_bool

    intersection = float((ref_edges_masked & gen_edges_masked).sum())
    union = float((ref_edges_masked | gen_edges_masked).sum())

    edge_iou = intersection / union if union > 0 else 1.0
    passed = edge_iou >= _IOU_STRUCTURAL_THRESHOLD

    return {
        "passed": passed,
        "edge_iou": round(edge_iou, 4),
        "reason": (
            ""
            if passed
            else f"structure_drift: Canny edge IoU={edge_iou:.3f} < {_IOU_STRUCTURAL_THRESHOLD}"
        ),
    }
