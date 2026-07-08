"""GrabCut-based product-mask boundary refinement (Layer 2).

A coarse segmentation mask (from SAM2 or rembg) often does not sit exactly on
the product's true edge. GrabCut, initialised from the coarse mask and driven by
the image's colour distribution, snaps the boundary onto real colour edges.

This is deliberately guarded: GrabCut fails on low-contrast subjects (e.g. a
metallic product on a white background — the exact hard case), so if the refined
mask collapses or diverges from the input, the original coarse mask is returned
unchanged. Refinement may improve a mask; it must never make one worse.
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.services.mask_utils import (
    compute_iou,
    dilate_mask,
    erode_mask,
    feather_mask,
)

_SURE_FG_ERODE_PX = 6      # eroded core = definite foreground
_PROBABLE_DILATE_PX = 12   # inside dilation = probable foreground
_GRABCUT_ITERS = 5
_MIN_IOU = 0.5             # refined vs coarse must overlap at least this much
_MAX_COVERAGE_DROP = 0.4  # refined area must keep >= 60% of coarse area
_EDGE_FEATHER_PX = 2      # soft edge on the accepted refined mask


def refine_to_edges(
    image_rgb: np.ndarray, coarse_mask_bool: np.ndarray
) -> np.ndarray:
    """Snap a coarse product mask to true image edges via GrabCut.

    Args:
        image_rgb: Source image (H, W, 3), RGB uint8.
        coarse_mask_bool: Coarse product mask (H, W), boolean.

    Returns:
        A float mask in [0, 1]. The GrabCut-refined mask (soft-edged) when it
        passes the never-worsen guard, otherwise the coarse mask unchanged.
    """
    coarse = coarse_mask_bool.astype(bool)
    coarse_f = coarse.astype(np.float32)
    if not coarse.any():
        return coarse_f

    h, w = coarse.shape[:2]
    if image_rgb.shape[:2] != (h, w):
        image_rgb = cv2.resize(image_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    sure_fg = erode_mask(coarse_f, _SURE_FG_ERODE_PX) > 0.5
    probable_fg = dilate_mask(coarse_f, _PROBABLE_DILATE_PX) > 0.5
    if not sure_fg.any():
        # Product too thin to carve a sure-foreground core — don't risk GrabCut.
        return coarse_f

    gc = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)
    gc[probable_fg] = cv2.GC_PR_FGD
    gc[coarse] = cv2.GC_PR_FGD
    gc[sure_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(
            bgr, gc, None, bgd_model, fgd_model, _GRABCUT_ITERS,
            cv2.GC_INIT_WITH_MASK,
        )
    except Exception:
        return coarse_f

    refined = np.where(
        (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 1.0, 0.0
    ).astype(np.float32)

    # Never-worsen guard.
    if refined.sum() == 0:
        return coarse_f
    coverage_ratio = float(refined.sum()) / max(1.0, float(coarse_f.sum()))
    if coverage_ratio < (1.0 - _MAX_COVERAGE_DROP):
        return coarse_f
    if compute_iou(refined, coarse_f) < _MIN_IOU:
        return coarse_f

    return np.clip(feather_mask(refined, _EDGE_FEATHER_PX), 0.0, 1.0)
