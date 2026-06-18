"""Mask utility functions for dilation, erosion, boundary extraction."""

from __future__ import annotations

import numpy as np
import cv2


def dilate_mask(mask: np.ndarray, pixels: int = 5) -> np.ndarray:
    """Expand mask boundary by specified number of pixels.

    Args:
        mask: Binary mask (H, W) with values in [0, 1].
        pixels: Number of pixels to dilate.

    Returns:
        Dilated binary mask.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels * 2 + 1,) * 2)
    return cv2.dilate((mask * 255).astype(np.uint8), kernel, iterations=1) / 255.0


def erode_mask(mask: np.ndarray, pixels: int = 5) -> np.ndarray:
    """Shrink mask by specified number of pixels.

    Args:
        mask: Binary mask (H, W) with values in [0, 1].
        pixels: Number of pixels to erode.

    Returns:
        Eroded binary mask.
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pixels * 2 + 1,) * 2)
    return cv2.erode((mask * 255).astype(np.uint8), kernel, iterations=1) / 255.0


def extract_boundary(mask: np.ndarray, width: int = 5) -> np.ndarray:
    """Extract boundary band around mask edge.

    Args:
        mask: Binary mask (H, W) with values in [0, 1].
        width: Width of boundary band in pixels.

    Returns:
        Boundary band mask — 1 on boundary, 0 elsewhere.
    """
    dilated = dilate_mask(mask, width).astype(bool)
    eroded = erode_mask(mask, width).astype(bool)
    # Boundary = dilated - eroded
    boundary = dilated.astype(np.uint8) - eroded.astype(np.uint8)
    return boundary.clip(0, 1).astype(np.float32)


def compute_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """Compute Intersection over Union between two binary masks."""
    intersection = np.logical_and(mask1 > 0.5, mask2 > 0.5).sum()
    union = np.logical_or(mask1 > 0.5, mask2 > 0.5).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def feather_mask(mask: np.ndarray, feather_px: int = 5) -> np.ndarray:
    """Apply Gaussian blur to mask edge for soft blending.

    Args:
        mask: Binary mask (H, W).
        feather_px: Standard deviation of Gaussian blur.

    Returns:
        Float mask with soft edges in [0, 1].
    """
    return cv2.GaussianBlur(
        mask.astype(np.float32), (0, 0), sigmaX=feather_px
    )
