"""Image loading helpers shared by OpenCV-backed services."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def safe_imread(path: str) -> np.ndarray:
    """Read an RGB image through PIL and return an OpenCV-compatible BGR array."""
    pil_img = Image.open(path).convert("RGB")
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def safe_grayread(path: str) -> np.ndarray:
    """Read a grayscale image through PIL as float32."""
    pil_img = Image.open(path).convert("L")
    return np.array(pil_img, dtype=np.float32)
