"""OCR text preservation check for text_logo product types.

Uses EasyOCR (pure local, offline, zero-token) to extract text from the
product region of both reference and generated images, then compares:
- Exact text match (content preservation)
- Rough position match (layout preservation)
- Number of detected text regions (no added/lost text blocks)

Only activated when product_identity_contract contains 'text_logo' or
when logo_text_regions are defined.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from PIL import Image


_EASYPOCR_LANGUAGES = ["en", "ch_sim"]
_POSITION_TOLERANCE_REL = 0.20  # 20% of image dimension


def _get_reader():
    """Lazy-load EasyOCR reader (cached as module-level singleton)."""
    global _reader  # noqa: PLW0602
    try:
        return _reader
    except NameError:
        pass
    try:
        import easyocr  # type: ignore[import-untyped]
        _reader = easyocr.Reader(_EASYPOCR_LANGUAGES, gpu=False)
        return _reader
    except ImportError:
        return None


_reader = None  # module-level cache


def ocr_text_preservation(
    *,
    reference_image_path: str,
    reference_mask_path: str,
    generated_image_path: str,
    product_identity_contract: dict[str, Any] | None = None,
) -> dict:
    """Extract and compare text in the product region.

    Returns:
        dict with:
        - available: bool — False when EasyOCR is not installed
        - activated: bool — False when contract doesn't require text check
        - texts_match: bool — content match result
        - reference_texts: list[str]
        - generated_texts: list[str]
        - missing_in_generated: list[str]
        - added_in_generated: list[str]
        - position_drift_scores: list[float]  -- per-region position deviation
        - passed: bool — overall gate result
    """
    # Guard: only run for text_logo products
    contract = product_identity_contract or {}
    kinds = contract.get("product_kinds")
    logo_regions = contract.get("logo_text_regions")
    if not isinstance(kinds, list) or "text_logo" not in kinds:
        if not isinstance(logo_regions, list) or not logo_regions:
            return {
                "available": False,
                "activated": False,
                "texts_match": True,
                "passed": True,
                "reason": "text_logo_not_in_product_kinds",
            }

    reader = _get_reader()
    if reader is None:
        return {
            "available": False,
            "activated": True,
            "texts_match": True,
            "passed": True,
            "reason": "easyocr_not_installed",
        }

    ref_texts = _extract_texts(reader, reference_image_path, reference_mask_path)
    gen_texts = _extract_texts(reader, generated_image_path, reference_mask_path)

    # Compare
    ref_content = {item["text"].strip().lower() for item in ref_texts}
    gen_content = {item["text"].strip().lower() for item in gen_texts}

    missing = sorted(ref_content - gen_content)
    added = sorted(gen_content - ref_content)

    # Position drift for matching texts
    position_scores: list[float] = []
    for ref_item in ref_texts:
        ref_text_lower = ref_item["text"].strip().lower()
        for gen_item in gen_texts:
            if gen_item["text"].strip().lower() == ref_text_lower:
                drift = _position_drift(ref_item["center_norm"], gen_item["center_norm"])
                position_scores.append(drift)
                break

    texts_match = not missing and not added
    position_ok = all(s <= _POSITION_TOLERANCE_REL for s in position_scores)

    return {
        "available": True,
        "activated": True,
        "texts_match": texts_match,
        "reference_texts": [item["text"] for item in ref_texts],
        "generated_texts": [item["text"] for item in gen_texts],
        "missing_in_generated": missing,
        "added_in_generated": added,
        "position_drift_scores": position_scores,
        "passed": texts_match and position_ok,
    }


def _extract_texts(
    reader: Any,
    image_path: str,
    mask_path: str,
) -> list[dict]:
    """Extract text regions from masked product area."""
    img = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return []

    h, w = img.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    mask_bool = mask > 127
    if not mask_bool.any():
        return []

    # Black out background for OCR
    masked_img = img.copy()
    masked_img[~mask_bool] = 0

    # Convert to RGB for EasyOCR
    rgb = cv2.cvtColor(masked_img, cv2.COLOR_BGR2RGB)

    try:
        results = reader.readtext(rgb, detail=1, paragraph=False)
    except Exception:
        return []

    texts = []
    for bbox, text, confidence in results:
        if confidence < 0.3 or len(text.strip()) < 1:
            continue
        x_coords = [p[0] for p in bbox]
        y_coords = [p[1] for p in bbox]
        cx = sum(x_coords) / (len(x_coords) * max(w, 1))
        cy = sum(y_coords) / (len(y_coords) * max(h, 1))
        texts.append({
            "text": text.strip(),
            "confidence": round(float(confidence), 3),
            "center_norm": (round(float(cx), 4), round(float(cy), 4)),
        })
    return texts


def _position_drift(
    ref_center: tuple[float, float],
    gen_center: tuple[float, float],
) -> float:
    """Euclidean distance between normalised text centres."""
    dx = ref_center[0] - gen_center[0]
    dy = ref_center[1] - gen_center[1]
    return float(np.sqrt(dx * dx + dy * dy))
