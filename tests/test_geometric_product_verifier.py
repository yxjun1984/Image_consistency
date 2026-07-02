from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
from PIL import Image

from backend.services.geometric_product_verifier import (
    GeometryPolicy,
    GeometricProductVerifier,
)
from backend.services.verifier import Verifier


def _mask(size: tuple[int, int] = (160, 160)) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    cv2.rectangle(mask, (50, 45), (110, 115), 255, -1)
    cv2.circle(mask, (65, 60), 6, 0, -1)
    cv2.circle(mask, (95, 100), 4, 0, -1)
    return mask


def _rotate_mask(mask: np.ndarray, degrees: float) -> np.ndarray:
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)


def test_allowed_rotation_passes_geometry_policy() -> None:
    reference = _mask()
    candidate = _rotate_mask(reference, 20)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert abs(result.rotation_degrees) <= 30


def test_rotation_outside_policy_fails() -> None:
    reference = _mask()
    candidate = _rotate_mask(reference, 45)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is False
    assert result.failure_reason == "geometry_out_of_policy"


def test_mirrored_product_fails_geometry_policy() -> None:
    reference = _mask()
    candidate = cv2.flip(reference, 1)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is False
    assert result.failure_reason == "geometry_out_of_policy"


def test_oversized_candidate_mask_is_product_ambiguous() -> None:
    reference = _mask()
    candidate = np.full_like(reference, 255)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is False
    assert result.failure_reason == "product_ambiguous"
    assert result.to_geometry()["candidate_area_ratio"] > 0.9


def _product_image_and_mask(tmp_path: Path) -> tuple[str, str]:
    img = np.full((160, 160, 3), 255, dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(img, (50, 45), (110, 115), (220, 20, 20), -1)
    cv2.circle(img, (65, 60), 6, (30, 30, 30), -1)
    cv2.circle(img, (95, 100), 4, (250, 250, 250), -1)
    cv2.rectangle(mask, (50, 45), (110, 115), 255, -1)
    cv2.circle(mask, (65, 60), 6, 0, -1)
    cv2.circle(mask, (95, 100), 4, 0, -1)
    image_path = tmp_path / "reference.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(img).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return str(image_path), str(mask_path)


def _layered_product_image_and_mask(tmp_path: Path) -> tuple[str, str]:
    img = np.full((180, 180, 3), 255, dtype=np.uint8)
    mask = np.zeros((180, 180), dtype=np.uint8)

    lower = np.array([[45, 90], [135, 90], [135, 140], [45, 140]], dtype=np.int32)
    upper = np.array([[60, 46], [145, 66], [130, 98], [48, 78]], dtype=np.int32)
    cv2.fillPoly(mask, [lower, upper], 255)
    cv2.fillPoly(img, [lower], (195, 120, 45))
    cv2.fillPoly(img, [upper], (230, 180, 70))
    cv2.line(img, (55, 88), (132, 102), (80, 50, 25), 3)
    cv2.circle(mask, (92, 116), 8, 0, -1)
    cv2.circle(img, (92, 116), 8, (255, 255, 255), -1)

    image_path = tmp_path / "layered_reference.png"
    mask_path = tmp_path / "layered_mask.png"
    Image.fromarray(img).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return str(image_path), str(mask_path)


def test_verifier_accepts_translated_same_product_after_alignment(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 240)
    translated_mask = np.roll(reference_mask, shift=(0, 12), axis=(0, 1))
    translated_product = np.roll(reference, shift=(0, 12), axis=(0, 1))
    generated[translated_mask] = translated_product[translated_mask]
    generated_path = tmp_path / "generated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_pass",
        strict_pixel_lock=False,
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert result.geometry["scale"] >= 0.7


def test_rigid_anchor_rejects_translated_product_without_alignment(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 240)
    translated_mask = np.roll(reference_mask, shift=(0, 12), axis=(0, 1))
    translated_product = np.roll(reference, shift=(0, 12), axis=(0, 1))
    generated[translated_mask] = translated_product[translated_mask]
    generated_path = tmp_path / "rigid_translated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="rigid_translated",
        strict_pixel_lock=True,
        confidence_threshold=0.98,
        verification_stage="final",
        allow_geometric_alignment=False,
    )

    assert result.passed is False
    assert "ssim" in result.failure_reason


def test_scene_integrity_rejects_duplicate_product_colored_blob(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 240)
    generated[reference_mask] = reference[reference_mask]
    generated[8:45, 8:62] = [220, 20, 20]
    generated_path = tmp_path / "duplicate_blob.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="duplicate_blob",
        strict_pixel_lock=True,
        confidence_threshold=0.98,
        verification_stage="final",
        allow_geometric_alignment=True,
        enforce_scene_integrity=True,
    )

    scene_metric = next(m for m in result.metrics if m.name == "scene_integrity")
    assert result.passed is False
    assert scene_metric.passed is False
    assert "scene_integrity" in result.failure_reason


def test_verifier_rejects_missing_product_with_geometry_reason(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    generated = np.full((160, 160, 3), 240, dtype=np.uint8)
    generated_path = tmp_path / "generated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_missing",
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is False
    assert result.failure_reason == "product_not_found"


def test_verifier_reports_ambiguous_product_when_candidate_covers_whole_scene(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    generated = np.full((160, 160, 3), 30, dtype=np.uint8)
    generated_path = tmp_path / "generated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_ambiguous",
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is False
    assert result.failure_reason == "product_ambiguous"
    assert result.geometry["candidate_area_ratio"] > 0.9


def test_verifier_ignores_large_scene_region_when_product_candidate_matches_reference(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 240)

    # Simulates a large person/table/background region that should not be
    # treated as the product just because it is the largest foreground blob.
    generated[10:150, 0:42] = [35, 35, 35]
    generated[reference_mask] = reference[reference_mask]
    generated_path = tmp_path / "generated_with_scene_region.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_scene_region",
        strict_pixel_lock=False,
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert result.confidence_score >= 0.8
    assert result.geometry["candidate_area_ratio"] < 0.4


def test_verifier_crops_reference_candidate_when_scene_region_touches_product(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 240)

    generated[10:150, 0:50] = [35, 35, 35]
    generated[reference_mask] = reference[reference_mask]
    generated_path = tmp_path / "generated_with_touching_scene_region.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_touching_scene_region",
        strict_pixel_lock=False,
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert result.confidence_score >= 0.8
    assert result.geometry["candidate_area_ratio"] < 0.4


def test_pixel_locked_layered_product_uses_reference_mask_for_geometry(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _layered_product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    reference_mask = np.array(Image.open(mask_path).convert("L")) > 127
    generated = np.full_like(reference, 238)

    generated[20:170, 0:62] = [35, 35, 35]
    generated[reference_mask] = reference[reference_mask]
    generated_path = tmp_path / "layered_pixel_locked.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="layered_pixel_locked",
        strict_pixel_lock=True,
        confidence_threshold=0.98,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert result.confidence_score >= 0.98
    assert result.geometry["scale"] == 1.0
    assert result.geometry["rotation_degrees"] == 0.0
