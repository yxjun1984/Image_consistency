from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometryPolicy:
    min_scale: float = 0.7
    max_scale: float = 1.3
    max_rotation_degrees: float = 30.0
    max_perspective_degrees: float = 15.0


@dataclass(frozen=True)
class AlignmentResult:
    passed: bool
    failure_reason: str = ""
    transform: np.ndarray | None = None
    scale: float = 1.0
    rotation_degrees: float = 0.0
    translation_px: tuple[float, float] = (0.0, 0.0)
    mirrored: bool = False
    reference_area_ratio: float = 0.0
    candidate_area_ratio: float = 0.0

    def to_geometry(self) -> dict[str, object]:
        return {
            "scale": float(self.scale),
            "rotation_degrees": float(self.rotation_degrees),
            "translation_px": [
                float(self.translation_px[0]),
                float(self.translation_px[1]),
            ],
            "mirrored": bool(self.mirrored),
            "reference_area_ratio": float(self.reference_area_ratio),
            "candidate_area_ratio": float(self.candidate_area_ratio),
        }


class GeometricProductVerifier:
    def __init__(self, policy: GeometryPolicy | None = None) -> None:
        self.policy = policy or GeometryPolicy()

    def estimate_alignment(
        self,
        reference_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> AlignmentResult:
        reference_points = self._mask_points(reference_mask)
        candidate_points = self._mask_points(candidate_mask)
        reference_area_ratio = self._area_ratio(reference_mask)
        candidate_area_ratio = self._area_ratio(candidate_mask)
        if reference_points is None or candidate_points is None:
            return AlignmentResult(
                False,
                failure_reason="product_not_found",
                reference_area_ratio=reference_area_ratio,
                candidate_area_ratio=candidate_area_ratio,
            )
        if candidate_area_ratio > 0.9 or (
            reference_area_ratio > 0
            and candidate_area_ratio > max(0.75, reference_area_ratio * 4.0)
        ):
            return AlignmentResult(
                False,
                failure_reason="product_ambiguous",
                reference_area_ratio=reference_area_ratio,
                candidate_area_ratio=candidate_area_ratio,
            )

        ref_props = self._mask_properties(reference_mask)
        cand_props = self._mask_properties(candidate_mask)
        if ref_props is None or cand_props is None:
            return AlignmentResult(
                False,
                failure_reason="alignment_failed",
                reference_area_ratio=reference_area_ratio,
                candidate_area_ratio=candidate_area_ratio,
            )

        ref_center, ref_axes, ref_angle = ref_props
        cand_center, cand_axes, cand_angle = cand_props

        scale_x = cand_axes[0] / ref_axes[0]
        scale_y = cand_axes[1] / ref_axes[1]
        scale = float((scale_x + scale_y) / 2.0)
        if max(scale_x, scale_y) / max(min(scale_x, scale_y), 1e-6) > 1.2:
            return AlignmentResult(
                False,
                failure_reason="geometry_out_of_policy",
                reference_area_ratio=reference_area_ratio,
                candidate_area_ratio=candidate_area_ratio,
            )

        rotation = self._normalize_angle(float(cand_angle - ref_angle))
        mirrored = self._is_mirrored(reference_mask, candidate_mask)
        translation = (
            float(cand_center[0] - ref_center[0]),
            float(cand_center[1] - ref_center[1]),
        )

        result = AlignmentResult(
            passed=True,
            transform=None,
            scale=scale,
            rotation_degrees=rotation,
            translation_px=translation,
            mirrored=mirrored,
            reference_area_ratio=reference_area_ratio,
            candidate_area_ratio=candidate_area_ratio,
        )
        if not self._within_policy(result):
            return AlignmentResult(
                False,
                failure_reason="geometry_out_of_policy",
                scale=scale,
                rotation_degrees=rotation,
                translation_px=translation,
                mirrored=mirrored,
                reference_area_ratio=reference_area_ratio,
                candidate_area_ratio=candidate_area_ratio,
            )
        return result

    def align_candidate_to_reference(
        self,
        candidate: np.ndarray,
        reference_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> tuple[np.ndarray, AlignmentResult]:
        result = self.estimate_alignment(reference_mask, candidate_mask)
        if not result.passed:
            return candidate, result

        ref_props = self._mask_properties(reference_mask)
        cand_props = self._mask_properties(candidate_mask)
        assert ref_props is not None and cand_props is not None
        ref_center, _ref_axes, ref_angle = ref_props
        cand_center, _cand_axes, cand_angle = cand_props

        rotation = float(ref_angle - cand_angle)
        scale = 1.0 / max(result.scale, 1e-6)
        matrix = cv2.getRotationMatrix2D(cand_center, rotation, scale)
        matrix[0, 2] += ref_center[0] - cand_center[0]
        matrix[1, 2] += ref_center[1] - cand_center[1]
        aligned = cv2.warpAffine(
            candidate,
            matrix,
            (candidate.shape[1], candidate.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned, result

    def _within_policy(self, result: AlignmentResult) -> bool:
        return (
            not result.mirrored
            and self.policy.min_scale <= result.scale <= self.policy.max_scale
            and abs(result.rotation_degrees) <= self.policy.max_rotation_degrees
        )

    @staticmethod
    def _mask_points(mask: np.ndarray) -> np.ndarray | None:
        ys, xs = np.where(mask > 127)
        if len(xs) < 8:
            return None
        return np.column_stack([xs, ys]).astype(np.float32)

    @staticmethod
    def _area_ratio(mask: np.ndarray) -> float:
        if mask.size == 0:
            return 0.0
        return float((mask > 127).sum()) / float(mask.size)

    @staticmethod
    def _ordered_size(size: tuple[float, float]) -> tuple[float, float]:
        width, height = float(size[0]), float(size[1])
        return (max(width, height), min(width, height))

    @staticmethod
    def _mask_properties(
        mask: np.ndarray,
    ) -> tuple[tuple[float, float], tuple[float, float], float] | None:
        binary = (mask > 127).astype(np.uint8)
        moments = cv2.moments(binary)
        if moments["m00"] <= 0:
            return None

        center = (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )
        covariance = np.array(
            [
                [
                    moments["mu20"] / moments["m00"],
                    moments["mu11"] / moments["m00"],
                ],
                [
                    moments["mu11"] / moments["m00"],
                    moments["mu02"] / moments["m00"],
                ],
            ],
            dtype=np.float64,
        )
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[0] <= 0 or eigenvalues[1] <= 0:
            return None

        axes = (
            float(math.sqrt(eigenvalues[1])),
            float(math.sqrt(eigenvalues[0])),
        )
        angle = 0.5 * math.degrees(
            math.atan2(
                2.0 * moments["mu11"],
                moments["mu20"] - moments["mu02"],
            )
        )
        return center, axes, float(angle)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        if angle > 45:
            angle -= 90
        elif angle < -45:
            angle += 90
        return angle

    @staticmethod
    def _is_mirrored(reference_mask: np.ndarray, candidate_mask: np.ndarray) -> bool:
        ref = cv2.resize(reference_mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        cand = cv2.resize(candidate_mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        ref_binary = ref > 127
        cand_binary = cand > 127
        flipped_ref_binary = cv2.flip(ref_binary.astype(np.uint8), 1) > 0

        direct = GeometricProductVerifier._foreground_iou(ref_binary, cand_binary)
        flipped = GeometricProductVerifier._foreground_iou(
            flipped_ref_binary,
            cand_binary,
        )
        return flipped > 0.8 and flipped > direct + 0.05

    @staticmethod
    def _foreground_iou(a: np.ndarray, b: np.ndarray) -> float:
        intersection = float(np.logical_and(a, b).sum())
        union = float(np.logical_or(a, b).sum())
        return intersection / union if union > 0 else 0.0
