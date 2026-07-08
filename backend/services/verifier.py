"""Verification engine for product consistency checking.

Layer 7: Runs SSIM, CIEDE2000, LPIPS, and DINOv2 similarity checks
on the masked product region between original and generated images.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.config import settings
from backend.models.verification import MetricResult, VerificationResult
from backend.services.image_io import safe_grayread, safe_imread
from backend.services.model_cache import resolve_dinov2_model


class Verifier:
    """Verify product consistency between original and generated images."""

    def __init__(self) -> None:
        self._lpips_model = None
        self._dino_model = None
        self._dino_processor = None
        self._device = None

    def _ensure_lpips(self):
        """Lazy-load LPIPS model."""
        if self._lpips_model is not None:
            return
        import lpips
        import torch

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._lpips_model = lpips.LPIPS(net="alex").to(self._device)
        self._lpips_model.eval()

    def _ensure_dino(self):
        """Lazy-load DINOv2 model for verification."""
        if self._dino_model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_source, local_files_only = resolve_dinov2_model()
        self._dino_processor = AutoImageProcessor.from_pretrained(
            model_source,
            local_files_only=local_files_only,
        )
        self._dino_model = AutoModel.from_pretrained(
            model_source,
            local_files_only=local_files_only,
        ).to(self._device)
        self._dino_model.eval()

    def verify(
        self,
        original_path: str,
        generated_path: str,
        product_mask_path: str,
        job_id: str,
        reference_product_path: str | None = None,
        reference_mask_path: str | None = None,
        strict_pixel_lock: bool = False,
        confidence_threshold: float | None = None,
        verification_stage: str = "final",
        allow_geometric_alignment: bool = False,
        allow_product_redraw: bool = False,
        enforce_scene_integrity: bool = False,
        product_identity_contract: dict[str, object] | None = None,
        mask_dilated_path: str | None = None,
        lighting_invariant: bool = False,
    ) -> VerificationResult:
        """Run full verification suite on product region.

        Args:
            original_path: Path to original product image.
            generated_path: Path to generated/composited image.
            product_mask_path: Path to product mask PNG.
            job_id: Current job ID for report storage.
            mask_dilated_path: When set, the dilated mask was used for Mouxihub
                generation protection. Verification always uses the original
                (undilated) mask. If the original mask is too small to compute
                reliable metrics, falls back to the dilated mask with relaxed
                thresholds (+15%).

        Returns:
            VerificationResult with metrics and pass/fail.
        """
        confidence_threshold = self._normalize_confidence_threshold(
            confidence_threshold,
            default=self._default_confidence_threshold(
                verification_stage,
                strict_pixel_lock,
            ),
        )
        verification_stage = (
            verification_stage if verification_stage in ("raw", "final") else "final"
        )

        original = safe_imread(reference_product_path or original_path)
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        generated = safe_imread(generated_path)
        generated_rgb = cv2.cvtColor(generated, cv2.COLOR_BGR2RGB)
        h, w = generated_rgb.shape[:2]
        mask = safe_grayread(reference_mask_path or product_mask_path) / 255.0
        mask_bool = mask > 0.5

        # Fork: when dilated mask was used for generation, verify on the original
        # (undilated) mask. If the original mask is too small to compute reliable
        # metrics (< 1% of image area), fall back to the dilated mask with relaxed
        # thresholds (all thresholds widened by 15%).
        mask_relaxed = False
        if mask_dilated_path and Path(mask_dilated_path).exists():
            original_mask_area = float(mask_bool.sum())
            total_area = float(mask_bool.size)
            if total_area > 0 and original_mask_area / total_area < 0.01:
                _dilated = safe_grayread(mask_dilated_path) / 255.0
                if _dilated.shape[:2] != (h, w):
                    _dilated = cv2.resize(_dilated, (w, h), interpolation=cv2.INTER_LINEAR)
                mask = _dilated
                mask_bool = mask > 0.5
                mask_relaxed = True

        if mask_relaxed:
            ssim_threshold_raw = 0.95 if strict_pixel_lock else 0.90
            delta_e_threshold_raw = 2.0 if strict_pixel_lock else 2.5
            lpips_threshold_raw = 0.05 if strict_pixel_lock else 0.08
            dino_threshold_raw = 0.92 if strict_pixel_lock else 0.88
        else:
            ssim_threshold_raw = 0.98 if strict_pixel_lock else 0.95
            delta_e_threshold_raw = 1.5 if strict_pixel_lock else 2.0
            lpips_threshold_raw = 0.03 if strict_pixel_lock else 0.05
            dino_threshold_raw = 0.95 if strict_pixel_lock else 0.92

        geometry: dict[str, object] = {}
        if (
            allow_geometric_alignment
            and verification_stage == "final"
        ):
            from backend.services.geometric_product_verifier import (
                GeometricProductVerifier,
            )

            candidate_mask = (
                (mask_bool.astype(np.uint8) * 255)
                if strict_pixel_lock
                else self._candidate_mask(
                    generated_rgb,
                    reference_mask=mask_bool,
                )
            )
            aligned_generated, alignment = (
                GeometricProductVerifier().align_candidate_to_reference(
                    generated_rgb,
                    (mask_bool.astype(np.uint8) * 255),
                    candidate_mask,
                )
            )
            geometry = alignment.to_geometry()
            if not alignment.passed:
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult(
                            name="product_geometry",
                            value=0.0,
                            threshold=1.0,
                            passed=False,
                            reason=alignment.failure_reason,
                        )
                    ],
                    unaltered_percentage=0.0,
                    confidence_score=0.0,
                    confidence_threshold=confidence_threshold,
                    failure_reason=alignment.failure_reason,
                    geometry=geometry,
                )
            if not self._is_near_identity_alignment(alignment):
                generated_rgb = aligned_generated

        # Crop to product bounding box for accurate metrics
        ys, xs = np.where(mask_bool)
        if len(ys) == 0:
            return VerificationResult(
                passed=False,
               metrics=[MetricResult(name="mask_empty", value=0, threshold=0, passed=False)],
               unaltered_percentage=0.0,
               confidence_score=0.0,
               confidence_threshold=confidence_threshold,
                failure_reason="mask_empty",
           )

        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1

        product_orig = original_rgb[y1:y2, x1:x2]
        product_gen = generated_rgb[y1:y2, x1:x2]
        product_mask = mask_bool[y1:y2, x1:x2]
        scoring_mask = self._scoring_mask(product_mask, verification_stage)

        # Lighting-invariant comparison: remove each image's own low-frequency
        # luminance so metrics measure chroma + high-frequency detail (the locked
        # identity) and tolerate the low-freq luminance the shell absorbed from
        # the scene. Raw product_orig/product_gen are kept for the heatmap.
        if lighting_invariant:
            from backend.services.scene_lighting_fusion import lighting_normalize_lab

            norm_orig = lighting_normalize_lab(product_orig, product_mask)
            norm_gen = lighting_normalize_lab(product_gen, product_mask)
        else:
            norm_orig, norm_gen = product_orig, product_gen

        # Apply mask to focus on product pixels only
        masked_orig = norm_orig.astype(np.float32) * scoring_mask[..., None]
        masked_gen = norm_gen.astype(np.float32) * scoring_mask[..., None]

        metrics: list[MetricResult] = []
        confidence_weights = self._confidence_weights(
            verification_stage,
            allow_product_redraw=allow_product_redraw,
            product_identity_contract=product_identity_contract,
        )
        ssim_threshold = ssim_threshold_raw
        delta_e_threshold = delta_e_threshold_raw
        lpips_threshold = lpips_threshold_raw
        dino_threshold = dino_threshold_raw
        pixel_altered_threshold = 0.5 if strict_pixel_lock else 1.0

        # 1. SSIM
        from skimage.metrics import structural_similarity as ssim

        ssim_val = ssim(
            masked_orig.astype(np.uint8),
            masked_gen.astype(np.uint8),
            channel_axis=-1,
            data_range=255,
        )
        metrics.append(
            MetricResult(
                name="ssim",
                value=float(ssim_val),
                threshold=ssim_threshold,
                passed=ssim_val > ssim_threshold,
                weight=confidence_weights.get("ssim", 0.0),
            )
        )

        # 2. CIEDE2000
        from skimage.color import deltaE_ciede2000, rgb2lab

        # Only on masked product pixels
        flat_orig = rgb2lab(masked_orig.astype(np.uint8)).reshape(-1, 3)
        flat_gen = rgb2lab(masked_gen.astype(np.uint8)).reshape(-1, 3)
        mask_flat = scoring_mask.reshape(-1)

        if mask_flat.sum() > 0:
            delta_e = deltaE_ciede2000(
                flat_orig[mask_flat], flat_gen[mask_flat]
            )
            delta_e_mean = float(delta_e.mean())
        else:
            delta_e_mean = 0.0

        metrics.append(
            MetricResult(
                name="delta_e",
                value=delta_e_mean,
                threshold=delta_e_threshold,
                passed=delta_e_mean < delta_e_threshold,
                weight=confidence_weights.get("delta_e", 0.0),
            )
        )

        # 3. LPIPS — skip when it contributes nothing to the confidence score
        lpips_weight = confidence_weights.get("lpips", 0.0)
        if lpips_weight > 0.0:
            try:
                lpips_val = self._compute_lpips(
                    masked_orig.astype(np.uint8), masked_gen.astype(np.uint8)
                )
                metrics.append(
                    MetricResult(
                        name="lpips",
                        value=lpips_val,
                        threshold=lpips_threshold,
                        passed=lpips_val < lpips_threshold,
                        weight=lpips_weight,
                    )
                )
            except Exception:
                metrics.append(
                    MetricResult(
                        name="lpips",
                        value=-1.0,
                        threshold=lpips_threshold,
                        passed=True,
                        available=False,
                        weight=0.0,
                        reason="LPIPS unavailable; excluded from confidence score",
                    )
                )
        else:
            metrics.append(
                MetricResult(
                    name="lpips",
                    value=-1.0,
                    threshold=lpips_threshold,
                    passed=True,
                    available=False,
                    weight=0.0,
                    reason="LPIPS skipped; weight is 0 in this verification stage",
                )
            )

        # 4. DINOv2 cosine similarity
        try:
            dino_sim = self._compute_dino_similarity(
                masked_orig.astype(np.uint8), masked_gen.astype(np.uint8)
            )
            metrics.append(
                MetricResult(
                    name="dino_similarity",
                    value=dino_sim,
                    threshold=dino_threshold,
                    passed=dino_sim > dino_threshold,
                    weight=confidence_weights.get("dino_similarity", 0.0),
                )
            )
        except Exception:
            metrics.append(
                MetricResult(
                    name="dino_similarity",
                    value=-1.0,
                    threshold=dino_threshold,
                    passed=True,
                    available=False,
                    weight=0.0,
                    reason="DINOv2 unavailable; excluded from confidence score",
                )
            )

        # Compute unaltered pixel percentage
        diff = np.abs(
            masked_orig.astype(np.int32) - masked_gen.astype(np.int32)
        ).sum(axis=-1)
        # ΔE > 3 approximation for RGB
        altered = (diff > 30) & scoring_mask
        total_product = scoring_mask.sum()
        unaltered_pct = (
            100.0 * (1.0 - altered.sum() / total_product)
            if total_product > 0
            else 100.0
        )
        pixel_altered_ratio = 100.0 - unaltered_pct
        metrics.append(
            MetricResult(
                name="pixel_altered_ratio",
                value=float(pixel_altered_ratio),
                threshold=pixel_altered_threshold,
                passed=pixel_altered_ratio < pixel_altered_threshold,
                weight=confidence_weights.get("pixel_altered_ratio", 0.0),
            )
        )

        # Generate diff heatmap
        diff_heatmap_path = self._generate_heatmap(
            product_orig, product_gen, product_mask, job_id
        )

        if enforce_scene_integrity and verification_stage == "final":
            scene_metric = self._scene_integrity_metric(
                generated_rgb, mask_bool
            )
            metrics.append(scene_metric)

        if verification_stage == "final":
            metrics.extend(
                self._identity_contract_metrics(product_identity_contract)
            )
            # OCR text preservation check for text_logo products (local, zero-token)
            ocr_metric = self._ocr_preservation_metric(
                original_path=reference_product_path or original_path,
                product_mask_path=reference_mask_path or product_mask_path,
                generated_path=generated_path,
                product_identity_contract=product_identity_contract,
            )
            if ocr_metric is not None:
                metrics.append(ocr_metric)

        if lighting_invariant and verification_stage == "final":
            metrics.append(
                self._lighting_offset_metric(
                    original_rgb,
                    generated_rgb,
                    mask_bool,
                    product_identity_contract,
                )
            )

        confidence_score = self._confidence_score(
            metrics,
            verification_stage,
            allow_product_redraw=allow_product_redraw,
            product_identity_contract=product_identity_contract,
        )
        metrics.append(
            MetricResult(
                name="product_confidence",
                value=confidence_score,
                threshold=confidence_threshold,
                passed=confidence_score >= confidence_threshold,
                weight=1.0,
            )
        )

        passed = self._gate_passed(
            metrics,
            verification_stage,
            confidence_score,
            confidence_threshold,
            enforce_scene_integrity=enforce_scene_integrity,
            product_identity_contract=product_identity_contract,
            allow_product_redraw=allow_product_redraw,
        )

        return VerificationResult(
            passed=passed,
            metrics=metrics,
            unaltered_percentage=unaltered_pct,
            confidence_score=confidence_score,
            confidence_threshold=confidence_threshold,
            diff_heatmap_path=diff_heatmap_path,
            geometry=geometry,
            failure_reason=self._failure_reason(passed, metrics),
        )

    @staticmethod
    def _default_confidence_threshold(
        verification_stage: str,
        strict_pixel_lock: bool,
    ) -> float:
        if verification_stage == "raw":
            return 0.20 if strict_pixel_lock else 0.35
        return 0.98 if strict_pixel_lock else 0.95

    @staticmethod
    def _normalize_confidence_threshold(
        threshold: float | None,
        default: float,
    ) -> float:
        if threshold is None:
            return default
        return max(0.0, min(1.0, float(threshold)))

    @staticmethod
    def _scoring_mask(product_mask: np.ndarray, verification_stage: str) -> np.ndarray:
        if verification_stage != "final":
            return product_mask
        mask_u8 = product_mask.astype(np.uint8)
        if int(mask_u8.sum()) < 64:
            return product_mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        eroded = cv2.erode(mask_u8, kernel, iterations=1).astype(bool)
        return eroded if eroded.any() else product_mask

    @staticmethod
    def _candidate_mask(
        generated_rgb: np.ndarray,
        reference_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        h, w = generated_rgb.shape[:2]
        border = np.concatenate(
            [
                generated_rgb[0, :, :],
                generated_rgb[h - 1, :, :],
                generated_rgb[:, 0, :],
                generated_rgb[:, w - 1, :],
            ],
            axis=0,
        )
        background = np.median(border.astype(np.float32), axis=0)
        color_distance = np.linalg.norm(
            generated_rgb.astype(np.float32) - background,
            axis=2,
        )
        mask = (color_distance > 18.0).astype(np.uint8) * 255
        gray = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2GRAY)
        if int(mask.sum()) == 0 and float(gray.mean()) < 80.0:
            return np.full((h, w), 255, dtype=np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 1:
            return np.zeros_like(mask)
        if reference_mask is not None:
            best = Verifier._best_reference_like_component(
                labels,
                stats,
                centroids,
                mask,
                reference_mask,
                image_area=h * w,
            )
            if best is not None:
                if best < 0:
                    return Verifier._reference_window_candidate(mask, reference_mask)
                return (labels == best).astype(np.uint8) * 255
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        area_ratio = float(stats[largest, cv2.CC_STAT_AREA]) / float(h * w)
        if area_ratio < 0.005 or area_ratio > 0.9:
            return np.zeros_like(mask)
        return (labels == largest).astype(np.uint8) * 255

    @staticmethod
    def _best_reference_like_component(
        labels: np.ndarray,
        stats: np.ndarray,
        centroids: np.ndarray,
        foreground_mask: np.ndarray,
        reference_mask: np.ndarray,
        *,
        image_area: int,
    ) -> int | None:
        ref = reference_mask.astype(bool)
        ref_area = int(ref.sum())
        if ref_area <= 0 or image_area <= 0:
            return None

        ys, xs = np.where(ref)
        ref_x, ref_y = float(xs.mean()), float(ys.mean())
        ref_w = max(1, int(xs.max()) - int(xs.min()) + 1)
        ref_h = max(1, int(ys.max()) - int(ys.min()) + 1)
        ref_aspect = ref_w / ref_h
        diagonal = max(1.0, float(np.hypot(*labels.shape[:2])))
        best_label: int | None = None
        best_score = float("inf")

        for label in range(1, stats.shape[0]):
            area = int(stats[label, cv2.CC_STAT_AREA])
            area_ratio = area / float(image_area)
            if area_ratio < 0.005 or area_ratio > 0.9:
                continue

            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = max(1, int(stats[label, cv2.CC_STAT_WIDTH]))
            h = max(1, int(stats[label, cv2.CC_STAT_HEIGHT]))
            aspect = w / h
            component = labels == label
            overlap = float(np.logical_and(component, ref).sum()) / float(ref_area)
            if overlap > 0.8 and area > ref_area * 1.8:
                return -1
            area_delta = abs(np.log(max(area, 1) / float(ref_area)))
            aspect_delta = abs(np.log(max(aspect, 1e-6) / max(ref_aspect, 1e-6)))
            cx, cy = centroids[label]
            center_delta = float(np.hypot(cx - ref_x, cy - ref_y)) / diagonal

            score = area_delta + aspect_delta + center_delta - (2.5 * overlap)
            if score < best_score:
                best_score = score
                best_label = label

        return best_label

    @staticmethod
    def _reference_window_candidate(
        foreground_mask: np.ndarray,
        reference_mask: np.ndarray,
    ) -> np.ndarray:
        ref = reference_mask.astype(bool)
        if not ref.any():
            return np.zeros_like(foreground_mask)

        ys, xs = np.where(ref)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        ref_w = max(1, x2 - x1)
        ref_h = max(1, y2 - y1)
        pad_x = max(2, int(round(ref_w * 0.08)))
        pad_y = max(2, int(round(ref_h * 0.08)))

        h, w = foreground_mask.shape[:2]
        wx1 = max(0, x1 - pad_x)
        wx2 = min(w, x2 + pad_x)
        wy1 = max(0, y1 - pad_y)
        wy2 = min(h, y2 + pad_y)

        candidate = np.zeros_like(foreground_mask)
        window = foreground_mask[wy1:wy2, wx1:wx2]
        if int(window.sum()) == 0:
            candidate[ref] = 255
        else:
            candidate[wy1:wy2, wx1:wx2] = window
        candidate &= (cv2.dilate(
            ref.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        ) * 255)
        return candidate

    @staticmethod
    def _is_near_identity_alignment(alignment: object) -> bool:
        scale = float(getattr(alignment, "scale", 1.0))
        rotation = abs(float(getattr(alignment, "rotation_degrees", 0.0)))
        translation = getattr(alignment, "translation_px", (0.0, 0.0))
        shift = float(np.hypot(float(translation[0]), float(translation[1])))
        return abs(scale - 1.0) <= 0.03 and rotation <= 1.0 and shift <= 2.0

    @staticmethod
    def _confidence_score(
        metrics: list[MetricResult],
        verification_stage: str,
        allow_product_redraw: bool = False,
        product_identity_contract: dict[str, object] | None = None,
    ) -> float:
        weighted_sum = 0.0
        total_weight = 0.0
        weights = Verifier._confidence_weights(
            verification_stage,
            allow_product_redraw=allow_product_redraw,
            product_identity_contract=product_identity_contract,
        )
        for metric in metrics:
            if not metric.available or metric.value < 0:
                continue
            weight = weights.get(metric.name, 0.0)
            if weight <= 0:
                continue
            if metric.name in ("ssim", "dino_similarity"):
                score = max(0.0, min(1.0, metric.value))
            elif metric.name == "delta_e":
                score = max(0.0, min(1.0, 1.0 - (metric.value / 30.0)))
            elif metric.name == "lpips":
                score = max(0.0, min(1.0, 1.0 - (metric.value / 0.2)))
            elif metric.name == "pixel_altered_ratio":
                score = max(0.0, min(1.0, 1.0 - (metric.value / 100.0)))
            else:
                continue
            weighted_sum += score * weight
            total_weight += weight
        if total_weight <= 0:
            return 0.0
        return float(weighted_sum / total_weight)

    @staticmethod
    def _confidence_weights(
        verification_stage: str,
        allow_product_redraw: bool = False,
        product_identity_contract: dict[str, object] | None = None,
    ) -> dict[str, float]:
        """Return per-metric confidence weights, optionally adapted to product_kinds.

        When product_identity_contract is present and contains 'product_kinds',
        the weights are tuned for the product's physical characteristics:
        - transparent: DINOv2-heavy (pixels change with refraction)
        - fuzzy: DINOv2 + pixel (edge pixels are inherently fuzzy)
        - text_logo: pixel-altered-ratio heavy (text must be exact)
        - layered: SSIM-heavy (structure matters most)
        - rigid: SSIM + delta_e heavy (hard surface, colour-critical)
        - generic: balanced defaults

        Multiple kinds → mean of their weight sets.
        """
        if verification_stage == "raw":
            return {
                "ssim": 0.25,
                "delta_e": 0.25,
                "lpips": 0.15,
                "dino_similarity": 0.20,
                "pixel_altered_ratio": 0.15,
            }

        # Per-kind weight tables (final stage)
        KIND_WEIGHTS: dict[str, dict[str, float]] = {
            "generic": {
                "dino_similarity": 0.30,
                "ssim": 0.25,
                "delta_e": 0.20,
                "pixel_altered_ratio": 0.15,
                "lpips": 0.10,
            },
            "transparent": {
                "dino_similarity": 0.55,
                "ssim": 0.10,
                "delta_e": 0.15,
                "pixel_altered_ratio": 0.15,
                "lpips": 0.05,
            },
            "fuzzy": {
                "dino_similarity": 0.50,
                "ssim": 0.10,
                "delta_e": 0.15,
                "pixel_altered_ratio": 0.20,
                "lpips": 0.05,
            },
            "text_logo": {
                "dino_similarity": 0.35,
                "ssim": 0.15,
                "delta_e": 0.10,
                "pixel_altered_ratio": 0.30,
                "lpips": 0.10,
            },
            "layered": {
                "dino_similarity": 0.30,
                "ssim": 0.30,
                "delta_e": 0.15,
                "pixel_altered_ratio": 0.15,
                "lpips": 0.10,
            },
            "rigid": {
                "dino_similarity": 0.25,
                "ssim": 0.30,
                "delta_e": 0.20,
                "pixel_altered_ratio": 0.15,
                "lpips": 0.10,
            },
        }

        if allow_product_redraw:
            return {
                "dino_similarity": 0.55,
                "ssim": 0.30,
                "delta_e": 0.15,
                "lpips": 0.10,
                "pixel_altered_ratio": 0.0,
            }

        # Extract product_kinds from contract
        kinds: list[str] = []
        if isinstance(product_identity_contract, dict):
            raw_kinds = product_identity_contract.get("product_kinds")
            if isinstance(raw_kinds, list):
                kinds = [
                    str(k).strip().lower()
                    for k in raw_kinds
                    if str(k).strip().lower() in KIND_WEIGHTS
                ]
        if not kinds:
            kinds = ["generic"]

        # Average weights across matched kinds
        metric_names = ["ssim", "delta_e", "lpips", "dino_similarity", "pixel_altered_ratio"]
        weights: dict[str, float] = {}
        for name in metric_names:
            values = [KIND_WEIGHTS[k][name] for k in kinds]
            weights[name] = sum(values) / len(values)
        return weights

    @staticmethod
    def _gate_passed(
        metrics: list[MetricResult],
        verification_stage: str,
        confidence_score: float,
        confidence_threshold: float,
        enforce_scene_integrity: bool = False,
        product_identity_contract: dict[str, object] | None = None,
        allow_product_redraw: bool = False,
    ) -> bool:
        if confidence_score < confidence_threshold:
            return False
        if verification_stage == "raw":
            return True

        required = {"ssim", "delta_e"}
        if not allow_product_redraw:
            required.add("pixel_altered_ratio")
        if enforce_scene_integrity:
            required = required | {"scene_integrity"}
        metric_map = {metric.name: metric for metric in metrics}
        if isinstance(product_identity_contract, dict) and product_identity_contract:
            required = required | {
                metric.name
                for metric in metrics
                if metric.name.endswith("_contract") and metric.available
            }
            # part_evidence_contract is a hard gate when it exists: if
            # the contract names parts but verification evidence for them
            # is missing, the product can't be confirmed consistent.
            part_evidence_metric = metric_map.get("part_evidence_contract")
            if part_evidence_metric is not None and part_evidence_metric.available:
                required.add("part_evidence_contract")
        # lighting_offset guards against the shell over-darkening past its
        # per-kind L-shift bound; a hard gate whenever it was computed.
        lighting_metric = metric_map.get("lighting_offset")
        if lighting_metric is not None and lighting_metric.available:
            required.add("lighting_offset")
        return all(metric_map.get(name) and metric_map[name].passed for name in required)

    @staticmethod
    def _lighting_offset_metric(
        original_rgb: np.ndarray,
        generated_rgb: np.ndarray,
        mask_bool: np.ndarray,
        product_identity_contract: dict[str, object] | None,
    ) -> MetricResult:
        """Guard: the shell's low-frequency L must not drift past the per-kind bound.

        Lighting normalization hides luminance differences from the other
        metrics, so this measures the raw low-frequency L drift between the
        reference product and the composited result directly.
        """
        from backend.services.scene_lighting_fusion import (
            low_freq_l_mean,
            max_l_shift_for_kinds,
        )

        kinds = (
            product_identity_contract.get("product_kinds")
            if isinstance(product_identity_contract, dict)
            else None
        )
        bound = max_l_shift_for_kinds(kinds)
        ref_l = low_freq_l_mean(original_rgb, mask_bool)
        gen_l = low_freq_l_mean(generated_rgb, mask_bool)
        offset = abs(gen_l - ref_l)
        return MetricResult(
            name="lighting_offset",
            value=float(offset),
            threshold=float(bound),
            passed=offset <= bound,
            weight=0.0,
            available=True,
            reason="low-frequency L drift of the shell vs reference (per-kind bound)",
        )

    @staticmethod
    def _failure_reason(passed: bool, metrics: list[MetricResult]) -> str:
        if passed:
            return ""
        failed = [m for m in metrics if not m.passed]
        if not failed:
            return "product_confidence_below_threshold"
        names = ", ".join(m.name for m in failed)
        return f"failed_metrics:{names}"

    @staticmethod
    def _scene_integrity_metric(
        generated_rgb: np.ndarray,
        product_mask_bool: np.ndarray,
    ) -> MetricResult:
        """Reject duplicate products / product-colored artifacts outside the mask.

        Compares the generated image outside a dilated product band against the
        reference product color. Large connected regions whose pixels stay close
        to the product's dominant color indicate a second product, a ghost
        silhouette, or product-colored residue that the product-mask gate cannot
        see (it only scores inside the mask).
        """
        max_ratio = float(settings.scene_integrity_max_outside_product_ratio)
        h, w = generated_rgb.shape[:2]
        image_area = max(1, h * w)
        mask_u8 = product_mask_bool.astype(np.uint8) * 255
        band_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (max(7, int(min(h, w) / 16)) | 1,) * 2
        )
        protected = cv2.dilate(mask_u8, band_kernel, iterations=1).astype(bool)
        outside = ~protected

        if not outside.any():
            return MetricResult(
                name="scene_integrity",
                value=1.0,
                threshold=1.0,
                passed=True,
                weight=0.0,
                reason="entire image is covered by the protected product band",
            )

        product_pixels = generated_rgb[product_mask_bool].astype(np.float32)
        if product_pixels.size == 0:
            return MetricResult(
                name="scene_integrity",
                value=1.0,
                threshold=1.0,
                passed=True,
                weight=0.0,
                reason="empty product mask; skipped scene integrity",
            )
        ref_color = np.median(product_pixels, axis=0)

        outside_pixels = generated_rgb[outside].astype(np.float32)
        color_dist = np.linalg.norm(outside_pixels - ref_color, axis=1)
        close_mask_flat = color_dist < 30.0

        close_mask = np.zeros((h, w), dtype=np.uint8)
        close_mask[outside] = close_mask_flat.astype(np.uint8) * 255

        num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            close_mask, connectivity=8
        )
        max_outside_ratio = 0.0
        for label in range(1, num_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            ratio = area / image_area
            if ratio > max_outside_ratio:
                max_outside_ratio = ratio

        passed = max_outside_ratio <= max_ratio
        return MetricResult(
            name="scene_integrity",
            value=float(max_outside_ratio),
            threshold=max_ratio,
            passed=passed,
            weight=0.0,
            reason=(
                "no duplicate product outside product mask"
                if passed
                else "duplicate product or product-colored artifact outside product mask"
            ),
        )

    @staticmethod
    def _identity_contract_metrics(
        product_identity_contract: dict[str, object] | None,
    ) -> list[MetricResult]:
        if not isinstance(product_identity_contract, dict) or not product_identity_contract:
            return []

        kinds = Verifier._contract_list(product_identity_contract, "product_kinds")
        gates = Verifier._contract_list(product_identity_contract, "verification_gates")
        part_names = Verifier._contract_list(product_identity_contract, "part_names")
        material_names = Verifier._contract_list(product_identity_contract, "material_names")
        texture_names = Verifier._contract_list(product_identity_contract, "texture_names")
        logo_text_regions = Verifier._contract_list(
            product_identity_contract,
            "logo_text_regions",
        )
        manual_reasons = Verifier._contract_list(
            product_identity_contract,
            "manual_confirmation_reasons",
        )
        instances = product_identity_contract.get("instances")
        instance_count = len(instances) if isinstance(instances, list) else 0
        part_evidence = product_identity_contract.get("part_evidence")
        part_evidence_items = part_evidence if isinstance(part_evidence, list) else []

        metrics: list[MetricResult] = []
        if "inventory_count" in gates or "set" in kinds:
            passed = instance_count > 1 and "set_detected_without_instance_inventory" not in manual_reasons
            metrics.append(
                MetricResult(
                    name="inventory_contract",
                    value=float(instance_count),
                    threshold=2.0,
                    passed=passed,
                    weight=0.0,
                    reason=(
                        "set inventory has per-instance evidence"
                        if passed
                        else "set product requires per-instance inventory before generation can be trusted"
                    ),
                )
            )

        if "part_topology" in gates or "layered" in kinds:
            passed = len(part_names) >= 2 and "layered_product_without_part_inventory" not in manual_reasons
            metrics.append(
                MetricResult(
                    name="layered_part_contract",
                    value=float(len(part_names)),
                    threshold=2.0,
                    passed=passed,
                    weight=0.0,
                    reason=(
                        "layered product has named part/topology evidence"
                        if passed
                        else "layered or foldable product requires multiple named parts, slots, hinges, or layers"
                    ),
                )
            )

        if (
            "part_topology" in gates
            or "per_instance_identity" in gates
            or "layered" in kinds
            or "set" in kinds
        ) and len(part_names) >= 2:
            evidence_names = {
                str(item.get("name") or item.get("part") or "").strip().lower()
                for item in part_evidence_items
                if isinstance(item, dict)
            }
            missing_parts = [
                part
                for part in part_names
                if part.strip().lower() not in evidence_names
            ]
            metrics.append(
                MetricResult(
                    name="part_evidence_contract",
                    value=float(len(part_names) - len(missing_parts)),
                    threshold=float(len(part_names)),
                    passed=not missing_parts,
                    weight=0.0,
                    reason=(
                        "all named parts have mask or manual evidence"
                        if not missing_parts
                        else "missing part evidence: " + ", ".join(missing_parts)
                    ),
                )
            )

        if "transparency_structure" in gates or "transparent" in kinds:
            evidence_count = len(material_names) + len(texture_names)
            metrics.append(
                MetricResult(
                    name="transparent_contract",
                    value=float(evidence_count),
                    threshold=1.0,
                    passed=evidence_count >= 1,
                    weight=0.0,
                    reason="transparent/translucent material evidence is present",
                )
            )

        if "fuzzy_edge_alpha" in gates or "fuzzy" in kinds:
            evidence_count = len(texture_names) + len(material_names)
            metrics.append(
                MetricResult(
                    name="fuzzy_edge_contract",
                    value=float(evidence_count),
                    threshold=1.0,
                    passed=evidence_count >= 1,
                    weight=0.0,
                    reason="fuzzy/fiber texture evidence is present",
                )
            )

        if "text_logo_preservation" in gates or "text_logo" in kinds:
            has_logo_regions = len(logo_text_regions) >= 1
            metrics.append(
                MetricResult(
                    name="text_logo_contract",
                    value=float(len(logo_text_regions)),
                    threshold=1.0,
                    passed=True,
                    available=has_logo_regions,
                    weight=0.0,
                    reason=(
                        "text/logo regions are explicitly inventoried"
                        if has_logo_regions
                        else "text/logo product was inferred, but no explicit text or marking regions were inventoried; skipped as a hard gate"
                    ),
                )
            )

        conflicts = [
            reason
            for reason in manual_reasons
            if reason.startswith("prompt_product_term_conflict:")
        ]
        if conflicts:
            metrics.append(
                MetricResult(
                    name="prompt_product_contract",
                    value=0.0,
                    threshold=1.0,
                    passed=False,
                    weight=0.0,
                    reason="user prompt contains product terms that conflict with analyzed uploaded product: "
                    + ", ".join(conflicts),
                )
            )

        review_reasons = [
            reason
            for reason in manual_reasons
            if reason
            and not reason.startswith("prompt_product_term_conflict:")
            and reason
            not in {
                "set_detected_without_instance_inventory",
                "layered_product_without_part_inventory",
            }
        ]
        if review_reasons:
            metrics.append(
                MetricResult(
                    name="identity_contract_review",
                    value=0.0,
                    threshold=1.0,
                    passed=True,
                    available=False,
                    weight=0.0,
                    reason=", ".join(review_reasons),
                )
            )
        return metrics

    @staticmethod
    def _contract_list(
        product_identity_contract: dict[str, object],
        key: str,
    ) -> list[str]:
        value = product_identity_contract.get(key)
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _compute_lpips(
        self, img1: np.ndarray, img2: np.ndarray
    ) -> float:
        """Compute LPIPS perceptual distance."""
        self._ensure_lpips()
        import torch
        from lpips import im2tensor

        t1 = im2tensor(img1).to(self._device)
        t2 = im2tensor(img2).to(self._device)
        with torch.no_grad():
            dist = self._lpips_model(t1, t2)
        return float(dist.item())

    def _compute_dino_similarity(
        self, img1: np.ndarray, img2: np.ndarray
    ) -> float:
        """Compute DINOv2 cosine similarity between two images."""
        self._ensure_dino()
        import torch

        pil1 = Image.fromarray(img1)
        pil2 = Image.fromarray(img2)

        inputs1 = self._dino_processor(images=pil1, return_tensors="pt").to(
            self._device
        )
        inputs2 = self._dino_processor(images=pil2, return_tensors="pt").to(
            self._device
        )

        with torch.no_grad():
            emb1 = (
                self._dino_model(**inputs1).last_hidden_state[:, 0, :]
            )
            emb2 = (
                self._dino_model(**inputs2).last_hidden_state[:, 0, :]
            )

        cos = torch.nn.functional.cosine_similarity(emb1, emb2)
        return float(cos.item())

    def _generate_heatmap(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        mask: np.ndarray,
        job_id: str,
    ) -> str | None:
        """Generate a per-pixel CIELAB difference heatmap.

        Green = no difference, Yellow = slight, Red = large difference.
        """
        try:
            from skimage.color import deltaE_ciede2000, rgb2lab

            lab1 = rgb2lab(img1)
            lab2 = rgb2lab(img2)
            h, w = lab1.shape[:2]
            delta_e_map = np.zeros((h, w), dtype=np.float32)

            mask_bool = mask.astype(bool)
            if mask_bool.any():
                delta_e_map[mask_bool] = deltaE_ciede2000(
                    lab1[mask_bool], lab2[mask_bool]
                )

            # Normalize and colorize
            delta_e_norm = np.clip(delta_e_map / 10.0, 0, 1)
            heatmap = np.zeros((h, w, 3), dtype=np.uint8)

            # Green (0) -> Yellow (0.3) -> Red (1.0)
            green = np.array([0, 180, 0], dtype=np.uint8)
            yellow = np.array([0, 180, 180], dtype=np.uint8)
            red = np.array([180, 0, 0], dtype=np.uint8)

            for c in range(3):
                heatmap[:, :, c] = (
                    (1 - delta_e_norm) * green[c]
                    + delta_e_norm * red[c]
                ).astype(np.uint8)

            # Apply mask: only show diff on product area
            heatmap[~mask_bool] = 0

            report_dir = Path(settings.storage_dir) / "reports" / job_id
            report_dir.mkdir(parents=True, exist_ok=True)
            path = str(report_dir / "diff_heatmap.png")
            Image.fromarray(heatmap).save(path)
            return path

        except Exception:
            return None

    @staticmethod
    def _ocr_preservation_metric(
        *,
        original_path: str,
        product_mask_path: str,
        generated_path: str,
        product_identity_contract: dict[str, object] | None = None,
    ) -> MetricResult | None:
        """Run OCR text preservation check (local EasyOCR, zero-token).

        Only activates when the contract contains 'text_logo' or
        explicit logo_text_regions.  Returns None when skipped.
        """
        if not isinstance(product_identity_contract, dict):
            return None
        kinds = product_identity_contract.get("product_kinds")
        logo_regions = product_identity_contract.get("logo_text_regions")
        if (
            not isinstance(kinds, list)
            or "text_logo" not in kinds
        ) and (
            not isinstance(logo_regions, list)
            or not logo_regions
        ):
            return None

        try:
            from backend.services.ocr_check import ocr_text_preservation

            result = ocr_text_preservation(
                reference_image_path=original_path,
                reference_mask_path=product_mask_path,
                generated_image_path=generated_path,
                product_identity_contract=product_identity_contract,
            )
        except Exception:
            return None

        if not result.get("available") or not result.get("activated"):
            return MetricResult(
                name="ocr_preservation",
                value=1.0,
                threshold=1.0,
                passed=True,
                available=result.get("available", False),
                weight=0.0,
                reason=result.get("reason", "OCR skipped"),
            )

        passed = bool(result.get("passed", True))
        missing = result.get("missing_in_generated", [])
        added = result.get("added_in_generated", [])
        score = 0.0 if not passed else 1.0

        return MetricResult(
            name="ocr_preservation",
            value=float(score),
            threshold=1.0,
            passed=passed,
            weight=0.0,
            reason=(
                "text preserved"
                if passed
                else f"OCR mismatch: missing={missing}, added={added}"
            ),
        )
