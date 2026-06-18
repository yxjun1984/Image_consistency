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
    ) -> VerificationResult:
        """Run full verification suite on product region.

        Args:
            original_path: Path to original product image.
            generated_path: Path to generated/composited image.
            product_mask_path: Path to product mask PNG.
            job_id: Current job ID for report storage.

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
        mask = safe_grayread(reference_mask_path or product_mask_path) / 255.0
        mask_bool = mask > 0.5

        # Ensure same size
        h, w = generated_rgb.shape[:2]
        if original_rgb.shape[:2] != (h, w):
            original_rgb = cv2.resize(
                original_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4
            )
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            mask_bool = mask > 0.5

        # Crop to product bounding box for accurate metrics
        ys, xs = np.where(mask_bool)
        if len(ys) == 0:
            return VerificationResult(
                passed=False,
                metrics=[MetricResult(name="mask_empty", value=0, threshold=0, passed=False)],
                unaltered_percentage=0.0,
                confidence_score=0.0,
                confidence_threshold=confidence_threshold,
            )

        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1

        product_orig = original_rgb[y1:y2, x1:x2]
        product_gen = generated_rgb[y1:y2, x1:x2]
        product_mask = mask_bool[y1:y2, x1:x2]
        scoring_mask = self._scoring_mask(product_mask, verification_stage)

        # Apply mask to focus on product pixels only
        masked_orig = product_orig.astype(np.float32) * scoring_mask[..., None]
        masked_gen = product_gen.astype(np.float32) * scoring_mask[..., None]

        metrics: list[MetricResult] = []
        confidence_weights = self._confidence_weights(verification_stage)
        ssim_threshold = 0.98 if strict_pixel_lock else 0.95
        delta_e_threshold = 1.5 if strict_pixel_lock else 2.0
        lpips_threshold = 0.03 if strict_pixel_lock else 0.05
        dino_threshold = 0.95 if strict_pixel_lock else 0.92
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

        # 3. LPIPS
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
                    weight=confidence_weights.get("lpips", 0.0),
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

        confidence_score = self._confidence_score(metrics, verification_stage)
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
        )

        return VerificationResult(
            passed=passed,
            metrics=metrics,
            unaltered_percentage=unaltered_pct,
            confidence_score=confidence_score,
            confidence_threshold=confidence_threshold,
            diff_heatmap_path=diff_heatmap_path,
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
    def _confidence_score(
        metrics: list[MetricResult],
        verification_stage: str,
    ) -> float:
        weighted_sum = 0.0
        total_weight = 0.0
        weights = Verifier._confidence_weights(verification_stage)
        for metric in metrics:
            if not metric.available or metric.value < 0:
                continue
            weight = weights.get(metric.name, 0.0)
            if weight <= 0:
                continue
            if metric.name in ("ssim", "dino_similarity"):
                score = max(0.0, min(1.0, metric.value))
            elif metric.name == "delta_e":
                score = max(0.0, min(1.0, 1.0 - (metric.value / 10.0)))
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
    def _confidence_weights(verification_stage: str) -> dict[str, float]:
        if verification_stage == "raw":
            return {
                "ssim": 0.25,
                "delta_e": 0.25,
                "lpips": 0.15,
                "dino_similarity": 0.20,
                "pixel_altered_ratio": 0.15,
            }
        return {
            "pixel_altered_ratio": 0.40,
            "delta_e": 0.30,
            "ssim": 0.20,
            "dino_similarity": 0.10,
            "lpips": 0.0,
        }

    @staticmethod
    def _gate_passed(
        metrics: list[MetricResult],
        verification_stage: str,
        confidence_score: float,
        confidence_threshold: float,
    ) -> bool:
        if confidence_score < confidence_threshold:
            return False
        if verification_stage == "raw":
            return True

        required = {"ssim", "delta_e", "pixel_altered_ratio"}
        metric_map = {metric.name: metric for metric in metrics}
        return all(metric_map.get(name) and metric_map[name].passed for name in required)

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
