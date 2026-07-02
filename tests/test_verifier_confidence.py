from __future__ import annotations

import numpy as np

from backend.models.verification import MetricResult
from backend.services.verifier import Verifier


def test_unavailable_perceptual_metrics_do_not_lower_confidence() -> None:
    metrics = [
        MetricResult("ssim", 0.99, 0.98, True),
        MetricResult("delta_e", 0.3, 1.5, True),
        MetricResult("lpips", -1.0, 0.03, True, available=False, weight=0.0),
        MetricResult("dino_similarity", -1.0, 0.95, True, available=False, weight=0.0),
        MetricResult("pixel_altered_ratio", 0.1, 0.5, True),
    ]

    score = Verifier._confidence_score(metrics, "final")

    assert score > 0.98


def test_raw_gate_accepts_low_but_sufficient_identity_score() -> None:
    metrics = [
        MetricResult("ssim", 0.1, 0.98, False),
        MetricResult("delta_e", 9.0, 1.5, False),
        MetricResult("dino_similarity", 0.2, 0.95, False),
        MetricResult("pixel_altered_ratio", 95.0, 0.5, False),
    ]

    assert Verifier._gate_passed(metrics, "raw", 0.165, 0.15) is True
    assert Verifier._gate_passed(metrics, "raw", 0.165, 0.20) is False


def test_final_confidence_weights_prioritize_pixel_lock_metrics() -> None:
    weights = Verifier._confidence_weights("final")

    assert weights["pixel_altered_ratio"] == 0.15
    assert weights["delta_e"] == 0.20
    assert weights["dino_similarity"] == 0.30
    assert weights["lpips"] == 0.10
    assert weights["ssim"] == 0.25


def test_final_scoring_mask_uses_core_product_region() -> None:
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:14, 2:14] = True

    scoring_mask = Verifier._scoring_mask(mask, "final")

    assert scoring_mask.sum() < mask.sum()
    assert scoring_mask[8, 8]
