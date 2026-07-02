"""Serialize completed generation jobs for the results API."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.models.job import Job, JobStatus
from backend.models.verification import MetricResult, SceneVerificationResult, VerificationResult


def safe_json_value(value: object) -> float | str:
    """Convert numpy numeric types to JSON-safe Python primitives."""
    import math

    import numpy as np

    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return 0.0
        return value
    return float(value) if isinstance(value, (int, float)) else str(value)


class ResultSerializer:
    """Build stable API response payloads from mutable job state."""

    def serialize(self, job: Job) -> dict[str, Any]:
        response: dict[str, Any] = {
            "job_id": job.job_id,
            "status": job.status.name.lower(),
            "error": job.error,
        }

        if job.status != JobStatus.COMPLETED:
            return response

        verification = job.verification_report
        response["results"] = self._results_payload(job, verification)
        if job.raw_generated_path:
            raw_path = Path(job.raw_generated_path)
            raw_job_id = raw_path.parent.name or job.job_id
            response["results"]["raw_generated_image"] = (
                f"/api/download/{raw_job_id}/{raw_path.name}"
            )

        if isinstance(verification, VerificationResult):
            response["verification"] = self._verification_payload(verification)
            if verification.diff_heatmap_path:
                response["diff_heatmap"] = (
                    f"/api/download/{job.job_id}/diff_heatmap.png"
                )

        scene_verification = job.scene_verification_report
        if isinstance(scene_verification, SceneVerificationResult):
            response["scene_verification"] = self._scene_verification_payload(
                scene_verification
            )

        # Attach failed candidates for diagnostic review
        if job.failed_candidates:
            response["failed_candidates"] = [
                {
                    "candidate_path": item.get("candidate_path"),
                    "retry_index": item.get("retry_index"),
                    "candidate_index": item.get("candidate_index"),
                    "confidence_score": item.get("confidence_score"),
                    "confidence_threshold": item.get("confidence_threshold"),
                    "failed_metrics": item.get("failed_metrics"),
                    "failure_reason": item.get("failure_reason"),
                }
                for item in job.failed_candidates
            ]

        # Cross-validation
        if job.cross_validation_enabled and job.cross_validation_report:
            response["cross_validation"] = job.cross_validation_report

        # Degradation info
        if job.generation_degraded:
            response["degradation"] = {
                "degraded": True,
                "fallback": job.degradation_fallback or "strict_diffusion",
            }

        return response

    @staticmethod
    def _results_payload(
        job: Job,
        verification: object | None,
    ) -> dict[str, Any]:
        return {
            "output_image": f"/api/download/{job.job_id}/final_output.png",
            "generated_prompt": job.generated_prompt,
            "product_lock_prompt": job.product_lock_prompt,
            "product_lock_revisions": job.product_lock_revisions,
            "strategy": job.generation_strategy,
            "generation_mode": job.generation_mode,
            "strictness": job.strictness,
            "anchor_lock_mode": job.anchor_lock_mode,
            "confidence_threshold": job.verification_confidence_threshold,
            "final_product_confidence_threshold": job.verification_confidence_threshold,
            "raw_model_identity_threshold": job.raw_verification_confidence_threshold,
            "model_backend": job.model_backend,
            "latent_lock_enabled": job.latent_lock_enabled,
            "verification_gate_passed": (
                bool(verification.passed)
                if isinstance(verification, VerificationResult)
                else False
            ),
            "fallback_reason": job.fallback_reason,
            "style_prompt": job.style_prompt,
            "prompt_intent": job.prompt_intent,
            "generation_trace": job.generation_trace,
        }

    @staticmethod
    def _verification_payload(verification: VerificationResult) -> dict[str, Any]:
        return {
            "passed": bool(verification.passed),
            "unaltered_percentage": safe_json_value(
                verification.unaltered_percentage
            ),
            "confidence_score": safe_json_value(verification.confidence_score),
            "confidence_threshold": safe_json_value(
                verification.confidence_threshold
            ),
            "failure_reason": verification.failure_reason,
            "geometry": dict(verification.geometry),
            "metrics": [
                ResultSerializer._metric_payload(metric)
                for metric in verification.metrics
            ],
        }

    @staticmethod
    def _metric_payload(metric: MetricResult) -> dict[str, Any]:
        return {
            "name": metric.name,
            "value": round(safe_json_value(metric.value), 4),
            "threshold": metric.threshold,
            "passed": bool(metric.passed),
            "available": bool(metric.available),
            "weight": metric.weight,
            "reason": metric.reason,
        }

    @staticmethod
    def _scene_verification_payload(
        scene_verification: SceneVerificationResult,
    ) -> dict[str, Any]:
        return {
            "passed": bool(scene_verification.passed),
            "score": safe_json_value(scene_verification.score),
            "threshold": safe_json_value(scene_verification.threshold),
            "missing": list(scene_verification.missing),
            "reason": scene_verification.reason,
            "available": bool(scene_verification.available),
        }
