"""Results API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.models.job import JobStatus
from backend.services.orchestrator import orchestrator

router = APIRouter(prefix="/api", tags=["Results"])


def _safe_val(v: object) -> float | str:
    """Convert numpy numeric types to Python native for JSON serialization."""
    import numpy as np
    if isinstance(v, (np.floating, np.integer)):
        return float(v)
    if isinstance(v, float):
        # Guard against NaN/Inf which aren't valid JSON
        import math
        if math.isnan(v) or math.isinf(v):
            return 0.0
    return float(v) if isinstance(v, (int, float)) else str(v)


@router.get("/results/{job_id}")
async def get_results(job_id: str):
    """Get generation results for a completed job."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    response: dict = {
        "job_id": job_id,
        "status": job.status.name.lower(),
        "error": job.error,
    }

    if job.status == JobStatus.COMPLETED:
        verification = job.verification_report
        response["results"] = {
            "output_image": f"/api/download/{job_id}/final_output.png",
            "generated_prompt": job.generated_prompt,
            "product_lock_prompt": job.product_lock_prompt,
            "product_lock_revisions": job.product_lock_revisions,
            "strategy": job.generation_strategy,
            "generation_mode": job.generation_mode,
            "strictness": job.strictness,
            "confidence_threshold": job.verification_confidence_threshold,
            "final_product_confidence_threshold": job.verification_confidence_threshold,
            "raw_model_identity_threshold": job.raw_verification_confidence_threshold,
            "model_backend": job.model_backend,
            "latent_lock_enabled": job.latent_lock_enabled,
            "post_pixel_lock_enabled": job.post_pixel_lock_enabled,
            "verification_gate_passed": bool(verification.passed) if verification else False,
            "fallback_reason": job.fallback_reason,
            "style_prompt": job.style_prompt,
            "prompt_intent": job.prompt_intent,
            "generation_trace": job.generation_trace,
        }
        if job.raw_generated_path:
            response["results"]["raw_generated_image"] = (
                f"/api/download/{job_id}/raw_generated.png"
            )

        if verification:
            response["verification"] = {
                "passed": bool(verification.passed),
                "unaltered_percentage": _safe_val(verification.unaltered_percentage),
                "confidence_score": _safe_val(verification.confidence_score),
                "confidence_threshold": _safe_val(verification.confidence_threshold),
                "metrics": [
                    {
                        "name": m.name,
                        "value": round(_safe_val(m.value), 4),
                        "threshold": m.threshold,
                        "passed": bool(m.passed),
                        "available": bool(m.available),
                        "weight": m.weight,
                        "reason": m.reason,
                    }
                    for m in verification.metrics
                ],
            }
            if verification.diff_heatmap_path:
                response["diff_heatmap"] = (
                    f"/api/download/{job_id}/diff_heatmap.png"
                )
        scene_verification = job.scene_verification_report
        if scene_verification:
            response["scene_verification"] = {
                "passed": bool(scene_verification.passed),
                "score": _safe_val(scene_verification.score),
                "threshold": _safe_val(scene_verification.threshold),
                "missing": list(scene_verification.missing),
                "reason": scene_verification.reason,
                "available": bool(scene_verification.available),
            }

    return response


@router.get("/download/{job_id}/{filename}")
async def download_file(job_id: str, filename: str):
    """Download a generated file (image, heatmap, report)."""
    from pathlib import Path

    from backend.config import settings

    candidates = [
        Path(settings.storage_dir) / "outputs" / job_id / filename,
        Path(settings.storage_dir) / "reports" / job_id / filename,
        Path(settings.storage_dir) / "uploads" / job_id / filename,
        Path(settings.storage_dir) / "masks" / job_id / filename,
    ]

    for path in candidates:
        if path.exists():
            return FileResponse(str(path))

    raise HTTPException(status_code=404, detail="File not found")
