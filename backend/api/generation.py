"""Generation trigger API endpoint."""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, HTTPException

from backend.models.job import JobStatus
from backend.services.errors import extract_error
from backend.services.orchestrator import orchestrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Generation"])


@router.post("/generate/{job_id}")
async def start_generation(
    job_id: str,
    template_type: str = "scene",
    scene_id: str = "",
    platform_id: str = "",
    style_prompt: str = "",
    mode: str = "strict_diffusion",
    strictness: str = "pixel_lock",
    confidence_threshold: float = 0.98,
):
    """Start image generation for an analyzed job."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.ANALYZED:
        raise HTTPException(
            status_code=400,
            detail=f"Job is in '{job.status.name.lower()}' state, need 'analyzed'",
        )
    if template_type not in ("scene", "white_bg", "lifestyle"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid template type: {template_type}",
        )
    if mode not in ("strict_diffusion", "composite"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid generation mode: {mode}",
        )
    if strictness != "pixel_lock":
        raise HTTPException(
            status_code=400,
            detail=f"Invalid strictness: {strictness}",
        )
    if confidence_threshold < 0.0 or confidence_threshold > 1.0:
        raise HTTPException(
            status_code=400,
            detail="confidence_threshold must be between 0 and 1",
        )

    task = asyncio.create_task(
        orchestrator.run_generation(
            job_id,
            template_type,
            scene_id,
            platform_id,
            style_prompt,
            mode=mode,
            strictness=strictness,
            confidence_threshold=confidence_threshold,
        )
    )

    def _log_error(fut: asyncio.Task) -> None:
        try:
            exc = fut.exception()
            if exc:
                msg = extract_error(exc)
                logger.error("Generation failed for job %s: %s", job_id, msg)
                j = orchestrator.get_job(job_id)
                if j:
                    j.update(status=JobStatus.FAILED, error=msg)
        except asyncio.CancelledError:
            pass

    task.add_done_callback(_log_error)

    return {
        "job_id": job_id,
        "status": "generating",
        "template_type": template_type,
        "scene_id": scene_id,
        "platform_id": platform_id,
        "style_prompt": style_prompt,
        "mode": mode,
        "strictness": strictness,
        "confidence_threshold": confidence_threshold,
    }


@router.get("/status/{job_id}")
async def get_generation_status(job_id: str):
    """Poll generation progress."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": job_id,
        "status": job.status.name.lower(),
        "progress": job.progress,
        "error": job.error,
        "generation_mode": job.generation_mode,
        "strictness": job.strictness,
        "confidence_threshold": job.verification_confidence_threshold,
        "generation_strategy": job.generation_strategy,
    }
