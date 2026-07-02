"""Generation trigger API endpoint."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException
from pydantic import BaseModel

from backend.config import settings
from backend.models.job import JobStatus
from backend.models.verification import VerificationResult
from backend.services.errors import extract_error
from backend.services.orchestrator import orchestrator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Generation"])


class GenerationStartRequest(BaseModel):
    template_type: str | None = None
    scene_id: str | None = None
    platform_id: str | None = None
    style_prompt: str | None = None
    mode: str | None = None
    strictness: str | None = None
    anchor_lock_mode: str | None = None
    confidence_threshold: float | None = None
    cross_validation: bool | None = None


@router.post("/generate/{job_id}")
async def start_generation(
    job_id: str,
    template_type: str = "scene",
    scene_id: str = "",
    platform_id: str = "",
    style_prompt: str = "",
    mode: str = "composite",
    strictness: str = "pixel_lock",
    anchor_lock_mode: str = "",
    confidence_threshold: float = 0.98,
    cross_validation: bool = False,
    request: GenerationStartRequest | None = Body(default=None),
):
    """Start image generation for an analyzed job."""
    if request is not None:
        template_type = request.template_type or template_type
        scene_id = request.scene_id if request.scene_id is not None else scene_id
        platform_id = (
            request.platform_id if request.platform_id is not None else platform_id
        )
        style_prompt = (
            request.style_prompt if request.style_prompt is not None else style_prompt
        )
        mode = request.mode or mode
        strictness = request.strictness or strictness
        anchor_lock_mode = request.anchor_lock_mode or anchor_lock_mode
        confidence_threshold = (
            request.confidence_threshold
            if request.confidence_threshold is not None
            else confidence_threshold
        )
        cross_validation = (
            request.cross_validation
            if request.cross_validation is not None
            else cross_validation
        )

    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status != JobStatus.ANALYZED:
        raise HTTPException(
            status_code=400,
            detail=f"Job is in '{job.status.name.lower()}' state, need 'analyzed'",
        )

    # Hard gate: block generation when the product identity contract requires
    # manual confirmation (low confidence, set without inventory, etc.).
    contract = job.product_identity_contract
    if isinstance(contract, dict) and contract.get("requires_manual_confirmation"):
        reasons = list(contract.get("manual_confirmation_reasons", []))
        # Auto-remove set-detected-without-inventory when instances now exist
        contract_instances = contract.get("instances", [])
        reasons = [
            r for r in reasons
            if r != "set_detected_without_instance_inventory"
            or len(contract_instances) <= 1
        ]
        if not reasons:
            # No remaining blocking reasons — allow generation
            pass
        else:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "product_identity_contract_not_confirmed",
                    "message": (
                        "The product identity contract requires manual confirmation "
                        "before generation can proceed."
                    ),
                    "reasons": reasons,
                    "resolve_url": f"/api/jobs/{job_id}/identity-contract",
                },
            )

    if template_type not in ("scene", "white_bg", "lifestyle"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid template type: {template_type}",
        )
    if mode not in ("strict_diffusion", "composite", "physical_consistency"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid generation mode: {mode}",
        )
    if strictness not in ("pixel_lock", "physical_consistency"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid strictness: {strictness}",
        )
    if mode == "physical_consistency" and strictness != "physical_consistency":
        strictness = "physical_consistency"
    anchor_lock_mode = (
        anchor_lock_mode
        or getattr(settings, "anchor_lock_mode", "reposeable")
        or "reposeable"
    )
    if anchor_lock_mode not in ("reposeable", "rigid"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid anchor lock mode: {anchor_lock_mode}",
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
            anchor_lock_mode=anchor_lock_mode,
            confidence_threshold=confidence_threshold,
            cross_validation=cross_validation,
        )
    )

    def _log_error(fut: asyncio.Task) -> None:
        try:
            exc = fut.exception()
            if exc:
                msg = extract_error(exc)
                logger.error(
                    "Generation failed for job %s: %s",
                    job_id,
                    msg,
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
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
        "anchor_lock_mode": anchor_lock_mode,
        "confidence_threshold": confidence_threshold,
        "cross_validation": cross_validation,
    }


@router.get("/status/{job_id}")
async def get_generation_status(job_id: str):
    """Poll generation progress."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    payload = {
        "job_id": job_id,
        "status": job.status.name.lower(),
        "progress": job.progress,
        "error": job.error
        or (
            "Generation failed without an error message."
            if job.status == JobStatus.FAILED
            else None
        ),
        "generation_mode": job.generation_mode,
        "strictness": job.strictness,
        "anchor_lock_mode": job.anchor_lock_mode,
        "confidence_threshold": job.verification_confidence_threshold,
        "generation_strategy": job.generation_strategy,
    }
    if isinstance(job.verification_report, VerificationResult):
        payload["verification"] = {
            "passed": job.verification_report.passed,
            "confidence_score": job.verification_report.confidence_score,
            "confidence_threshold": job.verification_report.confidence_threshold,
            "failure_reason": job.verification_report.failure_reason,
            "geometry": dict(job.verification_report.geometry),
            "metrics": {
                metric.name: metric.value
                for metric in job.verification_report.metrics
            },
        }
    if job.raw_generated_path:
        candidate_path = Path(job.raw_generated_path)
        candidate_job_id = candidate_path.parent.name or job_id
        payload["candidate_image"] = (
            f"/api/download/{candidate_job_id}/{candidate_path.name}"
        )
    return payload
