"""Analysis status and results API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.models.job import JobStatus
from backend.services.orchestrator import orchestrator
from backend.services.anchor_integrity import AnchorIntegrityChecker

router = APIRouter(prefix="/api", tags=["Analysis"])


class IdentityContractUpdateRequest(BaseModel):
    product_kinds: list[str] | None = None
    part_names: list[str] | None = None
    material_names: list[str] | None = None
    texture_names: list[str] | None = None
    logo_text_regions: list[str] | None = None
    must_preserve: list[str] | None = None
    instances: list[dict] | None = None
    part_evidence: list[dict] | None = None
    allows_repeated_instances: bool | None = None
    inventory_policy: str | None = None
    verification_gates: list[str] | None = None
    manual_confirmation_reasons: list[str] | None = None
    anchor_source_index: int | None = None
    override_note: str | None = None


@router.get("/analysis/{job_id}")
async def get_analysis(job_id: str):
    """Get VLM analysis status and results for a job."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    response = {
        "job_id": job_id,
        "status": job.status.name.lower(),
        "progress": job.progress,
        "error": job.error,
    }

    if job.status in (JobStatus.ANALYZED, JobStatus.COMPLETED, JobStatus.FAILED):
        # Return simplified product profile for frontend
        profile = job.product_profile
        if profile:
            response["analysis"] = {
                "product_type": profile.product_type,
                "sub_category": profile.sub_category,
                "brand_name": profile.brand_name,
                "confidence": profile.confidence,
                "colors": [
                    {"name": c.color_name, "hex": c.hex, "region": c.region}
                    for c in profile.visual_features.dominant_colors
                ],
                "materials": [
                    {"type": m.type, "region": m.region}
                    for m in profile.visual_features.materials
                ],
                "textures": [
                    {"type": t.type, "region": t.region}
                    for t in profile.visual_features.textures_and_patterns
                ],
                "selling_points": [
                    {"point": s.point, "evidence": s.evidence}
                    for s in profile.selling_points
                ],
                "use_scenarios": [
                    {"scene": s.scene, "tags": s.tags}
                    for s in profile.use_scenarios
                ],
                "shape_silhouette": profile.visual_features.shape_descriptors.silhouette,
                "logos": [
                    {"content": l.content, "position": l.position}
                    for l in profile.visual_features.logos_and_markings
                ],
                "image_summaries": [
                    {
                        "source_image_index": item.source_image_index,
                        "summary": item.summary,
                        "primary_product_visible": item.primary_product_visible,
                        "primary_product_view": item.primary_product_view,
                        "background_context": item.background_context,
                    }
                    for item in profile.image_summaries
                ],
                "detected_objects": [
                    {
                        "name": item.name,
                        "category": item.category,
                        "role": item.role,
                        "description": item.description,
                        "location": item.location,
                        "attributes": item.attributes,
                        "source_image_index": item.source_image_index,
                        "confidence": item.confidence,
                    }
                    for item in profile.detected_objects
                ],
                "image_relationships": [
                    {
                        "source_image_indices": item.source_image_indices,
                        "relationship_type": item.relationship_type,
                        "description": item.description,
                        "shared_objects": item.shared_objects,
                        "differences": item.differences,
                        "generation_relevance": item.generation_relevance,
                    }
                    for item in profile.image_relationships
                ],
                "product_identity_contract": job.product_identity_contract,
                "product_identity_contract_override": job.product_identity_contract_override,
                "cross_validation_enabled": job.cross_validation_enabled,
                "cross_validation_report": job.cross_validation_report,
                "anchor_candidates": _anchor_candidates(job),
                "anchor_integrity": _anchor_integrity(job),
            }

    return response


@router.put("/analysis/{job_id}")
async def update_analysis(job_id: str, corrections: dict):
    """Allow user to correct/edit VLM analysis results."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Store corrections; generation builds an effective ProductProfile from them.
    job.analysis_corrections = corrections

    return {"status": "ok", "message": "Analysis corrections saved"}


@router.get("/jobs/{job_id}/identity-contract")
async def get_identity_contract(job_id: str):
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "product_identity_contract": job.product_identity_contract,
        "product_identity_contract_override": job.product_identity_contract_override,
        "anchor_candidates": _anchor_candidates(job),
        "anchor_integrity": _anchor_integrity(job),
    }


@router.patch("/jobs/{job_id}/identity-contract")
async def update_identity_contract(
    job_id: str,
    request: IdentityContractUpdateRequest,
):
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    override = dict(job.product_identity_contract_override)
    payload = request.model_dump(exclude_none=True)
    anchor_index = payload.get("anchor_source_index")
    if anchor_index is not None:
        if int(anchor_index) < 0 or int(anchor_index) >= max(1, len(job.image_paths)):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid anchor_source_index: {anchor_index}",
            )
        payload["anchor_source_index"] = int(anchor_index)
        if int(anchor_index) < len(job.image_paths):
            payload["anchor_image_path"] = job.image_paths[int(anchor_index)]
        if int(anchor_index) < len(job.all_mask_paths):
            mask_path = job.all_mask_paths[int(anchor_index)].get("product")
            if mask_path:
                payload["anchor_mask_path"] = str(mask_path)

    override.update(payload)
    merged = orchestrator._contract_builder.merge_override(
        job.product_identity_contract,
        override,
    )
    job.update(
        product_identity_contract_override=override,
        product_identity_contract=merged,
    )
    return {
        "status": "ok",
        "product_identity_contract": job.product_identity_contract,
        "product_identity_contract_override": job.product_identity_contract_override,
        "anchor_integrity": _anchor_integrity(job),
    }


def _anchor_candidates(job) -> list[dict]:
    candidates: list[dict] = []
    for index, path in enumerate(job.image_paths):
        mask_path = ""
        if index < len(job.all_mask_paths):
            mask_path = str(job.all_mask_paths[index].get("product", "") or "")
        candidates.append(
            {
                "source_image_index": index,
                "image_path": path,
                "mask_path": mask_path,
                "selected": index == orchestrator._anchor_source_index(job),
            }
        )
    return candidates


def _anchor_integrity(job) -> dict:
    return AnchorIntegrityChecker().check(
        image_paths=job.image_paths,
        all_mask_paths=job.all_mask_paths,
        selected_anchor_index=orchestrator._anchor_source_index(job),
        product_identity_contract=job.product_identity_contract,
    )
