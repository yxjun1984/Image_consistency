"""Analysis status and results API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.models.job import JobStatus
from backend.services.orchestrator import orchestrator

router = APIRouter(prefix="/api", tags=["Analysis"])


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
