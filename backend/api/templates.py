"""Scene templates and platform specs listing API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.services.template_retriever import template_retriever

router = APIRouter(prefix="/api", tags=["Templates"])


@router.get("/templates")
async def list_templates():
    """List all available scene templates and platform specs."""
    scenes = template_retriever.list_all_templates()
    platforms = template_retriever.list_all_platforms()

    return {
        "scenes": [
            {
                "scene_id": s.scene_id,
                "name": s.name,
                "tags": s.tags,
                "lighting": s.suitable_lighting,
                "composition": s.suitable_composition,
                "background": s.background_description,
            }
            for s in scenes
        ],
        "platforms": [
            {
                "platform_id": p.platform_id,
                "name": p.name,
                "resolution": p.resolution,
                "aspect_ratio": p.aspect_ratio,
                "product_size_percent": p.product_size_percent,
                "description": p.description,
            }
            for p in platforms
        ],
    }
