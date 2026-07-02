"""Results API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from backend.services.orchestrator import orchestrator
from backend.services.result_serializer import ResultSerializer

router = APIRouter(prefix="/api", tags=["Results"])
_serializer = ResultSerializer()


@router.get("/results/{job_id}")
async def get_results(job_id: str):
    """Get generation results for a completed job."""
    job = orchestrator.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return _serializer.serialize(job)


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
