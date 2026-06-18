"""Upload API endpoint."""

from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile

from backend.config import settings
from backend.models.job import JobStatus
from backend.services.errors import extract_error
from backend.services.orchestrator import orchestrator

router = APIRouter(prefix="/api", tags=["Upload"])
logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _validate_uploads(files: list[UploadFile]) -> None:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    if len(files) > settings.upload_max_files:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {settings.upload_max_files} files allowed",
        )

    # Validate file types
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext}. Allowed: {ALLOWED_EXTENSIONS}",
            )


async def _save_uploads(job_id: str, files: list[UploadFile]) -> list[str]:
    upload_dir = Path(settings.storage_dir) / "uploads" / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[str] = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        save_path = upload_dir / f"{uuid.uuid4().hex[:12]}{ext}"
        content = await f.read()
        if len(content) > settings.max_image_size_mb * 1024 * 1024:
            raise HTTPException(
                status_code=400,
                detail=f"File {f.filename} exceeds {settings.max_image_size_mb}MB",
            )
        save_path.write_bytes(content)
        saved_paths.append(str(save_path.resolve()))
    return saved_paths


def _start_analysis_task(job_id: str) -> None:
    task = asyncio.create_task(orchestrator.run_analysis(job_id))

    def _log_error(fut: asyncio.Task) -> None:
        try:
            exc = fut.exception()
            if exc:
                msg = extract_error(exc)
                logger.error("Analysis failed for job %s: %s", job_id, msg)
                job = orchestrator.get_job(job_id)
                if job:
                    job.update(status=JobStatus.FAILED, error=msg)
        except asyncio.CancelledError:
            pass

    task.add_done_callback(_log_error)


@router.post("/upload")
async def upload_images(files: list[UploadFile]):
    """Upload 1-5 product images and start VLM analysis."""
    _validate_uploads(files)

    job_id = orchestrator.create_job([])
    saved_paths = await _save_uploads(job_id, files)

    job = orchestrator.get_job(job_id)
    if job:
        job.image_paths = saved_paths

    _start_analysis_task(job_id)

    return {
        "job_id": job_id,
        "file_count": len(saved_paths),
        "message": "Upload successful. Analysis started.",
    }
