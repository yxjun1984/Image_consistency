from __future__ import annotations

from fastapi.testclient import TestClient
import httpx

from backend.main import app
from backend.models.job import JobStatus
from backend.models.product import (
    ImageContentSummary,
    ImageRelationship,
    ObjectObservation,
    ProductProfile,
)
from backend.models.verification import MetricResult, SceneVerificationResult, VerificationResult
from backend.services.errors import extract_error
from backend.services.orchestrator import orchestrator


def _client() -> TestClient:
    return TestClient(app)


def test_upload_rejects_unsupported_file_type() -> None:
    response = _client().post(
        "/api/upload",
        files=[("files", ("notes.txt", b"not an image", "text/plain"))],
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_generation_rejects_job_before_analysis() -> None:
    job_id = orchestrator.create_job([])

    response = _client().post(f"/api/generate/{job_id}")

    assert response.status_code == 400
    assert "need 'analyzed'" in response.json()["detail"]


def test_generation_rejects_invalid_template_type() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        params={"template_type": "unknown"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid template type: unknown"


def test_generation_rejects_invalid_mode() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        params={"mode": "fake"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid generation mode: fake"


def test_generation_accepts_composite_compatibility_mode() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        params={"mode": "composite"},
    )

    assert response.status_code == 200
    assert response.json()["mode"] == "composite"


def test_generation_rejects_invalid_confidence_threshold() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        params={"confidence_threshold": "1.2"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "confidence_threshold must be between 0 and 1"


def test_analysis_response_includes_object_inventory_and_image_relationships() -> None:
    job_id = orchestrator.create_job(["front.png", "detail.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(
            product_type="portable blender bottle",
            image_summaries=[
                ImageContentSummary(
                    source_image_index=0,
                    summary="Bottle with lid on tabletop.",
                    primary_product_view="front view",
                    background_context="plain tabletop",
                )
            ],
            detected_objects=[
                ObjectObservation(
                    name="bottle",
                    category="primary_product",
                    role="lock_primary_product",
                    description="Main product body and lid.",
                    location="center",
                    attributes=["transparent body", "black lid"],
                    source_image_index=0,
                    confidence=0.96,
                )
            ],
            image_relationships=[
                ImageRelationship(
                    source_image_indices=[0, 1],
                    relationship_type="same_product_different_view",
                    description="Detail image shows the same lid from another angle.",
                    shared_objects=["bottle", "lid"],
                    differences=["detail crop"],
                    generation_relevance="Use both images as identity evidence, not duplicate products.",
                )
            ],
        ),
    )

    response = _client().get(f"/api/analysis/{job_id}")

    assert response.status_code == 200
    analysis = response.json()["analysis"]
    assert analysis["image_summaries"][0]["primary_product_view"] == "front view"
    assert analysis["detected_objects"][0]["role"] == "lock_primary_product"
    assert analysis["detected_objects"][0]["attributes"] == ["transparent body", "black lid"]
    assert analysis["image_relationships"][0]["relationship_type"] == "same_product_different_view"
    assert "not duplicate products" in analysis["image_relationships"][0]["generation_relevance"]


def test_completed_results_include_generation_and_verification_payload() -> None:
    job_id = orchestrator.create_job(["source.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.COMPLETED,
        generated_prompt="prompt",
        generation_strategy="scene_composite",
        generation_mode="strict_diffusion",
        strictness="pixel_lock",
        product_lock_prompt="lock prompt",
        product_lock_revisions=[
            {
                "revision": 0,
                "stage": "initial",
                "prompt_hash": "abc123",
            }
        ],
        verification_confidence_threshold=0.91,
        raw_verification_confidence_threshold=0.15,
        model_backend="physical",
        latent_lock_enabled=True,
        post_pixel_lock_enabled=True,
        style_prompt="clean studio",
        generation_trace={"target_size": {"width": 800, "height": 800}},
        verification_report=VerificationResult(
            passed=True,
            metrics=[MetricResult("ssim", 0.99991, 0.95, True)],
            unaltered_percentage=100.0,
            confidence_score=0.997,
            confidence_threshold=0.91,
        ),
        scene_verification_report=SceneVerificationResult(
            passed=True,
            score=0.86,
            threshold=0.75,
            reason="Scene prompt is visible.",
        ),
    )

    response = _client().get(f"/api/results/{job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["results"]["generated_prompt"] == "prompt"
    assert payload["results"]["product_lock_prompt"] == "lock prompt"
    assert payload["results"]["product_lock_revisions"][0]["stage"] == "initial"
    assert payload["results"]["style_prompt"] == "clean studio"
    assert payload["results"]["generation_mode"] == "strict_diffusion"
    assert payload["results"]["strictness"] == "pixel_lock"
    assert payload["results"]["latent_lock_enabled"] is True
    assert payload["results"]["confidence_threshold"] == 0.91
    assert payload["results"]["final_product_confidence_threshold"] == 0.91
    assert payload["results"]["raw_model_identity_threshold"] == 0.15
    assert payload["results"]["verification_gate_passed"] is True
    assert payload["verification"]["passed"] is True
    assert payload["verification"]["confidence_score"] == 0.997
    assert payload["verification"]["metrics"][0]["value"] == 0.9999
    assert payload["scene_verification"]["passed"] is True
    assert payload["scene_verification"]["score"] == 0.86


def test_results_include_scene_verification_without_product_verification() -> None:
    job_id = orchestrator.create_job(["source.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.COMPLETED,
        generated_prompt="prompt",
        generation_trace={},
        scene_verification_report=SceneVerificationResult(
            passed=False,
            score=0.2,
            threshold=0.75,
            missing=["mother", "baby"],
            reason="Only the product is visible.",
        ),
    )

    response = _client().get(f"/api/results/{job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["scene_verification"]["passed"] is False
    assert payload["scene_verification"]["missing"] == ["mother", "baby"]


def test_download_returns_404_for_unknown_file() -> None:
    response = _client().get("/api/download/missing-job/final_output.png")

    assert response.status_code == 404
    assert response.json()["detail"] == "File not found"


def test_extract_error_prefers_fastapi_detail() -> None:
    response = httpx.Response(
        503,
        json={"detail": "CUDA is required for strict diffusion generation."},
        request=httpx.Request("POST", "http://test/v1/product/generate"),
    )
    exc = httpx.HTTPStatusError("service unavailable", request=response.request, response=response)

    assert extract_error(exc) == "CUDA is required for strict diffusion generation."


def test_analysis_page_exposes_both_generation_modes() -> None:
    from pathlib import Path

    html = Path("backend/templates/analysis.html").read_text(encoding="utf-8")
    js = Path("backend/static/js/app.js").read_text(encoding="utf-8")

    assert 'value="strict_diffusion"' in html
    assert 'value="composite"' in html
    assert 'document.getElementById("generationMode")?.value' in js
