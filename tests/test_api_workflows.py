from __future__ import annotations

from fastapi.testclient import TestClient
import httpx
import numpy as np
from PIL import Image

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


def _make_mask(path, *, start: int = 10, end: int = 70) -> str:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[start:end, start:end] = 255
    Image.fromarray(mask).save(path)
    return str(path)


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


def test_generation_rejects_invalid_anchor_lock_mode() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        json={"anchor_lock_mode": "floating"},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid anchor lock mode: floating"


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


def test_generation_accepts_rigid_anchor_lock_mode() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        json={"mode": "composite", "anchor_lock_mode": "rigid"},
    )

    assert response.status_code == 200
    assert response.json()["anchor_lock_mode"] == "rigid"


def test_generation_accepts_physical_consistency_mode() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    response = _client().post(
        f"/api/generate/{job_id}",
        json={
            "mode": "physical_consistency",
            "strictness": "physical_consistency",
            "confidence_threshold": 0.98,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == "physical_consistency"
    assert payload["strictness"] == "physical_consistency"
    assert payload["confidence_threshold"] == 0.98


def test_generation_accepts_utf8_json_body_prompt() -> None:
    job_id = orchestrator.create_job([])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.ANALYZED)

    prompt = "鞋柜里满是Adjustable Shoe Rack，鞋子摆放有序，第一层是一只皮鞋"
    response = _client().post(
        f"/api/generate/{job_id}",
        json={
            "template_type": "scene",
            "scene_id": "lifestyle_home",
            "platform_id": "detail_1200",
            "style_prompt": prompt,
            "mode": "composite",
            "strictness": "pixel_lock",
            "confidence_threshold": 0.98,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["style_prompt"] == prompt
    assert payload["scene_id"] == "lifestyle_home"
    assert payload["platform_id"] == "detail_1200"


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


def test_analysis_response_includes_identity_contract_and_anchor_candidates() -> None:
    job_id = orchestrator.create_job(["front.png", "detail.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="foldable phone stand"),
        all_mask_paths=[{"product": "front-mask.png"}, {"product": "detail-mask.png"}],
        mask_paths={"product": "front-mask.png", "anchor_source_index": 1},
        product_identity_contract={
            "product_kinds": ["layered"],
            "part_names": ["single panel"],
            "manual_confirmation_reasons": [
                "layered_product_without_part_inventory"
            ],
            "requires_manual_confirmation": True,
        },
    )

    response = _client().get(f"/api/analysis/{job_id}")

    assert response.status_code == 200
    analysis = response.json()["analysis"]
    assert analysis["product_identity_contract"]["product_kinds"] == ["layered"]
    assert analysis["anchor_candidates"][1]["selected"] is True
    assert analysis["anchor_integrity"]["passed"] is False


def test_identity_contract_patch_saves_manual_override_and_recomputes_risks() -> None:
    from pathlib import Path as P
    import tempfile

    d = P(tempfile.mkdtemp())
    m1 = d / "front-mask.png"
    m2 = d / "detail-mask.png"
    # Create masks with realistic coverage (25% — within 12-92% range)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[25:75, 25:75] = 255
    Image.fromarray(mask).save(m1)
    Image.fromarray(mask).save(m2)
    job_id = orchestrator.create_job([str(m1), str(m2)])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="foldable phone stand"),
        all_mask_paths=[{"product": str(m1), "parts": {"base_plate": str(m1)}}, {"product": str(m2)}],
        mask_paths={"product": str(m1), "anchor_source_index": 0},
        product_identity_contract={
            "product_kinds": ["layered"],
            "part_names": ["single panel"],
            "instances": [{"id": "primary_product", "name": "phone stand"}],
            "manual_confirmation_reasons": [
                "layered_product_without_part_inventory"
            ],
            "requires_manual_confirmation": True,
        },
    )

    response = _client().patch(
        f"/api/jobs/{job_id}/identity-contract",
        json={
            "anchor_source_index": 1,
            "product_kinds": ["layered"],
            "part_names": ["base plate", "hinged support arm"],
            "instances": [
                {"id": "primary", "name": "phone stand", "role": "lock_primary_product"}
            ],
            "allows_repeated_instances": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["product_identity_contract"]["part_names"] == [
        "base plate",
        "hinged support arm",
    ]
    assert payload["product_identity_contract"]["requires_manual_confirmation"] is False
    assert payload["product_identity_contract_override"]["anchor_source_index"] == 1
    assert payload["product_identity_contract_override"]["anchor_mask_path"].endswith("detail-mask.png")
    # part_masks_missing and layered_product_without_part_inventory are both critical,
    # and detail.png has no part masks -> passed stays False.
    assert payload["anchor_integrity"]["passed"] is False
    detail_codes = {d["code"] for d in payload["anchor_integrity"].get("reasons_detail", [])}
    assert "part_evidence_missing" in detail_codes
    # part_masks_missing and layered_product_without_part_inventory should be critical
    for detail in payload["anchor_integrity"]["reasons_detail"]:
        if detail["code"] == "part_masks_missing":
            assert detail["severity"] == "critical"
        if detail["code"] == "part_evidence_missing":
            assert detail["severity"] == "warning"


def test_analysis_anchor_integrity_uses_real_mask_and_part_evidence(tmp_path) -> None:
    image_path = tmp_path / "front.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(image_path)
    partial_mask = _make_mask(tmp_path / "partial.png", start=40, end=50)
    full_mask = _make_mask(tmp_path / "full.png", start=20, end=80)

    job_id = orchestrator.create_job([str(image_path)])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="foldable phone stand"),
        all_mask_paths=[{"product": partial_mask, "parts": {}}],
        mask_paths={"product": partial_mask, "anchor_source_index": 0},
        product_identity_contract={
            "product_kinds": ["layered"],
            "verification_gates": ["part_topology"],
            "part_names": ["base plate", "hinged support arm"],
            "manual_confirmation_reasons": [],
        },
    )

    response = _client().get(f"/api/analysis/{job_id}")

    assert response.status_code == 200
    integrity = response.json()["analysis"]["anchor_integrity"]
    assert integrity["passed"] is False
    assert "anchor_mask_coverage_too_small" in integrity["reasons"]
    assert "part_masks_missing" in integrity["reasons"]

    response = _client().patch(
        f"/api/jobs/{job_id}/identity-contract",
        json={
            "anchor_source_index": 0,
            "part_names": ["base plate", "hinged support arm"],
            "part_evidence": [
                {"name": "base plate", "mask_path": full_mask},
                {"name": "hinged support arm", "mask_path": full_mask},
            ],
            "manual_confirmation_reasons": ["manual_part_confirmation"],
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["product_identity_contract"]["part_evidence"][0]["name"] == "base plate"
    assert "part_evidence_missing" not in payload["anchor_integrity"]["reasons"]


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


def test_results_include_product_geometry_failure_reason() -> None:
    from backend.models.job import Job
    from backend.services.result_serializer import ResultSerializer

    job = Job(job_id="job1", image_paths=["source.png"])
    job.update(
        status=JobStatus.COMPLETED,
        output_image_path="storage/outputs/job1/final_output.png",
        verification_report=VerificationResult(
            passed=False,
            metrics=[MetricResult("product_confidence", 0.2, 0.98, False)],
            confidence_score=0.2,
            confidence_threshold=0.98,
            failure_reason="geometry_out_of_policy",
            geometry={
                "scale": 1.8,
                "rotation_degrees": 12.0,
                "translation_px": [20.0, 30.0],
            },
        ),
    )

    payload = ResultSerializer().serialize(job)

    assert payload["verification"]["failure_reason"] == "geometry_out_of_policy"
    assert payload["verification"]["geometry"]["scale"] == 1.8


def test_generation_status_includes_failed_verification_diagnostics() -> None:
    job_id = orchestrator.create_job(["source.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.FAILED,
        error="Generated final product confidence 0.000 is below threshold 0.980",
        raw_generated_path="storage/outputs/job1/candidate_output.png",
        verification_report=VerificationResult(
            passed=False,
            metrics=[
                MetricResult(
                    "product_geometry",
                    0.0,
                    1.0,
                    False,
                    reason="geometry_out_of_policy",
                )
            ],
            confidence_score=0.0,
            confidence_threshold=0.98,
            failure_reason="geometry_out_of_policy",
            geometry={"candidate_area_ratio": 0.87},
        ),
    )

    response = _client().get(f"/api/status/{job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["verification"]["failure_reason"] == "geometry_out_of_policy"
    assert payload["verification"]["geometry"]["candidate_area_ratio"] == 0.87
    assert payload["verification"]["metrics"]["product_geometry"] == 0.0
    assert payload["candidate_image"] == "/api/download/job1/candidate_output.png"


def test_generation_status_never_returns_empty_error_for_failed_job() -> None:
    job_id = orchestrator.create_job(["source.png"])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(status=JobStatus.FAILED, error="")

    response = _client().get(f"/api/status/{job_id}")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "failed"
    assert payload["error"] != ""
    assert payload["error"] is not None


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


def test_extract_error_falls_back_when_exception_message_is_empty() -> None:
    assert extract_error(Exception()) == "Generation failed without an error message."


def test_extract_error_falls_back_to_http_status_message_when_body_is_empty() -> None:
    response = httpx.Response(
        503,
        content=b"",
        request=httpx.Request("POST", "http://test/v1/product/controls"),
    )
    exc = httpx.HTTPStatusError(
        "service unavailable",
        request=response.request,
        response=response,
    )

    assert "503 Service Unavailable" in extract_error(exc)


def test_analysis_page_exposes_generation_modes_including_physical_consistency() -> None:
    from pathlib import Path
    import re

    html = Path("backend/templates/analysis.html").read_text(encoding="utf-8")
    js = Path("backend/static/js/app.js").read_text(encoding="utf-8")

    assert 'value="strict_diffusion"' in html
    assert 'value="composite"' in html
    assert 'value="physical_consistency"' in html
    generation_mode_select = re.search(
        r'<select id="generationMode">(.*?)</select>',
        html,
        re.DOTALL,
    )
    assert generation_mode_select is not None
    first_mode = re.search(r'<option value="([^"]+)"', generation_mode_select.group(1))
    assert first_mode is not None
    assert first_mode.group(1) == "composite"
    assert 'document.getElementById("generationMode")?.value' in js
    assert 'mode === "physical_consistency" ? "physical_consistency" : "pixel_lock"' in js
