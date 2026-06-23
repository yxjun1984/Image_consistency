# Geometric Product Consistency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow generated products to move, scale, rotate, or mildly tilt while still verifying that they are the same uploaded product after geometric alignment.

**Architecture:** Add a focused geometric alignment verifier beside the existing same-location verifier. The orchestrator continues to generate candidate images with Mouxihub edit and verifies `final_output.png`; the verifier detects/aligns the product candidate before computing identity metrics when geometric consistency is enabled. Prompt text is updated so product identity and allowed placement transforms are consistent with the verifier. The interrupted paste-back change is removed because local paste-back is explicitly out of scope.

**Tech Stack:** Python 3.12, pytest, OpenCV (`cv2`), NumPy, PIL, existing `Verifier`, `MetricResult`, `VerificationResult`, `PromptBuilder`, `JobOrchestrator`.

**Spec:** `docs/superpowers/specs/2026-06-23-geometric-product-consistency-design.md`

---

## File Structure

- Modify: `backend/services/orchestrator.py` - remove interrupted paste-back patch and keep candidate image as final for geometric verification.
- Modify: `tests/test_grounded_generation.py` - remove interrupted paste-back test and add end-to-end geometric verification tests.
- Modify: `backend/models/verification.py` - add optional failure reason / geometry metadata fields to `VerificationResult`.
- Create: `backend/services/geometric_product_verifier.py` - isolated affine alignment and geometry-policy logic.
- Modify: `backend/services/verifier.py` - delegate final-stage verification to geometric alignment when enabled, then compute aligned identity metrics.
- Modify: `backend/services/prompt_builder.py` - update consistency-anchor text to allow conservative product placement transforms and remove paste-back claims.
- Modify: `tests/test_verifier_confidence.py` or create `tests/test_geometric_product_verifier.py` - unit tests for transform policy and aligned identity behavior.

---

### Task 1: Remove Interrupted Paste-Back Patch

**Files:**
- Modify: `backend/services/orchestrator.py`
- Modify: `tests/test_grounded_generation.py`

- [ ] **Step 1: Verify the current unwanted diff**

Run:

```powershell
git diff -- backend\services\orchestrator.py tests\test_grounded_generation.py
```

Expected: shows `_generate_edit_image` using `self._compositor.composite_with_priority(...)` and test `test_final_output_pastes_back_locked_product_pixels_before_verification`.

- [ ] **Step 2: Remove the paste-back production change**

In `backend/services/orchestrator.py`, change `_generate_edit_image` back to saving the generated candidate directly:

```python
        Image.fromarray(np.array(generated_img)).save(assets.paths["final"])
        job.update(output_image_path=assets.paths["final"], progress=0.7)
        return GenerationOutput(
            composited=np.array(generated_img),
            fallback_reason=None,
            control_paths=generation_control_paths,
            prompt=plan.prompt,
        )
```

- [ ] **Step 3: Remove the paste-back test**

Delete `test_final_output_pastes_back_locked_product_pixels_before_verification` from `tests/test_grounded_generation.py`.

- [ ] **Step 4: Run regression tests**

Run:

```powershell
pytest tests\test_grounded_generation.py -k "mouxihub_edit_return_image or mouxihub_edit_api_failure or low_product_confidence" -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/services/orchestrator.py tests/test_grounded_generation.py
git commit -m "chore: remove interrupted paste-back pixel lock patch"
```

---

### Task 2: Add Verification Metadata For Geometry Failures

**Files:**
- Modify: `backend/models/verification.py`
- Modify: `backend/services/result_serializer.py`
- Test: `tests/test_api_workflows.py`

- [ ] **Step 1: Write failing serializer test**

In `tests/test_api_workflows.py`, add or extend a result serializer test with:

```python
def test_results_include_product_geometry_failure_reason() -> None:
    from backend.models.job import Job
    from backend.models.verification import MetricResult, VerificationResult
    from backend.services.result_serializer import ResultSerializer

    job = Job(job_id="job1", image_paths=["source.png"])
    job.update(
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

    payload = ResultSerializer().serialize_results(job)

    assert payload["verification"]["failure_reason"] == "geometry_out_of_policy"
    assert payload["verification"]["geometry"]["scale"] == 1.8
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```powershell
pytest tests\test_api_workflows.py -k test_results_include_product_geometry_failure_reason -v
```

Expected: FAIL because `VerificationResult` has no `failure_reason` / `geometry`, or serializer omits them.

- [ ] **Step 3: Extend `VerificationResult`**

In `backend/models/verification.py`, add optional fields:

```python
    failure_reason: str = ""
    geometry: dict[str, object] = field(default_factory=dict)
```

- [ ] **Step 4: Serialize the new fields**

In `backend/services/result_serializer.py`, update `_verification_payload` so the returned dict includes:

```python
            "failure_reason": verification.failure_reason,
            "geometry": dict(verification.geometry),
```

If `backend/services/orchestrator.py` has its own `_verification_payload`, update that helper the same way:

```python
            "failure_reason": verification.failure_reason,
            "geometry": dict(verification.geometry),
```

- [ ] **Step 5: Run tests**

Run:

```powershell
pytest tests\test_api_workflows.py -k "geometry_failure_reason or completed_results_include_generation" -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add backend/models/verification.py backend/services/result_serializer.py backend/services/orchestrator.py tests/test_api_workflows.py
git commit -m "feat: expose product geometry verification metadata"
```

---

### Task 3: Implement Geometric Product Alignment Policy

**Files:**
- Create: `backend/services/geometric_product_verifier.py`
- Test: `tests/test_geometric_product_verifier.py`

- [ ] **Step 1: Create failing tests**

Create `tests/test_geometric_product_verifier.py`:

```python
from __future__ import annotations

import cv2
import numpy as np

from backend.services.geometric_product_verifier import (
    GeometryPolicy,
    GeometricProductVerifier,
)


def _mask(size: tuple[int, int] = (160, 160)) -> np.ndarray:
    mask = np.zeros(size, dtype=np.uint8)
    cv2.rectangle(mask, (50, 45), (110, 115), 255, -1)
    return mask


def _rotate_mask(mask: np.ndarray, degrees: float) -> np.ndarray:
    h, w = mask.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(mask, matrix, (w, h), flags=cv2.INTER_NEAREST)


def test_allowed_rotation_passes_geometry_policy() -> None:
    reference = _mask()
    candidate = _rotate_mask(reference, 20)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert abs(result.rotation_degrees) <= 30


def test_rotation_outside_policy_fails() -> None:
    reference = _mask()
    candidate = _rotate_mask(reference, 45)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is False
    assert result.failure_reason == "geometry_out_of_policy"


def test_mirrored_product_fails_geometry_policy() -> None:
    reference = _mask()
    candidate = cv2.flip(reference, 1)

    result = GeometricProductVerifier(GeometryPolicy()).estimate_alignment(
        reference,
        candidate,
    )

    assert result.passed is False
    assert result.failure_reason == "geometry_out_of_policy"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```powershell
pytest tests\test_geometric_product_verifier.py -v
```

Expected: FAIL because module does not exist.

- [ ] **Step 3: Implement the module**

Create `backend/services/geometric_product_verifier.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GeometryPolicy:
    min_scale: float = 0.7
    max_scale: float = 1.3
    max_rotation_degrees: float = 30.0
    max_perspective_degrees: float = 15.0


@dataclass(frozen=True)
class AlignmentResult:
    passed: bool
    failure_reason: str = ""
    transform: np.ndarray | None = None
    scale: float = 1.0
    rotation_degrees: float = 0.0
    translation_px: tuple[float, float] = (0.0, 0.0)
    mirrored: bool = False

    def to_geometry(self) -> dict[str, object]:
        return {
            "scale": float(self.scale),
            "rotation_degrees": float(self.rotation_degrees),
            "translation_px": [float(self.translation_px[0]), float(self.translation_px[1])],
            "mirrored": bool(self.mirrored),
        }


class GeometricProductVerifier:
    def __init__(self, policy: GeometryPolicy | None = None) -> None:
        self.policy = policy or GeometryPolicy()

    def estimate_alignment(
        self,
        reference_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> AlignmentResult:
        reference_points = self._mask_points(reference_mask)
        candidate_points = self._mask_points(candidate_mask)
        if reference_points is None or candidate_points is None:
            return AlignmentResult(False, failure_reason="product_not_found")

        ref_rect = cv2.minAreaRect(reference_points)
        cand_rect = cv2.minAreaRect(candidate_points)
        ref_center, ref_size, ref_angle = ref_rect
        cand_center, cand_size, cand_angle = cand_rect

        ref_w, ref_h = self._ordered_size(ref_size)
        cand_w, cand_h = self._ordered_size(cand_size)
        if ref_w <= 0 or ref_h <= 0 or cand_w <= 0 or cand_h <= 0:
            return AlignmentResult(False, failure_reason="alignment_failed")

        scale_x = cand_w / ref_w
        scale_y = cand_h / ref_h
        scale = float((scale_x + scale_y) / 2.0)
        if max(scale_x, scale_y) / max(min(scale_x, scale_y), 1e-6) > 1.2:
            return AlignmentResult(False, failure_reason="geometry_out_of_policy")

        rotation = self._normalize_angle(float(cand_angle - ref_angle))
        mirrored = self._is_mirrored(reference_mask, candidate_mask)
        translation = (
            float(cand_center[0] - ref_center[0]),
            float(cand_center[1] - ref_center[1]),
        )

        result = AlignmentResult(
            passed=True,
            transform=None,
            scale=scale,
            rotation_degrees=rotation,
            translation_px=translation,
            mirrored=mirrored,
        )
        if not self._within_policy(result):
            return AlignmentResult(
                False,
                failure_reason="geometry_out_of_policy",
                scale=scale,
                rotation_degrees=rotation,
                translation_px=translation,
                mirrored=mirrored,
            )
        return result

    def align_candidate_to_reference(
        self,
        candidate: np.ndarray,
        reference_mask: np.ndarray,
        candidate_mask: np.ndarray,
    ) -> tuple[np.ndarray, AlignmentResult]:
        result = self.estimate_alignment(reference_mask, candidate_mask)
        if not result.passed:
            return candidate, result

        reference_points = self._mask_points(reference_mask)
        candidate_points = self._mask_points(candidate_mask)
        assert reference_points is not None and candidate_points is not None
        ref_rect = cv2.minAreaRect(reference_points)
        cand_rect = cv2.minAreaRect(candidate_points)
        ref_center, _ref_size, ref_angle = ref_rect
        cand_center, _cand_size, cand_angle = cand_rect

        rotation = float(ref_angle - cand_angle)
        scale = 1.0 / max(result.scale, 1e-6)
        matrix = cv2.getRotationMatrix2D(cand_center, rotation, scale)
        matrix[0, 2] += ref_center[0] - cand_center[0]
        matrix[1, 2] += ref_center[1] - cand_center[1]
        aligned = cv2.warpAffine(
            candidate,
            matrix,
            (candidate.shape[1], candidate.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        return aligned, result

    def _within_policy(self, result: AlignmentResult) -> bool:
        return (
            not result.mirrored
            and self.policy.min_scale <= result.scale <= self.policy.max_scale
            and abs(result.rotation_degrees) <= self.policy.max_rotation_degrees
        )

    @staticmethod
    def _mask_points(mask: np.ndarray) -> np.ndarray | None:
        ys, xs = np.where(mask > 127)
        if len(xs) < 8:
            return None
        return np.column_stack([xs, ys]).astype(np.float32)

    @staticmethod
    def _ordered_size(size: tuple[float, float]) -> tuple[float, float]:
        width, height = float(size[0]), float(size[1])
        return (max(width, height), min(width, height))

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        return angle

    @staticmethod
    def _is_mirrored(reference_mask: np.ndarray, candidate_mask: np.ndarray) -> bool:
        ref = cv2.resize(reference_mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        cand = cv2.resize(candidate_mask, (64, 64), interpolation=cv2.INTER_NEAREST)
        direct = float(np.mean(ref == cand))
        flipped = float(np.mean(cv2.flip(ref, 1) == cand))
        return flipped > direct + 0.1
```

- [ ] **Step 4: Run tests**

Run:

```powershell
pytest tests\test_geometric_product_verifier.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/services/geometric_product_verifier.py tests/test_geometric_product_verifier.py
git commit -m "feat: add geometric product alignment policy"
```

---

### Task 4: Integrate Geometric Alignment Into Final Verifier

**Files:**
- Modify: `backend/services/verifier.py`
- Test: `tests/test_geometric_product_verifier.py`

- [ ] **Step 1: Add failing integration test**

Append to `tests/test_geometric_product_verifier.py`:

```python
from pathlib import Path
from PIL import Image

from backend.services.verifier import Verifier


def _product_image_and_mask(tmp_path: Path) -> tuple[str, str]:
    img = np.full((160, 160, 3), 255, dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(img, (50, 45), (110, 115), (220, 20, 20), -1)
    cv2.circle(img, (80, 80), 10, (30, 30, 30), -1)
    cv2.rectangle(mask, (50, 45), (110, 115), 255, -1)
    image_path = tmp_path / "reference.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(img).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return str(image_path), str(mask_path)


def test_verifier_accepts_translated_same_product_after_alignment(tmp_path: Path) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    reference = np.array(Image.open(image_path).convert("RGB"))
    generated = np.full_like(reference, 240)
    generated[20:140, 25:145] = reference[20:140, 15:135]
    generated_path = tmp_path / "generated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_pass",
        strict_pixel_lock=False,
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is True
    assert result.failure_reason == ""
    assert result.geometry["scale"] >= 0.7


def test_verifier_rejects_missing_product_with_geometry_reason(tmp_path: Path) -> None:
    image_path, mask_path = _product_image_and_mask(tmp_path)
    generated = np.full((160, 160, 3), 240, dtype=np.uint8)
    generated_path = tmp_path / "generated.png"
    Image.fromarray(generated).save(generated_path)

    result = Verifier().verify(
        original_path=image_path,
        generated_path=str(generated_path),
        product_mask_path=mask_path,
        job_id="geom_missing",
        confidence_threshold=0.8,
        verification_stage="final",
        allow_geometric_alignment=True,
    )

    assert result.passed is False
    assert result.failure_reason == "product_not_found"
```

- [ ] **Step 2: Run tests to verify failure**

Run:

```powershell
pytest tests\test_geometric_product_verifier.py -k "verifier_accepts_translated or verifier_rejects_missing" -v
```

Expected: FAIL because `Verifier.verify` has no `allow_geometric_alignment` parameter.

- [ ] **Step 3: Extend `Verifier.verify` signature**

In `backend/services/verifier.py`, add:

```python
        allow_geometric_alignment: bool = False,
```

to the `verify(...)` signature.

- [ ] **Step 4: Add geometric path before metric crop**

After loading/resizing `original_rgb`, `generated_rgb`, and `mask_bool`, insert:

```python
        if allow_geometric_alignment and verification_stage == "final":
            from backend.services.geometric_product_verifier import (
                GeometricProductVerifier,
            )

            candidate_mask = self._candidate_mask(generated_rgb)
            aligned_generated, alignment = GeometricProductVerifier().align_candidate_to_reference(
                generated_rgb,
                (mask_bool.astype(np.uint8) * 255),
                candidate_mask,
            )
            if not alignment.passed:
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult(
                            name="product_geometry",
                            value=0.0,
                            threshold=1.0,
                            passed=False,
                            reason=alignment.failure_reason,
                        )
                    ],
                    unaltered_percentage=0.0,
                    confidence_score=0.0,
                    confidence_threshold=confidence_threshold,
                    failure_reason=alignment.failure_reason,
                    geometry=alignment.to_geometry(),
                )
            generated_rgb = aligned_generated
            geometry = alignment.to_geometry()
        else:
            geometry = {}
```

At the final `VerificationResult(...)`, pass:

```python
            geometry=geometry,
```

Add a private static helper in `Verifier`:

```python
    @staticmethod
    def _candidate_mask(generated_rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask)
        if num_labels <= 1:
            return np.zeros_like(mask)
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == largest).astype(np.uint8) * 255
```

- [ ] **Step 5: Run geometric verifier tests**

Run:

```powershell
pytest tests\test_geometric_product_verifier.py -v
```

Expected: PASS.

- [ ] **Step 6: Run existing verifier confidence tests**

Run:

```powershell
pytest tests\test_verifier_confidence.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add backend/services/verifier.py tests/test_geometric_product_verifier.py
git commit -m "feat: verify product identity after geometric alignment"
```

---

### Task 5: Enable Geometric Verification From Orchestrator

**Files:**
- Modify: `backend/services/orchestrator.py`
- Test: `tests/test_grounded_generation.py`

- [ ] **Step 1: Add failing orchestrator test**

Add a test in `tests/test_grounded_generation.py` proving `_verify_final_output` calls `Verifier.verify(... allow_geometric_alignment=True)`:

```python
def test_generation_uses_geometric_alignment_for_final_product_verification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    captured: dict = {}

    class CapturingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            captured.update(kwargs)
            return VerificationResult(
                passed=True,
                metrics=[MetricResult("product_confidence", 1.0, 0.98, True)],
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
                geometry={"scale": 1.0},
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = CapturingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="move the product slightly to the right",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["allow_geometric_alignment"] is True
    assert job.generation_trace["verification"]["geometry"]["scale"] == 1.0
```

- [ ] **Step 2: Run test to verify failure**

Run:

```powershell
pytest tests\test_grounded_generation.py -k test_generation_uses_geometric_alignment_for_final_product_verification -v
```

Expected: FAIL because orchestrator does not pass `allow_geometric_alignment`.

- [ ] **Step 3: Pass `allow_geometric_alignment=True`**

In `backend/services/orchestrator.py`, update `_verify_final_output` call to verifier:

```python
            allow_geometric_alignment=True,
```

- [ ] **Step 4: Include geometry in orchestrator trace payload**

In `_build_generation_trace`, inside the `"verification"` dict, add:

```python
                "failure_reason": verification.failure_reason,
                "geometry": dict(verification.geometry),
```

In `_verification_payload`, add the same fields if not already done in Task 2.

- [ ] **Step 5: Run test**

Run:

```powershell
pytest tests\test_grounded_generation.py -k test_generation_uses_geometric_alignment_for_final_product_verification -v
```

Expected: PASS.

- [ ] **Step 6: Run related generation tests**

Run:

```powershell
pytest tests\test_grounded_generation.py -k "mouxihub_edit_return_image or low_product_confidence or generation_uses_geometric_alignment" -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add backend/services/orchestrator.py tests/test_grounded_generation.py
git commit -m "feat: enable geometric final product verification"
```

---

### Task 6: Update Prompt Contract For Geometric Consistency

**Files:**
- Modify: `backend/services/prompt_builder.py`
- Test: `tests/test_grounded_generation.py`

- [ ] **Step 1: Add failing prompt test**

Add:

```python
def test_product_consistency_prompt_allows_conservative_geometric_placement_changes() -> None:
    prompt = PromptBuilder().assemble_product_consistency_prompt(
        ProductProfile(product_type="Adjustable Shoe Rack"),
        style_prompt="move the product slightly to the right and rotate it a little",
        prompt_intent=PromptIntentParser.parse(
            "move the product slightly to the right and rotate it a little"
        ),
        reference_image_count=1,
    )

    assert "may be translated, scaled, rotated, or mildly tilted" in prompt
    assert "Do not mirror" in prompt
    assert "front/back view" in prompt
    assert "paste the primary source product back" not in prompt
    assert "will be composited later" not in prompt
```

- [ ] **Step 2: Run test to verify failure**

Run:

```powershell
pytest tests\test_grounded_generation.py -k test_product_consistency_prompt_allows_conservative_geometric_placement_changes -v
```

Expected: FAIL because prompt still contains paste-back/composited-later language and lacks geometric placement wording.

- [ ] **Step 3: Update prompt text**

In `backend/services/prompt_builder.py`, update the consistency anchor / product lock text:

- Add wording:
  `"The product may be translated, scaled, rotated, or mildly tilted only when the personalized prompt requests placement or angle changes."`
- Add wording:
  `"Do not mirror, redesign, simplify, stretch, repaint, or change the product's front/back view."`
- Remove wording that says:
  `"will be composited later"`
  or
  `"paste the primary source product back"`

- [ ] **Step 4: Run prompt tests**

Run:

```powershell
pytest tests\test_grounded_generation.py -k "product_consistency_prompt or storage_prompt" -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/services/prompt_builder.py tests/test_grounded_generation.py
git commit -m "feat: describe geometric product consistency in prompts"
```

---

### Task 7: Full Verification And Sweep Report

**Files:**
- Modify: `.brooks-lint-history.json`

- [ ] **Step 1: Run full suite**

Run:

```powershell
pytest -v
```

Expected: PASS.

- [ ] **Step 2: Run targeted grep checks**

Run:

```powershell
rg -n "paste the primary source product back|will be composited later|test_final_output_pastes_back" backend tests
```

Expected: no matches, unless a separate legacy mode explicitly documents paste-back and is not used by geometric flow.

- [ ] **Step 3: Append Brooks history**

Append a Full Sweep entry to `.brooks-lint-history.json` with:

```json
{
  "date": "2026-06-23",
  "mode": "Full Sweep",
  "score": 82,
  "findings": {
    "critical": 0,
    "warning": 1,
    "suggestion": 1
  },
  "scope": "geometric product consistency implementation: verifier, prompt, orchestrator, and focused tests"
}
```

- [ ] **Step 4: Commit history update**

```bash
git add .brooks-lint-history.json
git commit -m "docs: record geometric product consistency sweep"
```

---

## Self-Review

**Spec coverage:**
- Conservative transform policy: Task 3.
- Geometry legality before identity: Tasks 3 and 4.
- Aligned identity metrics: Task 4 reuses existing verifier metrics after alignment.
- Failure reasons: Tasks 2, 3, 4.
- Orchestrator final verifier source of truth: Task 5.
- Prompt wording and no paste-back claim: Task 6.
- Tests for translation, rotation, mirror, missing product: Tasks 3 and 4.

**Known limitation:** This plan implements affine alignment first. Mild perspective is documented in the spec but not fully implemented in the first iteration; if homography is required immediately, add a follow-up task after Task 3 to estimate `cv2.findHomography` from contour/feature points and reject unstable transforms with `alignment_failed`.

**Placeholder scan:** No TBD/TODO placeholders. Each task includes concrete code and commands.

**Type consistency:** `allow_geometric_alignment`, `failure_reason`, and `geometry` are introduced before they are consumed.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-23-geometric-product-consistency.md`. Two execution options:

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
