# Mouxihub Edit Strict Product Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Mouxihub `/v1/images/edits` the single main path for `final_output.png`, where the returned image is the final image and product-identity confidence is the only generation gate.

**Architecture:** The orchestrator stops branching on `mode`/`strict_diffusion`. `GenerationPayload` always forces Mouxihub edit. The edit return image is saved as `raw_generated.png`, normalized to target size, and saved unchanged as `final_output.png`. A single product-identity verification runs on `final_output.png`; scene verification stays disabled. All failures fail the job with no fallback, no paste-back, no repair retry.

**Tech Stack:** Python 3.12, pytest, httpx, PIL, existing `Verifier`, `GenerationClient`, `GenerationBackendRouter`, `GenerationPayloadBuilder`.

**Spec:** `docs/superpowers/specs/2026-06-22-mouxihub-edit-strict-product-gate-design.md`

---

## File Structure

- Modify: `backend/services/generation_payload.py` - make payload always force Mouxihub edit; `model_backend` returns "mouxihub".
- Modify: `backend/services/orchestrator.py` - remove raw verification, composite-before-verify, fallback, repair retry; save edit return image as final; run single product verification.
- Modify: `backend/models/job.py` - default `model_backend` to "mouxihub".
- Modify: `tests/test_grounded_generation.py` - rewrite affected tests to the strict single-gate contract; add happy-path and failure tests.

No new production files. The Mouxihub edit call already exists in `backend/services/gen_client.py::_edit_with_mouxihub`.

---

### Task 1: Payload Always Forces Mouxihub Edit

**Files:**
- Modify: `backend/services/generation_payload.py`
- Test: `tests/test_grounded_generation.py`

**Why first:** This is the routing switch. Once the payload always forces Mouxihub, every downstream change has a stable routing target to test against.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_grounded_generation.py` (after `test_generation_payload_builder_maps_job_identity_assets`):

```python
def test_payload_always_forces_mouxihub_edit_regardless_of_strict_diffusion(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=[image_path])

    for strict_diffusion in (True, False):
        payload = GenerationPayloadBuilder().build(
            job=job,
            prompt="locked prompt",
            size="800x800",
            target_size=(800, 800),
            raw_path=str(tmp_path / "raw.png"),
            reference_layer_path=str(tmp_path / "reference_product_layer.png"),
            reference_mask_path=str(tmp_path / "reference_product_mask.png"),
            generation_control_paths={"canny": mask_path},
            strict_diffusion=strict_diffusion,
        )
        assert payload.force_physical is False
        assert payload.force_mouxihub is True
        assert GenerationPayloadBuilder.model_backend(strict_diffusion=strict_diffusion) == "mouxihub"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounded_generation.py -k test_payload_always_forces_mouxihub_edit_regardless_of_strict_diffusion -v`
Expected: FAIL - `payload.force_physical is True` when `strict_diffusion=True`, and `model_backend(strict_diffusion=True)` returns "physical".

- [ ] **Step 3: Write minimal implementation**

In `backend/services/generation_payload.py`, replace the `model_backend` method and the `build` method's force flags:

```python
    @staticmethod
    def model_backend(*, strict_diffusion: bool) -> str:
        return "mouxihub"
```

In `build`, change:

```python
            force_physical=False,
            force_mouxihub=True,
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounded_generation.py -k test_payload_always_forces_mouxihub_edit_regardless_of_strict_diffusion -v`
Expected: PASS

- [ ] **Step 5: Update existing payload tests that assert physical routing**

In `test_generation_payload_builder_maps_job_identity_assets`, change the last two assertions to:

```python
    assert payload.force_physical is False
    assert payload.force_mouxihub is True
    assert GenerationPayloadBuilder.model_backend(strict_diffusion=True) == "mouxihub"
    assert GenerationPayloadBuilder.model_backend(strict_diffusion=False) == "mouxihub"
```

- [ ] **Step 6: Run the affected tests**

Run: `pytest tests/test_grounded_generation.py -k "payload or generation_backend_router" -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add backend/services/generation_payload.py tests/test_grounded_generation.py
git commit -m "feat: force Mouxihub edit payload regardless of strict_diffusion"
```

---

### Task 2: Default Job model_backend To Mouxihub

**Files:**
- Modify: `backend/models/job.py:68`
- Test: `tests/test_grounded_generation.py`

- [ ] **Step 1: Write the failing test**

Append:

```python
def test_job_default_model_backend_is_mouxihub() -> None:
    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=["x.png"])
    assert job.model_backend == "mouxihub"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounded_generation.py -k test_job_default_model_backend_is_mouxihub -v`
Expected: FAIL - default is "physical".

- [ ] **Step 3: Write minimal implementation**

In `backend/models/job.py`, change:

```python
    model_backend: str = "mouxihub"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_grounded_generation.py -k test_job_default_model_backend_is_mouxihub -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/models/job.py tests/test_grounded_generation.py
git commit -m "feat: default job model_backend to mouxihub"
```

---

### Task 3: Single Product Gate On Edit Return Image

**Files:**
- Modify: `backend/services/orchestrator.py`
- Test: `tests/test_grounded_generation.py`

**Why this is the core change:** This removes raw verification, local paste-back composite, repair retry, and fallback. The edit return image becomes `final_output.png` and the only gate is product verification on it.

- [ ] **Step 1: Write the failing happy-path test**

Append:

```python
def test_mouxihub_edit_return_image_is_final_and_passes_single_product_gate(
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

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.output_image_path is not None
    assert job.fallback_reason is None
    assert job.raw_product_verification_report is None
    assert job.verification_report is not None
    assert job.verification_report.passed is True
    assert job.generation_trace["raw_product_verification"] is None
    assert job.generation_trace["model_backend"] == "mouxihub"
    assert job.generation_trace["scene_verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["available"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_grounded_generation.py -k test_mouxihub_edit_return_image_is_final_and_passes_single_product_gate -v`
Expected: FAIL - raw verification still runs and sets `raw_product_verification_report`, and/or `raw_product_verification` in trace is not None.

- [ ] **Step 3: Implement the single-gate generation flow**

In `backend/services/orchestrator.py`, replace the body of `run_generation` from after `self._mark_generation_started(job, plan)` through the end of the `try` block (before `except Exception as e`) with:

```python
            assets = self._prepare_reference_assets(job, job_id, plan)

            output = await self._generate_edit_image(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
            )

            verification = self._verify_final_output(
                job=job,
                job_id=job_id,
                generated_path=assets.paths["final"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                plan=plan,
            )
            if not verification.passed:
                raise self._product_confidence_error(verification, "final")

            scene_verification = await self._verify_scene_output(
                generated_path=assets.paths["final"],
                plan=plan,
            )
            trace = self._build_generation_trace(
                job=job,
                job_id=job_id,
                template_type=plan.template_type,
                scene_id=plan.scene_id,
                platform_id=plan.platform_id,
                style_prompt=plan.style_prompt,
                target_size=plan.target_size,
                bbox=assets.bbox,
                generated_path=assets.paths["final"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                generation_control_paths=output.control_paths,
                strategy=plan.strategy,
                fallback_reason=None,
                generated_prompt=output.prompt,
                verification_feedback_prompt="",
                generation_retry_count=0,
                final_retry_count=0,
                verification=verification,
                scene_verification=scene_verification,
            )
            job.update(
                verification_report=verification,
                scene_verification_report=scene_verification,
                generation_trace=trace,
                progress=1.0,
            )
            self._save_verification_report(job_id, verification, trace)
            job.update(status=JobStatus.COMPLETED, progress=1.0)
```

Add a new method `_generate_edit_image` that calls the Mouxihub edit backend and saves the return image as both raw and final:

```python
    async def _generate_edit_image(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
    ) -> GenerationOutput:
        generation_control_paths = job.control_signal_paths
        if self._gen_client is None:
            self._gen_client = GenerationClient()
        generation_control_paths = await self._build_generation_controls(
            job,
            job_id,
            assets.paths["reference_layer"],
            assets.paths["reference_mask"],
            generation_control_paths,
            strict_diffusion=False,
        )
        generated_img = await self._run_generation_backend(
            job=job,
            job_id=job_id,
            plan=plan,
            assets=assets,
            generation_control_paths=generation_control_paths,
        )
        Image.fromarray(np.array(generated_img)).save(assets.paths["final"])
        job.update(output_image_path=assets.paths["final"], progress=0.7)
        return GenerationOutput(
            composited=np.array(generated_img),
            fallback_reason=None,
            control_paths=generation_control_paths,
            prompt=plan.prompt,
        )
```

`_run_generation_backend` already writes `raw_generated.png` and returns the resized image; no change needed there.

- [ ] **Step 4: Run the happy-path test**

Run: `pytest tests/test_grounded_generation.py -k test_mouxihub_edit_return_image_is_final_and_passes_single_product_gate -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add backend/services/orchestrator.py tests/test_grounded_generation.py
git commit -m "feat: single product gate on Mouxihub edit return image"
```

---

### Task 4: Strict Failure, No Fallback

**Files:**
- Modify: `backend/services/orchestrator.py`
- Test: `tests/test_grounded_generation.py`

- [ ] **Step 1: Write the failing test for API failure**

Append:

```python
def test_mouxihub_edit_api_failure_fails_job_without_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    monkeypatch.setattr(settings, "generation_backend", "mouxihub")

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class FailingGenClient:
        async def generate(self, *args, **kwargs):
            raise RuntimeError("upstream 502")

    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.FAILED
    assert "upstream 502" in (job.error or "")
    assert job.fallback_reason is None
    assert job.output_image_path is None
```

- [ ] **Step 2: Write the failing test for low product confidence**

Append:

```python
def test_low_product_confidence_fails_job_without_fallback(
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

    class FailingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=False,
                metrics=[
                    MetricResult("ssim", 0.2, 0.95, False),
                    MetricResult("delta_e", 20.0, 2.0, False),
                    MetricResult("pixel_altered_ratio", 80.0, 1.0, False),
                    MetricResult("product_confidence", 0.1, 0.98, False),
                ],
                unaltered_percentage=20.0,
                confidence_score=0.1,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = FailingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.FAILED
    assert "product confidence" in (job.error or "")
    assert job.fallback_reason is None
    assert job.output_image_path is None
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `pytest tests/test_grounded_generation.py -k "mouxihub_edit_api_failure_fails_job_without_fallback or low_product_confidence_fails_job_without_fallback" -v`
Expected: FAIL - old fallback/composite path may complete the job, or low confidence may trigger repair retry.

- [ ] **Step 4: Remove fallback and repair retry**

In `backend/services/orchestrator.py`, delete the methods that are no longer reachable after Task 3 replaced `run_generation`:

- `_generate_or_fallback`
- `_fallback_generation_output`
- `_fallback_composite`
- `_white_background_composite`
- `_uses_local_white_background`
- `_scene_fallback_would_violate_intent`
- `_finalize_generation`
- `_finalize_generation_with_product_repair`
- `_generate_with_raw_verification_repair`
- `_run_generation_backend_with_raw_gate`
- `_verify_raw_product`
- `_raw_confidence_failure_blocks`
- `_should_retry_raw_verification`
- `_should_retry_final_verification`
- `_compose_generated_with_product`
- `_merge_feedback_prompts`

Keep `_run_generation_backend`, `_build_generation_controls`, `_verify_final_output`, `_verify_scene_output`, `_verify_generated_product`, `_product_confidence_error`, `_failed_metric_summary`, `_record_product_lock_revision`, `_build_generation_trace`, and all trace/payload helpers.

After Task 3 these methods have no callers, so deleting them keeps the file honest about the single-path flow. The happy-path test from Task 3 must still pass after deletion.

- [ ] **Step 5: Run the failure tests**

Run: `pytest tests/test_grounded_generation.py -k "mouxihub_edit_api_failure_fails_job_without_fallback or low_product_confidence_fails_job_without_fallback" -v`
Expected: PASS

- [ ] **Step 6: Run the happy-path test to confirm no regression**

Run: `pytest tests/test_grounded_generation.py -k test_mouxihub_edit_return_image_is_final_and_passes_single_product_gate -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add backend/services/orchestrator.py tests/test_grounded_generation.py
git commit -m "feat: strict failure, no fallback or repair retry"
```

---

### Task 5: Update Existing Tests To The Single-Gate Contract

**Files:**
- Modify: `tests/test_grounded_generation.py`

**Why:** Several existing tests assert the old multi-stage/raw-gate/fallback behavior and will now contradict the spec. They need to be rewritten or removed, not patched around.

- [ ] **Step 1: Run the full generation test file to see what breaks**

Run: `pytest tests/test_grounded_generation.py -v`
Expected: Multiple failures in tests that assert raw verification, fallback, physical routing, or scene repair.

- [ ] **Step 2: Remove or rewrite obsolete tests**

Delete the following tests entirely (they assert removed behavior):

- `test_low_raw_confidence_blocks_single_product_prompt_even_when_final_pixel_lock_would_pass`
- `test_multiplicity_prompt_allows_final_pixel_lock_after_low_raw_confidence`
- `test_generation_repairs_prompt_after_repairable_raw_confidence_failure`
- `test_low_raw_confidence_does_not_block_successful_final_pixel_lock`
- `test_generation_repairs_prompt_after_final_confidence_failure`
- `test_composite_mode_can_fallback_when_prompt_has_no_scene_intent`
- `test_composite_fallback_scene_check_is_not_a_generation_gate`
- `test_composite_mode_fails_instead_of_fallback_when_scene_intent_requires_generation`
- `test_strict_generation_does_not_fallback_to_composite`
- `test_generation_ignores_scene_prompt_fulfillment_for_success_gate`
- `test_scene_fulfillment_failure_does_not_trigger_prompt_repair`

Rewrite these to assert the new contract instead of deleting, only if they cover a still-valid behavior not covered by Tasks 3-4:

- `test_composite_mode_uses_mouxihub_even_when_physical_backend_is_configured` - keep, but remove assertions that only make sense under the old two-path routing. It should assert `force_physical is False`, `force_mouxihub is True`, `model_backend == "mouxihub"`, job `COMPLETED`, and `fallback_reason is None`.
- `test_strict_generation_sends_physical_inputs_and_records_trace` - rename to `test_generation_routes_to_mouxihub_edit_and_records_trace`. Assert `captured["force_physical"] is False`, `captured["force_mouxihub"] is True`, `model_backend == "mouxihub"`, and `scene_verification.available is False`. Remove any assertion that `confidence_threshold == 0.35` for raw stage.
- `test_strict_generation_records_physical_service_detail` - if it asserts physical routing, rewrite to assert Mouxihub routing; otherwise delete.

For any test that calls `run_generation` with `mode="strict_diffusion"` expecting physical backend behavior, change the expectation to Mouxihub edit routing.

- [ ] **Step 3: Run the full generation test file**

Run: `pytest tests/test_grounded_generation.py -v`
Expected: PASS (all remaining tests)

- [ ] **Step 4: Run the full test suite**

Run: `pytest -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_grounded_generation.py
git commit -m "test: align generation tests with single Mouxihub edit gate"
```

---

### Task 6: Verify Frontend Sends Edit-Compatible Request

**Files:**
- Modify: `backend/static/js/app.js`

**Why:** The spec says generation must route to Mouxihub edit. The backend now ignores `mode`, but the frontend still sends it. Confirm no frontend value triggers a non-edit path or requires UI changes beyond confirming the request shape.

- [ ] **Step 1: Inspect the generate API call**

Run: `rg -n "generate\(|confidence_threshold|mode" backend/static/js/app.js`

Confirm `API.generate` sends `job_id`, `template_type`, `scene_id`, `platform_id`, `style_prompt`, `mode`, `strictness`, `confidence_threshold`. The backend now ignores `mode` for routing, so no change is required unless a value actively breaks the new flow.

- [ ] **Step 2: If no change needed, document and stop**

No frontend change is expected. Record this in the commit message of the next task, or skip the commit. The acceptance criterion is: any `mode` value reaches Mouxihub edit.

- [ ] **Step 3: Run a quick backend smoke check**

Run: `pytest tests/test_grounded_generation.py -k "mouxihub_edit_return_image or mouxihub_edit_api_failure" -v`
Expected: PASS

---

## Self-Review

**Spec coverage:**
- Decision 1 (fixed Mouxihub edit): Task 1 forces payload; Task 3 routes through `_run_generation_backend` -> `GenerationClient.generate` -> `_edit_with_mouxihub`.
- Decision 2 (strict failure): Task 4 removes fallback/repair and adds API-failure and low-confidence failure tests.
- Decision 3 (verify edit return image only): Task 3 saves edit image as final and runs single verification; `raw_product_verification_report is None` asserted.
- Decision 4 (scene not a gate): Task 3 keeps `_verify_scene_output` disabled; trace asserts `available is False`.
- Acceptance - malformed response / missing assets: `GenerationClient.generate` already raises on malformed response and missing physical assets; since physical is now never forced, the relevant failure is API/HTTP errors, covered by Task 4 Step 1.

**Placeholder scan:** No TBD/TODO. Every code step shows full code or exact line changes.

**Type consistency:** `GenerationPayload.force_physical`/`force_mouxihub` fields remain (set to False/True). `_generate_edit_image` returns `GenerationOutput`, matching existing usage. `_build_generation_trace` signature unchanged.

**Gap note:** Task 4 deletes `_compose_generated_with_product`, which references `self._compositor.composite_with_priority`. Confirm no remaining caller after Task 3 before deletion (the search in Task 4 Step 4 covers this).

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-22-mouxihub-edit-strict-product-gate.md`. Two execution options:

1. **Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints.

Which approach?
