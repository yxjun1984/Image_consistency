# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

生图Demo3 (ProductGen) is a 7-layer pipeline for e-commerce product image generation. Users upload product photos → VLM analysis → segmentation→ embedding → prompt construction → masked image generation → verification. The output is a scene image with the product identity pixel-locked while background, props, lighting, and people are generated around it.

## Commands

```bash
# Install
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run the main app
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Run the strict Diffusers service (separate process, required for physical pipeline)
.venv\Scripts\python.exe -m uvicorn backend.strict_diffusion_service:app --host 127.0.0.1 --port 9001

# One-click startup (both services + health checks + browser)
start_project.bat

# Run all tests
.venv\Scripts\python.exe -m pytest tests/ -v

# Run a single test
.venv\Scripts\python.exe -m pytest tests/test_api_workflows.py::test_upload_rejects_unsupported_file_type -v

# Run with coverage
.venv\Scripts\python.exe -m pytest tests/ --cov=backend --cov-report=term-missing

# Download required models (before first run)
.venv\Scripts\python.exe scripts/download_dinov2.py
.venv\Scripts\python.exe scripts/download_strict_diffusion.py
.venv\Scripts\python.exe scripts/download_physical_conditioning_models.py
```

## Architecture: 7-Layer Pipeline

```
Upload → Layer1(VLM) → Layer2(Seg+Embed) → Layer3(Controls) → Layer4(Templates) → Layer5(Prompt) → Layer6(Generation) → Layer7(Verify)
```

**Layer 1 — VLM Analysis** (`orchestrator._run_analysis`, `VLMClient`): Sends uploaded images to Dashscope qwen3.6-35b-a3b VLM which returns a structured JSON product profile (type, colors, materials, textures, logos, shape, detected objects, image relationships). Parsed into `ProductProfile` via `parse_product_profile()`.

**Layer 2 — Segmentation & Embedding** (`Segmenter`, `EmbeddingExtractor`, `ReferenceAssetBuilder`, `AnchorIntegrityChecker`): Three-tier fallback segmentation:
- **Tier 1**: Normal SAM2/GroundingDINO segmentation (physical mode) or rembg fallback — produces product masks, part masks, and material masks. Acceptable when mask coverage > 5% of image and edge sharpness > 0.
- **Tier 2**: If Tier 1 fails, VLM-predicted `product_bbox` is used to crop the image → SAM2 retry on the cropped region → remap masks back to full coordinates.
- **Tier 3**: If Tier 2 fails, same VLM bbox crop → rembg retry → remap. Tiers 2/3 produce a **dilated mask** (~5% dilation with soft edge) for Mouxihub protection during generation; the original (undilated) mask is preserved for verification.
DINOv2 extracts a product identity embedding (PID). `ReferenceAssetBuilder` selects best anchor image, builds product cutouts and a pre-positioned reference layer + mask on the target canvas (for local compositing). `AnchorIntegrityChecker` validates anchor mask coverage, part/material mask presence, and contract-level gates before generation proceeds; reports blocking (critical) vs. advisory (warning/info) reasons.

**Layer 3 — Control Signals** (`Indexer`, `PhysicalModelPipelineClient`): Builds Canny edge, depth (ZoeDepth), normal (DSINE), soft-edge, and tile control maps from the product image + mask. These drive ControlNet conditioning during physical/consistency generation.

**Layer 4 — Scene Templates** (`template_retriever`): Pre-defined JSON templates for scenes (scene.json, white_bg.json) and platform specs (e-commerce resolutions/aspect ratios). Returned via `/api/templates`.

**Layer 5 — Prompt Construction** (`PromptBuilder`, `PromptIntentParser`, `ProductIdentityContractBuilder`, `PromptVariant`): 
- **Scheme A (current)**: `build_scene_only_prompt()` — Mouxihub only receives a scene description (style, subjects, actions, setting, composition, resolution). No product preservation instructions — product identity is guaranteed locally by the compositor. This avoids the tension between "preserve" and "generate" that causes the model to redraw the product.
- **Legacy product-lock prompts** (`build_product_lock_prompt`, `assemble_product_consistency_prompt`): comprehensive 4-layer prompt with product identity fingerprint, adaptive lock contract, product-type rules (6 families), and identity anchor — still present in the codebase but not called by the main generation path.
- `PromptIntentParser`: Rule-based extraction of subjects, actions, setting, composition, forbidden items from user style prompts.
- `PromptVariant`: A/B prompt variants — `full` vs `concise`. Default is `full`.

**Layer 6 — Generation** (`GenerationClient`, `GenerationBackendRouter`, `GenerationPayloadBuilder`, `StrictDiffusionEngine`, `CanvasQuality`): 
- **Scheme A — Local compositing**: The Mouxihub `/v1/images/edits` call now sends a **scene-only canvas** where the product region is filled with neutral gray (NOT the actual product pixels) and the edit mask allows editing everywhere. Mouxihub paints only the scene/background. After Mouxihub returns, `_composite_reference_direct()` pastes the pre-positioned reference product layer onto the candidate. Product identity is guaranteed locally — verification compares reference product pixels against the composited result (effectively verifying the compositor, not Mouxihub). This replaces the previous "product-locked canvas" approach where the model was asked to preserve product pixels in-prompt.
- **Mouxihub** (`gpt-image-2`): Masked image editing API (`/v1/images/edits`) — sole main generation path for all modes.
- **StrictDiffusion** (`StrictDiffusionEngine`): Local SDXL Inpaint + ControlNet + IP-Adapter pipeline. Used only as degradation fallback when all Mouxihub retries are exhausted.
- `GenerationPayloadBuilder` assembles the model-facing request from job state (prompt, masks, size, etc.).
- `GenerationBackendRouter` dispatches to the correct backend and saves the raw output.
- `CanvasQuality` (`backend/services/canvas_quality.py`): Pre-send local checks (resolution, mask-canvas alignment, alpha hole ratio, mask jaggedness) to avoid wasting API calls on bad inputs.
- `_composite_reference_direct()` (`orchestrator.py`): Pastes the pre-positioned reference layer onto the Mouxihub-generated scene with dilated artifact suppression + soft-edge blend + hard pixel-replace in the mask core.

**Layer 7 — Verification** (`Verifier`, `SceneVerifier`, `GeometricProductVerifier`, `StructurePrescreen`, `OCRCheck`, `ProductRepairer`, `ResultSerializer`): Multi-metric suite:
- **Product identity**: SSIM, CIEDE2000 (color delta), LPIPS (perceptual), DINOv2 cosine similarity — computed on product-mask region
- **Mask fork**: When a dilated mask was used for generation (Tier 2/3 fallback), verification uses the original (undilated) mask by default. If the original mask covers < 1% of image area, falls back to the dilated mask with **relaxed thresholds** (+15%).
- **Scene integrity** (`SceneVerifier`): VLM-driven check that scene description and user intent are fulfilled (ghost/duplicate product detection, forbidden item check)
- **Geometric alignment** (`GeometricProductVerifier`): For reposable mode — estimates scale/rotation/translation drift between reference and candidate masks via PCA on mask moments; re-aligns candidate before scoring if within policy bounds
- **Structure pre-screen** (`structure_prescreen.py`): Fast Canny edge IoU gate (~10× faster than DINOv2) — rejects obvious structural drift before expensive perceptual metrics run
- **OCR text preservation** (`ocr_check.py`): EasyOCR-based text content/position check for text_logo product types — verifies no text was lost, added, or shifted
- **Product repair** (`product_repair.py`): Adaptive colour correction (NOT paste-back) — per-pixel ΔE-weighted blend → local LAB moment matching → Poisson edge blend. Lifts ΔE from ~40 toward <5 while preserving generated scene lighting/texture
- Pixel altered ratio, identity contract gates (inventory count, part topology, transparency, fuzzy edge, text/logo preservation)
- Weighted confidence score with per-stage thresholds (raw=0.35, final=0.95–0.98)
- `ResultSerializer` builds stable JSON API payloads from mutable job state, handling numpy values

## Key Design Decisions

**Scheme A — local compositing guarantees product identity**: Mouxihub generates only the scene/background around a neutral-gray placeholder. After generation, `_composite_reference_direct()` pastes the reference product layer onto the candidate (dilated mask artifact suppression → soft-edge blend → hard pixel-replace in mask core). Product identity is guaranteed locally; verification compares reference product pixels against the composited result. This replaces the previous "in-prompt product lock" strategy where Mouxihub was asked to preserve product pixels — that approach created tension between "preserve" and "generate" instructions, causing the model to redraw the product. `ProductRepairer` (adaptive colour correction) remains as a final salvage path but is rarely needed under scheme A.

**Immutable product, editable scene**: The architecture treats product identity as inviolable. Scene, lighting, people, and props change around the locked product. The product identity contract (`ProductIdentityContract`) governs what's preserved vs. editable.

**Two anchor lock modes**: `rigid` (product stays in exact mask position) vs `reposeable` (can translate/rotate/scale within bounds; geometric verifier re-aligns before scoring). Controlled by `ANCHOR_LOCK_MODE` env var or per-request `anchor_lock_mode`.

**Mouxihub edit as sole main path**: All generation is routed through Mouxihub `/v1/images/edits` regardless of the requested `mode`. The canvas sent to Mouxihub has the product region filled with neutral gray (to provide placement context without exposing product pixels). The edit mask allows editing everywhere. Mouxihub paints the scene; the local compositor then pastes the reference product. The physical/strict_diffusion generation path is NOT used for the primary flow — it exists only as a degradation fallback when all Mouxihub retries are exhausted. The composited image is the final image (after optional target-size normalization).

**Mode names preserved but aliased**: The UI still accepts `composite`, `physical_consistency`, and `strict_diffusion` mode values, but `composite` and `strict_diffusion` both route to `_generate_verified_mouxihub_candidates`. `physical_consistency` mode is special: it calls `_generate_verified_physical_candidates` which has its own multi-candidate generation loop (up to `PHYSICAL_GENERATION_CANDIDATE_COUNT` candidates × `PHYSICAL_GENERATION_FEEDBACK_RETRIES` retries) and caps resolution to `PHYSICAL_GENERATION_MAX_SIDE` — but it still routes to the same Mouxihub backend. The real StrictDiffusion engine (local SDXL) is only ever reached when the Mouxihub retry cascade has been fully exhausted.

**Job state machine**: `UPLOADED → ANALYZING → ANALYZED → GENERATING → COMPLETED/FAILED`. Jobs are in-memory (`InMemoryJobRepository`) with JSON reports persisted to `storage/reports/<job_id>/`.

**Generation retries + degradation**: Mouxihub edit is the sole main path. Under scheme A, product verification almost always passes (product pixels are reference-exact from local compositing) — retries are mainly for generation failures (HTTP errors, content filtering). Two candidates are generated per job; the best by confidence score is kept. If all Mouxihub retries are exhausted, the orchestrator degrades to `strict_diffusion` (latent-locked SDXL) as a last resort. If that also fails, `ProductRepairer` applies adaptive colour correction as a final salvage before the job is marked `FAILED`.

**Anchor integrity gate**: Before generation, `AnchorIntegrityChecker` validates that the selected product anchor has sufficient mask coverage, required part/material masks, and contract evidence. Critical reasons (empty/missing mask, missing parts for set/layered products) block generation; warning reasons (missing part evidence) allow it with UI feedback.

**Product identity contract**: `ProductIdentityContract` (frozen dataclass) is the shared truth between prompting and verification. Derived from observed product evidence by `ProductIdentityContractBuilder`. Includes inventory policy (single_primary_product), per-instance contracts with preserve lists, part/material/texture names, verification gates, and manual confirmation flags. Can be edited via `PATCH /api/jobs/{job_id}/identity-contract`.

**Scene verification**: `SceneVerifier` (VLM-driven) is available but **disabled as a generation gate** — `_verify_scene_output` always returns `passed=True, available=False`. Product-identity confidence is the sole completion gate. Scene requirements remain only in the prompt; they are never scored, never block completion, and never trigger retries. The `SceneVerifier` class remains available for offline/opt-in analysis.

## Configuration

Copy `.env.example` → `.env`. Required: `DASHSCOPE_API_KEY` and `MOUXIHUB_API_KEY`. The physical pipeline defaults to `required=true` — if no local SDXL service is running, set `PHYSICAL_PIPELINE_REQUIRED=false` and `SEGMENTATION_BACKEND=rembg`, `CONTROL_BACKEND=local`, `GENERATION_BACKEND=mouxihub`.

Key config variables (`backend/config.py`, `Settings`):
- **Generation backend routing**: `GENERATION_BACKEND` (mouxihub | physical | strict_diffusion), `SEGMENTATION_BACKEND` (rembg | physical), `CONTROL_BACKEND` (local | physical)
- **Anchor policy**: `ANCHOR_LOCK_MODE` (rigid | reposeable)
- **Scene integrity**: `SCENE_INTEGRITY_REQUIRED` (bool), `SCENE_INTEGRITY_MAX_OUTSIDE_PRODUCT_RATIO` (float)
- **Verification thresholds**: `RAW_PRODUCT_CONFIDENCE_THRESHOLD` (default 0.35), `RAW_PRODUCT_CONFIDENCE_REQUIRED` (bool)
- **Physical pipeline**: `PHYSICAL_PIPELINE_BASE_URL`, `PHYSICAL_GENERATION_CANDIDATE_COUNT`, `PHYSICAL_GENERATION_FEEDBACK_RETRIES`
- **Strict diffusers**: `STRICT_DIFFUSION_STEPS`, `STRICT_DIFFUSION_GUIDANCE`, `STRICT_IP_ADAPTER_PATH`, `STRICT_CONTROLNET_CANNY`
- **DINOv2**: `DINOV2_MODEL_NAME`, `DINOV2_LOCAL_DIR`, `DINOV2_LOCAL_FILES_ONLY` — keep local to avoid HF HEAD retries
- **Retry/repair**: `RAW_GENERATION_MAX_RETRIES`, `FINAL_GENERATION_MAX_RETRIES`

## Storage Layout

```
storage/
├── uploads/<job_id>/     # Uploaded product images
├── masks/<job_id>/       # Segmentation masks (product, parts, materials)
├── controls/<job_id>/    # ControlNet maps (canny, depth, normal, softedge, tile)
├── outputs/<job_id>/     # raw_generated.png, candidate_output.png, final_output.png
├── reports/<job_id>/     # analysis.json, verification.json
└── models/               # Downloaded DINOv2, SDXL, ControlNet, IP-Adapter weights
```

## API Routes

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/api/upload` | Upload 1-5 product images, starts analysis |
| GET | `/api/analysis/{job_id}` | Poll analysis status + product profile |
| PUT | `/api/analysis/{job_id}` | Submit user corrections to VLM analysis |
| PATCH | `/api/jobs/{job_id}/identity-contract` | Edit product identity contract |
| GET | `/api/templates` | List scene templates + platform specs |
| POST | `/api/generate/{job_id}` | Start generation (requires analyzed state) |
| GET | `/api/status/{job_id}` | Poll generation progress + verification |
| GET | `/api/results/{job_id}` | Get final results |
| GET | `/api/download/{job_id}/{filename}` | Download generated files |
| GET | `/api/health` | Health check |

## Key Service Classes

- `JobOrchestrator` (`backend/services/orchestrator.py`) — Singleton, ties all 7 layers together
- `VLMClient` (`backend/services/vlm_client.py`) — Dashscope VLM for product analysis and scene verification
- `Segmenter` (`backend/services/segmenter.py`) — Three-tier segmentation: SAM2/GroundingDINO or rembg. Supports `crop_bbox` parameter for Tier 2/3 fallback — crops image before segmentation, remaps masks to full coordinates, generates dilated mask for generation protection.
- `EmbeddingExtractor` (`backend/services/embedding.py`) — DINOv2 PID extraction
- `ReferenceAssetBuilder` (`backend/services/reference_assets.py`) — Anchor selection, cutouts, contact sheet, pre-positioned reference layer/mask on target canvas. Orchestrates 3-tier fallback when Tier 1 SAM2 fails. Produces `ProductReferenceAssets` with `mask_dilated_path`.
- `AnchorIntegrityChecker` (`backend/services/anchor_integrity.py`) — Pre-generation mask/contract validation with severity levels (critical blocks generation, warning is advisory)
- `ProductIdentityContractBuilder` (`backend/services/product_identity_contract.py`) — Adaptive contract from VLM evidence: product kind detection (set/transparent/fuzzy/layered/text_logo/rigid), auto part evidence bridging, prompt conflict detection
- `Indexer` (`backend/services/indexer.py`) — Visual control feature extraction
- `GenerationClient` (`backend/services/gen_client.py`) — Mouxihub gpt-image-2 client. Scheme A: sends scene-only canvas (neutral-gray product region) with edit-anywhere mask; Mouxihub generates background only.
- `GenerationBackendRouter` (`backend/services/generation_router.py`) — Dispatches to correct backend, persists raw output
- `GenerationPayloadBuilder` (`backend/services/generation_payload.py`) — Assembles frozen `GenerationPayload` from job state; `model_backend()` classmethod decides routing
- `PhysicalModelPipelineClient` (`backend/services/physical_pipeline.py`) — HTTP client for physical model service
- `StrictDiffusionEngine` (`backend/strict_diffusion_service.py`) — Local SDXL pipeline
- `Verifier` (`backend/services/verifier.py`) — SSIM/CIEDE2000/LPIPS/DINOv2 product verification. Supports dilated-mask fork: falls back to dilated mask with relaxed thresholds when original mask is too small (< 1% area).
- `SceneVerifier` (`backend/services/scene_verifier.py`) — VLM-based scene fulfillment check
- `GeometricProductVerifier` (`backend/services/geometric_product_verifier.py`) — Mask alignment for reposeable mode
- `StructurePrescreen` (`backend/services/structure_prescreen.py`) — Fast Canny edge IoU gate before expensive perceptual metrics
- `OCRCheck` (`backend/services/ocr_check.py`) — EasyOCR text preservation for text_logo product types
- `CanvasQuality` (`backend/services/canvas_quality.py`) — Pre-send canvas/mask quality validation
- `ProductRepairer` (`backend/services/product_repair.py`) — Adaptive colour correction (NOT paste-back): ΔE-weighted blend → LAB moment match → Poisson edge blend
- `PromptBuilder` (`backend/services/prompt_builder.py`) — `build_scene_only_prompt()` (scheme A: scene-only, no product lock) and legacy product-lock prompts (not called by main generation path)
- `PromptIntentParser` (`backend/services/prompt_intent.py`) — Rule-based prompt intent extraction
- `PromptVariant` (`backend/services/prompt_variant.py`) — A/B prompt variants (full vs concise)
- `ResultSerializer` (`backend/services/result_serializer.py`) — Job-to-API-response serialization
- `InMemoryJobRepository` (`backend/services/job_repository.py`) — Job storage boundary (in-memory, replaceable)
- `Compositor` (`backend/services/compositor.py`) — Reference layer compositing for generation

## Key Domain Models (all `frozen=True` dataclasses)

- `Job` (`backend/models/job.py`) — Mutable job state machine (`UPLOADED → ANALYZING → ANALYZED → GENERATING → COMPLETED/FAILED`). `model_backend` records which backend was used; `latent_lock_enabled` tracks per-step latent lock; `generation_trace` holds variant/metadata for post-hoc analysis.
- `ProductIdentityContract` / `ProductInstanceContract` (`backend/models/product_identity_contract.py`) — Preservation rules from evidence: instances, parts, materials, textures, logo regions, verification gates, inventory policy. `frozen=True`; serialized via `to_dict()`.
- `VerificationResult` / `MetricResult` / `SceneVerificationResult` (`backend/models/verification.py`) — Verification output models
- `ProductProfile` / `ProductPart` / `DetectedObject` / `ImageContentSummary` (`backend/models/product.py`) — VLM analysis output. `ImageContentSummary.product_bbox` carries the VLM-predicted normalized bounding box `[x1, y1, x2, y2]` for each source image, used as the crop hint for Tier 2/3 segmentation fallback.
- `GenerationPlan` / `SceneTemplate` / `PlatformSpec` (`backend/models/generation.py`) — Generation request models
- `GenerationPayload` (`backend/services/generation_payload.py`) — Frozen DTO for model-facing generation request (prompt, size, paths, force flags)
- `PromptIntent` (`backend/models/prompt_intent.py`) — Parsed user prompt intent
- `PromptVariant` (`backend/services/prompt_variant.py`) — Frozen DTO: name, label, description for A/B prompt variants

## Design Specs

Architectural decisions are documented in `docs/superpowers/`:
- `specs/2026-06-22-mouxihub-edit-strict-product-gate-design.md` — Mouxihub edit as sole path; strict failure; scene verification disabled as gate
- `specs/2026-06-23-geometric-product-consistency-design.md` — Geometric transform consistency (translation/scale/rotation within policy) instead of pixel equality; two-stage verification (geometry legality → aligned identity)
- Corresponding `plans/` directory with implementation breakdowns

## Code Conventions

- Python 3.12+, `from __future__ import annotations` in all files
- Dataclasses for domain models (`frozen=True` for value objects like `GenerationPlan`, `PromptIntent`)
- `pydantic-settings` for configuration via `.env`
- Lazy initialization pattern for ML models (e.g., `_ensure_lpips()`, `_ensure_dino()`)
- Tenacity for retry logic on HTTP calls
- Immutable state updates via `Job.update(**kwargs)` pattern
- Static methods preferred where `self` state isn't needed
- Conventional commits: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`, `ci:`

## Behavioral guidelines

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
