# Mouxihub Edit Strict Product Gate

Date: 2026-06-22
Status: Approved (design)
Owner: ProductGen backend

## Goal

Make Mouxihub `/v1/images/edits` the single main path for producing
`final_output.png`. The returned image is the final image; the only generation
gate is product-identity confidence. Scene prompt fulfillment is never a
generation gate and never triggers failure or regeneration.

## Confirmed Decisions

1. Main path is fixed to Mouxihub edit. UI `mode` values, including
   `strict_diffusion`, no longer select a different generation backend at run
   time. The physical/strict_diffusion generation path is not used for this
   flow.
2. Failure is strict. If the Mouxihub edit call fails, the response is
   malformed, required assets are missing, or product confidence is below
   threshold, the job is marked `FAILED`. There is no white-background fallback,
   no local paste-back rescue, no physical backend fallback, and no prompt
   repair retry loop.
3. Product confidence is checked on the Mouxihub edit return image only.
   `final_output.png` is the edit return image, normalized to target size if
   needed. No local compositing of the uploaded product cutout is performed
   before verification. The edit result itself must pass product-identity
   verification.
4. Scene verification is not a gate. Scene requirements stay in the prompt only;
   they are never scored, never block completion, and never trigger retries.

## Inputs

Existing analysis outputs are reused and not regenerated:

- Product profile / product understanding result: colors, materials, textures,
  shape, distinctive elements, and must-preserve flags.
- Product mask and product cutout layer: `reference_product_mask.png` and
  `reference_product_layer.png`.
- Product cutout references and contact sheet used as the consistency anchor.
- Control/material/part-relation signals already collected on the job. These
  remain in the local grounding manifest but are not required beyond what the
  Mouxihub edit endpoint accepts.
- Sanitized personalized prompt and parsed prompt intent.

## Generation Flow

1. Analysis continues to produce product understanding, object/relationship
   detection, product cutout, mask, contact sheet, and consistency-anchor prompt
   sections. This stage is unchanged.
2. On generation, the orchestrator ignores generation-mode differences and
   routes all generation through Mouxihub `/v1/images/edits`.
3. The edit request uses the product-locked canvas as `image` and the product
   mask as `mask`, so the remote model fills the scene around the protected
   product region. The prompt combines product understanding, consistency
   anchor, and the personalized prompt.
4. The Mouxihub return image is saved as `raw_generated.png`. After optional
   target-size normalization, the same image is saved as `final_output.png`.
   `final_output.png` is not a locally composited blend of uploaded product and
   generated scene.
5. Only `final_output.png` is passed to the product-identity verifier. Scene
   verification either returns a disabled/diagnostic result or is not invoked.
   It never blocks completion and never triggers regeneration.
6. Any failure sets `JobStatus.FAILED` and records the error. No fallback is
   attempted.

## Removed Or Bypassed

- The strict_diffusion/physical generation branch as a default generation path.
- Local paste-back / rescue compositing of the uploaded product cutout before
  verification.
- White-background fallback and composite-mode fallback generation.
- Raw verification as a separate hard gate before final verification. There is
  one product-confidence gate on the final image.
- Scene verification as a generation gate, scene-feedback repair, and
  `scene_retry_count`.

## Kept Behavior

- Product-understanding analysis, cutout/contact-sheet creation, and
  consistency-anchor prompt construction.
- Product mask and product layer preparation for Mouxihub edit `image` and
  `mask` assets.
- Product-identity verifier as the single gate: SSIM, deltaE, LPIPS, DINOv2,
  pixel-altered ratio, and confidence score.
- `JobStatus.FAILED` semantics and error reporting.

## Acceptance Criteria

- Happy path: Mouxihub edit returns a valid image, product confidence is at or
  above threshold, job ends `COMPLETED`, and `final_output.png` exists.
- `final_output.png` equals the edit return image, except for target-size
  normalization if needed.
- Mouxihub API failure marks the job `FAILED` and produces no fallback result.
- Malformed Mouxihub response marks the job `FAILED`.
- Missing required edit assets marks the job `FAILED`.
- Product confidence below threshold marks the job `FAILED`, with no fallback or
  retry.
- Scene prompt requirements can affect prompt content but never cause failure,
  regeneration, or retry.

## Out Of Scope

- Changing the product analysis stage or product-understanding prompt.
- Improving product mask/cutout quality.
- Auto-tuning the product confidence threshold.
- Maintaining physical/strict_diffusion as an alternate generation path for this
  flow.
- UI changes beyond what is needed to ensure generation routes to Mouxihub edit.

## Resolved Questions

- Main path: fixed to Mouxihub edit.
- Failure strategy: strict failure, no fallback.
- Verification target: Mouxihub edit return image only.
- Scene verification: not a gate.
