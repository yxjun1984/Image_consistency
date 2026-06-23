# Geometric Product Consistency Design

Date: 2026-06-23
Status: Approved (design)
Owner: ProductGen backend

## Goal

Support personalized prompts that ask the uploaded product to move position or
adjust angle while still enforcing product consistency. The verifier must no
longer require same-location pixel equality when the product is allowed to move.
Instead, it must validate that the final product is the same uploaded product
after an allowed geometric transform.

## Confirmed Decisions

1. Product consistency means geometric-transform consistency, not original-canvas
   pixel equality.
2. Allowed transforms use the conservative policy:
   - translation within the generated canvas,
   - scale 0.7 to 1.3,
   - in-plane rotation up to +/-30 degrees,
   - mild perspective tilt up to +/-15 degrees.
3. Disallowed transforms:
   - mirror flips,
   - front/back view changes,
   - major pose changes such as upright to lying down,
   - structural stretching,
   - added/removed product components,
   - color/material/category changes.
4. The final verifier is the source of truth. Mouxihub edit or inpainting may
   generate candidate images, but passing requires geometry-policy compliance
   and aligned identity confidence.
5. The main solution must not rely on local paste-back as the primary success
   path. If a prior paste-back patch exists, implementation should remove it or
   keep it disabled for this geometric-consistency flow.

## Core Model

Product verification is split into two stages:

1. **Geometry legality**
   - Locate the product candidate in `final_output.png`.
   - Estimate the transform from reference product anchor to the generated
     candidate.
   - Accept only conservative translation, scale, rotation, and mild
     perspective changes.
   - Fail if the product candidate is missing, ambiguous, mirrored, or outside
     policy.

2. **Aligned identity consistency**
   - Warp the generated product candidate back to the reference product anchor
     coordinate system.
   - Compute identity metrics after alignment:
     - mask / contour overlap,
     - SSIM,
     - deltaE,
     - LPIPS,
     - DINO similarity,
     - optional part/edge/slot/holes preservation checks when part masks exist.
   - Pass only when aligned product confidence is at or above threshold.

## Data Flow

1. Upload and analysis remain unchanged:
   - product understanding,
   - segmentation masks,
   - product cutout references,
   - contact sheet,
   - material/control/part signals.
2. Generation builds a prompt that distinguishes:
   - immutable product identity,
   - allowed geometric placement changes,
   - scene/background instructions.
3. Mouxihub edit / inpainting generates a candidate final image.
4. The verifier detects a product candidate in the generated image.
5. The verifier estimates the candidate transform against the uploaded product
   anchor.
6. The verifier rejects out-of-policy geometry.
7. The verifier aligns the generated product to the reference anchor and computes
   identity metrics.
8. The scene remains outside the confidence gate.

## Product Candidate Detection

The implementation may use a staged detector, from cheapest to strongest:

1. Use the expected anchor placement and reference mask as a search prior.
2. Use generated-image segmentation to identify product-like regions.
3. Use template/feature matching inside a search window.
4. Use DINO/embedding similarity to choose among multiple candidates.

If multiple candidates are present, the verifier selects the highest-confidence
candidate that satisfies geometry policy. If no candidate satisfies policy, the
job fails.

## Transform Estimation

Initial implementation should support affine transform first:

- translation,
- uniform or near-uniform scale,
- in-plane rotation.

Mild perspective can be added with homography when enough reliable contour or
feature points exist. If homography estimation is unstable, the verifier should
fail with `alignment_failed` rather than silently accepting low-quality
alignment.

## Failure Reasons

Final generation errors should identify the failure stage:

- `product_not_found`: no credible product candidate in final image.
- `product_ambiguous`: multiple candidates satisfy weak identity but none is
  clearly the uploaded product.
- `geometry_out_of_policy`: transform exceeds conservative policy.
- `alignment_failed`: transform could not be estimated reliably.
- `identity_after_alignment_below_threshold`: product aligns geometrically but
  identity metrics fail.
- `protected_features_changed`: important holes, slots, logos, markings, color
  regions, or components changed after alignment.

## Prompt Requirements

Prompt text should say:

- The product may be translated, scaled, rotated, or mildly tilted only when the
  personalized prompt asks for placement or angle changes.
- Product identity must remain unchanged: shape, proportions, color regions,
  materials, texture, holes, slots, logos, and visible components.
- Do not mirror, redesign, simplify, replace, stretch, repaint, or change the
  product's front/back view.
- If requested scene placement conflicts with identity preservation, preserve
  identity first.

Prompt text must not claim that a later local paste-back will repair the product
unless that path is actually enabled for a separate mode.

## Verification Acceptance Criteria

- A prompt asking for product movement or slight angle change can pass when the
  product is the same uploaded product after an allowed transform.
- A generated product with 90+% mask-pixel difference can still pass only if the
  difference is explained by legal geometry and aligned metrics pass.
- A generated product that is redrawn, structurally simplified, mirrored, or
  materially changed fails even if it is semantically similar.
- A generated scene that misses requested scene details does not fail product
  verification; scene remains prompt-only.
- Existing strict same-location pixel-lock behavior can remain available as a
  separate mode, but it must not be used for prompts requiring placement or angle
  changes.

## Testing Strategy

Add focused tests for:

- Same product translated within canvas passes after alignment.
- Same product scaled within 0.7 to 1.3 passes after alignment.
- Same product rotated within +/-30 degrees passes after alignment.
- Mirrored product fails with `geometry_out_of_policy`.
- Scale outside policy fails.
- Rotation outside policy fails.
- Redrawn same-category product fails after alignment.
- Missing product fails with `product_not_found`.
- Mouxihub edit final image is not accepted solely because prompt requested a
  product; verifier must detect and align the product.

## Out Of Scope

- Full 3D pose estimation.
- Arbitrary front/back/side-view synthesis.
- Multi-product-instance pixel locking for every repeated product in a cabinet.
- Local paste-back as the primary success path.
- Scene-quality or prompt-fulfillment scoring.

## Implementation Note

The current interrupted workspace may contain a paste-back patch in
`backend/services/orchestrator.py` and a paste-back test in
`tests/test_grounded_generation.py`. That patch does not match this design and
should be removed or replaced during implementation.
