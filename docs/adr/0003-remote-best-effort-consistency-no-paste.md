---
status: accepted
supersedes: ADR-0001, ADR-0002 (local-paste consistency is no longer the primary mechanism)
---

# Remote best-effort consistency (GPU-free, no paste-back)

## Context

Local paste-back guaranteed pixel-exact product identity but fought scene
coherence and prompt adherence (ADR-0001/0002): the model generated blind to the
product, the product was composited blind to the scene, and strict identity
verification degraded identity-perfect composites into SDXL redraws.

The two ways to get strong consistency without paste-back both cost something the
project rejected: local conditioned generation (SDXL+IP-Adapter+ControlNet) needs
a GPU, and the alternative — keep paste-back — is the mechanism being retired.
GPU-free + no-paste therefore leaves only remote best-effort consistency: the
vendor model (gpt-image-2) must preserve the product itself.

## Decision

Consistency is pursued, not guaranteed, entirely on the remote model, with five
soft levers and no local safety net on the primary path:

1. **Protect-mask canvas** (`remote_edit_mode="protect"`): send the real product
   on the canvas under a protect mask (`_build_mouxihub_edit_assets`,
   `remote_masked_edit=True`) plus a high-res reference image. The mask is the
   only thing that can actually hold text/logo pixels the model cannot re-render.
2. **Per-kind identity meta-prompt** (`build_grounded_scene_prompt`): inject exact
   colours, materials, silhouette, part inventory, and **verbatim logo/label
   text**, plus per-kind emphasis and negative constraints.
3. **Verify the raw output** — no paste. Product-identity metrics now measure
   real drift instead of a tautological paste.
4. **Feedback-retry**: identity drift builds a targeted repair prompt for the
   next attempt (`remote_feedback_retries`).
5. **Scene soft-gate** (`SceneVerifier`): drives prompt-adherence candidate
   selection; never fails the job.

Completion accepts the perceptual best. Identity and scene are soft gates; the
job FAILS only on no-image / hard errors / anchor block. When identity confidence
is below `identity_advisory_floor`, the job completes with a `low_confidence`
flag advising a reshoot — there is no local salvage.

The stack becomes CPU/remote: BiRefNet (rembg) segmentation + Mouxihub
generation. Paste-back, lighting fusion, `strict_diffusion`, and `ProductRepairer`
remain in the code but are off the primary path.

## Consequences

- Fixes 突兀 and prompt adherence at the source; removes spurious redraw 走样.
- **Consistency is not guaranteed** — it depends on the vendor honouring the
  protect mask. Hard kinds (text_logo / transparent / set) are the main risk;
  the meta-prompt raises the floor but cannot force exact text rendering.
- Milestone 0 (`scripts/probe_protect_mask.py`) empirically measures mask
  fidelity per hard kind. If it fails, `hard_kind_paste_fallback` reintroduces
  targeted paste for those kinds only — a data-driven exception to "no paste".
- Scene gate adds one VLM call per candidate (no-op without a dashscope key).
- Pixel-exact identity is given up by design; Placement Coherence stays out of
  scope.
