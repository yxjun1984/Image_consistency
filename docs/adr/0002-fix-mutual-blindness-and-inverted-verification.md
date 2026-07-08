---
status: accepted
supersedes: parts of the Scheme A gray-canvas + strict-identity-gate design
---

# Fix Scheme A's mutual blindness and inverted verification

## Context

Scheme A produced three field-observed symptoms: the personalized prompt was not
followed, the composited product looked pasted-on (突兀), and the product itself
was distorted (走样). Tracing the whole flow found two root causes.

**Mutual Blindness.** Mouxihub receives a white canvas with the product region
filled **gray** and an edit-everywhere mask, plus a prompt that says "you only
need to generate the background." So the scene is generated blind to the real
product, and the product is later composited blind to the scene (fixed-center,
fixed-percent paste). Neither half is built for the other. The gray fill was
meant to stop the model "preserving" the product — but under Scheme A the model's
product-region output is discarded anyway (we paste the reference back), so the
gray fill buys nothing on identity and costs everything on scene coherence and
prompt adherence.

**Inverted Verification.** Verification strictly gates product identity (0.98
threshold + `scene_integrity` / `part_evidence` hard gates), which Scheme A
already guarantees via local paste, while `_verify_scene_output` — the thing
actually broken — is permanently disabled. Real jobs with `dino=0.996` /
`ssim=0.982` (identity-perfect) failed the gate and were degraded to a
`strict_diffusion` SDXL **redraw**, which repaints the product. That
Spurious Degradation is the direct source of 走样.

## Decision

1. **Let the generator see the real product** (fixes Mutual Blindness). Replace
   the gray fill: send either (A) the real product layer on the canvas with
   edit-everywhere, or (B) the real product with a protect mask
   (`remote_masked_edit`). Both are implemented behind a config switch to A/B
   which integrates better on this vendor. The local reference paste-back is
   unchanged, so identity stays locally guaranteed regardless of what the model
   does to the product region.

2. **Stop degrading local-paste composites to a redraw.** Under Scheme A a
   guaranteed-identity composite must never be replaced by a `strict_diffusion`
   redraw. Remove that degradation trigger from the local-paste path.

3. **Re-point verification.** Product identity becomes advisory + a *lenient*
   floor that only rejects an obviously broken mask/reference (never triggers a
   redraw). The **Scene Coherence Gate** (re-enabled `SceneVerifier`) becomes the
   meaningful check: a *soft* gate that drives up to N retries toward a
   prompt-faithful scene, then accepts the best candidate. A job is FAILED only
   on hard errors (generation API failure, empty mask, anchor-integrity block).

## Consequences

- 走样 is removed at its source: identity-perfect composites are kept, not
  repainted.
- 突兀 and prompt adherence are fixed at the source (the model builds the scene
  around the real product) rather than papered over downstream.
- Verification now measures what is actually at risk (scene) and stops fighting
  what is guaranteed (identity).
- `strict_diffusion` remains only for genuine generation-failure fallback, not as
  a response to identity-verification results.
- New dependency on `SceneVerifier` VLM calls per candidate (cost/latency);
  bounded by the soft-gate retry budget.
- Placement Coherence (product position/scale following scene semantics) is still
  out of scope; showing the real product mitigates but does not fully solve it.
