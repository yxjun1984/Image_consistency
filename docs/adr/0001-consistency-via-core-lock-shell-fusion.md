---
status: accepted
---

# Product consistency via core-lock + shell lighting-fusion

## Context

Scheme A guarantees Identity Fidelity by having `_composite_reference_direct`
hard-replace the product region with reference pixels. This maximises pixel
identity but produces the **Paste-On Look**: the product shares none of the
generated scene's lighting, contact shadow, or perspective, so the output reads
as an obvious composite. Verification is also tautological — it compares the
composited result against the very reference pixels that were just hard-pasted,
so it verifies the compositor rather than survival of identity.

Investigation of the data path found that the scene lighting the product should
absorb **does exist** in the Mouxihub output (the edit mask is "edit everywhere",
so the model paints scene into the gray footprint), but the compositor destroys
it: `output[cleanup] = median_color` flat-fills the footprint and a ~9px ring,
erasing both the local lighting field and any contact shadow the model painted.

## Decision

Shift the consistency strategy from **pixel hard-replace** to **hybrid
core-lock + shell lighting-fusion**:

1. **Core/shell split is by channel/frequency, not by spatial region.** The
   Discriminative Core = chroma (LAB a,b) + high-frequency luminance detail,
   locked everywhere in the product. The Adaptable Shell = low-frequency
   luminance, allowed to drift toward the scene. No logo pixel-localisation
   needed (the contract only stores logo regions as strings anyway).

2. **Scene lighting is ring-sampled.** Stop the flat-fill; preserve trusted
   scene pixels just outside the mask and extrapolate a smooth low-frequency
   luminance field inward. The footprint interior (possible Ghost Product) is
   not trusted for lighting.

3. **Selective Cleanup replaces flat-fill.** Keep low-saturation/dark ring
   pixels (Contact Shadow); suppress high-saturation/product-coloured ring
   pixels (Ghost Product).

4. **Verification becomes lighting-invariant.** Before ΔE/SSIM, normalise the
   low-frequency L of both reference and composited, so metrics measure only
   chroma + high-frequency structure — the things we promised to preserve — and
   tolerate the low-freq luminance we deliberately changed. A bounded low-freq
   L-offset guard prevents the shell from over-darkening.

Placement Coherence (product position/scale following scene semantics) is
explicitly **out of scope** for this decision — it remains Fixed-Center.

## Consequences

- Removes the Paste-On Look without sacrificing the discriminative features a
  buyer recognises (colour, logo, texture, silhouette).
- Un-tautologizes verification: it now measures real chroma/detail survival
  through the fusion, not the paste.
- Compositor and verifier both change; the reference-layer construction and the
  Mouxihub canvas are unchanged.
- New failure mode to watch: a logo defined purely by soft brightness contrast
  (no colour, no sharp edge) could dim slightly under low-freq L drift. Rare for
  e-commerce; the L-offset guard bounds it.
