# ProductGen — Product Consistency

The domain language for how this pipeline keeps a product's identity intact while
generating a new scene around it. These terms are the shared truth between the
compositor (which builds the final image) and the verifier (which scores it).

## Language

### Consistency axes

**Product Consistency**:
The overall goal: the product in the output is trusted by a buyer to be the real
product they will receive. It decomposes into two independent axes — _Identity
Fidelity_ and _Placement Coherence_. Never use the bare phrase without saying
which axis you mean.

**Identity Fidelity**:
How faithful the product's own pixels are to the source. Ranges from _Pixel
Identity_ (per-pixel equal) to _Perceptual Identity_ (recognisably the same
material/colour/logo, but allowed to absorb scene lighting).
_Avoid_: "accuracy", "fidelity" alone.

**Placement Coherence**:
Whether the product's position, scale, and orientation agree with the generated
scene's semantics (e.g. "bottle on the left table" actually sits on the table).
Ranges from _Fixed-Center_ (always scaled to canvas centre) to _Scene-Coherent_.

### Identity mechanics

**Discriminative Core**:
The subset of the product a buyer uses to recognise it — logo/text regions,
dominant colours, distinctive textures, and silhouette. This is what must stay
_Pixel Identity_ locked. Sourced from logo regions + material/part masks + the
identity contract.
_Avoid_: "important pixels", "the product itself".

**Adaptable Shell**:
The rest of the product surface that _should_ absorb scene lighting, contact
shadow, and micro-perspective so the result does not look pasted on. The
complement of the Discriminative Core inside the product mask.

**Scene-Lighting Fusion**:
The compositor step that lets the Adaptable Shell take on the generated scene's
luminance/shadow while the Discriminative Core stays locked. The chosen approach
for Identity Fidelity: hybrid pixel-lock-core + lighting-fused-shell.
_Avoid_: "relight", "harmonization" (until an approach is picked).

**Paste-On Look**:
The failure mode where a pixel-exact product is dropped onto a scene with no
shared lighting/shadow/perspective, so it reads as an obvious composite. The
thing Scene-Lighting Fusion exists to remove.

**Contact Shadow (Grounding)**:
The soft shadow where the product meets its supporting surface. Its presence is
what makes a product read as *sitting in* the scene rather than floating. Sourced
by preserving what the generator painted in the ring around the footprint.

**Ghost Product**:
A second silhouette, stray part, or duplicate the generator invents in or around
the product footprint. Must be suppressed. The reason the old compositor flat-
filled the footprint region.

**Selective Cleanup**:
The compositor step that keeps _Contact Shadow_ (low-saturation / dark ring
pixels) while suppressing _Ghost Product_ (high-saturation / product-coloured
ring pixels), instead of flat-filling the whole ring.

### Scheme A failure modes

**Mutual Blindness**:
The core defect of the gray-placeholder pipeline: the scene is generated blind
to the product (Mouxihub sees a gray blob) and the product is composited blind
to the scene (fixed-center paste). Neither half is built for the other, which
produces the Paste-On Look and a scene that ignores the personalized prompt.
The fix is to let the generator see the real product (real-product canvas or
protect-mask inpaint).

**Inverted Verification**:
The contradiction where verification strictly gates the thing Scheme A already
guarantees (product identity, via local paste) at a 0.98 threshold, while not
gating the thing that is actually broken (scene coherence / prompt adherence —
`_verify_scene_output` is permanently disabled). The strict identity gate fails
identity-perfect local composites (observed `dino=0.996` jobs failing) and
triggers Spurious Degradation.

**Spurious Degradation**:
A local-paste composite (guaranteed identity) failing the identity gate and
being replaced by a `strict_diffusion` SDXL **redraw**, which repaints — and so
distorts — a product that was already pixel-correct. The direct source of the
"product 走样" symptom. Under Scheme A this degradation is never beneficial.

**Scene Coherence Gate**:
The verification the pipeline *should* gate on instead of identity: does the
generated scene fulfil the user's prompt and host the product plausibly. Intended
to be a _soft_ gate (drive retries toward a better scene, then accept the best)
— never a hard fail and never a trigger for redraw.

### Data-path artifacts

**Reference Layer**:
The product cutout re-cropped to its mask bbox, scaled to `product_pct` of the
canvas, and centred — the pixel source the compositor pastes. Built by
`prepare_product_layer`.
_Avoid_: "product layer", "cutout" (those are stages, not the positioned result).

**Reference Mask**:
The product mask positioned on the canvas alongside the Reference Layer. Governs
where the compositor pastes.

**Original Mask vs Dilated Mask**:
_Original Mask_ is the tight segmentation mask. _Dilated Mask_ is the ~5%-expanded
soft-edge mask produced only by the Tier 2/3 crop-retry fallback; it is used for
generation protection, and (currently) also to build the Reference Layer — which
pulls a ring of the source image's background onto the new scene.
