"""4-layer structured prompt builder.

Layer 5: Auto-populates prompt templates from VLM analysis results
and user-selected scene/platform parameters.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from backend.models.prompt_intent import PromptIntent
from backend.models.product import (
    ImageContentSummary,
    ImageRelationship,
    ObjectObservation,
    ProductProfile,
    SellingPoint,
    UseScenario,
)
from backend.models.verification import SceneVerificationResult, VerificationResult
from backend.services.prompt_intent import PromptIntentParser
from backend.services.template_retriever import (
    PlatformSpec,
    SceneTemplate,
    template_retriever,
)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def _load_template(template_type: str) -> dict[str, Any]:
    """Load a prompt template from JSON file."""
    path = TEMPLATE_DIR / f"{template_type}.json"
    if not path.exists():
        # Fallback to built-in default
        return _get_default_template(template_type)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _get_default_template(template_type: str) -> dict[str, Any]:
    """Return hardcoded default templates."""
    if template_type == "white_bg":
        return {
            "system": "You are a product image generation system. Your PRIMARY DIRECTIVE is PRESERVATION, not creation. The product in the output MUST be pixel-level identical to the reference product.",
            "layer1_identity": "[REFERENCE_IMAGE: all_uploaded_product_images]\nThis is the ONLY product to appear.",
            "layer2_description": "A {{product_type}} with:\n- Colors: {{colors}}\n- Materials: {{materials}}\n- Textures: {{textures}}\n- Key features: {{features}}\n- Logos: {{logos}}",
            "layer3_scene": "Background: pure white (#FFFFFF), seamless, infinite white sweep\nLighting: soft diffused studio lighting from 3-point setup\n- Key light: 45° left, softbox, 5600K\n- Fill light: right, -1.5 stops, 5600K\n- Rim light: top-back, +0.5 stops, 5600K\nShadow: soft natural contact shadow on floor only\nComposition: product centered, slightly elevated, shot at product eye-level",
            "layer4_technical": "Output resolution: {{resolution}}\nAspect ratio: {{ratio}}\nProduct occupies {{product_pct}}% of frame\nStyle: photorealistic e-commerce product photography\nQuality: commercial grade, sharp focus on product\nFormat: RGB, sRGB color space",
            "negative_prompt": "ugly, low quality, watermark, text overlay, blurry background, harsh lighting, overexposed, underexposed, busy background, cluttered scene, floating objects, unrealistic proportions, extra limbs, bad anatomy",
        }
    return _load_template("scene")


class PromptBuilder:
    """Build generation prompts from product understanding and scene selection."""

    PRODUCT_TYPE_LOCK_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
        (
            "storage / organizer",
            ("rack", "shelf", "organizer", "storage", "cabinet", "holder", "stand", "架", "柜", "收纳", "置物", "鞋架", "鞋柜"),
            (
                "Preserve the exact organizer frame silhouette, support angle, slot/shelf spacing, locking mechanism, side supports, backstop geometry, plastic thickness, and load-bearing structure.",
                "Do not treat the product as the item it stores; shoes, bottles, tools, or props may change as scene context while the organizer/rack structure remains locked.",
                "When the user requests capacity, cabinet, shelf, or before/after storage scenes, repeated same-product instances may appear only as identical copies of the locked organizer design.",
            ),
        ),
        (
            "cosmetic / container",
            ("cosmetic", "cream", "jar", "tube", "spray", "perfume", "makeup", "护肤", "化妆", "香水"),
            (
                "Preserve exact container proportions, cap/pump/nozzle shape, label boundaries, printed text placement, transparent glass/plastic tint, and liquid/cream visibility.",
                "Do not rewrite label text, add new labels, change cap color, alter pump orientation, duplicate containers, or invent packaging.",
                "Keep specular highlights and refraction consistent with the reference material instead of stylizing the product body.",
            ),
        ),
        (
            "drinkware / bottle",
            ("bottle", "cup", "tumbler", "blender", "drinkware", "water bottle", "水杯", "瓶"),
            (
                "Preserve the exact bottle body contour, neck width, cap/lid geometry, opening position, seam lines, and handle/strap layout.",
                "Do not invent extra lids, straws, measurement marks, blades, logos, duplicated bottles, liquid color changes, or alternate bottle views.",
                "Keep transparent/translucent regions, reflections, highlights, and liquid visibility consistent with the reference product.",
            ),
        ),
        (
            "footwear",
            ("shoe", "sneaker", "boot", "sandal", "footwear", "鞋", "靴"),
            (
                "Preserve the exact upper silhouette, toe box, heel counter, outsole thickness, tread edge, lace/strap positions, stitching, panels, and logo placement.",
                "Do not change shoe side, sole color, lace count, eyelet layout, textile/leather finish, pair count, or create an extra matching shoe unless it exists in the reference.",
                "Keep the shoe on-model only by placing body parts around it; never deform the shoe to fit a foot or pose.",
            ),
        ),
        (
            "apparel / textile",
            ("shirt", "dress", "jacket", "bag", "backpack", "cloth", "apparel", "服", "衣", "包"),
            (
                "Preserve exact fabric silhouette, folds, seams, straps, handles, zipper/pocket positions, print alignment, embroidery, and textile grain.",
                "Do not recolor fabric panels, simplify seams, invent tags, alter pattern scale, add extra accessories, or change how straps/handles attach.",
                "If worn or held in a scene, keep the product's visible shape and pattern locked instead of conforming it to a new body shape.",
            ),
        ),
        (
            "electronics / device",
            ("phone", "watch", "camera", "speaker", "headphone", "charger", "device", "electronics", "电子", "手机", "相机"),
            (
                "Preserve exact device bevels, screen/button/port/sensor placement, lens modules, grille holes, seams, edge radius, and material finish.",
                "Do not change screen ratio, button count, camera layout, cable/port shape, indicator lights, printed markings, or add UI/text not present in the reference.",
                "Scene reflections may change only outside the product mask; product glass, metal, and plastic surfaces must keep reference-like response.",
            ),
        ),
    )

    @staticmethod
    def apply_corrections(
        profile: ProductProfile, corrections: dict[str, Any] | None
    ) -> ProductProfile:
        """Apply user-confirmed analysis corrections before prompt assembly."""
        if not corrections:
            return profile

        updates: dict[str, Any] = {}
        for key in ("product_type", "sub_category", "brand_name"):
            value = corrections.get(key)
            if isinstance(value, str):
                updates[key] = value.strip()

        selling_points = corrections.get("selling_points")
        if isinstance(selling_points, list):
            parsed_points: list[SellingPoint] = []
            for item in selling_points:
                if isinstance(item, str) and item.strip():
                    parsed_points.append(
                        SellingPoint(point=item.strip(), evidence="user correction")
                    )
                elif isinstance(item, dict):
                    parsed_points.append(
                        SellingPoint(
                            point=str(item.get("point", "")).strip(),
                            evidence=str(item.get("evidence", "user correction")).strip(),
                            source_image_index=int(item.get("source_image_index", 0) or 0),
                        )
                    )
            if parsed_points:
                updates["selling_points"] = parsed_points

        use_scenarios = corrections.get("use_scenarios")
        if isinstance(use_scenarios, list):
            parsed_scenarios: list[UseScenario] = []
            for item in use_scenarios:
                if isinstance(item, str) and item.strip():
                    parsed_scenarios.append(UseScenario(scene=item.strip()))
                elif isinstance(item, dict):
                    parsed_scenarios.append(
                        UseScenario(
                            scene=str(item.get("scene", "")).strip(),
                            tags=list(item.get("tags", []) or []),
                            suitable_lighting=str(item.get("suitable_lighting", "")).strip(),
                            suitable_composition=str(item.get("suitable_composition", "")).strip(),
                        )
                    )
            if parsed_scenarios:
                updates["use_scenarios"] = parsed_scenarios

        image_summaries = corrections.get("image_summaries")
        if isinstance(image_summaries, list):
            parsed_summaries: list[ImageContentSummary] = []
            for item in image_summaries:
                if isinstance(item, dict):
                    parsed_summaries.append(
                        ImageContentSummary(
                            source_image_index=int(item.get("source_image_index", 0) or 0),
                            summary=str(item.get("summary", "")).strip(),
                            primary_product_visible=bool(item.get("primary_product_visible", True)),
                            primary_product_view=str(item.get("primary_product_view", "")).strip(),
                            background_context=str(item.get("background_context", "")).strip(),
                        )
                    )
            if parsed_summaries:
                updates["image_summaries"] = parsed_summaries

        detected_objects = corrections.get("detected_objects")
        if isinstance(detected_objects, list):
            parsed_objects: list[ObjectObservation] = []
            for item in detected_objects:
                if isinstance(item, dict):
                    parsed_objects.append(
                        ObjectObservation(
                            name=str(item.get("name", "")).strip(),
                            category=str(item.get("category", "unknown")).strip() or "unknown",
                            role=str(item.get("role", "unknown")).strip() or "unknown",
                            description=str(item.get("description", "")).strip(),
                            location=str(item.get("location", "")).strip(),
                            attributes=[
                                str(value).strip()
                                for value in list(item.get("attributes", []) or [])
                                if str(value).strip()
                            ],
                            source_image_index=int(item.get("source_image_index", 0) or 0),
                            confidence=float(item.get("confidence", 0.0) or 0.0),
                        )
                    )
            if parsed_objects:
                updates["detected_objects"] = parsed_objects

        image_relationships = corrections.get("image_relationships")
        if isinstance(image_relationships, list):
            parsed_relationships: list[ImageRelationship] = []
            for item in image_relationships:
                if isinstance(item, dict):
                    parsed_relationships.append(
                        ImageRelationship(
                            source_image_indices=[
                                int(value)
                                for value in list(item.get("source_image_indices", []) or [])
                            ],
                            relationship_type=str(item.get("relationship_type", "")).strip(),
                            description=str(item.get("description", "")).strip(),
                            shared_objects=[
                                str(value).strip()
                                for value in list(item.get("shared_objects", []) or [])
                                if str(value).strip()
                            ],
                            differences=[
                                str(value).strip()
                                for value in list(item.get("differences", []) or [])
                                if str(value).strip()
                            ],
                            generation_relevance=str(item.get("generation_relevance", "")).strip(),
                        )
                    )
            if parsed_relationships:
                updates["image_relationships"] = parsed_relationships

        return replace(profile, **updates) if updates else profile

    @staticmethod
    def sanitize_style_prompt(style_prompt: str | None, max_len: int = 300) -> str:
        """Keep free-form style input scoped and short."""
        if not style_prompt:
            return ""
        cleaned = " ".join(str(style_prompt).split())
        return cleaned[:max_len]

    def build_product_lock_prompt(
        self,
        profile: ProductProfile,
        corrections: dict[str, Any] | None = None,
        anchor_source_index: int = 0,
        anchor_image_path: str | None = None,
        anchor_mask_path: str | None = None,
        anchor_lock_mode: str = "reposeable",
        strict_pixel_lock: bool = False,
        product_identity_contract: dict[str, object] | None = None,
    ) -> str:
        """Generate a product-locking prompt from product understanding.

        This is the meta-prompt layer: it turns VLM product understanding into
        a reusable identity contract before any scene, platform, or user style
        prompt is applied.
        """
        profile = self.apply_corrections(profile, corrections)
        colors = self._join_prompt_items(
            f"{c.color_name} ({c.hex}, {c.region})"
            for c in profile.visual_features.dominant_colors
        )
        # Build precise hex color inventory for the model
        hex_inventory = self._join_prompt_items(
            f"exact hex {c.hex}: {c.color_name} on {c.region}"
            for c in profile.visual_features.dominant_colors
        ) if profile.visual_features.dominant_colors else "none recorded"
        materials = self._join_prompt_items(
            f"{m.type} ({m.region})" for m in profile.visual_features.materials
        )
        textures = self._join_prompt_items(
            f"{t.type} ({t.region})"
            for t in profile.visual_features.textures_and_patterns
        )
        features = self._join_prompt_items(
            profile.visual_features.shape_descriptors.distinctive_elements
        )
        logos = self._join_prompt_items(
            f"{l.content} ({l.position})"
            for l in profile.visual_features.logos_and_markings
        )
        silhouette = profile.visual_features.shape_descriptors.silhouette
        proportions = profile.visual_features.shape_descriptors.key_proportions
        # Quantitative size / proportion values
        size_hint = self._build_size_ratio_hint(profile) if hasattr(self, '_build_size_ratio_hint') else proportions
        type_lock = self._product_type_lock_prompt(profile)
        adaptive_lock = self._adaptive_product_lock_prompt(profile)
        anchor_lock_mode = (
            anchor_lock_mode if anchor_lock_mode in ("reposeable", "rigid") else "reposeable"
        )
        anchor_policy = (
            "Rigid anchor lock: keep the product in the exact locked mask placement; do not translate, rotate, resize, tilt, or change viewpoint."
            if anchor_lock_mode == "rigid"
            else "Reposeable identity lock: preserve the exact product identity; translate, scale, rotate, or mildly tilt only when the personalized prompt explicitly requests placement or angle changes."
        )

        return "\n".join(
            [
                "# META PROMPT: PRODUCT IDENTITY ANCHOR",
                "PRESERVATION RULE — the product region in the generated output must be",
                "a pixel-accurate, color-accurate, and structure-accurate copy of the",
                "reference product. The reference image is the single source of truth.",
                "",
                "# HOW TO FOLLOW THIS RULE",
                "1. Match every pixel inside the product mask to the reference product.",
                "2. Match the exact hex color of every region as listed in the inventory.",
                "3. Match the exact silhouette, edge contour, and part layout.",
                "4. Match the exact material finish, texture scale, and logo placement.",
                "5. Generate the scene, background, lighting, and props independently of the product.",
                "",
                "# PRODUCT COLOR INVENTORY (exact hex values)",
                hex_inventory,
                "",
                "Identity fingerprint:",
                f"- Category/subtype: {self._prompt_value(profile.product_type)} / {self._prompt_value(profile.sub_category)}",
                f"- Brand: {self._prompt_value(profile.brand_name, fallback='none visible')}",
                f"- Silhouette/proportions: {self._prompt_value(silhouette)}; {self._prompt_value(proportions)}",
                f"- Color regions: {self._prompt_value(colors)}",
                f"- Material finish: {self._prompt_value(materials)}",
                f"- Texture/pattern: {self._prompt_value(textures)}",
                f"- Logo/marking positions: {self._prompt_value(logos, fallback='none visible')}",
                f"- Distinctive parts: {self._prompt_value(features)}",
                f"- Size & proportions: {size_hint}",
                f"- Analysis confidence: {profile.confidence:.3f}",
                "",
                "Authoritative anchor:",
                f"- Anchor source image index: {int(anchor_source_index) + 1}",
                f"- Anchor lock mode: {anchor_lock_mode}",
                f"- Anchor policy: {anchor_policy}",
                "- Use only this anchor image as the product identity reference.",
                "- Other uploaded images are supporting references; do not merge products across images.",
                "",
                self._identity_contract_prompt(product_identity_contract),
                "",
                self._object_understanding_prompt(profile),
                "",
                type_lock,
                "",
                adaptive_lock,
                "",
                "Verification standard (the generated product will be compared to the reference):",
                f"- Structural similarity (SSIM) must exceed 0.95 — product shape must match exactly.",
                f"- Color difference (Delta E) must stay below 2.0 — product colors must match exactly.",
                f"- Semantic identity (DINOv2) must stay above 0.92 — the product instance must be recognized as identical.",
                f"- Pixel alteration must stay below 1% — product pixels must match exactly.",
                "",
                "Single-product rule:",
                f"- {self._product_instance_protocol_line(PromptIntentParser.parse(''))}",
                "",
                self._verification_target_text(anchor_lock_mode, strict_pixel_lock),
            ]
        )

    def build_grounded_scene_prompt(
        self,
        profile: ProductProfile,
        *,
        style_prompt: str = "",
        prompt_intent: PromptIntent | None = None,
        platform: PlatformSpec | None = None,
        product_identity_contract: dict[str, object] | None = None,
        corrections: dict[str, Any] | None = None,
    ) -> str:
        """Scene prompt + always-on, per-kind product identity lock.

        Because the pipeline no longer pastes the reference product back, the
        prompt carries half the identity burden. On top of the scene description
        it injects exact colours, materials, textures, silhouette, and verbatim
        logo/label text, plus per-kind emphasis and negative constraints, so the
        remote model has concrete preservation targets.
        """
        scene = self.build_scene_only_prompt(
            profile,
            style_prompt=style_prompt,
            prompt_intent=prompt_intent,
            platform=platform,
        )
        identity = self._build_identity_lock_block(
            profile, product_identity_contract, corrections
        )
        return f"{scene}\n\n{identity}" if identity else scene

    def _build_identity_lock_block(
        self,
        profile: ProductProfile | None,
        product_identity_contract: dict[str, object] | None,
        corrections: dict[str, Any] | None,
    ) -> str:
        if profile is not None:
            profile = self.apply_corrections(profile, corrections)
        vf = profile.visual_features if profile else None

        lines = [
            "# PRODUCT IDENTITY LOCK (preserve exactly)",
            "The product already on the canvas is the exact item to keep. Do NOT "
            "redraw, recolour, reshape, restyle, add, remove, or duplicate any "
            "product feature.",
        ]
        if vf and vf.dominant_colors:
            lines.append(
                "- Exact colours: "
                + self._join_prompt_items(
                    f"{c.hex} on {c.region}" for c in vf.dominant_colors
                )
                + ". Keep every region's hex unchanged."
            )
        if vf and vf.materials:
            lines.append(
                "- Materials: "
                + self._join_prompt_items(
                    f"{m.type} ({m.region})" for m in vf.materials
                )
                + "."
            )
        if vf and vf.textures_and_patterns:
            lines.append(
                "- Textures: "
                + self._join_prompt_items(
                    f"{t.type} ({t.region})" for t in vf.textures_and_patterns
                )
                + "."
            )
        if vf:
            lines.append(
                "- Silhouette: "
                + self._prompt_value(
                    vf.shape_descriptors.silhouette, fallback="as shown"
                )
                + "; proportions: "
                + self._prompt_value(
                    vf.shape_descriptors.key_proportions, fallback="as shown"
                )
                + "."
            )

        # Verbatim logo/label text — the thing the model most easily mangles.
        logo_texts: list[str] = []
        if vf and vf.logos_and_markings:
            logo_texts.extend(
                str(l.content).strip()
                for l in vf.logos_and_markings
                if str(getattr(l, "content", "")).strip()
            )
        if isinstance(product_identity_contract, dict):
            for t in product_identity_contract.get("logo_text_regions", []) or []:
                if isinstance(t, str) and t.strip():
                    logo_texts.append(t.strip())
        if logo_texts:
            joined = "; ".join(f'"{t}"' for t in dict.fromkeys(logo_texts))
            lines.append(
                f"- Text/labels read EXACTLY: {joined}. Reproduce them "
                "character-for-character; do not alter, translate, or restyle any text."
            )

        # Per-kind emphasis.
        kind_notes = {
            "transparent": "Preserve transparency, refraction, and reflections exactly; the product is see-through.",
            "text_logo": "This is a text/logo product — text fidelity is the top priority; keep every glyph identical.",
            "set": "This is a SET/kit — keep the exact same item count and arrangement; do not add, drop, or merge items.",
            "layered": "Preserve every part and its layout/topology; do not rearrange or omit parts.",
            "fuzzy": "Preserve soft fuzzy edges and fibre texture; do not harden or smooth the outline.",
            "rigid": "Preserve the rigid silhouette, edges, and highlights.",
        }
        kinds = []
        if isinstance(product_identity_contract, dict):
            kinds = [str(k) for k in (product_identity_contract.get("product_kinds") or [])]
        for k in dict.fromkeys(kinds):
            if k in kind_notes:
                lines.append(f"- {kind_notes[k]}")

        lines.append(
            "- Negative: no altered text, no changed colours, no extra/duplicate/"
            "missing product parts, no restyling of the product."
        )
        # Only meaningful if we injected at least one concrete attribute line.
        return "\n".join(lines) if len(lines) > 3 else ""

    def build_verification_feedback_prompt(
        self,
        verification: VerificationResult | None,
        profile: ProductProfile | None = None,
        corrections: dict[str, Any] | None = None,
        repair_revision: int = 1,
    ) -> str:
        """Turn failed verification metrics into precise, attribute-driven repair instructions.

        Instead of generic "fix color / fix geometry" messages, this builds exact
        attribute descriptions from the VLM analysis so the model has concrete targets.
        Delta E failure → list exact hex colors. SSIM failure → describe silhouette
        with precision. DINO failure → list materials/textures/logos.
        """
        if verification is None:
            return ""

        if profile is not None:
            profile = self.apply_corrections(profile, corrections)

        metric_map = {metric.name: metric for metric in verification.metrics}
        feedback: list[str] = []

        # Collect all exactly-failed dimensions
        failed_dims: list[str] = []
        for name, label in [("delta_e", "color"), ("ssim", "structure"), ("dino_similarity", "identity")]:
            m = metric_map.get(name)
            if m is not None and not m.passed:
                failed_dims.append(label)

        # Build precise attribute descriptions
        if "color" in failed_dims:
            hex_parts = self._join_prompt_items(
                f"{c.hex} on {c.region}"
                for c in profile.visual_features.dominant_colors
            ) if profile else ""
            feedback.append(
                f"COLOR RESTORE: Product colors are {hex_parts or 'as shown in reference'}. "
                "Every region must match its exact hex color. Do not shift hue, "
                "saturation, or brightness. Scene lighting must not bleed into product colors."
            )

        if "structure" in failed_dims:
            feedback.append(
                f"SILHOUETTE LOCK: Product silhouette is {self._prompt_value(profile.visual_features.shape_descriptors.silhouette, fallback='as shown in reference') if profile else 'as shown in reference'}. "
                f"Proportions: {self._prompt_value(profile.visual_features.shape_descriptors.key_proportions, fallback='as shown in reference') if profile else 'as shown in reference'}. "
                f"Parts: {self._join_prompt_items(profile.visual_features.shape_descriptors.distinctive_elements) if profile else 'as shown in reference'}. "
                "Preserve exact edge contour and part layout."
            )

        if "identity" in failed_dims:
            mat_text = self._join_prompt_items(
                f"{m.type} ({m.region})" for m in profile.visual_features.materials
            ) if profile else "as shown in reference"
            tex_text = self._join_prompt_items(
                f"{t.type} ({t.region})" for t in profile.visual_features.textures_and_patterns
            ) if profile else "as shown in reference"
            logo_text = self._join_prompt_items(
                f"{l.content} ({l.position})" for l in profile.visual_features.logos_and_markings
            ) if profile else "as shown in reference"
            feedback.append(
                f"IDENTITY RESTORE: Materials: {mat_text}. "
                f"Textures: {tex_text}. "
                f"Logos/Markings: {logo_text}. "
                "Keep the exact same physical product instance; do not substitute, "
                "redesign, or invent product features."
            )

        if not feedback:
            return ""

        conv_val = 0
        if verification.confidence_score < 1.0:
            conv_val = int(round((verification.confidence_score + 0.05) * 100))

        lines = [
            "# TARGETED PRODUCT FIX",
            f"Repair revision {repair_revision}: the previous output scored {verification.confidence_score:.3f}",
            f"(threshold {verification.confidence_threshold:.3f}). The product needs to reach {conv_val}% convergence.",
            "Fix the following exact dimensions before generating the scene:",
        ]
        lines.extend(f"- {item}" for item in feedback)
        return "\n".join(lines)

    @staticmethod
    def build_scene_only_prompt(
        profile: ProductProfile,
        *,
        style_prompt: str = "",
        prompt_intent: PromptIntent | None = None,
        platform: PlatformSpec | None = None,
    ) -> str:
        """Build a scene-only prompt for background generation.

        Scheme A: product identity is guaranteed by local compositing.
        Mouxihub only needs to generate a realistic scene/background that
        will surround the composited product. No product preservation
        instructions — the model is free to paint the scene.

        The prompt describes:
        1. Scene context from the user's style prompt
        2. Resolution / composition constraints
        3. Negative constraints (no watermarks, UI, etc.)
        4. Quality constraints (natural lighting, realistic textures)
        """
        from backend.services.prompt_intent import PromptIntentParser

        intent = prompt_intent or PromptIntentParser.parse(style_prompt)
        profile = PromptBuilder.apply_corrections(profile, None)

        scene_desc = style_prompt.strip() or (
            "Create a natural, commercially usable product scene with "
            "suitable lighting, context, and composition."
        )

        resolution = platform.resolution if platform else "1024x1024"
        ratio = platform.aspect_ratio if platform else "1:1"

        # Extract subjects/actions from intent for scene guidance
        subjects_text = ", ".join(intent.subjects) if intent.subjects else ""
        actions_text = ", ".join(intent.actions) if intent.actions else ""
        setting_text = intent.setting or ""
        intent_context = ""
        if subjects_text or actions_text or setting_text:
            parts = []
            if subjects_text:
                parts.append(f"Include: {subjects_text}")
            if actions_text:
                parts.append(f"Action: {actions_text}")
            if setting_text:
                parts.append(f"Setting: {setting_text}")
            intent_context = ". ".join(parts) + "."

        return "\n".join(
            [
                "# SCENE GENERATION",
                "Generate a realistic, prompt-faithful commercial product scene. The "
                "real product is already present on the canvas — build a scene that "
                "plausibly hosts it (surface, contact, lighting, perspective) while "
                "keeping the product itself completely unchanged.",
                "",
                "# SCENE DESCRIPTION",
                scene_desc,
                intent_context,
                "",
                "# CONTEXT",
                f"The product is a {profile.product_type}"
                + (f" / {profile.sub_category}" if profile.sub_category else "")
                + ". Use this only to understand what kind of environment, "
                "lighting, and props would be appropriate.",
                "",
                "# COMPOSITION",
                f"- Output resolution: {resolution}",
                f"- Aspect ratio: {ratio}",
                "- Generate a complete scene — fill the entire image area naturally",
                "- Lighting: natural and consistent across the scene",
                "- Shadows: ambient occlusion, contact shadows where objects meet surfaces",
                "- Perspective: consistent throughout the scene",
                "- Colors: harmonious palette that would complement the product",
                "",
                "# NEGATIVE CONSTRAINTS",
                "- No watermarks, text overlays, UI elements, or captions",
                "- No comparison grids, collages, or multi-panel layouts",
                "- No blank/white void areas — fill the entire background",
                "- No duplicate or floating objects",
                "- ugly, low quality, blurry, harsh lighting, overexposed",
                "- busy background with distracting elements",
            ]
        )
        """Turn failed verification metrics into precise, attribute-driven repair instructions.

        Instead of generic "fix color / fix geometry" messages, this builds exact
        attribute descriptions from the VLM analysis so the model has concrete targets.
        Delta E failure → list exact hex colors. SSIM failure → describe silhouette
        with precision. DINO failure → list materials/textures/logos.
        """
        if verification is None:
            return ""

        if profile is not None:
            profile = self.apply_corrections(profile, corrections)

        metric_map = {metric.name: metric for metric in verification.metrics}
        feedback: list[str] = []

        # Collect all exactly-failed dimensions
        failed_dims: list[str] = []
        for name, label in [("delta_e", "color"), ("ssim", "structure"), ("dino_similarity", "identity")]:
            m = metric_map.get(name)
            if m is not None and not m.passed:
                failed_dims.append(label)

        # Build precise attribute descriptions
        if "color" in failed_dims:
            hex_parts = self._join_prompt_items(
                f"{c.hex} on {c.region}"
                for c in profile.visual_features.dominant_colors
            ) if profile else ""
            feedback.append(
                f"COLOR RESTORE: Product colors are {hex_parts or 'as shown in reference'}. "
                "Every region must match its exact hex color. Do not shift hue, "
                "saturation, or brightness. Scene lighting must not bleed into product colors."
            )

        if "structure" in failed_dims:
            feedback.append(
                f"SILHOUETTE LOCK: Product silhouette is {self._prompt_value(profile.visual_features.shape_descriptors.silhouette, fallback='as shown in reference') if profile else 'as shown in reference'}. "
                f"Proportions: {self._prompt_value(profile.visual_features.shape_descriptors.key_proportions, fallback='as shown in reference') if profile else 'as shown in reference'}. "
                f"Parts: {self._join_prompt_items(profile.visual_features.shape_descriptors.distinctive_elements) if profile else 'as shown in reference'}. "
                "Preserve exact edge contour and part layout."
            )

        if "identity" in failed_dims:
            mat_text = self._join_prompt_items(
                f"{m.type} ({m.region})" for m in profile.visual_features.materials
            ) if profile else "as shown in reference"
            tex_text = self._join_prompt_items(
                f"{t.type} ({t.region})" for t in profile.visual_features.textures_and_patterns
            ) if profile else "as shown in reference"
            logo_text = self._join_prompt_items(
                f"{l.content} ({l.position})" for l in profile.visual_features.logos_and_markings
            ) if profile else "as shown in reference"
            feedback.append(
                f"IDENTITY RESTORE: Materials: {mat_text}. "
                f"Textures: {tex_text}. "
                f"Logos/Markings: {logo_text}. "
                "Keep the exact same physical product instance; do not substitute, "
                "redesign, or invent product features."
            )

        if not feedback:
            return ""

        conv_val = 0
        if verification.confidence_score < 1.0:
            conv_val = int(round((verification.confidence_score + 0.05) * 100))

        lines = [
            "# TARGETED PRODUCT FIX",
            f"Repair revision {repair_revision}: the previous output scored {verification.confidence_score:.3f}",
            f"(threshold {verification.confidence_threshold:.3f}). The product needs to reach {conv_val}% convergence.",
            "Fix the following exact dimensions before generating the scene:",
        ]
        lines.extend(f"- {item}" for item in feedback)
        return "\n".join(lines)

    @staticmethod
    def append_verification_feedback(prompt: str, feedback_prompt: str) -> str:
        """Append a verifier-driven prompt patch without changing base assembly."""
        if not feedback_prompt:
            return prompt
        return f"{prompt}\n\n{feedback_prompt}"

    @staticmethod
    def _join_prompt_items(items: Any) -> str:
        cleaned = [str(item).strip() for item in items if str(item).strip()]
        return ", ".join(cleaned)

    @staticmethod
    def _prompt_value(value: Any, fallback: str = "unknown") -> str:
        text = str(value or "").strip()
        return text if text else fallback

    def build_user_prompt_intent_prompt(self, prompt_intent: PromptIntent) -> str:
        """Render parsed free-form prompt intent as generation constraints."""
        lines = [
            "# USER PROMPT INTENT",
            f"Original free prompt: {self._prompt_value(prompt_intent.raw_prompt, fallback='none')}",
        ]
        lines.extend(self._prompt_intent_lines(prompt_intent))
        lines.extend(
            [
                "Intent constraints:",
                "- The final image must visibly satisfy all required subjects, actions, setting, and composition from the user prompt.",
                "- If people, babies, hands, pets, or actions are requested, show them clearly in the scene outside the immutable product mask.",
                "- If product interaction is requested, the person, hand, body posture, or scene action must naturally interact with the locked product placement.",
                "- If the requested action requires using one component from a product set, the scene may show that single existing component being held or used as an interaction prop while the locked reference product remains pixel-preserved.",
                "- Forbidden items from the user prompt must not appear.",
            ]
        )
        lines.extend(self._specific_action_constraint_lines(prompt_intent))
        return "\n".join(lines)

    def _prompt_intent_lines(self, prompt_intent: PromptIntent) -> list[str]:
        return [
            f"Required subjects: {self._prompt_list(prompt_intent.subjects)}",
            f"Required actions: {self._prompt_list(prompt_intent.actions)}",
            f"Setting: {self._prompt_value(prompt_intent.setting, fallback='not specified')}",
            f"Composition: {self._prompt_value(prompt_intent.composition, fallback='not specified')}",
            f"Style: {self._prompt_value(prompt_intent.style, fallback='not specified')}",
            f"Forbidden: {self._prompt_list(prompt_intent.forbidden, fallback='none')}",
            f"Scene requirements: {self._prompt_list(prompt_intent.scene_requirements, fallback='not specified')}",
            f"Product multiplicity allowed: {str(prompt_intent.allows_product_multiplicity).lower()}",
            f"Product interaction required: {str(prompt_intent.product_interaction).lower()}",
            f"People required: {str(prompt_intent.needs_people).lower()}",
        ]

    @staticmethod
    def _specific_action_constraint_lines(prompt_intent: PromptIntent) -> list[str]:
        if "Trimming nails" not in prompt_intent.actions:
            return []
        return [
            "Nail-trimming action requirement: show a close, readable action where the mother is holding a nail clipper between her fingers and positioning the clipper jaws at the baby's fingernail or toenail.",
            "The baby's small hand or foot and nail must be visible at the point of contact; the scene must not merely show nail tools displayed on a table.",
            "The held nail clipper should visually match an existing clipper component from the uploaded manicure set; do not introduce a second full manicure kit.",
        ]

    @staticmethod
    def _product_instance_protocol_line(prompt_intent: PromptIntent) -> str:
        if prompt_intent.allows_product_multiplicity:
            return (
                "4. The output may contain multiple same-product instances only because "
                "the user explicitly requested a capacity, shelf, row, pair, or full-cabinet "
                "storage scene. Each visible product instance must look like the locked "
                "reference product; do not create alternate designs or unrelated product-like props."
            )
        return (
            "4. The output may contain exactly one product instance: the locked source product. "
            "The background must not contain duplicate products, alternate views, packaging, "
            "accessories, loose parts, product reflections, product-like props, or hallucinated product details."
        )

    @staticmethod
    def _contract_allows_repeated_instances(
        product_identity_contract: dict[str, object] | None,
    ) -> bool:
        if not isinstance(product_identity_contract, dict):
            return False
        return bool(product_identity_contract.get("allows_repeated_instances"))

    def _contract_product_instance_protocol_line(
        self,
        prompt_intent: PromptIntent,
        product_identity_contract: dict[str, object] | None,
    ) -> str:
        if (
            prompt_intent.allows_product_multiplicity
            and self._contract_allows_repeated_instances(product_identity_contract)
        ):
            return self._product_instance_protocol_line(prompt_intent)
        if prompt_intent.allows_product_multiplicity:
            return (
                "4. The user prompt contains capacity, shelf, row, or multi-item language, "
                "but the adaptive product identity contract does not authorize repeated "
                "copies of the uploaded product. Treat repeated items as scene props only "
                "when they are not the locked product, and keep exactly one locked product instance."
            )
        return self._product_instance_protocol_line(prompt_intent)

    @staticmethod
    def _anchor_lock_policy_line(anchor_lock_mode: str) -> str:
        if anchor_lock_mode == "rigid":
            return (
                "- Rigid anchor lock: keep the product in the exact locked placement. "
                "Do not translate, rotate, resize, tilt, or change viewpoint even if the "
                "personalized prompt implies movement; satisfy the scene by changing only "
                "the background, props, lighting, and people around the fixed product."
            )
        return (
            "- The product may be translated, scaled, rotated, or mildly tilted only when "
            "the personalized prompt requests placement or angle changes. The local verifier "
            "re-aligns the candidate to the anchor before scoring identity, so pose drift is "
            "acceptable only within the geometric policy (scale 0.7-1.3, rotation within 30 degrees, no mirror)."
        )

    @staticmethod
    def _verification_target_text(
        anchor_lock_mode: str,
        strict_pixel_lock: bool = False,
    ) -> str:
        if strict_pixel_lock or anchor_lock_mode == "rigid":
            return "\n".join([
                "Verification target (strict pixel lock):",
                "- Product-mask pixels MUST be pixel-level identical to the reference product.",
                "- SSIM > 0.98, delta-E < 1.5, DINOv2 > 0.95.",
                "- Pixel-altered-ratio must stay below 0.5%.",
            ])
        return "\n".join([
            "Verification target (identity lock):",
            "- The generated product must visually match the reference product.",
            "- SSIM > 0.95 (structural similarity).",
            "- Delta-E < 2.0 (color similarity).",
            "- DINOv2 > 0.92 (semantic identity similarity).",
            "- Pixel-altered-ratio must stay below 1.0%.",
            "- Geometric realignment is allowed (scale 0.7-1.3, rotation +/-30deg).",
        ])

    @staticmethod
    def _identity_contract_prompt(
        product_identity_contract: dict[str, object] | None,
    ) -> str:
        if not isinstance(product_identity_contract, dict) or not product_identity_contract:
            return "# ADAPTIVE PRODUCT IDENTITY CONTRACT\n- Contract unavailable; preserve all observed product pixels, mask contour, materials, colors, texture, logos, parts, and component count."

        def list_value(key: str, fallback: str = "none") -> str:
            value = product_identity_contract.get(key)
            if isinstance(value, list):
                items = [str(item).strip() for item in value if str(item).strip()]
                return ", ".join(items) if items else fallback
            return fallback

        instances = product_identity_contract.get("instances")
        instance_lines: list[str] = []
        if isinstance(instances, list):
            for item in instances[:12]:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or item.get("id") or "instance").strip()
                role = str(item.get("role") or "unknown").strip()
                category = str(item.get("category") or "").strip()
                preserve = item.get("must_preserve")
                preserve_text = (
                    ", ".join(str(v) for v in preserve)
                    if isinstance(preserve, list)
                    else "identity"
                )
                instance_lines.append(
                    f"- {name} [{role}; {category}] preserve: {preserve_text}"
                )
        if not instance_lines:
            instance_lines.append("- primary product [lock_primary_product] preserve: identity")

        repeated = str(
            bool(product_identity_contract.get("allows_repeated_instances"))
        ).lower()
        manual = str(
            bool(product_identity_contract.get("requires_manual_confirmation"))
        ).lower()
        reasons = list_value("manual_confirmation_reasons", fallback="none")

        return "\n".join(
            [
                "# ADAPTIVE PRODUCT IDENTITY CONTRACT",
                f"- Product kinds: {list_value('product_kinds')}",
                f"- Inventory policy: {product_identity_contract.get('inventory_policy', 'single_primary_product')}",
                f"- Repeated locked product instances allowed: {repeated}",
                f"- Contract confidence: {float(product_identity_contract.get('confidence', 0.0) or 0.0):.3f}",
                f"- Requires manual confirmation: {manual}; reasons: {reasons}",
                f"- Must preserve: {list_value('must_preserve')}",
                f"- Part names: {list_value('part_names')}",
                f"- Materials: {list_value('material_names')}",
                f"- Textures: {list_value('texture_names')}",
                f"- Text/logo regions: {list_value('logo_text_regions')}",
                f"- Verification gates: {list_value('verification_gates')}",
                "- Instances:",
                *instance_lines,
            ]
        )

    @staticmethod
    def _product_lock_reassertion_line(prompt_intent: PromptIntent) -> str:
        if prompt_intent.allows_product_multiplicity:
            return (
                "The product identity lock remains higher priority than this scene/style context. "
                "Preserve the reference product inside the product mask exactly. Because the user "
                "requested a storage-capacity scene, additional visible product instances may appear "
                "only as identical copies of the locked product design, arranged in shelves/rows/cabinet levels."
            )
        return (
            "The product identity lock remains higher priority than this scene/style context. "
            "Preserve the reference product inside the product mask exactly, and keep all background "
            "pixels free of extra product instances or invented product parts."
        )

    @staticmethod
    def _prompt_list(items: list[str], fallback: str = "not specified") -> str:
        return ", ".join(items) if items else fallback

    def _product_type_lock_prompt(self, profile: ProductProfile) -> str:
        lines = [
            "# PRODUCT-TYPE LOCK",
            f"Lock family: {self._product_lock_family(profile)}",
        ]
        lines.extend(f"- {item}" for item in self._product_type_lock_lines(profile))
        return "\n".join(lines)

    def _adaptive_product_lock_prompt(self, profile: ProductProfile) -> str:
        lines = [
            "# ADAPTIVE PRODUCT LOCK CONTRACT",
            "This contract is generated from the observed product features.",
            "Every trait below must appear in the generated product exactly as described.",
        ]
        lines.extend(f"- {item}" for item in self._adaptive_product_lock_lines(profile))
        lines.extend(
            [
                "Preservation rules:",
                "- Unusual geometry, rare materials, irregular textures, tiny markings, asymmetry,",
                "  transparent parts, straps, seams, joints, ports, or detachable pieces must be",
                "  preserved exactly as they appear in the reference.",
                "- Scene, background, and context are generated around the product.",
                "- The product itself is never altered to fit the scene.",
                "",
                "# POSITIVE PRESERVATION RULES",
                "These replace the old negative prompt for product identity:",
                "- MUST preserve exact product shape without warping, stretching, squashing, or distortion.",
                "- MUST preserve exact product colours without shift, bleeding, or desaturation.",
                "- MUST preserve exact product textures without blurring, smoothing, or alteration.",
                "- MUST preserve exact product patterns without scale change or repetition change.",
                "- MUST preserve all logos and markings without moving, rewriting, or omitting them.",
                "- MUST preserve product component count without adding, removing, or duplicating parts.",
                "- MUST keep the product distinct from background without merging edges into the scene.",
            ]
        )
        return "\n".join(lines)

    def _object_understanding_prompt(self, profile: ProductProfile) -> str:
        lines = ["# META PROMPT: OBJECT AND MULTI-IMAGE UNDERSTANDING"]

        if profile.image_summaries:
            lines.append("Per-image content summaries:")
            for summary in profile.image_summaries[:8]:
                bits = [
                    f"image {summary.source_image_index}",
                    self._prompt_value(summary.primary_product_view, fallback="view unknown"),
                    self._prompt_value(summary.background_context, fallback="context unknown"),
                    self._prompt_value(summary.summary),
                ]
                lines.append(f"- {' | '.join(bits)}")

        if profile.detected_objects:
            lines.append("Detected object inventory and generation roles:")
            for obj in profile.detected_objects[:24]:
                attrs = self._prompt_list(obj.attributes, fallback="no attributes")
                lines.append(
                    "- "
                    f"image {obj.source_image_index}: {self._prompt_value(obj.name)} "
                    f"[{self._prompt_value(obj.category)}; role={self._prompt_value(obj.role)}; "
                    f"confidence={obj.confidence:.2f}] "
                    f"at {self._prompt_value(obj.location, fallback='unknown location')} - "
                    f"{self._prompt_value(obj.description)}; attributes: {attrs}."
                )

        if profile.image_relationships:
            lines.append("Relationships across uploaded images:")
            for rel in profile.image_relationships[:12]:
                indices = self._prompt_list(
                    [str(index) for index in rel.source_image_indices],
                    fallback="unspecified images",
                )
                lines.append(
                    "- "
                    f"images {indices}: {self._prompt_value(rel.relationship_type)} - "
                    f"{self._prompt_value(rel.description)} "
                    f"Shared: {self._prompt_list(rel.shared_objects, fallback='none')}. "
                    f"Differences: {self._prompt_list(rel.differences, fallback='none')}. "
                    f"Generation relevance: {self._prompt_value(rel.generation_relevance)}."
                )

        lines.extend(
            [
                "Object-role rules:",
                "- Objects marked lock_primary_product define the exact product identity and must be pixel-locked with the primary product mask.",
                "- Objects marked preserve_if_present may remain only if they are part of the uploaded product set; do not hallucinate additional copies.",
                "- Objects marked editable_scene_context are scene context and may be changed by user prompt edits without changing the locked product.",
                "- Objects marked exclude_from_generation or reference_only must not be generated as extra product-like objects in the background.",
                "- Multi-image relationships are evidence for identity, views, parts, packaging, accessories, and scale; they must not cause duplicate product instances unless the relationship explicitly says the uploaded product set contains multiple products.",
            ]
        )
        return "\n".join(lines)

    def _adaptive_product_lock_lines(
        self,
        profile: ProductProfile,
        verification: VerificationResult | None = None,
    ) -> list[str]:
        vf = profile.visual_features
        lines: list[str] = []
        metric_map = {metric.name: metric for metric in verification.metrics} if verification else {}
        emphasize_color = self._metric_failed(metric_map, "delta_e")
        emphasize_geometry = self._metric_failed(metric_map, "ssim") or self._metric_failed(
            metric_map,
            "dino_similarity",
        )
        emphasize_pixel = self._metric_failed(metric_map, "pixel_altered_ratio")

        colors = [
            f"{c.region}: {c.color_name} {c.hex}".strip()
            for c in vf.dominant_colors
            if c.color_name or c.hex or c.region
        ]
        if colors:
            prefix = "Color repair priority" if emphasize_color else "Observed color-region map"
            lines.append(
                f"{prefix}: preserve {self._prompt_list(colors)} without hue shift, saturation drift, or boundary bleeding."
            )

        materials = [
            self._material_lock_text(material)
            for material in vf.materials
            if material.type or material.region or material.properties
        ]
        if materials:
            lines.append(
                f"Observed material map: preserve {self._prompt_list(materials)} and keep each finish response tied to its original region."
            )

        textures = [
            self._texture_lock_text(texture)
            for texture in vf.textures_and_patterns
            if texture.type or texture.region or texture.description
        ]
        if textures:
            lines.append(
                f"Observed texture/pattern map: preserve {self._prompt_list(textures)} without blur, scale change, smoothing, or invented repeats."
            )

        shape = vf.shape_descriptors
        shape_parts = [
            self._prompt_value(shape.silhouette, fallback=""),
            self._prompt_value(shape.key_proportions, fallback=""),
        ]
        shape_parts.extend(shape.distinctive_elements)
        shape_text = self._join_prompt_items(shape_parts)
        if shape_text:
            prefix = "Geometry repair priority" if emphasize_geometry else "Observed geometry fingerprint"
            lines.append(
                f"{prefix}: preserve silhouette, edge contour, proportions, part spacing, and distinctive elements exactly: {shape_text}."
            )

        logos = [
            self._logo_lock_text(logo)
            for logo in vf.logos_and_markings
            if logo.content or logo.position or logo.type or logo.size
        ]
        if logos:
            lines.append(
                f"Observed markings/logos: preserve {self._prompt_list(logos)}; do not rewrite, move, blur, omit, or invent markings."
            )

        if emphasize_pixel:
            lines.append(
                "Pixel repair priority: keep the entire product-mask region reference-identical; do not repaint, soften, relight, inpaint, or synthesize details inside the mask."
            )

        preserve_flags = self._must_preserve_lines(profile)
        if preserve_flags:
            lines.append(
                f"Must-preserve flags from analysis: {self._prompt_list(preserve_flags)}."
            )

        if not lines:
            lines.append(
                "Observed profile is sparse: treat the uploaded product pixels, mask contour, and reference image as the authoritative identity source; do not infer a cleaner or more common product."
            )

        return lines

    def _product_type_lock_lines(self, profile: ProductProfile) -> list[str]:
        product_text = " ".join(
            [
                profile.product_type or "",
                profile.sub_category or "",
                profile.brand_name or "",
            ]
        ).lower()
        for _family, keywords, rules in self.PRODUCT_TYPE_LOCK_RULES:
            if any(keyword.lower() in product_text for keyword in keywords):
                return list(rules)
        return [
            "Preserve exact outer contour, internal part layout, scale relationships, color-region boundaries, material response, texture, pattern, logo placement, and visible markings.",
            "Do not add, remove, duplicate, crop, recolor, relabel, simplify, restyle, or replace any product component.",
            "When the scene requires hands, people, props, or motion, compose those elements around the locked product instead of regenerating or reshaping the product.",
        ]

    def _product_lock_family(self, profile: ProductProfile) -> str:
        product_text = " ".join(
            [
                profile.product_type or "",
                profile.sub_category or "",
                profile.brand_name or "",
            ]
        ).lower()
        for family, keywords, _rules in self.PRODUCT_TYPE_LOCK_RULES:
            if any(keyword.lower() in product_text for keyword in keywords):
                return family
        return "generic product"

    @staticmethod
    def _metric_failed(metric_map: dict[str, Any], name: str) -> bool:
        metric = metric_map.get(name)
        return bool(metric is not None and not metric.passed)

    def _material_lock_text(self, material: Any) -> str:
        properties = self._prompt_list(list(material.properties), fallback="")
        bits = [material.region, material.type, properties]
        return " ".join(bit for bit in bits if bit).strip()

    def _texture_lock_text(self, texture: Any) -> str:
        bits = [texture.region, texture.type, texture.description]
        return " ".join(bit for bit in bits if bit).strip()

    def _logo_lock_text(self, logo: Any) -> str:
        bits = [logo.content, logo.position, logo.size, logo.type]
        return " ".join(bit for bit in bits if bit).strip()

    @staticmethod
    def _must_preserve_lines(profile: ProductProfile) -> list[str]:
        preserve = profile.must_preserve
        flags = {
            "colors": preserve.colors,
            "shape": preserve.shape,
            "textures": preserve.textures,
            "patterns": preserve.patterns,
            "logos": preserve.logos,
            "materials": preserve.materials,
            "proportions": preserve.proportions,
        }
        return [name for name, enabled in flags.items() if enabled]

    def assemble(
        self,
        template_type: str,
        profile: ProductProfile,
        scene: SceneTemplate | None = None,
        platform: PlatformSpec | None = None,
        corrections: dict[str, Any] | None = None,
        style_prompt: str = "",
        strategy: str = "",
        prompt_intent: PromptIntent | None = None,
    ) -> str:
        """Assemble a complete prompt string.

        Args:
            template_type: "scene", "white_bg", or "lifestyle".
            profile: Analyzed product profile from VLM.
            scene: Selected scene template (optional for white_bg).
            platform: Selected platform spec (optional).

        Returns:
            Fully populated prompt string.
        """
        profile = self.apply_corrections(profile, corrections)
        style_prompt = self.sanitize_style_prompt(style_prompt)
        prompt_intent = prompt_intent or PromptIntentParser.parse(style_prompt)
        template = _load_template(template_type)
        product_lock_prompt = self.build_product_lock_prompt(profile)

        # Build placeholders
        colors = ", ".join(
            f"{c.color_name} ({c.hex})" for c in profile.visual_features.dominant_colors
        )
        materials = ", ".join(
            f"{m.type} ({m.region})" for m in profile.visual_features.materials
        )
        textures = ", ".join(
            f"{t.type} ({t.region})" for t in profile.visual_features.textures_and_patterns
        )
        features = ", ".join(
            profile.visual_features.shape_descriptors.distinctive_elements
        )
        logos = ", ".join(
            f"{l.content} ({l.position})" for l in profile.visual_features.logos_and_markings
        )

        # Layer 2: Product description
        layer2 = template["layer2_description"]
        layer2 = layer2.replace("{{product_type}}", profile.product_type)
        layer2 = layer2.replace("{{colors}}", colors or "unknown")
        layer2 = layer2.replace("{{materials}}", materials or "unknown")
        layer2 = layer2.replace("{{textures}}", textures or "unknown")
        layer2 = layer2.replace("{{features}}", features or "unknown")
        layer2 = layer2.replace("{{logos}}", logos or "none visible")

        # Layer 3: Scene context
        layer3 = template["layer3_scene"]
        if scene:
            layer3 = f"Scene: {scene.name}\nBackground: {scene.background_description}\nMood: {scene.mood_keywords}\nLighting: {scene.suitable_lighting}\nComposition: {scene.suitable_composition}"
        if template_type == "white_bg":
            layer3 = template["layer3_scene"]
        elif style_prompt:
            layer3 = (
                f"{layer3}\n"
                f"{self.build_user_prompt_intent_prompt(prompt_intent)}\n"
                "Scene changes are limited to background, atmosphere, lighting, camera, "
                "props, people, composition, and action — product identity is locked."
            )
        if strategy in (
            "scene_composite",
            "lifestyle_composite",
            "strict_diffusion_pixel_lock",
        ):
            interaction_clause = ""
            if prompt_intent.product_interaction:
                interaction_clause = (
                    " If the product is a set with detachable tools or parts and the user "
                    "asks for an active use scene, one matching existing component may appear "
                    "in a person's hand as the used tool; this is not an extra product set."
                )
            multiplicity_clause = ""
            if prompt_intent.allows_product_multiplicity:
                multiplicity_clause = (
                    " The user prompt explicitly requests a capacity/storage arrangement, "
                    "so multiple same-product instances may appear as identical copies of "
                    "the locked product to fill shelves, rows, or cabinet levels; do not "
                    "collapse the scene into a single studio product shot."
                )
            layer3 = (
                f"{layer3}\n"
                "Generate the complete requested scene around the locked reference product "
                "placement. If the user prompt asks for people, babies, hands, feeding, "
                "holding, using, or any other action, those subjects and actions must be "
                "clearly visible and must occur around the product. Preserve the product "
                "identity pixels in the generated candidate; do not "
                "invent, repaint, duplicate, or alter the product. Do not place product-like "
                "objects, alternate product views, packaging, accessories, loose parts, "
                "reflections, labels, or extra silhouettes anywhere in the scene. Satisfy "
                "every parsed user prompt subject, action, setting, composition, and forbidden "
                "constraint unless it directly conflicts with the immutable reference product; "
                "do not drop people or actions to protect product identity."
                f"{interaction_clause}"
                f"{multiplicity_clause}"
            )
        if strategy == "strict_diffusion_pixel_lock":
            layer3 = (
                f"{layer3}\n"
                "Strict diffusion mode is enabled: during every denoising step, the product "
                "mask latent is restored from the source product latent. The prompt must only "
                "guide non-product pixels. Generate the new scene around the fixed product "
                "with natural contact shadow, ambient occlusion, perspective-consistent support "
                "surface, coherent light direction, and no visible pasted-edge effect."
            )

        # Layer 4: Technical
        layer4 = template["layer4_technical"]
        if platform:
            layer4 = layer4.replace("{{resolution}}", platform.resolution)
            layer4 = layer4.replace("{{ratio}}", platform.aspect_ratio)
            layer4 = layer4.replace(
                "{{product_pct}}", str(platform.product_size_percent)
            )
        else:
            layer4 = layer4.replace("{{resolution}}", "1024×1024")
            layer4 = layer4.replace("{{ratio}}", "1:1")
            layer4 = layer4.replace("{{product_pct}}", "80")

        if strategy == "strict_diffusion_pixel_lock":
            identity_anchor_lines = [
                "## Product Region — ABSOLUTELY IMMUTABLE:",
                "- Shape/silhouette -> EXACT match to reference [Enforced by: Canny Edge ControlNet, weight=1.0]",
                "- Colors (all regions) -> EXACT match to reference [Enforced by: IP-Adapter, weight=1.0, ColorPreserve=ON]",
                "- Textures and patterns -> EXACT match to reference [Enforced by: IP-Adapter Texture Module + Tile ControlNet]",
                "- Logos and markings -> EXACT match to reference [Enforced by: Reference-Only ControlNet]",
                "- Material appearance -> EXACT match to reference [Enforced by: Material Reference Map]",
                "- Proportions -> EXACT match to reference [Enforced by: Depth ControlNet + Pose ControlNet]",
                "",
                "Masked generation protocol:",
                "1. Background/scene pixels may be generated.",
                "2. Product-mask pixels must remain locked from the uploaded source product layer in the returned image; no local paste-back will repair them.",
                "3. Boundary blending may occur only outside the immutable product mask.",
                self._product_instance_protocol_line(prompt_intent),
                "5. If verification fails SSIM/deltaE/LPIPS/DINOv2 thresholds, the generation is invalid.",
                "VIOLATION OF ANY OF THESE = GENERATION FAILED.",
            ]
        else:
            identity_anchor_lines = [
                "## Product Region — ABSOLUTELY IMMUTABLE:",
                "- The meta prompt, uploaded reference image, product mask, product cutout layer, control maps, material maps, part relations, and identity embedding are sent as grounding assets when the image API accepts them.",
                "- The returned edit image itself must preserve the uploaded source product pixels and product identity; local verification will reject product drift instead of repairing it.",
                "- The model should generate the requested scene around the locked product placement and leave the product identity unchanged.",
                "",
                "Composite generation protocol:",
                "1. Background/scene pixels may be generated.",
                "2. Product-mask pixels in the returned image must match the uploaded source product layer.",
                "3. Boundary blending may occur only outside the immutable product mask.",
                self._product_instance_protocol_line(prompt_intent),
                "5. If verification fails SSIM/deltaE/LPIPS/DINOv2 thresholds, the generation is invalid.",
                "VIOLATION OF ANY OF THESE = GENERATION FAILED.",
            ]

        # Assemble final prompt
        layers = [
            "# SYSTEM",
            template["system"],
            "",
            product_lock_prompt,
            "",
            "# LAYER 1: IDENTITY ANCHOR",
            template["layer1_identity"],
            "",
            *identity_anchor_lines,
            "",
            "# LAYER 2: PRODUCT DESCRIPTION",
            layer2,
            "",
            "# LAYER 3: SCENE CONTEXT",
            layer3,
            "",
            "# PRODUCT LOCK REASSERTION",
            self._product_lock_reassertion_line(prompt_intent),
            "",
            "# LAYER 4: TECHNICAL CONSTRAINTS",
            layer4,
            "",
            "# NEGATIVE PROMPT (STRICT)",
            template["negative_prompt"],
        ]

        return "\n".join(layers)

    def assemble_product_consistency_prompt(
        self,
        profile: ProductProfile,
        platform: PlatformSpec | None = None,
        corrections: dict[str, Any] | None = None,
        style_prompt: str = "",
        prompt_intent: PromptIntent | None = None,
        strict_diffusion: bool = False,
        reference_image_count: int = 1,
        anchor_source_index: int = 0,
        anchor_lock_mode: str = "reposeable",
        product_identity_contract: dict[str, object] | None = None,
    ) -> str:
        """Build the production generation prompt without scene templates."""
        profile = self.apply_corrections(profile, corrections)
        style_prompt = self.sanitize_style_prompt(style_prompt, max_len=1200)
        prompt_intent = prompt_intent or PromptIntentParser.parse(style_prompt)
        anchor_lock_mode = (
            anchor_lock_mode if anchor_lock_mode in ("reposeable", "rigid") else "reposeable"
        )
        product_lock_prompt = self.build_product_lock_prompt(
            profile,
            anchor_source_index=anchor_source_index,
            anchor_lock_mode=anchor_lock_mode,
            product_identity_contract=product_identity_contract,
        )

        resolution = platform.resolution if platform else "1024x1024"
        ratio = platform.aspect_ratio if platform else "1:1"
        product_pct = platform.product_size_percent if platform else 80
        user_prompt = self._prompt_value(
            style_prompt,
            fallback="Create a commercially usable product image around the locked reference product.",
        )

        product_instance_rule = self._contract_product_instance_protocol_line(
            prompt_intent,
            product_identity_contract,
        )
        return "\n".join(
            [
                "# SYSTEM",
                "You generate one finished image from the user's personalized prompt while preserving only the uploaded product identity.",
                "Do not apply stock scene templates, platform templates, category templates, or default studio layouts unless the user explicitly asked for them.",
                "",
                product_lock_prompt,
                "",
                "# CONSISTENCY ANCHOR",
                f"- The scalar image input contains {max(1, reference_image_count)} uploaded product cutout reference(s) combined into one contact sheet.",
                f"- Authoritative anchor source: uploaded image #{int(anchor_source_index) + 1}.",
                f"- Anchor lock mode: {anchor_lock_mode}.",
                "- Treat the cutout contact sheet and the product identity lock as the only authoritative product reference.",
                "- Treat the adaptive product identity contract as the governing inventory, material, part, and verification policy for unusual products.",
                "- Preserve product identity: silhouette, proportions, color regions, material finish, texture/pattern, logos/markings, visible components, and distinctive geometry.",
                self._anchor_lock_policy_line(anchor_lock_mode),
                "- Do not mirror, redesign, simplify, stretch, repaint, or change the product's front/back view.",
                "- The returned edit image itself must preserve the uploaded product identity; local verification will reject product drift instead of repairing it.",
                "- The final local pipeline verifies product consistency after geometric alignment; it does not accept product redesigns, repaints, or identity drift.",
                "- Outside product identity, the user's personalized prompt has priority over all inferred analysis, defaults, and templates.",
                product_instance_rule,
                "",
                "# PERSONALIZED PROMPT - MUST BE FULFILLED",
                user_prompt,
                "",
                self.build_user_prompt_intent_prompt(prompt_intent),
                "",
                "# GENERATION RULES",
                "- Generate the complete requested scene, people, actions, setting, props, camera, lighting, and composition from the personalized prompt.",
                "- Do not collapse an action scene into a studio product shot when the prompt asks for people, hands, use, storage, home context, or motion.",
                "- Props, people, background, furniture, shoes, tools, food, packaging, and atmosphere may be created or changed freely when requested, as long as they do not alter the locked product identity.",
                "- If the prompt asks for a product in use, show the action clearly and make contact/interaction visually readable.",
                "- If any non-product detail conflicts with product identity, keep product identity and still satisfy the rest of the personalized prompt as visibly as possible.",
                "- Keep product-like pixels out of the generated background: no duplicate product, ghost product, alternate view, product-colored residue, packaging, accessory, or product reflection outside the product mask unless repeated identical products are explicitly requested.",
                "- Do not add watermarks, text overlays, labels, UI, comparison grids, or explanatory captions.",
                "",
                "# OUTPUT CONSTRAINTS",
                f"- Output resolution: {resolution}",
                f"- Aspect ratio: {ratio}",
                f"- Approximate primary product occupancy target: {product_pct}%",
                f"- Strict diffusion latent lock: {str(strict_diffusion).lower()}",
            ]
        )
