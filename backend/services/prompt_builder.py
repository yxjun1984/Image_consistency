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
            "negative_prompt": "deformed product, distorted product, warped shape, stretched product, squashed product, color changed, different color, color shifted, color bleeding, texture changed, texture blurred, pattern altered, logo changed, logo missing, different product, wrong product, ugly, low quality, blurry product, watermark, text overlay, multiple different products, product merging with background, colored background, gray background, gradient background, reflective floor, harsh shadows, busy background",
        }
    return _load_template("scene")


class PromptBuilder:
    """Build generation prompts from product understanding and scene selection."""

    PRODUCT_TYPE_LOCK_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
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
        type_lock = self._product_type_lock_prompt(profile)
        adaptive_lock = self._adaptive_product_lock_prompt(profile)

        return "\n".join(
            [
                "# META PROMPT: PRODUCT LOCK",
                "PRODUCT IDENTITY LOCK - NON NEGOTIABLE.",
                "The generated output must depict the exact same physical product instance as the reference, not a similar item.",
                "Use this product contract before applying any default, personalized, scene, platform, or style prompt.",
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
                f"- Analysis confidence: {profile.confidence:.3f}",
                "",
                self._object_understanding_prompt(profile),
                "",
                type_lock,
                "",
                adaptive_lock,
                "",
                "Hard constraints:",
                "1. Preserve the same physical product, not just the same category.",
                "2. Do not repaint, redesign, replace, simplify, duplicate, crop, cover, relight, or warp the product.",
                "3. Preserve exact silhouette, edge contour, proportions, part layout, color-region boundaries, material response, texture, pattern, logo placement, and visible markings.",
                "4. Scene, lighting, camera, props, and atmosphere may change only outside the product identity.",
                "5. The final image may contain exactly one product instance: the locked reference product. Do not create extra products, alternate views, packaging, loose parts, accessories, reflections, stickers, labels, or product-like props unless they exist in the reference product.",
                "6. If any scene/style request conflicts with product identity preservation, product identity preservation wins.",
                "",
                "Verification target:",
                "- Product-mask pixels must remain visually identical to the reference product.",
                "- Avoid color shift, boundary deformation, texture blur, logo loss, shape warping, category-level replacement, duplicate products, and invented product-adjacent artifacts.",
            ]
        )

    def build_verification_feedback_prompt(
        self,
        verification: VerificationResult | None,
        profile: ProductProfile | None = None,
        corrections: dict[str, Any] | None = None,
        repair_revision: int = 1,
    ) -> str:
        """Turn failed verification metrics into a targeted prompt patch."""
        if verification is None:
            return ""

        if profile is not None:
            profile = self.apply_corrections(profile, corrections)

        metric_map = {metric.name: metric for metric in verification.metrics}
        feedback: list[str] = []

        delta_e = metric_map.get("delta_e")
        if delta_e and not delta_e.passed:
            feedback.append(
                "Color lock: preserve the reference hue, saturation, value, and color boundaries for every product region; do not recolor the product under scene lighting."
            )

        ssim = metric_map.get("ssim")
        if ssim and not ssim.passed:
            feedback.append(
                "Geometry lock: preserve the exact silhouette, edge contour, part layout, scale relationships, and proportions from the reference product."
            )

        pixel_altered = metric_map.get("pixel_altered_ratio")
        if pixel_altered and not pixel_altered.passed:
            feedback.append(
                "Pixel lock: do not repaint, regenerate, blur, or invent details inside the product mask; keep the product region reference-identical."
            )

        dino = metric_map.get("dino_similarity")
        if dino and not dino.passed:
            feedback.append(
                "Identity lock: keep the same physical product instance, not a category-level substitute or a visually similar redesign."
            )

        confidence = metric_map.get("product_confidence")
        if confidence and not confidence.passed:
            feedback.append(
                f"Confidence repair target: raise product confidence from {verification.confidence_score:.3f} to at least {verification.confidence_threshold:.3f} by preserving product identity before changing the scene."
            )

        if not feedback:
            return ""

        lines = [
            "# VERIFICATION FEEDBACK PROMPT PATCH",
            "The previous generated product failed identity verification. Apply these corrections with higher priority than scene or style requests:",
        ]
        if profile is not None:
            lines.extend(
                [
                    "- Re-apply the product meta prompt before sampling any scene details.",
                    f"- Locked product category/subtype: {self._prompt_value(profile.product_type)} / {self._prompt_value(profile.sub_category)}",
                    "- Product-type invariants to recover:",
                ]
            )
            lines.extend(f"  - {item}" for item in self._product_type_lock_lines(profile))
            lines.extend(
                [
                    f"- Adaptive lock revision: repair_{repair_revision}",
                    "- Adaptive product fingerprint to reinforce:",
                ]
            )
            lines.extend(
                f"  - {item}"
                for item in self._adaptive_product_lock_lines(
                    profile,
                    verification=verification,
                )
            )
        lines.extend(f"- {item}" for item in feedback)
        return "\n".join(lines)

    def build_scene_fulfillment_feedback_prompt(
        self,
        verification: SceneVerificationResult | None,
        *,
        style_prompt: str,
        prompt_intent: PromptIntent | None = None,
    ) -> str:
        """Turn failed scene verification into a targeted prompt patch."""
        if verification is None or verification.passed:
            return ""

        missing = ", ".join(verification.missing) or "required scene subjects and actions"
        intent = prompt_intent or PromptIntentParser.parse(style_prompt)
        lines = [
            "# SCENE FULFILLMENT FEEDBACK PROMPT PATCH",
            "The previous generated image failed scene prompt verification. Regenerate the complete requested scene, not a product-only tabletop shot.",
            f"- User scene prompt that must be visibly satisfied: {self._prompt_value(style_prompt)}",
            f"- Missing required visual elements/actions: {missing}",
            f"- Verification reason: {self._prompt_value(verification.reason)}",
            "- Parsed intent to preserve during repair:",
        ]
        lines.extend(f"  - {line}" for line in self._prompt_intent_lines(intent))
        lines.extend(
            [
            "- Make the missing people, relationship, action, and contact with the product clearly visible outside the immutable product mask.",
            "- Keep the locked product as the only product instance; place people, hands, body posture, environment, and interaction naturally around it.",
            "- Do not solve the prompt by removing the people/action or by showing only the product on a table.",
            ]
        )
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
                "- Forbidden items from the user prompt must not appear.",
            ]
        )
        return "\n".join(lines)

    def _prompt_intent_lines(self, prompt_intent: PromptIntent) -> list[str]:
        return [
            f"Required subjects: {self._prompt_list(prompt_intent.subjects)}",
            f"Required actions: {self._prompt_list(prompt_intent.actions)}",
            f"Setting: {self._prompt_value(prompt_intent.setting, fallback='not specified')}",
            f"Composition: {self._prompt_value(prompt_intent.composition, fallback='not specified')}",
            f"Style: {self._prompt_value(prompt_intent.style, fallback='not specified')}",
            f"Forbidden: {self._prompt_list(prompt_intent.forbidden, fallback='none')}",
            f"Product interaction required: {str(prompt_intent.product_interaction).lower()}",
            f"People required: {str(prompt_intent.needs_people).lower()}",
        ]

    @staticmethod
    def _prompt_list(items: list[str], fallback: str = "not specified") -> str:
        return ", ".join(items) if items else fallback

    def _product_type_lock_prompt(self, profile: ProductProfile) -> str:
        lines = [
            "# META PROMPT: PRODUCT-TYPE LOCK",
            f"Detected lock family: {self._product_lock_family(profile)}",
        ]
        lines.extend(f"- {item}" for item in self._product_type_lock_lines(profile))
        return "\n".join(lines)

    def _adaptive_product_lock_prompt(self, profile: ProductProfile) -> str:
        lines = [
            "# META PROMPT: ADAPTIVE PRODUCT LOCK CONTRACT",
            "This runtime contract is generated from the product analysis itself, so unusual products are locked by their observed features rather than by a fixed template.",
        ]
        lines.extend(f"- {item}" for item in self._adaptive_product_lock_lines(profile))
        lines.extend(
            [
                "Adaptive behavior:",
                "- If a product has unusual geometry, rare materials, irregular textures, tiny markings, asymmetry, transparent parts, straps, seams, joints, ports, or detachable-looking pieces, preserve those observed details exactly.",
                "- New scenes may add context around the product only after this contract is satisfied.",
                "- On verification failure, regenerate by strengthening the failed contract dimensions instead of changing the product to fit the scene.",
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
                "User prompt intent may change only scene pixels, background, atmosphere, "
                "lighting, camera treatment, action, people, and composition outside the "
                "product mask. It must not change product shape, color, material, logo, "
                "texture, pattern, or proportions."
            )
        if strategy in (
            "scene_composite",
            "lifestyle_composite",
            "strict_diffusion_pixel_lock",
        ):
            layer3 = (
                f"{layer3}\n"
                "Generate the complete requested scene around the locked reference product "
                "placement. If the user prompt asks for people, babies, hands, feeding, "
                "holding, using, or any other action, those subjects and actions must be "
                "clearly visible and must occur around the product. Reserve the product-mask "
                "pixels for the reference product that will be composited later; do not "
                "invent, repaint, duplicate, or alter the product. Do not place product-like "
                "objects, alternate product views, packaging, accessories, loose parts, "
                "reflections, labels, or extra silhouettes anywhere in the scene. Satisfy "
                "every parsed user prompt subject, action, setting, composition, and forbidden "
                "constraint unless it directly conflicts with the immutable reference product; "
                "do not drop people or actions to protect product identity."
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
            "## Product Region — ABSOLUTELY IMMUTABLE:",
            "- Shape/silhouette → EXACT match to reference [Enforced by: Canny Edge ControlNet, weight=1.0]",
            "- Colors (all regions) → EXACT match to reference [Enforced by: IP-Adapter, weight=1.0, ColorPreserve=ON]",
            "- Textures and patterns → EXACT match to reference [Enforced by: IP-Adapter Texture Module + Tile ControlNet]",
            "- Logos and markings → EXACT match to reference [Enforced by: Reference-Only ControlNet]",
            "- Material appearance → EXACT match to reference [Enforced by: Material Reference Map]",
            "- Proportions → EXACT match to reference [Enforced by: Depth ControlNet + Pose ControlNet]",
            "",
            "Masked generation protocol:",
            "1. Background/scene pixels may be generated.",
            "2. Product-mask pixels in the final output are copied from the uploaded source product layer.",
            "3. Boundary blending may occur only outside the immutable product mask.",
            "4. The output may contain exactly one product instance: the locked source product. The background must not contain duplicate products, alternate views, packaging, accessories, loose parts, product reflections, product-like props, or hallucinated product details.",
            "4. If verification fails SSIM/ΔE/LPIPS/DINOv2 thresholds, the generation is invalid.",
            "VIOLATION OF ANY OF THESE = GENERATION FAILED.",
            "",
            "# LAYER 2: PRODUCT DESCRIPTION",
            layer2,
            "",
            "# LAYER 3: SCENE CONTEXT",
            layer3,
            "",
            "# PRODUCT LOCK REASSERTION",
            "The product identity lock remains higher priority than this scene/style context. Preserve the reference product inside the product mask exactly, and keep all background pixels free of extra product instances or invented product parts.",
            "",
            "# LAYER 4: TECHNICAL CONSTRAINTS",
            layer4,
            "",
            "# NEGATIVE PROMPT (STRICT)",
            template["negative_prompt"],
        ]

        return "\n".join(layers)
