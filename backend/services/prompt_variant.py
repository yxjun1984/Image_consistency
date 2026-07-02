"""A/B Prompt variant factory for evaluating prompt-length / constraint trade-offs.

Two variants are defined:

- **full**: The current comprehensive 4-layer prompt (baseline).
- **concise**: A shorter variant that keeps only the identity anchor, colour
  hex inventory, scene description, and core negative prompt.  The hypothesis
  is that shorter prompts improve constraint adherence for model architectures
  with limited attention span on long contexts.

The variant used is recorded in the generation trace for offline comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.models.product import ProductProfile


@dataclass(frozen=True)
class PromptVariant:
    name: str
    label: str
    description: str


VARIANTS = {
    "full": PromptVariant(
        name="full",
        label="完整提示词",
        description="Complete 4-layer prompt with meta-prompt, adaptive contract, "
        "type-lock rules, object inventory, scene constraints, and full negative prompt",
    ),
    "concise": PromptVariant(
        name="concise",
        label="精简提示词",
        description="Concise prompt: identity anchor + colour hex inventory + scene "
        "description + core negative constraints only",
    ),
}

DEFAULT_VARIANT = "full"


def build_concise_product_lock_prompt(profile: ProductProfile) -> str:
    """Build a compact product-lock prompt for the concise variant.

    Focuses on the three highest-signal sections:
    1. Identity anchor (product pixels must be preserved)
    2. Exact colour hex inventory
    3. Core preservation rules
    """
    hex_inventory = ", ".join(
        f"{c.hex} ({c.color_name} on {c.region})"
        for c in profile.visual_features.dominant_colors
    ) or "none recorded"

    materials = ", ".join(
        f"{m.type} ({m.region})" for m in profile.visual_features.materials
    ) or "unknown"

    features = ", ".join(
        profile.visual_features.shape_descriptors.distinctive_elements
    ) or "none recorded"

    logos = ", ".join(
        f"{l.content} ({l.position})"
        for l in profile.visual_features.logos_and_markings
    ) or "none visible"

    return "\n".join(
        [
            "# PRODUCT IDENTITY LOCK (CONCISE)",
            "The product region in the generated image MUST be identical to the reference product.",
            "Do not redraw, recolor, reshape, retouch, or replace any product pixel.",
            "",
            "# EXACT COLOUR INVENTORY",
            hex_inventory,
            "",
            "# PRESERVATION MANDATE",
            f"- Silhouette: {profile.visual_features.shape_descriptors.silhouette}",
            f"- Proportions: {profile.visual_features.shape_descriptors.key_proportions}",
            f"- Materials: {materials}",
            f"- Distinctive parts: {features}",
            f"- Logos/markings: {logos}",
            "",
            "POSITIVE PRESERVATION RULES:",
            "- MUST preserve exact silhouette edge contour and component layout.",
            "- MUST preserve exact colour of every region (see hex inventory above).",
            "- MUST preserve exact material finish, texture pattern, and logo placement.",
            "- MUST preserve exact product proportions and part relationships.",
            "- Scene, background, lighting, and props are generated around the locked product.",
            "- The product itself is NEVER altered to fit the scene.",
        ]
    )


def build_concise_negative_prompt() -> str:
    """Return scene-only negative prompt (product constraints are in positive form)."""
    return (
        "watermark, text overlay, UI elements, comparison grid, "
        "explanatory caption, ugly, low quality, blurry background, "
        "busy background, harsh shadows, reflective floor"
    )


def get_variant(variant_name: str | None) -> PromptVariant:
    """Resolve a variant by name, falling back to the default."""
    name = (variant_name or DEFAULT_VARIANT).strip().lower()
    return VARIANTS.get(name, VARIANTS[DEFAULT_VARIANT])
