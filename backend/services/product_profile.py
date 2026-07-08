"""Parse VLM JSON output into ProductProfile model."""

from __future__ import annotations

from backend.models.product import (
    ColorInfo,
    ImageContentSummary,
    ImageRelationship,
    LogoInfo,
    Material,
    MustPreserve,
    ObjectObservation,
    ProductProfile,
    SellingPoint,
    ShapeDescriptor,
    TextureInfo,
    UseScenario,
    VisualFeatures,
)


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _int_list(value: object) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    for item in value:
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return result


def _coerce_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _coerce_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_bbox(value: object) -> tuple[float, float, float, float] | None:
    """Parse a normalized product bounding box from VLM output."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in value)
        # Must be in [0, 1] range with x1 < x2 and y1 < y2
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            return None
        return (x1, y1, x2, y2)
    except (TypeError, ValueError):
        return None


def parse_product_profile(vlm_result: dict) -> ProductProfile:
    """Parse raw VLM JSON dict into a validated ProductProfile.

    Args:
        vlm_result: The JSON dict returned by VLMClient.analyze_images().

    Returns:
        A validated ProductProfile dataclass instance.
    """
    profile_data = vlm_result.get("product_profile", {})
    visual_data = vlm_result.get("visual_features", {})

    # Parse visual features
    colors = [
        ColorInfo(**c)
        for c in visual_data.get("dominant_colors", [])
        if isinstance(c, dict)
    ]

    materials = [
        Material(
            type=m.get("type", ""),
            region=m.get("region", ""),
            properties=m.get("properties", []),
        )
        for m in visual_data.get("materials", [])
        if isinstance(m, dict)
    ]

    textures = [
        TextureInfo(
            type=t.get("type", ""),
            region=t.get("region", ""),
            description=t.get("description", ""),
        )
        for t in visual_data.get("textures_and_patterns", [])
        if isinstance(t, dict)
    ]

    shape_raw = visual_data.get("shape_descriptors", {})
    shape = ShapeDescriptor(
        silhouette=shape_raw.get("silhouette", ""),
        key_proportions=shape_raw.get("key_proportions", ""),
        distinctive_elements=shape_raw.get("distinctive_elements", []),
    )

    logos = [
        LogoInfo(
            type=l.get("type", ""),
            position=l.get("position", ""),
            size=l.get("size", ""),
            content=l.get("content", ""),
        )
        for l in visual_data.get("logos_and_markings", [])
        if isinstance(l, dict)
    ]

    visual_features = VisualFeatures(
        dominant_colors=colors,
        materials=materials,
        textures_and_patterns=textures,
        shape_descriptors=shape,
        logos_and_markings=logos,
    )

    image_summaries = [
        ImageContentSummary(
            source_image_index=_coerce_int(item.get("source_image_index", 0)),
            summary=str(item.get("summary", "")).strip(),
            primary_product_visible=bool(item.get("primary_product_visible", True)),
            primary_product_view=str(item.get("primary_product_view", "")).strip(),
            background_context=str(item.get("background_context", "")).strip(),
            product_bbox=_parse_bbox(item.get("product_bbox")),
        )
        for item in vlm_result.get("image_summaries", [])
        if isinstance(item, dict)
    ]

    detected_objects = [
        ObjectObservation(
            name=str(item.get("name", "")).strip(),
            category=str(item.get("category", "")).strip() or "unknown",
            role=str(item.get("role", "")).strip() or "unknown",
            description=str(item.get("description", "")).strip(),
            location=str(item.get("location", "")).strip(),
            attributes=_string_list(item.get("attributes", [])),
            source_image_index=_coerce_int(item.get("source_image_index", 0)),
            confidence=_coerce_float(item.get("confidence", 0.0)),
        )
        for item in vlm_result.get("detected_objects", [])
        if isinstance(item, dict)
    ]

    image_relationships = [
        ImageRelationship(
            source_image_indices=_int_list(item.get("source_image_indices", [])),
            relationship_type=str(item.get("relationship_type", "")).strip(),
            description=str(item.get("description", "")).strip(),
            shared_objects=_string_list(item.get("shared_objects", [])),
            differences=_string_list(item.get("differences", [])),
            generation_relevance=str(item.get("generation_relevance", "")).strip(),
        )
        for item in vlm_result.get("image_relationships", [])
        if isinstance(item, dict)
    ]

    # Parse selling points
    selling_points = [
        SellingPoint(
            point=s.get("point", ""),
            evidence=s.get("evidence", ""),
            source_image_index=s.get("source_image_index", 0),
        )
        for s in vlm_result.get("selling_points", [])
        if isinstance(s, dict)
    ]

    # Parse use scenarios
    use_scenarios = [
        UseScenario(
            scene=s.get("scene", ""),
            tags=s.get("tags", []),
            suitable_lighting=s.get("suitable_lighting", ""),
            suitable_composition=s.get("suitable_composition", ""),
        )
        for s in vlm_result.get("use_scenarios", [])
        if isinstance(s, dict)
    ]

    # Parse must_preserve
    mp = vlm_result.get("must_preserve", {})
    must_preserve = MustPreserve(
        colors=mp.get("colors", True),
        shape=mp.get("shape", True),
        textures=mp.get("textures", True),
        patterns=mp.get("patterns", True),
        logos=mp.get("logos", True),
        materials=mp.get("materials", True),
        proportions=mp.get("proportions", True),
    )

    return ProductProfile(
        product_type=profile_data.get("product_type", ""),
        sub_category=profile_data.get("sub_category", ""),
        brand_name=profile_data.get("brand_name"),
        confidence=float(profile_data.get("confidence", 0.0)),
        visual_features=visual_features,
        image_summaries=image_summaries,
        detected_objects=detected_objects,
        image_relationships=image_relationships,
        selling_points=selling_points,
        use_scenarios=use_scenarios,
        must_preserve=must_preserve,
        raw_vlm_response=vlm_result.get("raw_vlm_response"),
    )
