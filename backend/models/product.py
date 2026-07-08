"""Data models for product analysis results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ColorInfo:
    color_name: str
    hex: str
    region: str


@dataclass(frozen=True)
class Material:
    type: str
    region: str
    properties: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class TextureInfo:
    type: str
    region: str
    description: str = ""


@dataclass(frozen=True)
class ShapeDescriptor:
    silhouette: str = ""
    key_proportions: str = ""
    distinctive_elements: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class LogoInfo:
    type: str = ""
    position: str = ""
    size: str = ""
    content: str = ""


@dataclass(frozen=True)
class SellingPoint:
    point: str = ""
    evidence: str = ""
    source_image_index: int = 0


@dataclass(frozen=True)
class UseScenario:
    scene: str = ""
    tags: list[str] = field(default_factory=list)
    suitable_lighting: str = ""
    suitable_composition: str = ""


@dataclass(frozen=True)
class ObjectObservation:
    name: str = ""
    category: str = ""
    role: str = "unknown"
    description: str = ""
    location: str = ""
    attributes: list[str] = field(default_factory=list)
    source_image_index: int = 0
    confidence: float = 0.0


@dataclass(frozen=True)
class ImageContentSummary:
    source_image_index: int = 0
    summary: str = ""
    primary_product_visible: bool = True
    primary_product_view: str = ""
    background_context: str = ""
    product_bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class ImageRelationship:
    source_image_indices: list[int] = field(default_factory=list)
    relationship_type: str = ""
    description: str = ""
    shared_objects: list[str] = field(default_factory=list)
    differences: list[str] = field(default_factory=list)
    generation_relevance: str = ""


@dataclass(frozen=True)
class VisualFeatures:
    dominant_colors: list[ColorInfo] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    textures_and_patterns: list[TextureInfo] = field(default_factory=list)
    shape_descriptors: ShapeDescriptor = field(default_factory=ShapeDescriptor)
    logos_and_markings: list[LogoInfo] = field(default_factory=list)


@dataclass(frozen=True)
class MustPreserve:
    colors: bool = True
    shape: bool = True
    textures: bool = True
    patterns: bool = True
    logos: bool = True
    materials: bool = True
    proportions: bool = True


@dataclass(frozen=True)
class ProductProfile:
    product_type: str = ""
    sub_category: str = ""
    brand_name: str | None = None
    confidence: float = 0.0
    visual_features: VisualFeatures = field(default_factory=VisualFeatures)
    image_summaries: list[ImageContentSummary] = field(default_factory=list)
    detected_objects: list[ObjectObservation] = field(default_factory=list)
    image_relationships: list[ImageRelationship] = field(default_factory=list)
    selling_points: list[SellingPoint] = field(default_factory=list)
    use_scenarios: list[UseScenario] = field(default_factory=list)
    must_preserve: MustPreserve = field(default_factory=MustPreserve)
    raw_vlm_response: str | None = None
