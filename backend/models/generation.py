"""Generation request/output models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SceneTemplate:
    """A scene template for product image generation."""

    scene_id: str
    name: str
    tags: list[str] = field(default_factory=list)
    suitable_lighting: str = ""
    suitable_composition: str = ""
    background_description: str = ""
    mood_keywords: str = ""


@dataclass(frozen=True)
class PlatformSpec:
    """E-commerce platform image specifications."""

    platform_id: str
    name: str
    resolution: str
    aspect_ratio: str
    product_size_percent: int
    background_color: str = "#FFFFFF"
    description: str = ""


@dataclass
class GenerationRequest:
    """User's generation request parameters."""

    job_id: str
    template_type: str = "scene"  # "scene", "white_bg", "lifestyle"
    scene_id: str = ""
    platform_id: str = ""
    scene_params: dict | None = None
