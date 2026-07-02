"""Verification result data models."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MetricResult:
    name: str
    value: float
    threshold: float
    passed: bool
    available: bool = True
    weight: float = 1.0
    reason: str = ""


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    metrics: list[MetricResult] = field(default_factory=list)
    unaltered_percentage: float = 0.0
    confidence_score: float = 0.0
    confidence_threshold: float = 0.0
    diff_heatmap_path: str | None = None
    failure_reason: str = ""
    geometry: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SceneVerificationResult:
    passed: bool
    score: float = 0.0
    threshold: float = 0.75
    missing: list[str] = field(default_factory=list)
    reason: str = ""
    available: bool = True


@dataclass(frozen=True)
class GenerationTrace:
    """Full traceability record for a generation."""

    generation_id: str
    source_images: list[str] = field(default_factory=list)
    product_mask_source: str = ""
    identity_embedding_source: str = ""
    control_signals: dict[str, str] = field(default_factory=dict)
    generated_image: str = ""
    verification: dict | None = None
