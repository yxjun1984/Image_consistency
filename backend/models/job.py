"""Job state machine model."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any


class JobStatus(Enum):
    UPLOADED = auto()
    ANALYZING = auto()
    ANALYZED = auto()
    GENERATING = auto()
    COMPLETED = auto()
    FAILED = auto()


@dataclass
class Job:
    """Tracks the lifecycle of a single generation job."""

    job_id: str
    status: JobStatus = JobStatus.UPLOADED
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    progress: float = 0.0
    error: str | None = None

    # Upload paths
    image_paths: list[str] = field(default_factory=list)

    # Layer 1 result
    product_profile: Any | None = None  # ProductProfile

    # Layer 2 result
    mask_paths: dict[str, Any] = field(default_factory=dict)
    all_mask_paths: list[dict[str, Any]] = field(default_factory=list)
    product_cutout_paths: list[str] = field(default_factory=list)
    reference_contact_sheet_path: str | None = None
    pid_embedding_path: str | None = None

    # Layer 3 result
    control_signal_paths: dict[str, str] = field(default_factory=dict)
    material_map_paths: dict[str, str] = field(default_factory=dict)
    part_relations: list[dict[str, Any]] = field(default_factory=list)
    product_identity_contract: dict[str, Any] = field(default_factory=dict)
    product_identity_contract_override: dict[str, Any] = field(default_factory=dict)
    anchor_integrity_report: dict[str, Any] = field(default_factory=dict)

    # Layer 5-6 params
    selected_scene: str | None = None
    selected_platform: str | None = None
    analysis_corrections: dict[str, Any] = field(default_factory=dict)
    style_prompt: str = ""
    prompt_intent: dict[str, Any] = field(default_factory=dict)
    product_lock_prompt: str | None = None
    product_lock_revisions: list[dict[str, Any]] = field(default_factory=list)
    generated_prompt: str | None = None
    generation_mode: str = "composite"
    strictness: str = "pixel_lock"
    anchor_lock_mode: str = "reposeable"
    verification_confidence_threshold: float = 0.98
    raw_verification_confidence_threshold: float = 0.15

    # Layer 6 result
    output_image_path: str | None = None
    raw_generated_path: str | None = None
    generation_strategy: str | None = None
    fallback_reason: str | None = None
    model_backend: str = "mouxihub"
    latent_lock_enabled: bool = False
    generation_trace: dict[str, Any] = field(default_factory=dict)

    # Layer 7 result
    verification_report: Any | None = None  # VerificationResult
    raw_product_verification_report: Any | None = None  # VerificationResult
    scene_verification_report: Any | None = None  # SceneVerificationResult
    diff_heatmap_path: str | None = None
    failed_candidates: list[dict[str, Any]] = field(default_factory=list)
    generation_degraded: bool = False
    degradation_fallback: str | None = None
    # Remote best-effort: completed but product consistency is weak (advise reshoot).
    low_confidence: bool = False

    # Cross-validation
    cross_validation_enabled: bool = False
    cross_validation_report: dict[str, Any] = field(default_factory=dict)

    def update(self, **kwargs: Any) -> None:
        """Immutable-style update: returns new instance with changes."""
        for k, v in kwargs.items():
            setattr(self, k, v)
        self.updated_at = datetime.now()
