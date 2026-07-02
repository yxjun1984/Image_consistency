"""Generation backend payload assembly.

This module keeps product-grounding request shape out of the orchestrator so the
job flow can remain about sequencing, retries, and verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.models.job import Job


@dataclass(frozen=True)
class GenerationPayload:
    prompt: str
    size: str
    target_size: tuple[int, int]
    raw_path: str
    reference_image_path: str | None
    product_mask_path: str
    product_layer_path: str
    control_signal_paths: dict[str, str]
    material_map_paths: dict[str, str]
    part_relations: list[dict[str, Any]]
    identity_embedding_path: str | None
    force_physical: bool
    force_mouxihub: bool
    additional_reference_paths: list[str] | None = None


class GenerationPayloadBuilder:
    """Build the model-facing request from job state and prepared assets."""

    @staticmethod
    @staticmethod
    def physical_consistency_mode(mode: str, strictness: str = "") -> bool:
        return mode == "physical_consistency" or strictness == "physical_consistency"

    @classmethod
    def model_backend(
        cls,
        *,
        strict_diffusion: bool,
        mode: str = "",
        strictness: str = "",
    ) -> str:
        if cls.physical_consistency_mode(mode, strictness):
            return "physical"
        return "mouxihub"

    def build(
        self,
        *,
        job: Job,
        prompt: str,
        size: str,
        target_size: tuple[int, int],
        raw_path: str,
        reference_layer_path: str,
        reference_mask_path: str,
        generation_control_paths: dict[str, str],
        strict_diffusion: bool,
        mode: str = "",
        strictness: str = "",
        reference_image_path: str | None = None,
    ) -> GenerationPayload:
        physical_consistency = self.physical_consistency_mode(mode, strictness)
        return GenerationPayload(
            prompt=prompt,
            size=size,
            target_size=target_size,
            raw_path=raw_path,
            reference_image_path=reference_image_path
            or job.reference_contact_sheet_path
            or (job.image_paths[0] if job.image_paths else None),
            additional_reference_paths=(
                [p for p in (job.image_paths or []) if p != (reference_image_path or job.image_paths[0])]
                if len(job.image_paths or []) > 1 else None
            ),
            product_mask_path=reference_mask_path,
            product_layer_path=reference_layer_path,
            control_signal_paths=generation_control_paths,
            material_map_paths=job.material_map_paths,
            part_relations=job.part_relations,
            identity_embedding_path=job.pid_embedding_path,
            force_physical=physical_consistency,
            force_mouxihub=not physical_consistency,
        )
