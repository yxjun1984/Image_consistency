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


class GenerationPayloadBuilder:
    """Build the model-facing request from job state and prepared assets."""

    @staticmethod
    def model_backend(*, strict_diffusion: bool) -> str:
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
        reference_image_path: str | None = None,
    ) -> GenerationPayload:
        return GenerationPayload(
            prompt=prompt,
            size=size,
            target_size=target_size,
            raw_path=raw_path,
            reference_image_path=reference_image_path
            or job.reference_contact_sheet_path
            or (job.image_paths[0] if job.image_paths else None),
            product_mask_path=reference_mask_path,
            product_layer_path=reference_layer_path,
            control_signal_paths=generation_control_paths,
            material_map_paths=job.material_map_paths,
            part_relations=job.part_relations,
            identity_embedding_path=job.pid_embedding_path,
            force_physical=False,
            force_mouxihub=True,
        )
