"""Job orchestration — ties all 7 layers together.

Manages the async pipeline: upload → analyze → segment → embed → build prompt → generate → verify.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from backend.config import settings
from backend.models.generation import PlatformSpec, SceneTemplate
from backend.models.job import Job, JobStatus
from backend.models.prompt_intent import PromptIntent
from backend.models.product import ProductProfile
from backend.models.verification import SceneVerificationResult, VerificationResult
from backend.services.compositor import Compositor
from backend.services.embedding import EmbeddingExtractor
from backend.services.errors import extract_error
from backend.services.gen_client import GenerationClient
from backend.services.generation_payload import GenerationPayloadBuilder
from backend.services.generation_router import GenerationBackendRouter
from backend.services.indexer import Indexer, indexer
from backend.services.job_repository import InMemoryJobRepository
from backend.services.physical_pipeline import PhysicalModelPipelineClient
from backend.services.product_profile import parse_product_profile
from backend.services.prompt_builder import PromptBuilder
from backend.services.prompt_intent import PromptIntentParser
from backend.services.reference_assets import ReferenceAssetBuilder
from backend.services.segmenter import Segmenter
from backend.services.template_retriever import TemplateRetriever, template_retriever
from backend.services.verifier import Verifier
from backend.services.vlm_client import VLMClient


class ProductConfidenceError(RuntimeError):
    """Raised when the generated product fails the configured identity gate."""

    def __init__(
        self,
        message: str,
        *,
        verification: VerificationResult,
        stage: str,
    ) -> None:
        super().__init__(message)
        self.verification = verification
        self.stage = stage


@dataclass(frozen=True)
class GenerationPlan:
    template_type: str
    scene_id: str
    platform_id: str
    scene: SceneTemplate | None
    platform: PlatformSpec | None
    product_pct: int
    target_size: tuple[int, int]
    size: str
    style_prompt: str
    mode: str
    strictness: str
    strict_diffusion: bool
    strategy: str
    confidence_threshold: float
    raw_confidence_threshold: float
    prompt_intent: PromptIntent
    product_lock_prompt: str
    prompt: str


@dataclass(frozen=True)
class ReferenceAssets:
    paths: dict[str, str]
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class GenerationOutput:
    composited: np.ndarray
    fallback_reason: str | None
    control_paths: dict[str, str]
    prompt: str
    verification_feedback_prompt: str = ""
    retry_count: int = 0
    final_retry_count: int = 0


class JobOrchestrator:
    """Orchestrates the full 7-layer pipeline for each job."""

    def __init__(self, jobs: InMemoryJobRepository | None = None) -> None:
        self._jobs = jobs or InMemoryJobRepository()
        self._vlm: VLMClient | None = None
        self._segmenter: Segmenter | None = None
        self._embedder: EmbeddingExtractor | None = None
        self._gen_client: GenerationClient | None = None
        self._physical_pipeline: PhysicalModelPipelineClient | None = None
        self._compositor = Compositor()
        self._prompt_builder = PromptBuilder()
        self._payload_builder = GenerationPayloadBuilder()
        self._reference_asset_builder = ReferenceAssetBuilder()
        self._generation_router = GenerationBackendRouter()
        self._verifier = Verifier()
        self._indexer: Indexer = indexer
        self._template_retriever: TemplateRetriever = template_retriever

    def create_job(self, image_paths: list[str]) -> str:
        """Create a new job and return its ID."""
        job_id = uuid.uuid4().hex[:12]
        job = Job(job_id=job_id, image_paths=image_paths)
        self._jobs.add(job)
        return job_id

    def get_job(self, job_id: str) -> Job | None:
        """Get a job by ID."""
        return self._jobs.get(job_id)

    async def run_analysis(self, job_id: str) -> None:
        """Run Layer 1-3 analysis pipeline in background."""
        job = self.get_job(job_id)
        if not job:
            return

        try:
            # Layer 1: VLM Analysis
            job.update(status=JobStatus.ANALYZING, progress=0.1)
            if self._vlm is None:
                self._vlm = VLMClient()

            try:
                vlm_result = await self._vlm.analyze_images(job.image_paths)
            except Exception as e:
                # Extract meaningful error from tenacity RetryError
                msg = extract_error(e)
                raise RuntimeError(f"VLM 分析失败: {msg}") from e

            profile = parse_product_profile(vlm_result)
            job.update(product_profile=profile, progress=0.4)

            # Layer 2: Segmentation
            if self._segmenter is None:
                self._segmenter = Segmenter()

            all_masks = await self._segment_all_uploads(job.image_paths, job_id)
            masks = all_masks[0] if all_masks else {}
            cutout_paths, contact_sheet_path = (
                self._reference_asset_builder.build_product_references(
                    image_paths=job.image_paths,
                    mask_groups=all_masks,
                    job_id=job_id,
                )
            )
            job.update(
                mask_paths=masks,
                all_mask_paths=all_masks,
                product_cutout_paths=cutout_paths,
                reference_contact_sheet_path=contact_sheet_path,
                progress=0.6,
            )

            # Layer 2: Embedding
            if self._embedder is None:
                self._embedder = EmbeddingExtractor()

            if masks:
                pid_path = await self._embedder.extract_pid(
                    job.image_paths[0], masks["product"], job_id
                )
                job.update(pid_embedding_path=pid_path, progress=0.8)

            # Layer 3: Multi-modal index signals
            material_maps = masks.get("materials", {}) if isinstance(masks, dict) else {}
            part_masks = masks.get("parts", {}) if isinstance(masks, dict) else {}
            if settings.control_backend == "physical" or settings.physical_pipeline_required:
                if self._physical_pipeline is None:
                    self._physical_pipeline = PhysicalModelPipelineClient()
                control_signals = await self._physical_pipeline.build_control_signals(
                    job.image_paths[0],
                    masks["product"],
                    job_id,
                    material_map_paths=material_maps,
                    part_mask_paths=part_masks,
                )
            else:
                control_signals = self._indexer.build_control_signals(
                    job.image_paths[0], masks["product"], job_id
                )
            part_relations = self._indexer.extract_part_relations(part_masks)
            job.update(
                control_signal_paths=control_signals,
                material_map_paths=material_maps,
                part_relations=part_relations,
                progress=0.9,
            )

            self._indexer.index_product(
                job_id,
                profile,
                pid_embedding_path=job.pid_embedding_path,
                control_signal_paths=control_signals,
                material_map_paths=material_maps,
                part_relations=part_relations,
            )

            # Save analysis report
            self._save_analysis_report(job_id, profile)

            job.update(status=JobStatus.ANALYZED, progress=1.0)

        except Exception as e:
            job.update(status=JobStatus.FAILED, error=extract_error(e))

    async def run_generation(
        self,
        job_id: str,
        template_type: str,
        scene_id: str,
        platform_id: str,
        style_prompt: str = "",
        mode: str = "composite",
        strictness: str = "pixel_lock",
        confidence_threshold: float = 0.98,
    ) -> None:
        """Run Layer 5-7 generation pipeline."""
        job = self.get_job(job_id)
        if not job or not job.product_profile:
            return

        try:
            job.update(status=JobStatus.GENERATING, progress=0.1)

            plan = self._build_generation_plan(
                job=job,
                template_type=template_type,
                scene_id=scene_id,
                platform_id=platform_id,
                style_prompt=style_prompt,
                mode=mode,
                strictness=strictness,
                confidence_threshold=confidence_threshold,
            )
            self._mark_generation_started(job, plan)

            assets = self._prepare_reference_assets(job, job_id, plan)

            output = await self._generate_edit_image(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
            )

            verification = self._verify_final_output(
                job=job,
                job_id=job_id,
                generated_path=assets.paths["final"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                plan=plan,
            )
            if not verification.passed:
                raise self._product_confidence_error(verification, "final")

            scene_verification = await self._verify_scene_output(
                generated_path=assets.paths["final"],
                plan=plan,
            )
            trace = self._build_generation_trace(
                job=job,
                job_id=job_id,
                template_type=plan.template_type,
                scene_id=plan.scene_id,
                platform_id=plan.platform_id,
                style_prompt=plan.style_prompt,
                target_size=plan.target_size,
                bbox=assets.bbox,
                generated_path=assets.paths["final"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                generation_control_paths=output.control_paths,
                strategy=plan.strategy,
                fallback_reason=None,
                generated_prompt=output.prompt,
                verification_feedback_prompt="",
                generation_retry_count=0,
                final_retry_count=0,
                verification=verification,
                scene_verification=scene_verification,
            )
            job.update(
                verification_report=verification,
                scene_verification_report=scene_verification,
                generation_trace=trace,
                progress=1.0,
            )
            self._save_verification_report(job_id, verification, trace)
            job.update(status=JobStatus.COMPLETED, progress=1.0)

        except Exception as e:
            job.update(status=JobStatus.FAILED, error=extract_error(e))

    def _build_generation_plan(
        self,
        *,
        job: Job,
        template_type: str,
        scene_id: str,
        platform_id: str,
        style_prompt: str,
        mode: str,
        strictness: str,
        confidence_threshold: float,
    ) -> GenerationPlan:
        profile: ProductProfile = job.product_profile
        scene = self._template_retriever.get_template(scene_id)
        platform = self._template_retriever.match_platform(platform_id)
        product_pct = platform.product_size_percent if platform else 80
        target_size = self._compositor.parse_resolution(
            platform.resolution if platform else None
        )
        strict_diffusion = mode == "strict_diffusion"
        strategy = self._generation_strategy(template_type, mode)
        clean_style_prompt = self._prompt_builder.sanitize_style_prompt(
            style_prompt,
            max_len=1200,
        )
        prompt_intent = PromptIntentParser.parse(clean_style_prompt)
        normalized_threshold = self._normalize_confidence_threshold(
            confidence_threshold
        )
        product_lock_prompt = self._prompt_builder.build_product_lock_prompt(
            profile,
            corrections=job.analysis_corrections,
        )
        prompt = self._prompt_builder.assemble_product_consistency_prompt(
            profile,
            platform,
            corrections=job.analysis_corrections,
            style_prompt=clean_style_prompt,
            prompt_intent=prompt_intent,
            strict_diffusion=strict_diffusion,
            reference_image_count=len(job.product_cutout_paths or job.image_paths),
        )
        return GenerationPlan(
            template_type=template_type,
            scene_id=scene_id,
            platform_id=platform_id,
            scene=scene,
            platform=platform,
            product_pct=product_pct,
            target_size=target_size,
            size=f"{target_size[0]}x{target_size[1]}",
            style_prompt=clean_style_prompt,
            mode=mode,
            strictness=strictness,
            strict_diffusion=strict_diffusion,
            strategy=strategy,
            confidence_threshold=normalized_threshold,
            raw_confidence_threshold=self._raw_confidence_threshold(
                normalized_threshold
            ),
            prompt_intent=prompt_intent,
            product_lock_prompt=product_lock_prompt,
            prompt=prompt,
        )

    def _mark_generation_started(self, job: Job, plan: GenerationPlan) -> None:
        job.update(
            selected_scene=plan.scene_id,
            selected_platform=plan.platform_id,
            style_prompt=plan.style_prompt,
            prompt_intent=plan.prompt_intent.to_dict(),
            product_lock_prompt=plan.product_lock_prompt,
            product_lock_revisions=[
                {
                    "revision": 0,
                    "stage": "initial",
                    "reason": "vlm_product_analysis",
                    "prompt_hash": self._prompt_hash(plan.product_lock_prompt),
                    "feedback_prompt": "",
                }
            ],
            generated_prompt=plan.prompt,
            generation_mode=plan.mode,
            strictness=plan.strictness,
            verification_confidence_threshold=plan.confidence_threshold,
            raw_verification_confidence_threshold=plan.raw_confidence_threshold,
            generation_strategy=plan.strategy,
            fallback_reason=None,
            model_backend=self._payload_builder.model_backend(
                strict_diffusion=plan.strict_diffusion
            ),
            latent_lock_enabled=plan.strict_diffusion,
            post_pixel_lock_enabled=True,
            progress=0.3,
        )

    def _prepare_reference_assets(
        self,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
    ) -> ReferenceAssets:
        paths = self._prepare_generation_paths(job_id)
        bbox = self._save_reference_layers(
            job,
            plan.target_size,
            plan.product_pct,
            paths["reference_layer"],
            paths["reference_mask"],
        )
        return ReferenceAssets(paths=paths, bbox=bbox)

    async def _finalize_generation(
        self,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        output: GenerationOutput,
    ) -> None:
        paths = assets.paths
        Image.fromarray(output.composited).save(paths["final"])
        job.update(output_image_path=paths["final"], progress=0.7)

        verification = self._verify_final_output(
            job=job,
            job_id=job_id,
            generated_path=paths["final"],
            reference_layer_path=paths["reference_layer"],
            reference_mask_path=paths["reference_mask"],
            plan=plan,
        )
        if not verification.passed:
            raise self._product_confidence_error(verification, "final")

        scene_verification = await self._verify_scene_output(
            generated_path=paths["final"],
            plan=plan,
        )
        trace = self._build_generation_trace(
            job=job,
            job_id=job_id,
            template_type=plan.template_type,
            scene_id=plan.scene_id,
            platform_id=plan.platform_id,
            style_prompt=plan.style_prompt,
            target_size=plan.target_size,
            bbox=assets.bbox,
            generated_path=paths["final"],
            reference_layer_path=paths["reference_layer"],
            reference_mask_path=paths["reference_mask"],
            generation_control_paths=output.control_paths,
            strategy=plan.strategy,
            fallback_reason=output.fallback_reason,
            generated_prompt=output.prompt,
            verification_feedback_prompt=output.verification_feedback_prompt,
            generation_retry_count=output.retry_count,
            final_retry_count=output.final_retry_count,
            verification=verification,
            scene_verification=scene_verification,
        )
        job.update(
            verification_report=verification,
            scene_verification_report=scene_verification,
            generation_trace=trace,
            progress=0.9,
        )
        self._save_verification_report(job_id, verification, trace)

    async def _finalize_generation_with_product_repair(
        self,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        output: GenerationOutput,
    ) -> None:
        try:
            await self._finalize_generation(job, job_id, plan, assets, output)
            return
        except ProductConfidenceError as exc:
            if not self._should_retry_final_verification(exc, output):
                raise

            feedback_prompt = self._prompt_builder.build_verification_feedback_prompt(
                exc.verification,
                profile=job.product_profile,
                corrections=job.analysis_corrections,
                repair_revision=output.final_retry_count + 1,
            )
            if not feedback_prompt:
                raise

            self._record_product_lock_revision(
                job,
                stage="final",
                feedback_prompt=feedback_prompt,
                verification=exc.verification,
            )
            repaired_prompt = self._prompt_builder.append_verification_feedback(
                output.prompt,
                feedback_prompt,
            )
            job.update(generated_prompt=repaired_prompt)
            repaired_img = await self._run_generation_backend_with_raw_gate(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
                generation_control_paths=output.control_paths,
                prompt=repaired_prompt,
            )
            repaired_output = GenerationOutput(
                composited=self._compose_generated_with_product(
                    job,
                    plan,
                    repaired_img,
                ),
                fallback_reason=output.fallback_reason,
                control_paths=output.control_paths,
                prompt=repaired_prompt,
                verification_feedback_prompt=self._merge_feedback_prompts(
                    output.verification_feedback_prompt,
                    feedback_prompt,
                ),
                retry_count=output.retry_count,
                final_retry_count=output.final_retry_count + 1,
            )
            await self._finalize_generation_with_product_repair(
                job,
                job_id,
                plan,
                assets,
                repaired_output,
            )
            return

    @staticmethod
    def _generation_strategy(template_type: str, mode: str = "composite") -> str:
        if mode == "strict_diffusion":
            return "strict_diffusion_pixel_lock"
        return "product_consistency_mouxihub"

    @staticmethod
    def _prepare_generation_paths(job_id: str) -> dict[str, str]:
        output_dir = Path(settings.storage_dir) / "outputs" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "raw": str(output_dir / "raw_generated.png"),
            "final": str(output_dir / "final_output.png"),
            "reference_layer": str(output_dir / "reference_product_layer.png"),
            "reference_mask": str(output_dir / "reference_product_mask.png"),
        }

    async def _segment_all_uploads(
        self,
        image_paths: list[str],
        job_id: str,
    ) -> list[dict[str, str]]:
        if self._segmenter is None:
            self._segmenter = Segmenter()
        masks: list[dict[str, str]] = []
        for index, image_path in enumerate(image_paths):
            mask_job_id = job_id if index == 0 else f"{job_id}_ref_{index + 1}"
            masks.append(await self._segmenter.segment(image_path, mask_job_id))
        return masks

    def _save_reference_layers(
        self,
        job: Job,
        target_size: tuple[int, int],
        product_pct: int,
        reference_layer_path: str,
        reference_mask_path: str,
    ) -> tuple[int, int, int, int]:
        prepared = self._compositor.prepare_product_layer(
            product_image_path=job.image_paths[0],
            product_mask_path=job.mask_paths["product"],
            target_size=target_size,
            product_size_percent=product_pct,
        )
        Image.fromarray(prepared["product_layer"]).save(reference_layer_path)
        mask_layer = (prepared["mask_layer"] * 255).astype(np.uint8)
        Image.fromarray(mask_layer).save(reference_mask_path)
        return prepared["bbox"]

    async def _generate_or_fallback(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
    ) -> GenerationOutput:
        generation_control_paths = job.control_signal_paths
        try:
            if self._uses_local_white_background(plan):
                return GenerationOutput(
                    composited=self._white_background_composite(job, plan),
                    fallback_reason=None,
                    control_paths=generation_control_paths,
                    prompt=plan.prompt,
                )

            if self._gen_client is None:
                self._gen_client = GenerationClient()

            generation_control_paths = await self._build_generation_controls(
                job,
                job_id,
                assets.paths["reference_layer"],
                assets.paths["reference_mask"],
                generation_control_paths,
                strict_diffusion=plan.strict_diffusion,
            )
            generated_img, final_prompt, feedback_prompt, retry_count = (
                await self._generate_with_raw_verification_repair(
                    job=job,
                    job_id=job_id,
                    plan=plan,
                    assets=assets,
                    generation_control_paths=generation_control_paths,
                )
            )
            return GenerationOutput(
                composited=self._compose_generated_with_product(
                    job,
                    plan,
                    generated_img,
                ),
                fallback_reason=None,
                control_paths=generation_control_paths,
                prompt=final_prompt,
                verification_feedback_prompt=feedback_prompt,
                retry_count=retry_count,
            )

        except Exception as exc:
            if (
                plan.strict_diffusion
                or self._physical_generation_required(plan)
                or isinstance(exc, ProductConfidenceError)
                or self._scene_fallback_would_violate_intent(plan)
            ):
                raise
            return self._fallback_generation_output(
                job,
                plan,
                generation_control_paths,
                exc,
            )

    async def _generate_edit_image(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
    ) -> GenerationOutput:
        generation_control_paths = job.control_signal_paths
        if self._gen_client is None:
            self._gen_client = GenerationClient()
        generation_control_paths = await self._build_generation_controls(
            job,
            job_id,
            assets.paths["reference_layer"],
            assets.paths["reference_mask"],
            generation_control_paths,
            strict_diffusion=False,
        )
        generated_img = await self._run_generation_backend(
            job=job,
            job_id=job_id,
            plan=plan,
            assets=assets,
            generation_control_paths=generation_control_paths,
        )
        Image.fromarray(np.array(generated_img)).save(assets.paths["final"])
        job.update(output_image_path=assets.paths["final"], progress=0.7)
        return GenerationOutput(
            composited=np.array(generated_img),
            fallback_reason=None,
            control_paths=generation_control_paths,
            prompt=plan.prompt,
        )

    async def _build_generation_controls(
        self,
        job: Job,
        job_id: str,
        reference_layer_path: str,
        reference_mask_path: str,
        default_control_paths: dict[str, str],
        strict_diffusion: bool = False,
    ) -> dict[str, str]:
        if not strict_diffusion:
            return default_control_paths
        if self._physical_pipeline is None:
            self._physical_pipeline = PhysicalModelPipelineClient()
        return await self._physical_pipeline.build_control_signals(
            reference_layer_path,
            reference_mask_path,
            f"{job_id}_target",
            material_map_paths=job.material_map_paths,
        )

    @staticmethod
    def _uses_local_white_background(plan: GenerationPlan) -> bool:
        return False

    @staticmethod
    def _scene_fallback_would_violate_intent(plan: GenerationPlan) -> bool:
        intent = plan.prompt_intent
        return bool(
            intent.needs_people
            or intent.product_interaction
            or intent.subjects
            or intent.actions
            or intent.setting
            or intent.composition
        )

    def _white_background_composite(
        self,
        job: Job,
        plan: GenerationPlan,
    ) -> np.ndarray:
        return self._compositor.composite_onto_background(
            product_image_path=job.image_paths[0],
            product_mask_path=job.mask_paths["product"],
            background_color=(255, 255, 255),
            target_size=plan.target_size,
            product_size_percent=plan.product_pct,
        )

    async def _run_generation_backend(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        generation_control_paths: dict[str, str],
        prompt: str | None = None,
    ) -> Image.Image:
        assert self._gen_client is not None
        payload = self._payload_builder.build(
            job=job,
            prompt=prompt or plan.prompt,
            size=plan.size,
            target_size=plan.target_size,
            raw_path=assets.paths["raw"],
            reference_image_path=job.reference_contact_sheet_path,
            reference_layer_path=assets.paths["reference_layer"],
            reference_mask_path=assets.paths["reference_mask"],
            generation_control_paths=generation_control_paths,
            strict_diffusion=plan.strict_diffusion,
        )
        generated_img = await self._generation_router.generate_raw(
            self._gen_client,
            payload,
        )
        job.update(raw_generated_path=assets.paths["raw"])
        return generated_img

    async def _generate_with_raw_verification_repair(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        generation_control_paths: dict[str, str],
    ) -> tuple[Image.Image, str, str, int]:
        prompt = plan.prompt
        feedback_prompt = ""
        last_verification: VerificationResult | None = None

        max_attempts = max(1, settings.raw_generation_max_retries + 1)
        for attempt in range(max_attempts):
            generated_img = await self._run_generation_backend(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
                generation_control_paths=generation_control_paths,
                prompt=prompt,
            )
            raw_verification = self._verify_raw_product(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
            )
            job.update(raw_product_verification_report=raw_verification)
            last_verification = raw_verification

            if raw_verification.passed:
                if attempt > 0:
                    job.update(generated_prompt=prompt)
                return generated_img, prompt, feedback_prompt, attempt

            if attempt >= max_attempts - 1 or not self._should_retry_raw_verification(
                raw_verification,
                plan,
            ):
                break

            feedback_prompt = self._prompt_builder.build_verification_feedback_prompt(
                raw_verification,
                profile=job.product_profile,
                corrections=job.analysis_corrections,
                repair_revision=attempt + 1,
            )
            if not feedback_prompt:
                break
            self._record_product_lock_revision(
                job,
                stage="raw",
                feedback_prompt=feedback_prompt,
                verification=raw_verification,
            )
            prompt = self._prompt_builder.append_verification_feedback(
                plan.prompt,
                feedback_prompt,
            )
            job.update(generated_prompt=prompt)

        assert last_verification is not None
        if self._raw_confidence_failure_blocks(last_verification, plan):
            raise self._product_confidence_error(last_verification, "raw")
        return generated_img, prompt, feedback_prompt, max_attempts - 1

    def _verify_raw_product(
        self,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
    ) -> VerificationResult:
        return self._verify_generated_product(
            job=job,
            job_id=job_id,
            generated_path=assets.paths["raw"],
            reference_layer_path=assets.paths["reference_layer"],
            reference_mask_path=assets.paths["reference_mask"],
            strict_pixel_lock=self._strict_pixel_lock_enabled(plan),
            confidence_threshold=plan.raw_confidence_threshold,
            verification_stage="raw",
        )

    async def _run_generation_backend_with_raw_gate(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        generation_control_paths: dict[str, str],
        prompt: str,
    ) -> Image.Image:
        generated_img = await self._run_generation_backend(
            job=job,
            job_id=job_id,
            plan=plan,
            assets=assets,
            generation_control_paths=generation_control_paths,
            prompt=prompt,
        )
        raw_verification = self._verify_raw_product(
            job=job,
            job_id=job_id,
            plan=plan,
            assets=assets,
        )
        job.update(raw_product_verification_report=raw_verification)
        if self._raw_confidence_failure_blocks(raw_verification, plan):
            raise self._product_confidence_error(raw_verification, "raw")
        return generated_img

    def _compose_generated_with_product(
        self,
        job: Job,
        plan: GenerationPlan,
        generated_img: Image.Image,
    ) -> np.ndarray:
        return self._compositor.composite_with_priority(
            original_path=job.image_paths[0],
            generated=np.array(generated_img),
            product_mask_path=job.mask_paths["product"],
            feather_px=5,
            product_size_percent=plan.product_pct,
        )

    def _fallback_generation_output(
        self,
        job: Job,
        plan: GenerationPlan,
        generation_control_paths: dict[str, str],
        exc: Exception,
    ) -> GenerationOutput:
        fallback_reason = extract_error(exc)
        job.update(
            generation_strategy=f"{plan.strategy}_fallback",
            fallback_reason=fallback_reason,
        )
        return GenerationOutput(
            composited=self._fallback_composite(job, plan),
            fallback_reason=fallback_reason,
            control_paths=generation_control_paths,
            prompt=plan.prompt,
        )

    def _fallback_composite(
        self,
        job: Job,
        plan: GenerationPlan,
    ) -> np.ndarray:
        background_color = (
            (255, 255, 255) if plan.template_type == "white_bg" else (240, 240, 240)
        )
        return self._compositor.composite_onto_background(
            product_image_path=job.image_paths[0],
            product_mask_path=job.mask_paths["product"],
            background_color=background_color,
            target_size=plan.target_size,
            product_size_percent=plan.product_pct,
        )

    def _verify_final_output(
        self,
        *,
        job: Job,
        job_id: str,
        generated_path: str,
        reference_layer_path: str,
        reference_mask_path: str,
        plan: GenerationPlan,
    ) -> VerificationResult:
        return self._verifier.verify(
            original_path=job.image_paths[0],
            generated_path=generated_path,
            product_mask_path=job.mask_paths["product"],
            job_id=job_id,
            reference_product_path=reference_layer_path,
            reference_mask_path=reference_mask_path,
            strict_pixel_lock=self._strict_pixel_lock_enabled(plan),
            confidence_threshold=plan.confidence_threshold,
            verification_stage="final",
        )

    async def _verify_scene_output(
        self,
        *,
        generated_path: str,
        plan: GenerationPlan,
    ) -> SceneVerificationResult:
        return SceneVerificationResult(
            passed=True,
            score=0.0,
            threshold=0.0,
            reason=(
                "Scene prompt fulfillment verification is disabled; product "
                "consistency is the only generation gate."
            ),
            available=False,
        )

    def _verify_generated_product(
        self,
        *,
        job: Job,
        job_id: str,
        generated_path: str,
        reference_layer_path: str,
        reference_mask_path: str,
        strict_pixel_lock: bool,
        confidence_threshold: float,
        verification_stage: str = "raw",
    ) -> VerificationResult:
        return self._verifier.verify(
            original_path=job.image_paths[0],
            generated_path=generated_path,
            product_mask_path=job.mask_paths["product"],
            job_id=job_id,
            reference_product_path=reference_layer_path,
            reference_mask_path=reference_mask_path,
            strict_pixel_lock=strict_pixel_lock,
            confidence_threshold=confidence_threshold,
            verification_stage=verification_stage,
        )

    @staticmethod
    def _strict_pixel_lock_enabled(plan: GenerationPlan) -> bool:
        return plan.strict_diffusion and plan.strictness == "pixel_lock"

    @staticmethod
    def _physical_generation_required(plan: GenerationPlan) -> bool:
        return plan.strict_diffusion and (
            settings.generation_backend == "physical"
            or settings.physical_pipeline_required
        )

    @staticmethod
    def _normalize_confidence_threshold(confidence_threshold: float) -> float:
        return max(0.0, min(1.0, float(confidence_threshold)))

    @staticmethod
    def _raw_confidence_threshold(final_threshold: float) -> float:
        configured = JobOrchestrator._normalize_confidence_threshold(
            settings.raw_product_confidence_threshold
        )
        return min(configured, final_threshold)

    @staticmethod
    def _should_retry_raw_verification(
        verification: VerificationResult,
        plan: GenerationPlan,
    ) -> bool:
        if verification.passed:
            return False
        if plan.raw_confidence_threshold <= 0:
            return False
        repair_floor = max(0.05, plan.raw_confidence_threshold * 0.60)
        return verification.confidence_score >= repair_floor

    @staticmethod
    def _raw_confidence_failure_blocks(
        verification: VerificationResult,
        plan: GenerationPlan,
    ) -> bool:
        if not settings.raw_product_confidence_required or verification.passed:
            return False
        return not plan.prompt_intent.allows_product_multiplicity

    @staticmethod
    def _should_retry_final_verification(
        exc: ProductConfidenceError,
        output: GenerationOutput,
    ) -> bool:
        if output.final_retry_count >= settings.final_generation_max_retries:
            return False
        if exc.stage != "final":
            return False
        if exc.verification.passed or exc.verification.confidence_threshold <= 0:
            return False
        return True

    @staticmethod
    def _merge_feedback_prompts(existing: str, new_feedback: str) -> str:
        if not existing:
            return new_feedback
        if not new_feedback:
            return existing
        return f"{existing}\n\n{new_feedback}"

    def _product_confidence_error(
        self,
        verification: VerificationResult,
        stage: str,
    ) -> ProductConfidenceError:
        message = (
            f"Generated {stage} product confidence "
            f"{verification.confidence_score:.3f} is below threshold "
            f"{verification.confidence_threshold:.3f}; "
            f"metrics={self._failed_metric_summary(verification)}"
        )
        return ProductConfidenceError(message, verification=verification, stage=stage)

    @staticmethod
    def _failed_metric_summary(verification: VerificationResult) -> dict[str, float]:
        return {
            metric.name: round(float(metric.value), 4)
            for metric in verification.metrics
            if not metric.passed
        }

    def _record_product_lock_revision(
        self,
        job: Job,
        *,
        stage: str,
        feedback_prompt: str,
        verification: VerificationResult,
    ) -> None:
        current_prompt = job.product_lock_prompt or ""
        revised_prompt = self._prompt_builder.append_verification_feedback(
            current_prompt,
            feedback_prompt,
        )
        revisions = list(job.product_lock_revisions)
        revisions.append(
            {
                "revision": len(revisions),
                "stage": stage,
                "reason": "product_confidence_repair",
                "confidence_score": verification.confidence_score,
                "confidence_threshold": verification.confidence_threshold,
                "failed_metrics": self._failed_metric_summary(verification),
                "feedback_prompt": feedback_prompt,
                "prompt_hash": self._prompt_hash(revised_prompt),
            }
        )
        job.update(
            product_lock_prompt=revised_prompt,
            product_lock_revisions=revisions,
        )

    def _build_generation_trace(
        self,
        *,
        job: Job,
        job_id: str,
        template_type: str,
        scene_id: str,
        platform_id: str,
        style_prompt: str,
        target_size: tuple[int, int],
        bbox: tuple[int, int, int, int],
        generated_path: str,
        reference_layer_path: str,
        reference_mask_path: str,
        generation_control_paths: dict[str, str],
        strategy: str,
        fallback_reason: str | None,
        generated_prompt: str,
        verification_feedback_prompt: str,
        generation_retry_count: int,
        final_retry_count: int,
        verification: VerificationResult,
        scene_verification: SceneVerificationResult,
    ) -> dict:
        product_lock_prompt = job.product_lock_prompt or ""
        return {
            "generation_id": f"gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{job_id}",
            "source_images": job.image_paths,
            "product_mask_source": job.mask_paths.get("product", ""),
            "all_product_mask_sources": [
                masks.get("product", "")
                for masks in job.all_mask_paths
                if isinstance(masks, dict)
            ],
            "product_cutout_references": job.product_cutout_paths,
            "mouxihub_reference_contact_sheet": job.reference_contact_sheet_path or "",
            "identity_embedding_source": job.pid_embedding_path or "",
            "control_signals": {
                "ip_adapter": job.reference_contact_sheet_path or job.image_paths[0],
                "reference_only": job.reference_contact_sheet_path or job.image_paths[0],
                "product_mask": reference_mask_path,
                "product_layer": reference_layer_path,
                "analysis_controls": job.control_signal_paths,
                "generation_controls": generation_control_paths,
                "strategy": job.generation_strategy or strategy,
            },
            "generation_mode": job.generation_mode,
            "strictness": job.strictness,
            "model_backend": job.model_backend,
            "latent_lock_enabled": job.latent_lock_enabled,
            "post_pixel_lock_enabled": job.post_pixel_lock_enabled,
            "physical_pipeline": {
                "required": settings.physical_pipeline_required,
                "segmentation_backend": settings.segmentation_backend,
                "control_backend": settings.control_backend,
                "generation_backend": settings.generation_backend,
                "generation_model": settings.physical_generation_model
                if job.model_backend == "physical"
                else settings.gen_model_name,
                "actual_generation_backend": job.model_backend,
            },
            "material_maps": job.material_map_paths,
            "part_relations": job.part_relations,
            "template_type": template_type,
            "scene_id": scene_id,
            "platform_id": platform_id,
            "style_prompt": style_prompt,
            "prompt_intent": job.prompt_intent,
            "prompt_version": "product_lock_v3_structured_intent",
            "product_lock_prompt": product_lock_prompt,
            "product_lock_prompt_hash": self._prompt_hash(product_lock_prompt),
            "product_lock_revisions": job.product_lock_revisions,
            "generated_prompt": generated_prompt,
            "generated_prompt_hash": self._prompt_hash(generated_prompt),
            "verification_feedback_prompt": verification_feedback_prompt,
            "generation_retry_count": generation_retry_count,
            "final_retry_count": final_retry_count,
            "verification_confidence_threshold": job.verification_confidence_threshold,
            "final_product_confidence_threshold": job.verification_confidence_threshold,
            "raw_model_identity_threshold": job.raw_verification_confidence_threshold,
            "raw_verification_confidence_threshold": job.raw_verification_confidence_threshold,
            "retry_policy": {
                "raw_generation_max_retries": settings.raw_generation_max_retries,
                "final_generation_max_retries": settings.final_generation_max_retries,
            },
            "target_size": {"width": target_size[0], "height": target_size[1]},
            "product_bbox": {
                "x": int(bbox[0]),
                "y": int(bbox[1]),
                "width": int(bbox[2]),
                "height": int(bbox[3]),
            },
            "raw_generated_image": job.raw_generated_path or "",
            "generated_image": generated_path,
            "fallback_reason": fallback_reason,
            "raw_product_verification": self._verification_payload(
                job.raw_product_verification_report
            ),
            "verification": {
                "passed": verification.passed,
                "gate_passed": verification.passed,
                "unaltered_percentage": verification.unaltered_percentage,
                "confidence_score": verification.confidence_score,
                "confidence_threshold": verification.confidence_threshold,
                "metrics": {m.name: m.value for m in verification.metrics},
            },
            "scene_verification": self._scene_verification_payload(scene_verification),
        }

    @staticmethod
    def _prompt_hash(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16] if prompt else ""

    @staticmethod
    def _verification_payload(verification: object | None) -> dict | None:
        if not isinstance(verification, VerificationResult):
            return None
        return {
            "passed": verification.passed,
            "unaltered_percentage": verification.unaltered_percentage,
            "confidence_score": verification.confidence_score,
            "confidence_threshold": verification.confidence_threshold,
            "metrics": {m.name: m.value for m in verification.metrics},
        }

    @staticmethod
    def _scene_verification_payload(
        verification: SceneVerificationResult | None,
    ) -> dict | None:
        if not isinstance(verification, SceneVerificationResult):
            return None
        return {
            "passed": verification.passed,
            "score": verification.score,
            "threshold": verification.threshold,
            "missing": verification.missing,
            "reason": verification.reason,
            "available": verification.available,
        }

    def _save_analysis_report(
        self, job_id: str, profile: ProductProfile
    ) -> None:
        """Save analysis report as JSON."""
        import dataclasses

        report_dir = Path(settings.storage_dir) / "reports" / job_id
        report_dir.mkdir(parents=True, exist_ok=True)

        report = dataclasses.asdict(profile)
        # Remove binary/text blobs from report
        report.pop("raw_vlm_response", None)

        path = report_dir / "analysis.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    def _save_verification_report(
        self,
        job_id: str,
        verification: VerificationResult,
        generation_trace: dict | None = None,
    ) -> None:
        """Save verification report as JSON."""
        import dataclasses

        report_dir = Path(settings.storage_dir) / "reports" / job_id
        report_dir.mkdir(parents=True, exist_ok=True)

        report = dataclasses.asdict(verification)
        if generation_trace is not None:
            report["generation_trace"] = generation_trace
        path = report_dir / "verification.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    async def shutdown(self) -> None:
        """Clean up all service clients."""
        if self._vlm:
            await self._vlm.close()
        if self._segmenter:
            await self._segmenter.close()
        if self._gen_client:
            await self._gen_client.close()
        if self._physical_pipeline:
            await self._physical_pipeline.close()


# Global singleton
orchestrator = JobOrchestrator()
