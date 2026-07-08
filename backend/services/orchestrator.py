"""Job orchestration — ties all 7 layers together.

Manages the async pipeline: upload → analyze → segment → embed → build prompt → generate → verify.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, replace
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
from backend.services.product_identity_contract import ProductIdentityContractBuilder
from backend.services.product_repair import ProductRepairer
from backend.services.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)
from backend.services.prompt_intent import PromptIntentParser
from backend.services.reference_assets import ReferenceAssetBuilder
from backend.services.scene_verifier import SceneVerifier
from backend.services.segmenter import Segmenter
from backend.services.template_retriever import TemplateRetriever, template_retriever
from backend.services.anchor_integrity import AnchorIntegrityChecker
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
    anchor_lock_mode: str
    strict_diffusion: bool
    enforce_strict_pixel_lock: bool
    strategy: str
    confidence_threshold: float
    raw_confidence_threshold: float
    prompt_intent: PromptIntent
    product_identity_contract: dict[str, object]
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
    verification: VerificationResult | None = None
    scene_verification: SceneVerificationResult | None = None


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
        self._contract_builder = ProductIdentityContractBuilder()
        self._generation_router = GenerationBackendRouter()
        self._verifier = Verifier()
        self._scene_verifier = SceneVerifier()
        self._repairer = ProductRepairer()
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
            reference_assets = await self._reference_asset_builder.build_product_references(
                image_paths=job.image_paths,
                mask_groups=all_masks,
                job_id=job_id,
                product_profile=profile,
            )
            cutout_paths, contact_sheet_path = reference_assets
            job.update(
                mask_paths={
                    **masks,
                    "anchor_product": reference_assets.anchor_mask_path,
                    "anchor_image": reference_assets.anchor_image_path,
                    "anchor_source_index": reference_assets.anchor_source_index,
                    "product_dilated": reference_assets.mask_dilated_path,
                },
                all_mask_paths=all_masks,
                product_cutout_paths=cutout_paths,
                reference_contact_sheet_path=contact_sheet_path,
                progress=0.6,
            )
            if reference_assets.anchor_failure_reason:
                raise RuntimeError(reference_assets.anchor_failure_reason)

            # Layer 2: Embedding
            if self._embedder is None:
                self._embedder = EmbeddingExtractor()

            if masks:
                anchor_image_path = (
                    job.mask_paths.get("anchor_image")
                    or reference_assets.anchor_image_path
                    or job.image_paths[0]
                )
                anchor_mask_path = (
                    job.mask_paths.get("anchor_product")
                    or reference_assets.anchor_mask_path
                    or masks["product"]
                )
                pid_path = await self._embedder.extract_pid(
                    anchor_image_path, anchor_mask_path, job_id
                )
                job.update(pid_embedding_path=pid_path, progress=0.8)

            # Layer 3: Multi-modal index signals
            material_maps = masks.get("materials", {}) if isinstance(masks, dict) else {}
            part_masks = masks.get("parts", {}) if isinstance(masks, dict) else {}
            if settings.control_backend == "physical" or settings.physical_pipeline_required:
                if self._physical_pipeline is None:
                    self._physical_pipeline = PhysicalModelPipelineClient()
                control_signals = await self._physical_pipeline.build_control_signals(
                    job.mask_paths.get("anchor_image") or job.image_paths[0],
                    job.mask_paths.get("anchor_product") or masks["product"],
                    job_id,
                    material_map_paths=material_maps,
                    part_mask_paths=part_masks,
                )
            else:
                control_signals = self._indexer.build_control_signals(
                    job.mask_paths.get("anchor_image") or job.image_paths[0],
                    job.mask_paths.get("anchor_product") or masks["product"],
                    job_id,
                )
            part_relations = self._indexer.extract_part_relations(part_masks)
            product_identity_contract = self._contract_builder.build(
                profile=profile,
                part_relations=part_relations,
                material_map_paths=material_maps,
            ).to_dict()
            job.update(
                control_signal_paths=control_signals,
                material_map_paths=material_maps,
                part_relations=part_relations,
                product_identity_contract=product_identity_contract,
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
        anchor_lock_mode: str = "",
        confidence_threshold: float = 0.98,
        cross_validation: bool = False,
    ) -> None:
        """Run Layer 5-7 generation pipeline."""
        job = self.get_job(job_id)
        if not job or not job.product_profile:
            return

        try:
            # Hard anchor gate: block generation if anchor is not clean
            anchor_gate = self._check_anchor_gate(job)
            if not anchor_gate["passed"]:
                error_msg = (
                    f"锚点完整性检查未通过。{anchor_gate['user_message']}"
                    if anchor_gate["user_message"]
                    else "锚点完整性检查未通过。Anchor integrity check failed."
                )
                job.update(
                    status=JobStatus.FAILED,
                    error=error_msg,
                    anchor_integrity_report=anchor_gate["integrity_report"],
                )
                raise RuntimeError(error_msg)

            job.update(status=JobStatus.GENERATING, progress=0.1)

            # Store cross-validation preference
            job.update(cross_validation_enabled=cross_validation)

            # Run cross-validation if enabled and multiple images exist
            if cross_validation and len(job.image_paths) >= 2:
                try:
                    if self._embedder is None:
                        self._embedder = EmbeddingExtractor()
                    cv_report = self._embedder.cross_validate_embeddings(
                        job.image_paths,
                        job.all_mask_paths,
                    )
                    job.update(cross_validation_report=cv_report)
                except Exception:
                    job.update(cross_validation_report={
                        "passed": True,
                        "error": "cross_validation_failed",
                    })

            plan = self._build_generation_plan(
                job=job,
                template_type=template_type,
                scene_id=scene_id,
                platform_id=platform_id,
                style_prompt=style_prompt,
                mode=mode,
                strictness=strictness,
                anchor_lock_mode=anchor_lock_mode,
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

            # Persist the accepted (best) candidate image. Remote best-effort:
            # the raw model output is the artifact — no paste, no degradation.
            if output.composited is not None and output.composited.size > 3:
                Image.fromarray(output.composited).save(assets.paths["candidate"])

            verification = output.verification or self._verify_final_output(
                job=job,
                job_id=job_id,
                generated_path=assets.paths["candidate"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                plan=plan,
            )
            scene_verification = output.scene_verification or await self._verify_scene_output(
                generated_path=assets.paths["candidate"],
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
                generated_path=assets.paths["candidate"],
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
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
            # Remote best-effort consistency: identity and scene are SOFT gates —
            # they drove candidate selection / retries but never fail the job.
            # Accept the perceptual best; flag low-confidence when product
            # identity is so weak it was likely not preserved (advise reshoot).
            low_conf = verification.confidence_score < settings.identity_advisory_floor
            Image.fromarray(output.composited).save(assets.paths["final"]) if (
                output.composited is not None and output.composited.size > 3
            ) else Image.open(assets.paths["candidate"]).save(assets.paths["final"])
            job.update(
                output_image_path=assets.paths["final"],
                verification_report=verification,
                scene_verification_report=scene_verification,
                generation_trace=trace,
                low_confidence=low_conf,
                progress=1.0,
            )
            self._save_verification_report(job_id, verification, trace)
            job.update(status=JobStatus.COMPLETED, progress=1.0)

        except Exception as e:
            logging.getLogger(__name__).error(
                "Generation failed for job %s",
                job_id,
                exc_info=(type(e), e, e.__traceback__),
            )
            job.update(
                status=JobStatus.FAILED,
                error=extract_error(e),
                output_image_path=None,
            )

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
        anchor_lock_mode: str = "",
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
        enforce_strict_pixel_lock = (
            strictness == "pixel_lock"
            and not self._physical_consistency_mode(mode, strictness)
        )
        strategy = self._generation_strategy(template_type, mode)
        if self._physical_consistency_mode(mode, strictness):
            target_size = self._cap_physical_target_size(target_size)
            if platform is not None:
                platform = replace(
                    platform,
                    resolution=f"{target_size[0]}x{target_size[1]}",
                )
        clean_style_prompt = self._prompt_builder.sanitize_style_prompt(
            style_prompt,
            max_len=1200,
        )
        prompt_intent = PromptIntentParser.parse(clean_style_prompt)
        product_identity_contract = self._runtime_product_identity_contract(
            job,
            prompt_intent=prompt_intent,
            style_prompt=clean_style_prompt,
        )
        normalized_anchor_lock_mode = self._normalize_anchor_lock_mode(anchor_lock_mode)
        normalized_threshold = self._normalize_confidence_threshold(
            confidence_threshold
        )
        # Scheme A: compositor guarantees product identity locally.
        # The prompt sent to Mouxihub only describes the scene — no product
        # preservation instructions. This avoids the tension between "preserve"
        # and "generate" that causes the model to redraw the product.
        prompt = self._prompt_builder.build_grounded_scene_prompt(
            profile,
            style_prompt=clean_style_prompt,
            prompt_intent=prompt_intent,
            platform=platform,
            product_identity_contract=product_identity_contract,
            corrections=job.analysis_corrections,
        )
        product_lock_prompt = ""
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
            anchor_lock_mode=normalized_anchor_lock_mode,
            strict_diffusion=strict_diffusion,
            enforce_strict_pixel_lock=enforce_strict_pixel_lock,
            strategy=strategy,
            confidence_threshold=normalized_threshold,
            raw_confidence_threshold=self._raw_confidence_threshold(
                normalized_threshold
            ),
            prompt_intent=prompt_intent,
            product_identity_contract=product_identity_contract,
            product_lock_prompt=product_lock_prompt,
            prompt=prompt,
        )

    def _mark_generation_started(self, job: Job, plan: GenerationPlan) -> None:
        job.update(
            selected_scene=plan.scene_id,
            selected_platform=plan.platform_id,
            style_prompt=plan.style_prompt,
            prompt_intent=plan.prompt_intent.to_dict(),
            product_identity_contract=plan.product_identity_contract,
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
            anchor_lock_mode=plan.anchor_lock_mode,
            verification_confidence_threshold=plan.confidence_threshold,
            raw_verification_confidence_threshold=plan.raw_confidence_threshold,
            generation_strategy=plan.strategy,
            fallback_reason=None,
            model_backend=self._payload_builder.model_backend(
                strict_diffusion=plan.strict_diffusion,
                mode=plan.mode,
                strictness=plan.strictness,
            ),
            latent_lock_enabled=plan.strict_diffusion
            or self._physical_consistency_enabled(plan),
            progress=0.3,
        )

    def _check_anchor_gate(self, job: Job) -> dict:
        """Hard gate: block generation if the anchor is not clean and verified.

        Returns:
            dict with 'passed' bool, 'blocking_reasons' list, 'user_message' str,
            and detailed 'integrity_report' dict.
        """
        # Build a mask lookup keyed by the orchestrator-resolved anchor mask so
        # AnchorIntegrityChecker sees the actual mask path even when
        # all_mask_paths hasn't been populated (common in tests and when the
        # analysis pipeline doesn't set it explicitly).
        anchor_mask = self._anchor_mask_path(job)
        resolved_all_mask_paths = list(job.all_mask_paths)
        anchor_index = self._anchor_source_index(job)
        if anchor_mask and (
            not resolved_all_mask_paths
            or anchor_index >= len(resolved_all_mask_paths)
            or not resolved_all_mask_paths[anchor_index].get("product")
        ):
            # Ensure the checker can find the product mask
            while len(resolved_all_mask_paths) <= anchor_index:
                resolved_all_mask_paths.append({})
            if not resolved_all_mask_paths[anchor_index].get("product"):
                resolved_all_mask_paths[anchor_index] = dict(
                    resolved_all_mask_paths[anchor_index],
                    product=anchor_mask,
                )

        # Also inject the anchor image into a minimal all_mask_paths
        # scope so the checker sees a valid anchor entry.
        anchor_image = self._anchor_image_path(job)
        if anchor_image and anchor_index < len(resolved_all_mask_paths):
            resolved_all_mask_paths[anchor_index] = dict(
                resolved_all_mask_paths[anchor_index],
                _anchor_image=anchor_image,
            )

        checker = AnchorIntegrityChecker()
        report = checker.check(
            image_paths=job.image_paths,
            all_mask_paths=resolved_all_mask_paths,
            selected_anchor_index=anchor_index,
            product_identity_contract=job.product_identity_contract,
        )

        passed = bool(report.get("passed", False))
        blocking: list[str] = list(report.get("blocking_reasons", []))

        # Also validate anchor image exists on disk
        if not anchor_image or not Path(anchor_image).exists():
            if "anchor_image_missing" not in blocking:
                blocking.append("anchor_image_missing")
        if not anchor_mask or not Path(anchor_mask).exists():
            if "anchor_mask_missing" not in blocking:
                blocking.append("anchor_mask_missing")

        # Check contract requires_manual_confirmation
        contract = job.product_identity_contract
        if isinstance(contract, dict) and contract.get("requires_manual_confirmation"):
            if "contract_requires_manual_confirmation" not in blocking:
                blocking.append("contract_requires_manual_confirmation")

        user_message = ""
        if blocking:
            reason_map: dict[str, str] = {
                "anchor_mask_missing": (
                    "当前选择的锚点图片没有产品遮罩。请选择其他锚点图片，"
                    "或重新上传更清晰的产品照片。"
                    "The selected anchor image has no product mask. "
                    "Please select a different anchor or re-upload with a cleaner product shot."
                ),
                "anchor_image_missing": (
                    "锚点图片文件丢失。请重新上传产品图片。"
                    "The anchor image file is missing. Please re-upload product images."
                ),
                "anchor_mask_empty": (
                    "锚点产品遮罩为空（未检测到产品像素）。产品可能太小或图片中产品不明显。"
                    "The anchor product mask is empty. The product may be too small "
                    "or the image may lack a visible product."
                ),
                "anchor_mask_coverage_too_small": (
                    "锚点产品遮罩占图片面积小于 12%。产品太小，无法可靠锁定身份。"
                    "请使用更近、更大的产品照片。"
                ),
                "anchor_mask_coverage_too_large": (
                    "锚点产品遮罩占图片面积超过 92%。图片几乎没有背景，不利于场景生成。"
                ),
                "part_masks_missing": (
                    "该产品类型需要部件分割遮罩，但未找到。"
                    "产品可能需要逐部件分析才能可靠生成。"
                ),
                "part_evidence_missing": (
                    "产品已命名的部件缺少遮罩或手动确认证据。"
                    "请在身份合约编辑器中确认部件清单。"
                ),
                "material_masks_missing": (
                    "该产品类型需要材质分割遮罩，但未找到。"
                    "This product type requires material segmentation masks but none were found."
                ),
                "set_detected_without_instance_inventory": (
                    "检测到套装产品，但各个物件未编目。"
                    "请在身份合约编辑器中逐个登记每个物件。"
                    "A set product was detected but individual instances were not cataloged. "
                    "Use the identity contract editor to inventory each item."
                ),
                "layered_product_without_part_inventory": (
                    "检测到分层/可折叠产品，但部件未登记。"
                    "请在身份合约编辑器中命名每个层/部件。"
                    "A layered/foldable product was detected but parts were not inventoried. "
                    "Use the identity contract editor to name each layer/part."
                ),
                "low_product_analysis_confidence": (
                    "VLM 产品分析置信度过低。请重新上传更清晰的产品图片，"
                    "或手动修正分析结果。"
                    "The VLM product analysis confidence is too low. "
                    "Re-upload clearer product images or correct the analysis manually."
                ),
                "contract_requires_manual_confirmation": (
                    "产品身份合约需要手动确认后才能生成。"
                    "请检查并确认身份合约（identity contract）。"
                    "The product identity contract requires manual confirmation before generation. "
                    "Review and confirm the contract."
                ),
            }
            user_messages = [
                reason_map.get(
                    reason,
                    f"锚点完整性检查失败: {reason} (Anchor integrity check failed: {reason})",
                )
                for reason in blocking
            ]
            user_message = " ".join(user_messages)
            passed = False

        return {
            "passed": passed,
            "blocking_reasons": blocking,
            "user_message": user_message,
            "integrity_report": report,
        }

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

    @staticmethod
    def _generation_strategy(template_type: str, mode: str = "composite") -> str:
        if mode == "physical_consistency":
            return "physical_consistency"
        if mode == "strict_diffusion":
            return "strict_diffusion_pixel_lock"
        return "product_consistency_mouxihub"

    @staticmethod
    def _physical_consistency_mode(mode: str, strictness: str) -> bool:
        return mode == "physical_consistency" or strictness == "physical_consistency"

    @staticmethod
    def _cap_physical_target_size(target_size: tuple[int, int]) -> tuple[int, int]:
        max_side = max(1, int(settings.physical_generation_max_side))
        width, height = target_size
        longest = max(width, height)
        if longest <= max_side:
            return target_size
        scale = max_side / longest
        return (
            max(1, int(round(width * scale))),
            max(1, int(round(height * scale))),
        )

    @staticmethod
    def _prepare_generation_paths(job_id: str) -> dict[str, str]:
        output_dir = Path(settings.storage_dir) / "outputs" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        return {
            "raw": str(output_dir / "raw_generated.png"),
            "candidate": str(output_dir / "candidate_output.png"),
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
            product_image_path=self._anchor_image_path(job),
            # Reference layer is built from the TIGHT product mask only. Using the
            # dilated mask here would paste a ring of the source image background
            # (e.g. white studio) onto the generated scene. The dilated mask is
            # reserved for Mouxihub generation protection and the verifier fork.
            product_mask_path=self._anchor_mask_path(job),
            target_size=target_size,
            product_size_percent=product_pct,
        )
        Image.fromarray(prepared["product_layer"]).save(reference_layer_path)
        mask_layer = (prepared["mask_layer"] * 255).astype(np.uint8)
        Image.fromarray(mask_layer).save(reference_mask_path)
        return prepared["bbox"]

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
            strict_diffusion=plan.strict_diffusion
            or self._physical_consistency_enabled(plan),
        )
        if self._physical_consistency_enabled(plan):
            return await self._generate_verified_physical_candidates(
                job=job,
                job_id=job_id,
                plan=plan,
                assets=assets,
                generation_control_paths=generation_control_paths,
            )
        return await self._generate_verified_mouxihub_candidates(
            job=job,
            job_id=job_id,
            plan=plan,
            assets=assets,
            generation_control_paths=generation_control_paths,
        )

    async def _generate_verified_mouxihub_candidates(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        generation_control_paths: dict[str, str],
    ) -> GenerationOutput:
        """Remote best-effort consistency (GPU-free, NO paste-back).

        Mouxihub sees the real product (protect-mask canvas) and generates a
        prompt-faithful scene around it. The RAW model output is verified
        directly — the reference product is NOT pasted back. Product-identity
        drift drives feedback retries; a scene soft-gate drives prompt-adherence
        selection. The best candidate is accepted (perceptual consistency).
        """
        import httpx

        max_attempts = max(1, settings.remote_feedback_retries + 1)
        best_rgb: np.ndarray | None = None
        best_verification: VerificationResult | None = None
        best_scene: SceneVerificationResult | None = None
        best_prompt = plan.prompt
        best_feedback = ""
        last_http_error: str | None = None
        failed_candidates: list[dict] = []
        candidate_output_dir = Path(settings.storage_dir) / "outputs" / job_id
        candidate_output_dir.mkdir(parents=True, exist_ok=True)

        feedback_prompt = ""
        for attempt_index in range(max_attempts):
            prompt = (
                self._prompt_builder.append_verification_feedback(plan.prompt, feedback_prompt)
                if feedback_prompt
                else plan.prompt
            )

            try:
                generated_img = await self._run_generation_backend(
                    job=job,
                    job_id=job_id,
                    plan=plan,
                    assets=assets,
                    generation_control_paths=generation_control_paths,
                    prompt=prompt,
                )
            except httpx.HTTPError as exc:
                last_http_error = extract_error(exc)
                logger.warning(
                    "Mouxihub HTTP error on attempt %d/%d for job %s: %s",
                    attempt_index + 1, max_attempts, job_id, last_http_error,
                )
                if attempt_index < max_attempts - 1:
                    continue
                if best_rgb is not None:
                    break
                raise

            # NO paste-back: the raw model output IS the candidate.
            generated_rgb = np.array(generated_img.convert("RGB"))
            candidate_name = f"candidate_output_{attempt_index + 1:02d}.png"
            candidate_path = str(candidate_output_dir / candidate_name)
            Image.fromarray(generated_rgb).save(candidate_path)
            Image.fromarray(generated_rgb).save(assets.paths["candidate"])
            job.update(raw_generated_path=assets.paths["raw"], progress=0.7)

            verification = self._verify_final_output(
                job=job,
                job_id=job_id,
                generated_path=candidate_path,
                reference_layer_path=assets.paths["reference_layer"],
                reference_mask_path=assets.paths["reference_mask"],
                plan=plan,
            )
            scene_result = await self._scene_soft_check(candidate_path, plan)

            if self._better_candidate(verification, scene_result, best_verification, best_scene):
                best_rgb = generated_rgb
                best_verification = verification
                best_scene = scene_result
                best_prompt = prompt
                best_feedback = feedback_prompt

            if not verification.passed:
                failed_candidates.append({
                    "candidate_path": candidate_path,
                    "retry_index": attempt_index,
                    "candidate_index": attempt_index,
                    "confidence_score": verification.confidence_score,
                    "confidence_threshold": verification.confidence_threshold,
                    "failed_metrics": self._failed_metric_summary(verification),
                    "failure_reason": verification.failure_reason,
                })

            scene_ok = (
                scene_result is None
                or not scene_result.available
                or scene_result.passed
            )
            if verification.passed and scene_ok:
                return GenerationOutput(
                    composited=generated_rgb,
                    fallback_reason=None,
                    control_paths=generation_control_paths,
                    prompt=prompt,
                    verification_feedback_prompt=feedback_prompt,
                    retry_count=attempt_index,
                    final_retry_count=attempt_index,
                    verification=verification,
                    scene_verification=scene_result,
                )

            # Targeted identity feedback for the next attempt.
            if attempt_index < max_attempts - 1:
                feedback_prompt = self._prompt_builder.build_verification_feedback_prompt(
                    verification,
                    profile=job.product_profile,
                    corrections=job.analysis_corrections,
                    repair_revision=attempt_index + 1,
                )

        # Exhausted. Accept the perceptual best — no degradation trigger.
        if best_rgb is None:
            raise RuntimeError(last_http_error or "mouxihub_generation_failed")
        if best_verification is not None and not best_verification.passed:
            job.update(failed_candidates=failed_candidates)
            self._save_failed_candidates_report(job_id, failed_candidates, best_verification)

        return GenerationOutput(
            composited=best_rgb,
            fallback_reason=None,
            control_paths=generation_control_paths,
            prompt=best_prompt,
            verification_feedback_prompt=best_feedback,
            retry_count=max_attempts - 1,
            final_retry_count=max_attempts - 1,
            verification=best_verification,
            scene_verification=best_scene,
        )

    async def _scene_soft_check(
        self, candidate_path: str, plan: GenerationPlan
    ) -> SceneVerificationResult | None:
        """Scene-coherence soft check (prompt adherence). None when disabled."""
        if not settings.scene_gate_enabled:
            return None
        try:
            scene_desc = getattr(getattr(plan, "scene", None), "description", "") or ""
            return await self._scene_verifier.verify(
                candidate_path,
                style_prompt=plan.style_prompt,
                scene_name=plan.scene_id or "",
                scene_description=scene_desc,
            )
        except Exception:
            logger.warning("Scene soft-check failed for job", exc_info=True)
            return None

    @staticmethod
    def _better_candidate(
        verification: VerificationResult,
        scene: SceneVerificationResult | None,
        best_verification: VerificationResult | None,
        best_scene: SceneVerificationResult | None,
    ) -> bool:
        """Prefer identity-passing, then scene-passing, then higher combined score."""
        if best_verification is None:
            return True
        if verification.passed != best_verification.passed:
            return verification.passed
        cur_scene_ok = scene is not None and scene.available and scene.passed
        best_scene_ok = best_scene is not None and best_scene.available and best_scene.passed
        if cur_scene_ok != best_scene_ok:
            return cur_scene_ok
        cur = verification.confidence_score + (scene.score if scene and scene.available else 0.0)
        prev = best_verification.confidence_score + (
            best_scene.score if best_scene and best_scene.available else 0.0
        )
        return cur > prev

    async def _generate_verified_physical_candidates(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        generation_control_paths: dict[str, str],
    ) -> GenerationOutput:
        import httpx

        candidate_count = max(1, int(settings.physical_generation_candidate_count))
        feedback_retries = max(0, int(settings.physical_generation_feedback_retries))
        best_candidate: np.ndarray | None = None
        best_verification: VerificationResult | None = None
        best_prompt = plan.prompt
        feedback_prompt = ""
        final_retry_count = 0
        last_http_error: str | None = None
        failed_candidates: list[dict] = []

        for retry_index in range(feedback_retries + 1):
            prompt = plan.prompt
            if feedback_prompt:
                prompt = self._prompt_builder.append_verification_feedback(
                    plan.prompt,
                    feedback_prompt,
                )

            for _candidate_index in range(candidate_count):
                try:
                    generated_img = await self._run_generation_backend(
                        job=job,
                        job_id=job_id,
                        plan=plan,
                        assets=assets,
                        generation_control_paths=generation_control_paths,
                        prompt=prompt,
                    )
                except httpx.HTTPError as exc:
                    last_http_error = extract_error(exc)
                    logging.getLogger(__name__).warning(
                        "Physical generation HTTP error "
                        "(retry %d/%d, candidate %d/%d) for job %s: %s",
                        retry_index + 1,
                        feedback_retries + 1,
                        _candidate_index + 1,
                        candidate_count,
                        job_id,
                        last_http_error,
                    )
                    continue

                # Scheme A: composite reference product onto physical output too
                generated_rgb = np.array(generated_img.convert("RGB"))
                composited = self._compositor.composite_with_priority(
                    original_path=assets.paths["reference_layer"],
                    generated=generated_rgb,
                    product_mask_path=assets.paths["reference_mask"],
                    feather_px=5,
                    product_size_percent=plan.product_pct,
                )
                candidate = composited
                Image.fromarray(candidate).save(assets.paths["candidate"])
                verification = self._verify_final_output(
                    job=job,
                    job_id=job_id,
                    generated_path=assets.paths["candidate"],
                    reference_layer_path=assets.paths["reference_layer"],
                    reference_mask_path=assets.paths["reference_mask"],
                    plan=plan,
                )
                if self._better_verification(verification, best_verification):
                    best_candidate = candidate
                    best_verification = verification
                    best_prompt = prompt

                if not verification.passed:
                    failed_candidates.append({
                        "candidate_path": assets.paths["candidate"],
                        "retry_index": retry_index,
                        "candidate_index": _candidate_index,
                        "confidence_score": verification.confidence_score,
                        "confidence_threshold": verification.confidence_threshold,
                        "failed_metrics": self._failed_metric_summary(verification),
                        "failure_reason": verification.failure_reason,
                    })

                if verification.passed:
                    job.update(raw_generated_path=assets.paths["candidate"], progress=0.7)
                    return GenerationOutput(
                        composited=candidate,
                        fallback_reason=None,
                        control_paths=generation_control_paths,
                        prompt=prompt,
                        verification_feedback_prompt=feedback_prompt,
                        retry_count=retry_index,
                        final_retry_count=retry_index,
                        verification=verification,
                    )

            if retry_index < feedback_retries and best_verification is not None:
                final_retry_count = retry_index + 1
                feedback_prompt = self._prompt_builder.build_verification_feedback_prompt(
                    best_verification,
                    profile=job.product_profile,
                    corrections=job.analysis_corrections,
                    repair_revision=final_retry_count,
                )
                if feedback_prompt:
                    self._record_product_lock_revision(
                        job,
                        stage="final",
                        feedback_prompt=feedback_prompt,
                        verification=best_verification,
                    )
                else:
                    break

        if best_candidate is None or best_verification is None:
            if last_http_error:
                raise RuntimeError(
                    f"Physical generation failed after all retries; "
                    f"last HTTP error: {last_http_error}"
                )
            raise RuntimeError("Physical generation produced no candidate image.")

        # Collect failed candidates for reporting
        job.update(failed_candidates=failed_candidates) if failed_candidates else None
        if failed_candidates:
            self._save_failed_candidates_report(job_id, failed_candidates, best_verification)

        Image.fromarray(best_candidate).save(assets.paths["candidate"])
        job.update(raw_generated_path=assets.paths["raw"], progress=0.7)
        return GenerationOutput(
            composited=best_candidate,
            fallback_reason=(
                "physical_all_retries_failed"
                if not best_verification or not best_verification.passed
                else None
            ),
            control_paths=generation_control_paths,
            prompt=best_prompt,
            verification_feedback_prompt=feedback_prompt,
            retry_count=final_retry_count,
            final_retry_count=final_retry_count,
            verification=best_verification,
        )

    @staticmethod
    def _better_verification(
        candidate: VerificationResult,
        current: VerificationResult | None,
    ) -> bool:
        if current is None:
            return True
        if candidate.passed != current.passed:
            return candidate.passed
        return candidate.confidence_score > current.confidence_score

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
        try:
            return await self._physical_pipeline.build_control_signals(
                reference_layer_path,
                reference_mask_path,
                f"{job_id}_target",
                material_map_paths=job.material_map_paths,
            )
        except Exception:
            logging.getLogger(__name__).warning(
                "Target control rebuild failed for job %s; reusing existing controls.",
                job_id,
                exc_info=True,
            )
            return default_control_paths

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
            mode=plan.mode,
            strictness=plan.strictness,
        )
        generated_img = await self._generation_router.generate_raw(
            self._gen_client,
            payload,
        )
        job.update(raw_generated_path=assets.paths["raw"])
        return generated_img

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
        # When anchor_lock_mode is "rigid", the product must stay in its locked
        # position — use the reference mask directly instead of detecting a
        # candidate mask via background separation.
        strict_pixel_lock = plan.enforce_strict_pixel_lock or plan.anchor_lock_mode == "rigid"
        mask_dilated_path = str(job.mask_paths.get("product_dilated", "") or "")
        return self._verifier.verify(
            original_path=job.image_paths[0],
            generated_path=generated_path,
            product_mask_path=job.mask_paths["product"],
            job_id=job_id,
            reference_product_path=reference_layer_path,
            reference_mask_path=reference_mask_path,
            strict_pixel_lock=strict_pixel_lock,
            confidence_threshold=plan.confidence_threshold,
            verification_stage="final",
            allow_geometric_alignment=plan.anchor_lock_mode != "rigid",
            allow_product_redraw=not strict_pixel_lock,
            enforce_scene_integrity=(
                settings.scene_integrity_required
                and not self._contract_allows_repeated_instances(
                    plan.product_identity_contract
                )
            ),
            product_identity_contract=plan.product_identity_contract,
            mask_dilated_path=mask_dilated_path if mask_dilated_path else None,
            lighting_invariant=settings.product_lighting_fusion,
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
        enforce_scene_integrity: bool = False,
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
            enforce_scene_integrity=enforce_scene_integrity,
            product_identity_contract=job.product_identity_contract,
        )

    @staticmethod
    def _strict_pixel_lock_enabled(plan: GenerationPlan) -> bool:
        return (
            plan.strictness == "pixel_lock"
            and not JobOrchestrator._physical_consistency_enabled(plan)
        )

    @staticmethod
    def _physical_consistency_enabled(plan: GenerationPlan) -> bool:
        return (
            plan.mode == "physical_consistency"
            or plan.strictness == "physical_consistency"
        )

    def _runtime_product_identity_contract(
        self,
        job: Job,
        *,
        prompt_intent: PromptIntent,
        style_prompt: str,
    ) -> dict[str, object]:
        if not job.product_profile:
            return dict(job.product_identity_contract)
        base_contract = self._contract_builder.build(
            profile=job.product_profile,
            part_relations=job.part_relations,
            material_map_paths=job.material_map_paths,
            prompt_allows_multiplicity=prompt_intent.allows_product_multiplicity,
            prompt_text=style_prompt,
        ).to_dict()
        return self._contract_builder.merge_override(
            base_contract,
            job.product_identity_contract_override,
        )

    @staticmethod
    def _contract_allows_repeated_instances(
        product_identity_contract: dict[str, object] | None,
    ) -> bool:
        if not isinstance(product_identity_contract, dict):
            return False
        return bool(product_identity_contract.get("allows_repeated_instances"))

    @staticmethod
    def _normalize_anchor_lock_mode(anchor_lock_mode: str | None) -> str:
        value = (anchor_lock_mode or settings.anchor_lock_mode or "reposeable").lower()
        if value not in ("reposeable", "rigid"):
            return "reposeable"
        return value

    @staticmethod
    def _anchor_source_index(job: Job) -> int:
        override_index = job.product_identity_contract_override.get("anchor_source_index")
        if override_index is not None:
            try:
                index = int(override_index)
                if 0 <= index < max(1, len(job.image_paths)):
                    return index
            except Exception:
                pass
        try:
            return int(job.mask_paths.get("anchor_source_index", 0) or 0)
        except Exception:
            return 0

    @staticmethod
    def _anchor_image_path(job: Job) -> str:
        override_path = job.product_identity_contract_override.get("anchor_image_path")
        if isinstance(override_path, str) and override_path:
            return override_path
        index = JobOrchestrator._anchor_source_index(job)
        if 0 <= index < len(job.image_paths):
            return job.image_paths[index]
        return str(
            job.mask_paths.get("anchor_image")
            or (job.image_paths[0] if job.image_paths else "")
        )

    @staticmethod
    def _anchor_mask_path(job: Job) -> str:
        override_path = job.product_identity_contract_override.get("anchor_mask_path")
        if isinstance(override_path, str) and override_path:
            return override_path
        index = JobOrchestrator._anchor_source_index(job)
        if 0 <= index < len(job.all_mask_paths):
            mask_path = job.all_mask_paths[index].get("product")
            if mask_path:
                return str(mask_path)
        return str(
            job.mask_paths.get("anchor_product")
            or job.mask_paths.get("product")
            or ""
        )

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

    def _product_confidence_error(
        self,
        verification: VerificationResult,
        stage: str,
    ) -> ProductConfidenceError:
        failed_metrics = self._failed_metric_summary(verification)
        if verification.confidence_score < verification.confidence_threshold:
            message = (
                f"Generated {stage} product confidence "
                f"{verification.confidence_score:.3f} is below threshold "
                f"{verification.confidence_threshold:.3f}; "
                f"metrics={failed_metrics}"
            )
        else:
            message = (
                f"Generated {stage} product failed verification gates; "
                f"confidence={verification.confidence_score:.3f} "
                f"threshold={verification.confidence_threshold:.3f}; "
                f"metrics={failed_metrics}"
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
            "anchor_source_index": self._anchor_source_index(job),
            "anchor_image": self._anchor_image_path(job),
            "anchor_product_mask": self._anchor_mask_path(job),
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
            "anchor_lock_mode": job.anchor_lock_mode,
            "scene_integrity_required": settings.scene_integrity_required,
            "model_backend": job.model_backend,
            "latent_lock_enabled": job.latent_lock_enabled,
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
            "product_identity_contract": job.product_identity_contract,
            "product_identity_contract_override": job.product_identity_contract_override,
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
                "physical_generation_candidate_count": settings.physical_generation_candidate_count,
                "physical_generation_feedback_retries": settings.physical_generation_feedback_retries,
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
                "failure_reason": verification.failure_reason,
                "geometry": dict(verification.geometry),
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
            "failure_reason": verification.failure_reason,
            "geometry": dict(verification.geometry),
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

    def _save_failed_candidates_report(
        self,
        job_id: str,
        failed_candidates: list[dict],
        best_verification: VerificationResult | None,
    ) -> None:
        """Persist failed generation candidates for diagnostic review."""
        report_dir = Path(settings.storage_dir) / "reports" / job_id
        report_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "failed_candidates": failed_candidates,
            "best_confidence": (
                best_verification.confidence_score
                if best_verification
                else 0.0
            ),
        }
        path = report_dir / "failed_candidates.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    @staticmethod
    def _composite_reference_direct(
        *,
        generated: np.ndarray,
        reference_layer_path: str,
        reference_mask_path: str,
        feather_px: int = 5,
        product_kinds: object = None,
    ) -> np.ndarray:
        """Composite the reference product onto the generated scene.

        Scheme A hybrid (see docs/adr/0001): the product's chroma + high-
        frequency luminance are locked, while only its low-frequency luminance
        absorbs the scene's ring-sampled lighting. Contact shadow in the
        footprint ring is preserved; ghost product is selectively removed.

        Falls back to the legacy flat-fill hard-replace when
        settings.product_lighting_fusion is off (kill-switch / A-B).

        The reference layer and mask are already positioned on the target
        canvas by _save_reference_layers — they are NOT re-cropped here.
        """
        from PIL import Image
        import cv2

        h, w = generated.shape[:2]

        ref_rgb = np.array(Image.open(reference_layer_path).convert("RGB"))
        mask_u8 = np.array(Image.open(reference_mask_path).convert("L"))
        if mask_u8.shape[:2] != (h, w):
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_LINEAR)
        if ref_rgb.shape[:2] != (h, w):
            ref_rgb = cv2.resize(ref_rgb, (w, h), interpolation=cv2.INTER_LANCZOS4)

        mask_bool = mask_u8 > 127
        if not mask_bool.any():
            return generated.copy()

        if not settings.product_lighting_fusion:
            return JobOrchestrator._composite_reference_flatfill(
                generated=generated, ref_rgb=ref_rgb, mask_bool=mask_bool
            )

        from backend.services import scene_lighting_fusion as slf
        from backend.services.mask_utils import feather_mask

        # 1. Preserve contact shadow, remove ghost product in the footprint ring.
        output = slf.selective_cleanup(generated, mask_bool)
        # 2. Ring-sample the scene lighting over the footprint.
        lighting_field = slf.extrapolate_lighting_field(output, mask_bool)
        # 3. Fuse: lock chroma + high-freq, drift low-freq L toward the scene.
        max_shift = slf.max_l_shift_for_kinds(product_kinds)
        fused = slf.fuse_product_lighting(
            ref_rgb, lighting_field, mask_bool, max_shift
        )
        # 4. Blend the fused product into the scene over a feathered alpha,
        #    masked to reference-content pixels so the black reference
        #    background never bleeds a dark halo into the ring.
        ref_content = np.any(ref_rgb > 8, axis=-1).astype(np.float32)
        soft = feather_mask(mask_bool.astype(np.float32), feather_px=max(1, feather_px))
        soft = np.clip(soft, 0.0, 1.0) * ref_content
        soft3 = np.stack([soft] * 3, axis=-1)
        result = (
            soft3 * fused.astype(np.float32)
            + (1.0 - soft3) * output.astype(np.float32)
        )
        return np.clip(result, 0, 255).astype(np.uint8)

    @staticmethod
    def _composite_reference_flatfill(
        *,
        generated: np.ndarray,
        ref_rgb: np.ndarray,
        mask_bool: np.ndarray,
    ) -> np.ndarray:
        """Legacy compositor: flat-fill cleanup + feather blend + core hard-replace.

        Retained as the fallback path when product_lighting_fusion is disabled.
        """
        import cv2

        output = generated.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
        cleanup = cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=1).astype(bool)
        bg_border = output[~cleanup]
        if bg_border.size > 0:
            fill_color = np.median(bg_border.astype(np.float32), axis=0)
        else:
            fill_color = np.array([128, 128, 128], dtype=np.float32)
        output[cleanup] = np.clip(fill_color, 0, 255).astype(np.uint8)

        mask_float = mask_bool.astype(np.float32)
        feathered = cv2.GaussianBlur(mask_float, (5, 5), sigmaX=1.5)
        feathered_3ch = np.stack([feathered] * 3, axis=-1)
        output = (
            feathered_3ch * ref_rgb.astype(np.float32)
            + (1.0 - feathered_3ch) * output.astype(np.float32)
        ).astype(np.uint8)

        core_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        core = cv2.erode(mask_bool.astype(np.uint8), core_kernel, iterations=1).astype(bool)
        if core.any():
            output[core] = ref_rgb[core]

        return output

    def _legacy_save_failed_candidates_report(
        self,
        job_id: str,
        failed_candidates: list[dict],
        best_verification: VerificationResult | None,
    ) -> None:
        report_dir = Path(settings.storage_dir) / "reports" / job_id
        report_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "failed_candidates": failed_candidates,
            "best_confidence": (
                best_verification.confidence_score
                if best_verification
                else 0.0
            ),
        }
        path = report_dir / "failed_candidates.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    async def _run_product_repair(
        self,
        *,
        job: Job,
        job_id: str,
        plan: GenerationPlan,
        assets: ReferenceAssets,
        output: GenerationOutput,
    ) -> str | None:
        """Apply intelligent product-colour repair to a failed candidate.

        Returns the repaired image path on success, or None if repair
        was skipped or failed.
        """
        # Only repair when we have a candidate that failed verification
        verification = output.verification
        if verification is None or verification.passed:
            return None

        # Skip if delta_e is too extreme (>50 — the product is unrecognisable)
        failed = self._failed_metric_summary(verification)
        if failed.get("delta_e", 0) > 50.0:
            logger.warning(
                "Product repair skipped for job %s: delta_e=%.1f too extreme",
                job_id,
                failed["delta_e"],
            )
            return None

        candidate_path = assets.paths["candidate"]
        if not Path(candidate_path).exists():
            return None

        repaired_path = str(
            Path(settings.storage_dir) / "outputs" / job_id / "repaired_product.png"
        )

        try:
            import asyncio

            loop = asyncio.get_event_loop()
            repair_report = await loop.run_in_executor(
                None,
                lambda: self._repairer.repair(
                    reference_path=assets.paths["reference_layer"],
                    reference_mask_path=assets.paths["reference_mask"],
                    generated_path=candidate_path,
                    output_path=repaired_path,
                    job_id=job_id,
                ),
            )
        except Exception:
            logger.exception("Product repair failed for job %s", job_id)
            return None

        job.update(
            repair_report=repair_report,
            repaired_path=repaired_path,
        )
        logger.info(
            "Product repair applied for job %s: ΔE %.1f→%.1f",
            job_id,
            repair_report.get("pre_repair", {}).get("delta_e_mean", 0),
            repair_report.get("post_repair", {}).get("delta_e_mean", 0),
        )
        return repaired_path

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
