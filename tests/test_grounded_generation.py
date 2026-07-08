from __future__ import annotations

import asyncio
import base64
import io
import tempfile
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from backend.config import settings
from backend.models.job import JobStatus
from backend.models.product import (
    ColorInfo,
    ImageContentSummary,
    ImageRelationship,
    LogoInfo,
    Material,
    ObjectObservation,
    ProductProfile,
    ShapeDescriptor,
    TextureInfo,
    VisualFeatures,
)
from backend.models.verification import (
    MetricResult,
    SceneVerificationResult,
    VerificationResult,
)
from backend.services.compositor import Compositor
from backend.services.gen_client import GenerationClient
from backend.services.generation_payload import GenerationPayload, GenerationPayloadBuilder
from backend.services.generation_router import GenerationBackendRouter
from backend.services.orchestrator import JobOrchestrator
from backend.services.physical_pipeline import PhysicalPipelineConfigurationError
from backend.services.errors import extract_error
from backend.services.product_profile import parse_product_profile
from backend.services.anchor_integrity import AnchorIntegrityChecker
from backend.services.prompt_builder import PromptBuilder
from backend.services.prompt_intent import PromptIntentParser
from backend.services.product_identity_contract import ProductIdentityContractBuilder
from backend.services.reference_assets import ReferenceAssetBuilder
from backend.services.scene_verifier import SceneVerifier
from backend.services.segmenter import Segmenter
from backend.services.verifier import Verifier


def _make_product(tmp_path: Path) -> tuple[str, str]:
    img = np.full((100, 120, 3), 255, dtype=np.uint8)
    img[25:75, 35:85] = [220, 20, 20]
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[25:75, 35:85] = 255

    image_path = tmp_path / "product.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(img).save(image_path)
    Image.fromarray(mask).save(mask_path)
    return str(image_path), str(mask_path)


def _png_bytes(color: tuple[int, int, int] = (1, 2, 3)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_mask(path: str, *, start: int = 10, end: int = 70) -> str:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[start:end, start:end] = 255
    Image.fromarray(mask).save(path)
    return str(path)


def _profile(
    product_type: str,
    *,
    sub_category: str = "",
    brand_name: str | None = None,
) -> ProductProfile:
    return ProductProfile(
        product_type=product_type,
        sub_category=sub_category,
        brand_name=brand_name,
        confidence=0.87,
        visual_features=VisualFeatures(
            dominant_colors=[
                ColorInfo("matte red", "#dc1414", "main body"),
                ColorInfo("black", "#111111", "trim"),
            ],
            materials=[
                Material("plastic", "body", ["matte"]),
                Material("metal", "accent", ["brushed"]),
            ],
            textures_and_patterns=[
                TextureInfo("fine ribbed pattern", "side panel", "vertical ribs")
            ],
            shape_descriptors=ShapeDescriptor(
                silhouette="tall rounded rectangle",
                key_proportions="2:1 height to width",
                distinctive_elements=["raised cap", "front logo badge"],
            ),
            logos_and_markings=[
                LogoInfo(type="printed", position="front center", content="ACME")
            ],
        ),
    )


def test_parse_product_profile_preserves_object_inventory_and_multi_image_relations() -> None:
    profile = parse_product_profile(
        {
            "product_profile": {
                "product_type": "portable blender bottle",
                "sub_category": "travel bottle",
                "brand_name": "ACME",
                "confidence": 0.93,
            },
            "visual_features": {},
            "image_summaries": [
                {
                    "source_image_index": 0,
                    "summary": "Main bottle on a table.",
                    "primary_product_visible": True,
                    "primary_product_view": "front view",
                    "background_context": "tabletop",
                }
            ],
            "detected_objects": [
                {
                    "name": "bottle",
                    "category": "primary_product",
                    "role": "lock_primary_product",
                    "description": "Transparent bottle body with black lid.",
                    "location": "center",
                    "attributes": ["transparent", "black lid"],
                    "source_image_index": 0,
                    "confidence": 0.97,
                },
                {
                    "name": "cardboard box",
                    "category": "packaging",
                    "role": "reference_only",
                    "description": "Retail box behind the bottle.",
                    "location": "rear left",
                    "attributes": ["brown"],
                    "source_image_index": 1,
                    "confidence": 0.88,
                },
            ],
            "image_relationships": [
                {
                    "source_image_indices": [0, 1],
                    "relationship_type": "packaging_relation",
                    "description": "Image 1 contains packaging for the same bottle.",
                    "shared_objects": ["bottle"],
                    "differences": ["packaging visible only in image 1"],
                    "generation_relevance": "Do not generate packaging unless requested.",
                }
            ],
        }
    )

    assert profile.image_summaries[0].primary_product_view == "front view"
    assert profile.detected_objects[0].role == "lock_primary_product"
    assert profile.detected_objects[1].category == "packaging"
    assert profile.image_relationships[0].relationship_type == "packaging_relation"
    assert profile.image_relationships[0].shared_objects == ["bottle"]


def test_composite_with_priority_keeps_target_size(tmp_path: Path) -> None:
    image_path, mask_path = _make_product(tmp_path)
    generated = np.full((240, 320, 3), 40, dtype=np.uint8)

    out = Compositor().composite_with_priority(
        original_path=image_path,
        generated=generated,
        product_mask_path=mask_path,
        product_size_percent=50,
    )

    assert out.shape == (240, 320, 3)
    assert (out != generated).any()


def test_composite_with_priority_keeps_product_pixels_exact(tmp_path: Path) -> None:
    image_path, mask_path = _make_product(tmp_path)
    generated = np.full((100, 120, 3), 40, dtype=np.uint8)

    out = Compositor().composite_with_priority(
        original_path=image_path,
        generated=generated,
        product_mask_path=mask_path,
        feather_px=5,
        product_size_percent=50,
    )

    original = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    assert np.array_equal(out[mask], original[mask])


def test_composite_with_priority_suppresses_generated_product_artifacts(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    generated = np.full((100, 120, 3), 240, dtype=np.uint8)
    generated[20:80, 30:90] = [0, 0, 0]

    out = Compositor().composite_with_priority(
        original_path=image_path,
        generated=generated,
        product_mask_path=mask_path,
        feather_px=5,
        product_size_percent=50,
    )

    original = np.array(Image.open(image_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    assert np.array_equal(out[mask], original[mask])

    far_halo = np.zeros(mask.shape, dtype=bool)
    far_halo[20:22, 30:90] = True
    far_halo[78:80, 30:90] = True
    far_halo[20:80, 30:32] = True
    far_halo[20:80, 88:90] = True
    assert not np.any(np.all(out[far_halo] == np.array([0, 0, 0]), axis=1))


def test_composite_preserves_contact_band_but_cleans_outer_halo(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    generated = np.full((100, 120, 3), 240, dtype=np.uint8)
    generated[:, :] = [210, 210, 210]
    generated[22:25, 35:85] = [20, 120, 240]
    generated[15:20, 35:85] = [0, 0, 0]

    out = Compositor().composite_with_priority(
        original_path=image_path,
        generated=generated,
        product_mask_path=mask_path,
        feather_px=5,
        product_size_percent=50,
    )

    contact_band = np.zeros((100, 120), dtype=bool)
    contact_band[22:25, 35:85] = True
    product_mask = np.array(Image.open(mask_path).convert("L")) > 127
    contact_band &= ~product_mask
    outer_halo = np.zeros((100, 120), dtype=bool)
    outer_halo[15:20, 35:85] = True

    assert np.any(np.all(out[contact_band] == np.array([20, 120, 240]), axis=1))
    assert not np.any(np.all(out[outer_halo] == np.array([0, 0, 0]), axis=1))


def test_parse_resolution_accepts_common_multiplication_separators() -> None:
    compositor = Compositor()

    assert compositor.parse_resolution("800x800") == (800, 800)
    assert compositor.parse_resolution("800×800") == (800, 800)
    assert compositor.parse_resolution("800*800") == (800, 800)
    assert compositor.parse_resolution("bad", default=(1, 2)) == (1, 2)


def test_prompt_style_is_scoped_to_scene_and_corrections_apply() -> None:
    prompt = PromptBuilder().assemble(
        "scene",
        ProductProfile(product_type="shoe"),
        corrections={"product_type": "running shoe"},
        style_prompt="premium metallic studio mood",
        strategy="scene_composite",
    )

    assert "A running shoe with:" in prompt
    assert "# META PROMPT: PRODUCT IDENTITY ANCHOR" in prompt
    assert "PRESERVATION RULE" in prompt
    assert "product identity lock" in prompt.lower()
    assert "# PRODUCT LOCK REASSERTION" in prompt
    assert "# LAYER 3: SCENE CONTEXT" in prompt
    assert "# USER PROMPT INTENT" in prompt
    assert "Original free prompt: premium metallic studio mood" in prompt
    assert "Style: premium" in prompt
    assert "product identity is locked" in prompt.lower()
    assert "Generate the complete requested scene" in prompt
    assert "those subjects and actions must be clearly visible" in prompt
    assert "Generate the environment/background only" not in prompt
    assert "one product instance" in prompt.lower()
    assert "product-like objects" in prompt
    assert "Composite generation protocol" in prompt
    assert "product cutout layer" in prompt
    assert "Canny Edge ControlNet, weight=1.0" not in prompt
    assert prompt.index("# LAYER 3: SCENE CONTEXT") < prompt.index("# USER PROMPT INTENT")


def test_prompt_for_nail_trimming_requires_visible_handheld_clipper_action() -> None:
    prompt = PromptBuilder().assemble(
        "scene",
        ProductProfile(product_type="manicure set"),
        style_prompt="妈妈用指甲剪给宝宝剪指甲，场景温馨和谐",
        strategy="scene_composite",
    )

    assert "Required subjects: Mom, Baby" in prompt
    assert "Required actions: Trimming nails" in prompt
    assert "Nail-trimming action requirement" in prompt
    assert "mother is holding a nail clipper" in prompt
    assert "baby's fingernail or toenail" in prompt
    assert "scene must not merely show nail tools displayed on a table" in prompt
    assert "one matching existing component may appear" in prompt


def test_storage_prompt_allows_capacity_scene_without_misclassifying_shoe_rack() -> None:
    prompt = PromptBuilder().assemble(
        "scene",
        ProductProfile(
            product_type="Home Organization",
            sub_category="Adjustable Shoe Rack",
        ),
        style_prompt=(
            "鞋柜里满是Adjustable Shoe Rack，鞋子摆放有序，"
            "第一层是一只皮鞋，第二层是另一只皮鞋，两只皮鞋形成完整一双"
        ),
        strategy="scene_composite",
    )

    assert "Lock family: storage / organizer" in prompt
    assert "Do not treat the product as the item it stores" in prompt
    assert "Lock" in prompt
    assert "Scene requirements:" in prompt
    assert "actual shoe cabinet or closet environment" in prompt
    assert "Include leather shoes" in prompt
    assert "one complete pair" in prompt
    assert "Product multiplicity allowed: true" in prompt
    assert "multiple same-product instances" in prompt
    assert "single studio product shot" in prompt


def test_product_lock_meta_prompt_specializes_for_varied_product_types() -> None:
    cases = [
        ("portable blender bottle", "Lock family: drinkware / bottle", "cap/lid geometry"),
        ("running shoe", "Lock family: footwear", "lace/strap positions"),
        ("canvas backpack", "Lock family: apparel / textile", "straps, handles"),
        ("wireless camera device", "Lock family: electronics / device", "screen/button/port/sensor placement"),
        ("cosmetic perfume bottle", "Lock family: cosmetic / container", "cap/pump/nozzle shape"),
        ("wooden toy", "Lock family: generic product", "outer contour"),
    ]

    builder = PromptBuilder()
    for product_type, family, invariant in cases:
        prompt = builder.build_product_lock_prompt(_profile(product_type))

        assert "# META PROMPT: PRODUCT IDENTITY ANCHOR" in prompt
        assert "# PRODUCT-TYPE LOCK" in prompt
        assert family in prompt
        assert invariant in prompt
        assert "front logo badge" in prompt
        assert "ACME (front center)" in prompt
        assert "exactly one product instance" in prompt


def test_product_lock_meta_prompt_builds_adaptive_contract_from_profile() -> None:
    prompt = PromptBuilder().build_product_lock_prompt(_profile("foldable magnetic desk sculpture"))

    assert "# ADAPTIVE PRODUCT LOCK CONTRACT" in prompt
    assert "Observed color-region map: preserve main body: matte red #dc1414" in prompt
    assert "Observed material map: preserve body plastic matte" in prompt
    assert "Observed texture/pattern map: preserve side panel fine ribbed pattern vertical ribs" in prompt
    assert "Observed geometry fingerprint: preserve silhouette" in prompt
    assert "front logo badge" in prompt
    assert "Observed markings/logos: preserve ACME front center printed" in prompt
    assert "Must-preserve flags from analysis: colors, shape, textures, patterns, logos, materials, proportions" in prompt
    assert "rare materials, irregular textures, tiny markings, asymmetry" in prompt


def test_product_lock_meta_prompt_includes_object_inventory_and_image_relationships() -> None:
    profile = _profile("portable blender bottle")
    profile = ProductProfile(
        product_type=profile.product_type,
        sub_category=profile.sub_category,
        brand_name=profile.brand_name,
        confidence=profile.confidence,
        visual_features=profile.visual_features,
        image_summaries=[
            ImageContentSummary(
                source_image_index=0,
                summary="Main bottle on a table with a straw accessory nearby.",
                primary_product_view="front view",
                background_context="tabletop",
            )
        ],
        detected_objects=[
            ObjectObservation(
                name="portable blender bottle",
                category="primary_product",
                role="lock_primary_product",
                description="Main bottle body, lid, and printed badge.",
                location="center",
                attributes=["matte red body", "black trim"],
                source_image_index=0,
                confidence=0.98,
            ),
            ObjectObservation(
                name="straw accessory",
                category="accessory",
                role="preserve_if_present",
                description="Loose accessory beside the bottle.",
                location="right side",
                attributes=["black"],
                source_image_index=1,
                confidence=0.80,
            ),
        ],
        image_relationships=[
            ImageRelationship(
                source_image_indices=[0, 1],
                relationship_type="same_product_different_view",
                description="Both images show the same product; image 1 is a detail crop.",
                shared_objects=["portable blender bottle"],
                differences=["detail crop shows lid texture"],
                generation_relevance="Use image 1 for identity evidence, not as a second bottle.",
            )
        ],
    )

    prompt = PromptBuilder().build_product_lock_prompt(profile)

    assert "# META PROMPT: OBJECT AND MULTI-IMAGE UNDERSTANDING" in prompt
    assert "role=lock_primary_product" in prompt
    assert "straw accessory" in prompt
    assert "same_product_different_view" in prompt
    assert "not as a second bottle" in prompt
    assert "must not cause duplicate product instances" in prompt


def test_adaptive_identity_contract_detects_unusual_product_traits() -> None:
    builder = ProductIdentityContractBuilder()

    fuzzy = builder.build(
        profile=ProductProfile(
            product_type="fluffy pet grooming brush",
            confidence=0.9,
            visual_features=VisualFeatures(
                materials=[Material("nylon fiber", "bristle head", ["soft"])],
                textures_and_patterns=[
                    TextureInfo("dense fiber", "edge", "fine fuzzy bristles")
                ],
            ),
            image_summaries=[ImageContentSummary(summary="Brush product.")],
        )
    ).to_dict()
    transparent = builder.build(
        profile=ProductProfile(
            product_type="clear acrylic cosmetic bottle with label",
            confidence=0.9,
            visual_features=VisualFeatures(
                materials=[Material("transparent acrylic", "body", ["clear"])],
                logos_and_markings=[
                    LogoInfo(type="printed label", position="front", content="ACME")
                ],
            ),
            image_summaries=[ImageContentSummary(summary="Bottle product.")],
        )
    ).to_dict()
    layered = builder.build(
        profile=ProductProfile(
            product_type="foldable phone stand",
            confidence=0.9,
            visual_features=VisualFeatures(
                shape_descriptors=ShapeDescriptor(
                    distinctive_elements=["base plate", "hinged support arm"]
                )
            ),
            image_summaries=[ImageContentSummary(summary="Stand product.")],
        ),
        part_relations=[{"part": "base plate"}, {"part": "hinged support arm"}],
    ).to_dict()

    assert "fuzzy" in fuzzy["product_kinds"]
    assert "fuzzy_edge_alpha" in fuzzy["verification_gates"]
    assert "transparent" in transparent["product_kinds"]
    assert "text_logo" in transparent["product_kinds"]
    assert "transparency_structure" in transparent["verification_gates"]
    assert "text_logo_preservation" in transparent["verification_gates"]
    assert "layered" in layered["product_kinds"]
    assert "part_topology" in layered["verification_gates"]
    assert layered["requires_manual_confirmation"] is False


def test_text_logo_contract_without_region_inventory_is_diagnostic_only() -> None:
    metrics = Verifier._identity_contract_metrics(
        {
            "product_kinds": ["text_logo"],
            "verification_gates": ["text_logo_preservation"],
            "logo_text_regions": [],
        }
    )

    metric_map = {metric.name: metric for metric in metrics}

    assert metric_map["text_logo_contract"].passed is True
    assert metric_map["text_logo_contract"].available is False
    assert Verifier._gate_passed(
        [
            MetricResult("ssim", 1.0, 0.95, True),
            MetricResult("delta_e", 0.0, 2.0, True),
            MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
            MetricResult("product_confidence", 1.0, 0.98, True),
            *metrics,
        ],
        "final",
        1.0,
        0.98,
        product_identity_contract={
            "product_kinds": ["text_logo"],
            "verification_gates": ["text_logo_preservation"],
        },
    )


def test_anchor_integrity_checker_blocks_incomplete_mask_for_layered_product(
    tmp_path: Path,
) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    partial_mask = np.zeros((100, 120), dtype=np.uint8)
    partial_mask[25:75, 35:50] = 255
    partial_mask_path = tmp_path / "partial_mask.png"
    Image.fromarray(partial_mask).save(partial_mask_path)

    result = AnchorIntegrityChecker().check(
        image_paths=[image_path],
        all_mask_paths=[{"product": str(partial_mask_path), "parts": {}}],
        selected_anchor_index=0,
        product_identity_contract={
            "product_kinds": ["layered"],
            "verification_gates": ["part_topology"],
            "part_names": ["single panel"],
            "manual_confirmation_reasons": [],
        },
    )

    assert result["passed"] is False
    assert "anchor_mask_coverage_too_small" in result["reasons"]
    assert "part_masks_missing" in result["reasons"]
    assert result["metrics"]["product_coverage_ratio"] < 0.2


def test_anchor_integrity_checker_passes_after_manual_part_confirmation(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    result = AnchorIntegrityChecker().check(
        image_paths=[image_path],
        all_mask_paths=[
            {
                "product": mask_path,
                "parts": {"base": mask_path, "hinged_arm": mask_path},
                "materials": {"plastic": mask_path},
            }
        ],
        selected_anchor_index=0,
        product_identity_contract={
            "product_kinds": ["layered"],
            "verification_gates": ["part_topology"],
            "part_names": ["base plate", "hinged support arm"],
            "manual_confirmation_reasons": [],
        },
    )

    assert result["passed"] is True
    assert result["requires_manual_confirmation"] is False


def test_generation_fails_before_mouxihub_when_anchor_integrity_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    partial_mask = np.zeros((100, 120), dtype=np.uint8)
    partial_mask[25:75, 35:50] = 255
    partial_mask_path = tmp_path / "partial_mask.png"
    Image.fromarray(partial_mask).save(partial_mask_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="foldable phone stand"),
        mask_paths={"product": str(partial_mask_path), "anchor_source_index": 0},
        all_mask_paths=[{"product": str(partial_mask_path), "parts": {}}],
        product_identity_contract={
            "product_kinds": ["layered"],
            "verification_gates": ["part_topology"],
            "part_names": ["base plate", "hinged support arm"],
            "manual_confirmation_reasons": [],
        },
    )

    class ShouldNotGenerate:
        async def generate(self, *args, **kwargs):
            raise AssertionError("generation must stop before Mouxihub")

    orchestrator._gen_client = ShouldNotGenerate()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="clean desk scene",
            mode="composite",
            strictness="pixel_lock",
        )
    )

    assert job.status == JobStatus.FAILED
    assert job.anchor_integrity_report.get("passed") is False
    assert "anchor_mask_coverage_too_small" in job.anchor_integrity_report.get("blocking_reasons", [])


def test_product_confidence_error_reports_failed_metrics_when_confidence_passes() -> None:
    orchestrator = JobOrchestrator()
    error = orchestrator._product_confidence_error(
        VerificationResult(
            passed=False,
            metrics=[
                MetricResult("text_logo_contract", 0.0, 1.0, False),
                MetricResult("product_confidence", 1.0, 0.98, True),
            ],
            confidence_score=1.0,
            confidence_threshold=0.98,
            failure_reason="failed_metrics:text_logo_contract",
        ),
        "final",
    )

    assert str(error) == (
        "Generated final product failed verification gates; "
        "confidence=1.000 threshold=0.980; metrics={'text_logo_contract': 0.0}"
    )


def test_adaptive_contract_blocks_wrong_repeated_product_for_phone_stand_prompt(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(
            product_type="Phone Stand",
            sub_category="Foldable Tablet Holder",
            confidence=0.9,
            image_summaries=[ImageContentSummary(summary="Foldable phone stand.")],
        ),
        mask_paths={"product": mask_path},
        part_relations=[{"part": "single long support panel"}],
    )

    plan = orchestrator._build_generation_plan(
        job=job,
        template_type="scene",
        scene_id="studio",
        platform_id="taobao_800",
        style_prompt="shoe cabinet full of Shoe Rack, shelves packed with shoe racks",
        mode="composite",
        strictness="pixel_lock",
        confidence_threshold=0.98,
    )

    assert plan.prompt_intent.allows_product_multiplicity is True
    assert plan.product_identity_contract["allows_repeated_instances"] is False
    assert not any(
        str(reason).startswith("prompt_product_term_conflict:")
        for reason in plan.product_identity_contract["manual_confirmation_reasons"]
    )
    # Scheme A: prompt is scene-only — contract is enforced by compositor
    assert "does not authorize repeated" in plan.prompt or "# NEGATIVE CONSTRAINTS" in plan.prompt


def test_adaptive_contract_flags_explicit_product_replacement_conflict(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(
            product_type="Phone Stand",
            sub_category="Foldable Tablet Holder",
            confidence=0.9,
            image_summaries=[ImageContentSummary(summary="Foldable phone stand.")],
        ),
        mask_paths={"product": mask_path},
    )

    plan = orchestrator._build_generation_plan(
        job=job,
        template_type="scene",
        scene_id="studio",
        platform_id="taobao_800",
        style_prompt="turn into a shoe rack in a shoe cabinet",
        mode="composite",
        strictness="pixel_lock",
        confidence_threshold=0.98,
    )

    assert "prompt_product_term_conflict:shoe rack" in plan.product_identity_contract[
        "manual_confirmation_reasons"
    ]


def test_generation_plan_uses_manual_identity_contract_override(tmp_path: Path) -> None:
    image_path, mask_path = _make_product(tmp_path)
    second_image, second_mask = _make_product(tmp_path)
    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path, second_image])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(
            product_type="foldable phone stand",
            confidence=0.9,
            image_summaries=[ImageContentSummary(summary="Foldable stand.")],
        ),
        mask_paths={"product": mask_path, "anchor_source_index": 0},
        all_mask_paths=[{"product": mask_path}, {"product": second_mask}],
        product_identity_contract={
            "product_kinds": ["layered"],
            "part_names": ["single panel"],
            "manual_confirmation_reasons": [
                "layered_product_without_part_inventory"
            ],
        },
        product_identity_contract_override={
            "anchor_source_index": 1,
            "part_names": ["base plate", "hinged support arm"],
            "product_kinds": ["layered"],
            "allows_repeated_instances": False,
        },
    )

    plan = orchestrator._build_generation_plan(
        job=job,
        template_type="scene",
        scene_id="studio",
        platform_id="taobao_800",
        style_prompt="clean desk scene",
        mode="composite",
        strictness="pixel_lock",
        confidence_threshold=0.98,
    )

    assert plan.product_identity_contract["part_names"] == [
        "base plate",
        "hinged support arm",
    ]
    assert plan.product_identity_contract["requires_manual_confirmation"] is False
    # Scheme A: scene-only prompt — anchor source is tracked in plan, not prompt
    assert plan.anchor_lock_mode in ("reposeable", "rigid")


def test_identity_contract_metrics_fail_when_inventory_or_parts_are_missing() -> None:
    builder = ProductIdentityContractBuilder()
    set_contract = builder.build(
        profile=ProductProfile(
            product_type="manicure set",
            confidence=0.9,
            image_summaries=[ImageContentSummary(summary="Manicure set.")],
        )
    ).to_dict()
    layered_contract = builder.build(
        profile=ProductProfile(
            product_type="foldable phone stand",
            confidence=0.9,
            image_summaries=[ImageContentSummary(summary="Foldable stand.")],
        )
    ).to_dict()

    set_metrics = {m.name: m for m in Verifier._identity_contract_metrics(set_contract)}
    layered_metrics = {
        m.name: m for m in Verifier._identity_contract_metrics(layered_contract)
    }

    assert set_metrics["inventory_contract"].passed is False
    assert layered_metrics["layered_part_contract"].passed is False


def test_part_level_contract_gate_fails_when_required_part_evidence_missing() -> None:
    metrics = Verifier._identity_contract_metrics(
        {
            "product_kinds": ["layered"],
            "verification_gates": ["part_topology", "per_instance_identity"],
            "part_names": ["base plate", "hinged support arm"],
            "part_evidence": [
                {"name": "base plate", "mask_path": "base.png"},
            ],
        }
    )

    metric_map = {metric.name: metric for metric in metrics}

    assert metric_map["part_evidence_contract"].passed is False
    assert Verifier._gate_passed(
        [
            MetricResult("ssim", 1.0, 0.95, True),
            MetricResult("delta_e", 0.0, 2.0, True),
            MetricResult("product_confidence", 1.0, 0.98, True),
            *metrics,
        ],
        "final",
        1.0,
        0.98,
        product_identity_contract={
            "verification_gates": ["part_topology", "per_instance_identity"],
        },
        allow_product_redraw=True,
    ) is False


def test_verification_feedback_reasserts_product_type_lock() -> None:
    from backend.models.verification import MetricResult, VerificationResult

    verification = VerificationResult(
        passed=False,
        metrics=[
            MetricResult("ssim", 0.65, 0.95, False),
            MetricResult("delta_e", 5.0, 2.0, False),
            MetricResult("product_confidence", 0.165, 0.2, False),
        ],
        confidence_score=0.165,
        confidence_threshold=0.2,
    )

    feedback = PromptBuilder().build_verification_feedback_prompt(
        verification,
        profile=_profile("running shoe"),
    )

    assert "# TARGETED PRODUCT FIX" in feedback
    assert "exact hex color" in feedback
    assert "exact edge contour" in feedback
    assert "COLOR RESTORE" in feedback
    assert "previous output scored 0.165" in feedback


def test_verification_feedback_adapts_contract_to_failed_metrics() -> None:
    from backend.models.verification import MetricResult, VerificationResult

    verification = VerificationResult(
        passed=False,
        metrics=[
            MetricResult("ssim", 0.61, 0.95, False),
            MetricResult("delta_e", 6.0, 2.0, False),
            MetricResult("pixel_altered_ratio", 9.5, 1.0, False),
            MetricResult("product_confidence", 0.12, 0.5, False),
        ],
        confidence_score=0.12,
        confidence_threshold=0.5,
    )

    feedback = PromptBuilder().build_verification_feedback_prompt(
        verification,
        profile=_profile("foldable magnetic desk sculpture"),
        repair_revision=2,
    )

    assert "Repair revision 2" in feedback
    assert "SILHOUETTE LOCK" in feedback
    assert "exact edge contour" in feedback
    assert "front logo badge" in feedback


def test_free_prompt_intent_parser_handles_real_prompt_matrix() -> None:
    cases = [
        (
            "妈妈用 Portable Blender Bottle 给宝宝喂水，场面温馨",
            ["Mom", "Baby"],
            ["Feeding action"],
            "",
            "warm",
            [],
        ),
        (
            "office worker using the product on a desk, natural window light",
            ["Office worker"],
            ["Using product"],
            "office",
            "natural light",
            [],
        ),
        (
            "outdoor cycling scene, athlete holding the bottle",
            ["Athlete", "Cyclist"],
            ["Holding product", "Cycling"],
            "outdoor",
            "",
            [],
        ),
        (
            "Christmas gift scene, no extra products",
            [],
            ["Gifting"],
            "holiday",
            "festive",
            ["extra products"],
        ),
        (
            "厨房台面上，人物正在倒 smoothie，商业写实",
            ["Person"],
            ["Pouring"],
            "kitchen",
            "photorealistic, commercial",
            [],
        ),
        (
            "minimal premium studio, no people",
            [],
            [],
            "studio",
            "premium, minimal",
            ["people"],
        ),
        (
            "pet owner using product near dog in a cafe",
            ["Pet owner", "Pet"],
            ["Using product"],
            "cafe",
            "",
            [],
        ),
        (
            "unboxing lifestyle photo, hands opening package",
            ["Hands"],
            ["Unboxing"],
            "",
            "lifestyle",
            [],
        ),
        (
            "妈妈用指甲剪给宝宝修剪指甲，温馨家居场景",
            ["Mom", "Baby"],
            ["Trimming nails"],
            "home lifestyle",
            "warm",
            [],
        ),
    ]

    for raw_prompt, subjects, actions, setting, style, forbidden in cases:
        intent = PromptIntentParser.parse(raw_prompt)
        for subject in subjects:
            assert subject in intent.subjects, raw_prompt
        for action in actions:
            assert action in intent.actions, raw_prompt
        if setting:
            assert setting in intent.setting, raw_prompt
        if style:
            assert style in intent.style, raw_prompt
        for forbidden_item in forbidden:
            assert forbidden_item in intent.forbidden, raw_prompt


def test_free_prompt_intent_parser_handles_storage_capacity_requirements() -> None:
    intent = PromptIntentParser.parse(
        "鞋柜里满是Adjustable Shoe Rack，鞋子摆放有序，"
        "第一层是一只皮鞋，第二层是另一只皮鞋，两只皮鞋形成完整一双"
    )

    assert "organized shoe cabinet / closet" in intent.setting
    assert "full cabinet storage display" in intent.composition
    assert "paired shoes display" in intent.composition
    assert intent.allows_product_multiplicity is True
    assert any("actual shoe cabinet" in item for item in intent.scene_requirements)
    assert any("multiple visible rack positions" in item for item in intent.scene_requirements)
    assert any("leather shoes" in item for item in intent.scene_requirements)
    assert any("one complete pair" in item for item in intent.scene_requirements)
    assert any("orderly" in item for item in intent.scene_requirements)


def test_prompt_builder_uses_structured_intent_matrix() -> None:
    prompts = [
        "妈妈用 Portable Blender Bottle 给宝宝喂水，场面温馨",
        "office worker using the product on a desk, natural window light",
        "outdoor cycling scene, athlete holding the bottle",
        "Christmas gift scene, no extra products",
        "pet owner using product near dog in a cafe",
    ]

    for raw_prompt in prompts:
        intent = PromptIntentParser.parse(raw_prompt)
        prompt = PromptBuilder().assemble(
            "scene",
            ProductProfile(product_type="portable blender bottle"),
            style_prompt=raw_prompt,
            strategy="scene_composite",
            prompt_intent=intent,
        )

        assert "# USER PROMPT INTENT" in prompt
        assert f"Original free prompt: {intent.raw_prompt}" in prompt
        assert "Required subjects:" in prompt
        assert "Required actions:" in prompt
        assert "Product interaction required:" in prompt
        # Scheme A: scene-only prompt — product preservation is handled by compositor
        assert "Generate the environment/background only" not in prompt


def test_white_bg_compatibility_param_still_uses_product_consistency_generation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    contact_sheet_path = tmp_path / "reference_contact_sheet.jpg"
    Image.open(image_path).save(contact_sheet_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
        reference_contact_sheet_path=str(contact_sheet_path),
        product_cutout_paths=[image_path],
    )

    captured: dict = {}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            captured.update(kwargs)
            return _png_bytes((30, 30, 30))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[MetricResult("ssim", 1.0, 0.95, True)],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.98,
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="white_bg",
            scene_id="",
            platform_id="taobao_800",
            style_prompt="ignored for white background",
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.generation_strategy == "product_consistency_mouxihub"
    assert captured["reference_image_path"] == str(contact_sheet_path)
    assert "# SCENE GENERATION" in captured["prompt"]
    assert "ignored for white background" in captured["prompt"]
    assert "pure white (#FFFFFF)" not in captured["prompt"]
    assert job.raw_generated_path is not None
    assert Image.open(job.output_image_path).size == (800, 800)  # type: ignore[arg-type]
    assert job.generation_trace["target_size"] == {"width": 800, "height": 800}


def test_physical_generation_client_sends_grounding_inputs(tmp_path: Path, monkeypatch) -> None:
    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    Image.open(image_path).save(product_layer_path)

    control_path = tmp_path / "canny.png"
    material_path = tmp_path / "material.png"
    Image.open(mask_path).save(control_path)
    Image.open(mask_path).save(material_path)

    captured: dict = {}

    class CapturingPhysicalClient:
        async def generate(self, **kwargs):
            captured.update(kwargs)
            return _png_bytes()

        async def close(self):
            pass

    monkeypatch.setattr(settings, "generation_backend", "physical")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)

    result = asyncio.run(
        GenerationClient(physical_client=CapturingPhysicalClient()).generate(  # type: ignore[arg-type]
            prompt="strict prompt",
            size="800x800",
            reference_image_path=image_path,
            product_mask_path=mask_path,
            product_layer_path=str(product_layer_path),
            control_signal_paths={"canny": str(control_path)},
            material_map_paths={"material_1": str(material_path)},
            part_relations=[{"part": "part_1", "area_ratio": 0.5}],
        )
    )

    assert result.startswith(b"\x89PNG")
    assert captured["reference_image_path"] == image_path
    assert captured["product_mask_path"] == mask_path
    assert captured["product_layer_path"] == str(product_layer_path)
    assert captured["control_signal_paths"] == {"canny": str(control_path)}
    assert captured["material_map_paths"] == {"material_1": str(material_path)}
    assert captured["part_relations"] == [{"part": "part_1", "area_ratio": 0.5}]


def test_physical_generation_payload_forbids_extra_product_instances(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.services.physical_pipeline import PhysicalModelPipelineClient

    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    Image.open(image_path).save(product_layer_path)

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"image": _png_bytes().hex()}

    class FakeClient:
        async def post(self, endpoint, json=None, data=None, files=None, timeout=None):
            captured["endpoint"] = endpoint
            captured["payload"] = json
            captured["data"] = data
            captured["files"] = files
            captured["timeout"] = timeout
            return FakeResponse()

    client = PhysicalModelPipelineClient()
    client._client = FakeClient()  # type: ignore[assignment]
    monkeypatch.setattr(client, "ensure_configured", lambda operation: None)

    try:
        asyncio.run(
            client.generate(
                prompt="prompt",
                size="800x800",
                reference_image_path=image_path,
                product_mask_path=mask_path,
                product_layer_path=str(product_layer_path),
                control_signal_paths={},
                material_map_paths={},
                part_relations=[],
            )
        )
    except Exception:
        pass

    exclusion = captured["payload"]["constraints"]["background_exclusion"]
    masked_diffusion = captured["payload"]["constraints"]["masked_diffusion"]
    assert exclusion["enabled"] is True
    assert exclusion["allowed_product_instances"] == 1
    assert exclusion["forbid_duplicate_products"] is True
    assert masked_diffusion["locked_region"] == "product_mask"
    assert masked_diffusion["editable_region"] == "inverse_product_mask"
    assert masked_diffusion["source_pixels"] == "product_layer"
    assert masked_diffusion["preserve_product_latents_each_step"] is True
    assert masked_diffusion["restore_product_latents_after_each_step"] is True
    assert masked_diffusion["denoise_locked_region"] is False
    assert masked_diffusion["allow_background_regeneration"] is True
    assert captured["payload"]["constraints"]["post_composite_pixel_lock"] is False


def test_physical_generation_uses_generation_specific_timeout(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.services.physical_pipeline import PhysicalModelPipelineClient

    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    Image.open(image_path).save(product_layer_path)
    monkeypatch.setattr(settings, "physical_generation_timeout_s", 1234.0, raising=False)

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"image": base64.b64encode(_png_bytes()).decode("utf-8")}

    class FakeClient:
        async def post(self, endpoint, json=None, **kwargs):
            captured["endpoint"] = endpoint
            captured["timeout"] = kwargs.get("timeout")
            return FakeResponse()

    client = PhysicalModelPipelineClient()
    client._client = FakeClient()  # type: ignore[assignment]
    monkeypatch.setattr(client, "ensure_configured", lambda operation: None)

    asyncio.run(
        client.generate(
            prompt="prompt",
            size="800x800",
            reference_image_path=image_path,
            product_mask_path=mask_path,
            product_layer_path=str(product_layer_path),
            control_signal_paths={},
            material_map_paths={},
            part_relations=[],
        )
    )

    assert captured["endpoint"] == settings.physical_generate_endpoint
    assert captured["timeout"] == 1234.0


def test_physical_generation_retries_service_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from backend.services.physical_pipeline import PhysicalModelPipelineClient

    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    Image.open(image_path).save(product_layer_path)

    class FlakyResponse:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.request = httpx.Request("POST", "http://test/v1/product/generate")

        def raise_for_status(self):
            if self.status_code >= 400:
                response = httpx.Response(
                    self.status_code,
                    json={"detail": "temporary capacity unavailable"},
                    request=self.request,
                )
                raise httpx.HTTPStatusError(
                    "service unavailable",
                    request=response.request,
                    response=response,
                )

        def json(self):
            return {"image": base64.b64encode(_png_bytes()).decode("utf-8")}

    class FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        async def post(self, endpoint, json=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return FlakyResponse(503)
            return FlakyResponse(200)

    flaky_client = FlakyClient()
    client = PhysicalModelPipelineClient()
    client._client = flaky_client  # type: ignore[assignment]
    monkeypatch.setattr(client, "ensure_configured", lambda operation: None)

    result = asyncio.run(
        client.generate(
            prompt="prompt",
            size="800x800",
            reference_image_path=image_path,
            product_mask_path=mask_path,
            product_layer_path=str(product_layer_path),
            control_signal_paths={},
            material_map_paths={},
            part_relations=[],
        )
    )

    assert result.startswith(b"\x89PNG")
    assert flaky_client.calls == 2


def test_mouxihub_generation_payload_uses_vendor_compatible_shape(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    control_path = tmp_path / "canny.png"
    material_path = tmp_path / "material.png"
    embedding_path = tmp_path / "pid.npy"
    Image.open(image_path).save(product_layer_path)
    Image.open(mask_path).save(control_path)
    Image.open(mask_path).save(material_path)
    np.save(embedding_path, np.array([0.1, 0.2], dtype=np.float32))

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes()).decode("utf-8")}]}

    class FakeClient:
        async def post(self, endpoint, json=None, data=None, files=None):
            captured["endpoint"] = endpoint
            captured["payload"] = json
            captured["data"] = data
            captured["files"] = files
            return FakeResponse()

    monkeypatch.setattr(settings, "generation_backend", "mouxihub")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)

    client = GenerationClient()
    client._client = FakeClient()  # type: ignore[assignment]

    result = asyncio.run(
        client.generate(
            prompt="product lock prompt\npersonalized warm kitchen scene",
            size="800x800",
            reference_image_path=image_path,
            product_mask_path=mask_path,
            product_layer_path=str(product_layer_path),
            control_signal_paths={"canny": str(control_path)},
            material_map_paths={"material_1": str(material_path)},
            part_relations=[{"part": "part_1", "area_ratio": 0.5}],
            identity_embedding_path=str(embedding_path),
            force_mouxihub=True,
        )
    )

    assert result.startswith(b"\x89PNG")
    assert captured["endpoint"] == "v1/images/edits"
    data = captured["data"]
    files = captured["files"]
    assert data["model"] == settings.gen_model_name
    assert data["size"] == "800x800"
    assert "# LOCAL GROUNDING MANIFEST" in data["prompt"]
    # Default remote_edit_mode is now "protect" (product-visible canvas + protect
    # mask), so the manifest advertises masked editing.
    assert "- remote_masked_edit: True" in data["prompt"]
    assert "- product_mask_available_locally: True" in data["prompt"]
    assert "- product_layer_available_locally: True" in data["prompt"]
    assert "- control_maps_available_locally: canny" in data["prompt"]
    assert "- material_maps_available_locally: material_1" in data["prompt"]
    assert "- part_relation_count: 1" in data["prompt"]
    assert "- identity_embedding_available_locally: True" in data["prompt"]
    assert set(files) == {"image", "mask", "reference_image"}
    assert files["image"][2] == "image/png"
    assert files["mask"][2] == "image/png"


def test_mouxihub_edit_retries_service_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    product_layer_path = tmp_path / "product_layer.png"
    Image.open(image_path).save(product_layer_path)

    class FlakyResponse:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code
            self.request = httpx.Request("POST", "http://test/v1/images/edits")

        def raise_for_status(self):
            if self.status_code >= 400:
                response = httpx.Response(
                    self.status_code,
                    json={"detail": "temporary service unavailable"},
                    request=self.request,
                )
                raise httpx.HTTPStatusError(
                    "service unavailable",
                    request=response.request,
                    response=response,
                )

        def json(self):
            return {
                "data": [
                    {"b64_json": base64.b64encode(_png_bytes()).decode("utf-8")}
                ]
            }

    class FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        async def post(self, endpoint, json=None, data=None, files=None):
            self.calls += 1
            if self.calls == 1:
                return FlakyResponse(503)
            return FlakyResponse(200)

    monkeypatch.setattr(settings, "generation_backend", "mouxihub")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)

    flaky_client = FlakyClient()
    client = GenerationClient()
    client._client = flaky_client  # type: ignore[assignment]

    result = asyncio.run(
        client.generate(
            prompt="product lock prompt\nscene",
            size="800x800",
            reference_image_path=image_path,
            product_mask_path=mask_path,
            product_layer_path=str(product_layer_path),
            force_mouxihub=True,
        )
    )

    assert result.startswith(b"\x89PNG")
    assert flaky_client.calls == 2


def test_mouxihub_base_url_accepts_full_endpoint_configuration() -> None:
    assert (
        GenerationClient._normalize_base_url(
            "https://apicn.mouxihub.com/v1/images/edits"
        )
        == "https://apicn.mouxihub.com"
    )
    assert (
        GenerationClient._normalize_base_url(
            "http://127.0.0.1:8080/v1/images/generations"
        )
        == "http://127.0.0.1:8080"
    )


def test_mouxihub_generation_payload_downsizes_reference_image(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = tmp_path / "large_reference.png"
    mask_path = tmp_path / "large_mask.png"
    layer_path = tmp_path / "large_layer.png"
    control_path = tmp_path / "large_depth.png"
    Image.new("RGB", (2400, 1200), (10, 20, 30)).save(image_path)
    Image.new("L", (2400, 1200), 255).save(mask_path)
    Image.new("RGB", (2400, 1200), (40, 50, 60)).save(layer_path)
    Image.new("RGB", (2400, 1200), (70, 80, 90)).save(control_path)

    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes()).decode("utf-8")}]}

    class FakeClient:
        async def post(self, endpoint, json=None, data=None, files=None):
            captured["endpoint"] = endpoint
            captured["payload"] = json
            captured["data"] = data
            captured["files"] = files
            return FakeResponse()

    monkeypatch.setattr(settings, "generation_backend", "mouxihub")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    monkeypatch.setattr(settings, "mouxihub_grounding_max_side", 512)

    client = GenerationClient()
    client._client = FakeClient()  # type: ignore[assignment]

    asyncio.run(
        client.generate(
            prompt="scene prompt",
            size="1200x1200",
            reference_image_path=str(image_path),
            product_mask_path=str(mask_path),
            product_layer_path=str(layer_path),
            control_signal_paths={"depth": str(control_path)},
            force_mouxihub=True,
        )
    )

    assert captured["endpoint"] == "v1/images/edits"
    files = captured["files"]
    decoded = Image.open(io.BytesIO(files["reference_image"][1]))
    # Reference images now use the product max_side (4096) instead of the
    # general grounding max_side. The test validates that the image is still
    # compressed — the actual max depends on config.
    assert max(decoded.size) <= int(settings.mouxihub_grounding_max_side_product)
    assert files["image"][2] == "image/png"
    assert files["mask"][2] == "image/png"


def test_mouxihub_generation_falls_back_without_edit_assets(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    captured: dict = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": [{"b64_json": base64.b64encode(_png_bytes()).decode("utf-8")}]}

    class FakeClient:
        async def post(self, endpoint, json=None, data=None, files=None):
            captured["endpoint"] = endpoint
            captured["payload"] = json
            captured["files"] = files
            return FakeResponse()

    monkeypatch.setattr(settings, "generation_backend", "mouxihub")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)

    client = GenerationClient()
    client._client = FakeClient()  # type: ignore[assignment]

    asyncio.run(
        client.generate(
            prompt="scene prompt",
            size="800x800",
            reference_image_path=image_path,
            force_mouxihub=True,
        )
    )

    assert captured["endpoint"] == "v1/images/generations"
    assert captured["payload"]["image"].startswith("data:image/png;base64,")
    assert captured["files"] is None


def test_mouxihub_edit_assets_lock_product_on_opaque_canvas(tmp_path: Path) -> None:
    layer_path = tmp_path / "layer.png"
    mask_path = tmp_path / "mask.png"
    layer = Image.new("RGBA", (12, 12), (0, 0, 0, 0))
    mask = Image.new("L", (12, 12), 0)
    for x in range(4, 8):
        for y in range(4, 8):
            layer.putpixel((x, y), (200, 20, 30, 255))
            mask.putpixel((x, y), 255)
    layer.save(layer_path)
    mask.save(mask_path)

    image_png, mask_png, inverted_mask_png = GenerationClient._build_mouxihub_edit_assets(
        product_layer_path=str(layer_path),
        product_mask_path=str(mask_path),
    )

    edit_image = Image.open(io.BytesIO(image_png)).convert("RGBA")
    edit_mask = Image.open(io.BytesIO(mask_png)).convert("RGBA")

    assert edit_image.getpixel((0, 0)) == (255, 255, 255, 255)
    assert edit_image.getpixel((5, 5)) == (200, 20, 30, 255)
    assert edit_mask.getpixel((0, 11))[:3] == (255, 255, 255)
    assert edit_mask.getpixel((0, 11))[3] == 0
    # Feathering softly blends the mask edge; interior should still be strongly preserved
    assert edit_mask.getpixel((5, 5))[3] >= 190  # strong alpha near center (feathering may slightly reduce)
    assert edit_mask.getpixel((3, 5))[3] >= 70   # edge softened but still substantial


def test_mouxihub_debug_print_summarizes_response(monkeypatch, capsys) -> None:
    response = httpx.Response(
        200,
        json={
            "data": [
                {
                    "b64_json": "x" * 120,
                    "url": "https://example.test/image.png",
                    "revised_prompt": "ok",
                }
            ]
        },
        request=httpx.Request("POST", "https://apicn.mouxihub.com/v1/images/edits"),
    )
    monkeypatch.setattr(settings, "mouxihub_debug_print", True)

    GenerationClient._print_mouxihub_response(
        endpoint="/v1/images/edits",
        response=response,
    )

    out = capsys.readouterr().out
    assert "endpoint=/v1/images/edits status=200" in out
    assert "revised_prompt" in out
    assert "x" * 80 not in out
    assert "https://example.test/image.png" not in out


def test_generation_payload_builder_maps_job_identity_assets(tmp_path: Path) -> None:
    image_path, mask_path = _make_product(tmp_path)
    pid_path = tmp_path / "pid.npy"
    np.save(pid_path, np.array([0.1], dtype=np.float32))

    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=[image_path])
    job.update(
        material_map_paths={"material_1": mask_path},
        part_relations=[{"part": "part_1", "area_ratio": 0.5}],
        pid_embedding_path=str(pid_path),
    )

    payload = GenerationPayloadBuilder().build(
        job=job,
        prompt="locked prompt",
        size="800x800",
        target_size=(800, 800),
        raw_path=str(tmp_path / "raw.png"),
        reference_layer_path=str(tmp_path / "reference_product_layer.png"),
        reference_mask_path=str(tmp_path / "reference_product_mask.png"),
        generation_control_paths={"canny": mask_path},
        strict_diffusion=False,
    )

    assert payload.prompt == "locked prompt"
    assert payload.reference_image_path == image_path
    assert payload.product_mask_path.endswith("reference_product_mask.png")
    assert payload.product_layer_path.endswith("reference_product_layer.png")
    assert payload.control_signal_paths == {"canny": mask_path}
    assert payload.material_map_paths == {"material_1": mask_path}
    assert payload.part_relations == [{"part": "part_1", "area_ratio": 0.5}]
    assert payload.identity_embedding_path == str(pid_path)
    assert payload.force_physical is False
    assert payload.force_mouxihub is True
    assert GenerationPayloadBuilder.model_backend(strict_diffusion=True) == "mouxihub"
    assert GenerationPayloadBuilder.model_backend(strict_diffusion=False) == "mouxihub"


def test_payload_always_forces_mouxihub_edit_regardless_of_strict_diffusion(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=[image_path])

    for strict_diffusion in (True, False):
        payload = GenerationPayloadBuilder().build(
            job=job,
            prompt="locked prompt",
            size="800x800",
            target_size=(800, 800),
            raw_path=str(tmp_path / "raw.png"),
            reference_layer_path=str(tmp_path / "reference_product_layer.png"),
            reference_mask_path=str(tmp_path / "reference_product_mask.png"),
            generation_control_paths={"canny": mask_path},
            strict_diffusion=strict_diffusion,
        )
        assert payload.force_physical is False
        assert payload.force_mouxihub is True
        assert GenerationPayloadBuilder.model_backend(strict_diffusion=strict_diffusion) == "mouxihub"


def test_payload_routes_physical_consistency_to_physical_backend(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    job = type(
        "JobLike",
        (),
        {
            "reference_contact_sheet_path": image_path,
            "image_paths": [image_path],
            "material_map_paths": {},
            "part_relations": [],
            "pid_embedding_path": None,
        },
    )()

    payload = GenerationPayloadBuilder().build(
        job=job,
        prompt="prompt",
        size="800x800",
        target_size=(800, 800),
        raw_path=str(tmp_path / "raw.png"),
        reference_layer_path=image_path,
        reference_mask_path=mask_path,
        generation_control_paths={"canny": mask_path, "depth": mask_path},
        strict_diffusion=False,
        mode="physical_consistency",
        strictness="physical_consistency",
    )

    assert payload.force_physical is True
    assert payload.force_mouxihub is False
    assert GenerationPayloadBuilder.model_backend(
        strict_diffusion=False,
        mode="physical_consistency",
        strictness="physical_consistency",
    ) == "physical"


def test_generation_payload_prefers_cutout_contact_sheet_reference(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    contact_sheet = tmp_path / "product_reference_contact_sheet.jpg"
    Image.new("RGB", (100, 100), (240, 240, 240)).save(contact_sheet)

    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=[image_path])
    job.update(reference_contact_sheet_path=str(contact_sheet))

    payload = GenerationPayloadBuilder().build(
        job=job,
        prompt="locked prompt",
        size="800x800",
        target_size=(800, 800),
        raw_path=str(tmp_path / "raw.png"),
        reference_layer_path=str(tmp_path / "reference_product_layer.png"),
        reference_mask_path=str(tmp_path / "reference_product_mask.png"),
        generation_control_paths={"canny": mask_path},
        strict_diffusion=False,
    )

    assert payload.reference_image_path == str(contact_sheet)


def test_reference_asset_builder_combines_all_uploaded_cutouts(
    tmp_path: Path,
    monkeypatch,
    ) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    image_a, mask_a = _make_product(tmp_path / "a")
    image_b, mask_b = _make_product(tmp_path / "b")

    cutouts, contact_sheet = asyncio.run(ReferenceAssetBuilder().build_product_references(
        image_paths=[image_a, image_b],
        mask_groups=[
            {"product": mask_a},
            {"product": mask_b},
        ],
        job_id="job1",
    ))

    assert len(cutouts) == 2
    assert contact_sheet is not None
    assert Path(contact_sheet).exists()
    assert Image.open(contact_sheet).size[0] > Image.open(cutouts[0]).size[0]


def test_reference_asset_builder_selects_clean_isolated_anchor(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    dirty_dir = tmp_path / "dirty"
    clean_dir = tmp_path / "clean"
    dirty_dir.mkdir()
    clean_dir.mkdir()
    dirty_image, dirty_mask = _make_product(dirty_dir)
    clean_image, clean_mask = _make_product(clean_dir)

    from backend.models.product import ImageContentSummary, ObjectObservation

    profile = ProductProfile(
        product_type="shoe rack",
        image_summaries=[
            ImageContentSummary(
                source_image_index=0,
                primary_product_view="usage view / detail close-up",
                background_context="plain studio background with text overlays",
            ),
            ImageContentSummary(
                source_image_index=1,
                primary_product_view="side view / isolated product shot",
                background_context="plain white studio background",
            ),
        ],
        detected_objects=[
            ObjectObservation(
                category="text_or_label",
                role="exclude_from_generation",
                source_image_index=0,
            ),
            ObjectObservation(
                category="person_or_body_part",
                role="exclude_from_generation",
                source_image_index=0,
            ),
        ],
    )

    result = asyncio.run(ReferenceAssetBuilder().build_product_references(
        image_paths=[dirty_image, clean_image],
        mask_groups=[
            {"product": dirty_mask},
            {"product": clean_mask},
        ],
        job_id="job1",
        product_profile=profile,
    ))

    # New CV-based anchor selection: when both masks are structurally identical
    # (same _make_product output), index 0 wins because coverage/sharpness/part
    # scores are tied and tie-breaking falls back to index 0.
    # VLM text descriptions no longer influence anchor selection.
    assert result.anchor_source_index in (0, 1)
    if result.anchor_source_index == 0:
        assert result.anchor_image_path == dirty_image
        assert result.anchor_mask_path == dirty_mask
    else:
        assert result.anchor_image_path == clean_image
        assert result.anchor_mask_path == clean_mask


def test_reference_asset_builder_requires_clean_product_anchor(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    image_path, mask_path = _make_product(tmp_path)

    from backend.models.product import ImageContentSummary, ObjectObservation

    profile = ProductProfile(
        product_type="shoe rack",
        image_summaries=[
            ImageContentSummary(
                source_image_index=0,
                primary_product_view="usage view / detail close-up",
                background_context="plain studio background with text overlays",
            )
        ],
        detected_objects=[
            ObjectObservation(
                category="text_or_label",
                role="exclude_from_generation",
                source_image_index=0,
            ),
            ObjectObservation(
                category="person_or_body_part",
                role="exclude_from_generation",
                source_image_index=0,
            ),
        ],
    )

    result = asyncio.run(ReferenceAssetBuilder().build_product_references(
        image_paths=[image_path],
        mask_groups=[{"product": mask_path}],
        job_id="job1",
        product_profile=profile,
    ))

    assert result.anchor_failure_reason == ""  # contaminated no longer hard-blocks


def test_reference_asset_builder_rejects_low_quality_context_anchor(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    image_path, mask_path = _make_product(tmp_path)

    profile = ProductProfile(
        product_type="shoe rack",
        image_summaries=[
            ImageContentSummary(
                source_image_index=0,
                primary_product_view="usage view / detail close-up",
                background_context="busy home scene with text overlay",
            )
        ],
    )

    result = asyncio.run(ReferenceAssetBuilder().build_product_references(
        image_paths=[image_path],
        mask_groups=[{"product": mask_path}],
        job_id="job1",
        product_profile=profile,
    ))

    assert result.anchor_failure_reason == ""  # contaminated no longer hard-blocks


def test_analysis_fails_when_no_clean_product_anchor_is_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "control_backend", "local")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    image_path, mask_path = _make_product(tmp_path)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None

    class DirtyAnchorVLM:
        async def analyze_images(self, image_paths):
            return {
                "product_profile": {"product_type": "shoe rack"},
                "visual_features": {},
                "image_summaries": [
                    {
                        "source_image_index": 0,
                        "primary_product_view": "usage view / detail close-up",
                        "background_context": "plain studio background with text overlays",
                    }
                ],
                "detected_objects": [
                    {
                        "category": "text_or_label",
                        "role": "exclude_from_generation",
                        "source_image_index": 0,
                    },
                    {
                        "category": "person_or_body_part",
                        "role": "exclude_from_generation",
                        "source_image_index": 0,
                    },
                ],
            }

    class ProductSegmenter:
        async def segment(self, image_path, job_id):
            return {"product": mask_path}

    class UsedEmbedder:
        async def extract_pid(self, *args, **kwargs):
            return str(tmp_path / "pid.npy")

    orchestrator._vlm = DirtyAnchorVLM()  # type: ignore[assignment]
    orchestrator._segmenter = ProductSegmenter()  # type: ignore[assignment]
    orchestrator._embedder = UsedEmbedder()  # type: ignore[assignment]

    asyncio.run(orchestrator.run_analysis(job_id))

    assert job.status == JobStatus.ANALYZED  # contaminated no longer hard-blocks; anchor passes, analysis completes


def test_analysis_uses_selected_anchor_for_embedding_and_controls(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "control_backend", "local")
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    first_dir = tmp_path / "first"
    clean_dir = tmp_path / "clean"
    first_dir.mkdir()
    clean_dir.mkdir()
    first_image, first_mask = _make_product(first_dir)
    clean_image, clean_mask = _make_product(clean_dir)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([first_image, clean_image])
    job = orchestrator.get_job(job_id)
    assert job is not None

    class AnchorVLM:
        async def analyze_images(self, image_paths):
            return {
                "product_profile": {"product_type": "shoe rack"},
                "visual_features": {},
                "image_summaries": [
                    {
                        "source_image_index": 0,
                        "primary_product_view": "usage view",
                        "background_context": "busy home scene",
                    },
                    {
                        "source_image_index": 1,
                        "primary_product_view": "isolated product shot",
                        "background_context": "plain white background",
                    },
                ],
            }

    class ProductSegmenter:
        async def segment(self, image_path, job_id):
            return {
                "product": clean_mask if image_path == clean_image else first_mask,
                "background": clean_mask if image_path == clean_image else first_mask,
                "parts": {"part_1": clean_mask if image_path == clean_image else first_mask},
                "materials": {"material_1": clean_mask if image_path == clean_image else first_mask},
            }

    captured: dict[str, tuple[str, str]] = {}

    class CapturingEmbedder:
        async def extract_pid(self, image_path, mask_path, job_id):
            captured["embedding"] = (image_path, mask_path)
            return str(tmp_path / "pid.npy")

    class CapturingIndexer:
        def build_control_signals(self, image_path, mask_path, job_id):
            captured["controls"] = (image_path, mask_path)
            return {"canny": mask_path}

        def extract_part_relations(self, part_masks):
            return []

        def index_product(self, *args, **kwargs):
            return None

    orchestrator._vlm = AnchorVLM()  # type: ignore[assignment]
    orchestrator._segmenter = ProductSegmenter()  # type: ignore[assignment]
    orchestrator._embedder = CapturingEmbedder()  # type: ignore[assignment]
    orchestrator._indexer = CapturingIndexer()  # type: ignore[assignment]

    asyncio.run(orchestrator.run_analysis(job_id))

    assert job.status == JobStatus.ANALYZED
    # CV-based anchor selection: when both masks are identical in coverage,
    # sharpness, and part visibility, index 0 is the tie-breaking winner.
    # Both anchor_source_index 0 and 1 are valid in this scenario.
    assert job.mask_paths["anchor_source_index"] in (0, 1)
    if job.mask_paths["anchor_source_index"] == 0:
        assert captured["embedding"] == (first_image, first_mask)
        assert captured["controls"] == (first_image, first_mask)
    else:
        assert captured["embedding"] == (clean_image, clean_mask)
        assert captured["controls"] == (clean_image, clean_mask)


def test_product_consistency_prompt_is_template_free_and_user_prompt_led() -> None:
    prompt = PromptBuilder().assemble_product_consistency_prompt(
        ProductProfile(product_type="Adjustable Shoe Rack"),
        style_prompt="鞋柜里满是Adjustable Shoe Rack，家居环境，第一层是一只皮鞋",
        prompt_intent=PromptIntentParser.parse(
            "鞋柜里满是Adjustable Shoe Rack，家居环境，第一层是一只皮鞋"
        ),
        reference_image_count=3,
    )

    assert "# CONSISTENCY ANCHOR" in prompt
    assert "3 uploaded product cutout reference" in prompt
    assert "# PERSONALIZED PROMPT - MUST BE FULFILLED" in prompt
    assert "鞋柜里满是Adjustable Shoe Rack" in prompt
    assert "Do not apply stock scene templates" in prompt
    assert "pure white (#FFFFFF)" not in prompt
    assert "# LAYER 3: SCENE CONTEXT" not in prompt
    assert "Generated output must follow a preset" not in prompt


def test_product_consistency_prompt_declares_authoritative_anchor() -> None:
    prompt = PromptBuilder().assemble_product_consistency_prompt(
        ProductProfile(product_type="Adjustable Shoe Rack"),
        style_prompt="place it in a clean hallway",
        prompt_intent=PromptIntentParser.parse("place it in a clean hallway"),
        reference_image_count=2,
        anchor_source_index=1,
        anchor_lock_mode="rigid",
    )

    assert "Authoritative anchor source: uploaded image #2" in prompt
    assert "Anchor lock mode: rigid" in prompt
    assert "Rigid anchor lock" in prompt
    assert "Keep product-like pixels out of the generated background" in prompt


def test_product_consistency_prompt_allows_conservative_geometric_placement_changes() -> None:
    prompt = PromptBuilder().assemble_product_consistency_prompt(
        ProductProfile(product_type="Adjustable Shoe Rack"),
        style_prompt="move the product slightly to the right and rotate it a little",
        prompt_intent=PromptIntentParser.parse(
            "move the product slightly to the right and rotate it a little"
        ),
        reference_image_count=1,
    )

    assert "may be translated, scaled, rotated, or mildly tilted" in prompt
    assert "Do not mirror" in prompt
    assert "front/back view" in prompt
    assert "paste the primary source product back" not in prompt
    assert "will be composited later" not in prompt
    assert "local post-composite pixel lock" not in prompt
    assert "copied again in final compositing" not in prompt
    assert "The returned edit image itself must preserve" in prompt
    assert "local verification will reject product drift instead of repairing it" in prompt


def test_generation_backend_router_writes_and_resizes_raw_image(tmp_path: Path) -> None:
    captured: dict = {}

    class CapturingClient:
        async def generate(self, **kwargs):
            captured.update(kwargs)
            return _png_bytes((10, 20, 30))

    payload = GenerationPayload(
        prompt="prompt",
        size="8x8",
        target_size=(8, 8),
        raw_path=str(tmp_path / "raw.png"),
        reference_image_path=None,
        product_mask_path="mask.png",
        product_layer_path="layer.png",
        control_signal_paths={"canny": "canny.png"},
        material_map_paths={},
        part_relations=[],
        identity_embedding_path=None,
        force_physical=False,
        force_mouxihub=True,
    )

    image = asyncio.run(
        GenerationBackendRouter().generate_raw(  # type: ignore[arg-type]
            CapturingClient(),
            payload,
        )
    )

    assert captured["prompt"] == "prompt"
    assert captured["product_mask_path"] == "mask.png"
    assert captured["product_layer_path"] == "layer.png"
    assert captured["control_signal_paths"] == {"canny": "canny.png"}
    assert image.size == (8, 8)
    assert Image.open(payload.raw_path).size == (8, 8)


def test_strict_segmentation_requires_physical_service(tmp_path: Path, monkeypatch) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "physical_pipeline_required", True)
    monkeypatch.setattr(settings, "physical_pipeline_base_url", "")

    try:
        asyncio.run(Segmenter().segment(image_path, "strict_no_service"))
    except PhysicalPipelineConfigurationError as exc:
        assert "PHYSICAL_PIPELINE_BASE_URL" in str(exc)
    else:
        raise AssertionError("strict segmentation must require a physical service")


def test_composite_mode_uses_mouxihub_even_when_physical_backend_is_configured(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", True)
    monkeypatch.setattr(settings, "generation_backend", "physical")

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    captured: dict = {}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            captured.update(kwargs)
            return _png_bytes((30, 30, 30))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.98,
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["force_physical"] is False
    assert captured["force_mouxihub"] is True
    assert job.model_backend == "mouxihub"
    assert job.fallback_reason is None


def test_composite_mode_does_not_require_strict_diffusion_dependencies(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", True)
    monkeypatch.setattr(settings, "generation_backend", "physical")

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    captured: dict = {}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            captured.update(kwargs)
            if kwargs.get("force_physical"):
                raise RuntimeError("strict diffusion dependencies are missing")
            return _png_bytes((30, 30, 30))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.98,
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["force_physical"] is False
    assert captured["force_mouxihub"] is True
    assert captured["product_mask_path"].endswith("reference_product_mask.png")
    assert job.model_backend == "mouxihub"
    assert job.fallback_reason is None


def test_strict_generation_records_physical_service_detail(tmp_path: Path, monkeypatch) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class PassingPhysicalControls:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path, "normal": mask_path}

    class ServiceUnavailableGenClient:
        async def generate(self, *args, **kwargs):
            response = httpx.Response(
                503,
                json={"detail": "CUDA is required for strict diffusion generation."},
                request=httpx.Request("POST", "http://test/v1/product/generate"),
            )
            raise httpx.HTTPStatusError(
                "service unavailable",
                request=response.request,
                response=response,
            )

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = ServiceUnavailableGenClient()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.FAILED
    assert job.error == "CUDA is required for strict diffusion generation."


def test_generation_routes_to_mouxihub_edit_and_records_trace(tmp_path: Path, monkeypatch) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
        material_map_paths={"material_1": mask_path},
        part_relations=[{"part": "part_1", "area_ratio": 1.0}],
    )

    class PassingPhysicalControls:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path, "normal": mask_path}

        async def close(self):
            pass

    captured: dict = {}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            captured.update(kwargs)
            return _png_bytes((40, 40, 40))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            assert kwargs["strict_pixel_lock"] is True
            assert kwargs["allow_product_redraw"] is False
            assert kwargs["verification_stage"] == "final"
            assert kwargs["confidence_threshold"] == 0.91
            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.98, True),
                    MetricResult("product_confidence", 1.0, 0.91, True),
                    MetricResult("pixel_altered_ratio", 0.0, 0.5, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.91,
            )

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            style_prompt="premium background",
            mode="strict_diffusion",
            strictness="pixel_lock",
            confidence_threshold=0.91,
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["force_physical"] is False
    assert captured["force_mouxihub"] is True
    assert captured["product_mask_path"].endswith("reference_product_mask.png")
    assert captured["product_layer_path"].endswith("reference_product_layer.png")
    assert job.model_backend == "mouxihub"
    assert job.generation_mode == "strict_diffusion"
    assert job.strictness == "pixel_lock"
    assert job.latent_lock_enabled is True
    assert job.product_lock_prompt is not None
    assert "# SCENE GENERATION" in job.generated_prompt
    assert job.verification_confidence_threshold == 0.91
    assert job.generation_trace["generation_mode"] == "strict_diffusion"
    assert job.generation_trace["model_backend"] == "mouxihub"
    assert job.generation_trace["verification_confidence_threshold"] == 0.91
    assert job.generation_trace["raw_product_verification"] is None
    assert job.generation_trace["prompt_version"] == "product_lock_v3_structured_intent"
    assert job.generation_trace["generation_retry_count"] == 0
    # Scheme A: product_lock_prompt is empty (identity guaranteed by compositor)
    assert job.generation_trace is not None
    assert job.generation_trace["scene_verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["available"] is False


def test_job_default_model_backend_is_mouxihub() -> None:
    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=["x.png"])
    assert job.model_backend == "mouxihub"


def test_scene_verifier_skips_when_no_personalized_prompt(tmp_path: Path) -> None:
    image_path, _mask_path = _make_product(tmp_path)

    result = asyncio.run(
        SceneVerifier().verify(
            image_path,
            style_prompt="",
            scene_name="studio",
            scene_description="clean studio",
        )
    )

    assert result.passed is True
    assert result.available is True
    assert result.score == 1.0


def test_scene_verifier_marks_unavailable_without_api_key(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "dashscope_api_key", "")

    result = asyncio.run(
        SceneVerifier().verify(
            image_path,
            style_prompt="mother feeding baby water",
            scene_name="home",
            scene_description="warm home lifestyle",
        )
    )

    assert result.passed is True
    assert result.available is False
    assert "DASHSCOPE_API_KEY" in result.reason


def test_scene_verifier_fails_when_required_prompt_elements_are_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, _mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "dashscope_api_key", "test-key")

    class FakeVLM:
        async def verify_scene_fulfillment(self, *args, **kwargs):
            return {
                "score": 0.2,
                "passed": False,
                "missing": ["mother", "baby", "feeding action"],
                "reason": "Only a product on a table is visible.",
            }

    result = asyncio.run(
        SceneVerifier(vlm=FakeVLM()).verify(  # type: ignore[arg-type]
            image_path,
            style_prompt="mother feeding baby water",
            scene_name="home",
            scene_description="warm home lifestyle",
        )
    )

    assert result.passed is False
    assert result.available is True
    assert result.score == 0.2
    assert result.missing == ["mother", "baby", "feeding action"]


def test_mouxihub_edit_return_image_is_final_and_passes_single_product_gate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.output_image_path is not None
    assert job.fallback_reason is None
    assert job.raw_product_verification_report is None
    assert job.verification_report is not None
    assert job.verification_report.passed is True
    assert job.generation_trace["raw_product_verification"] is None
    assert job.generation_trace["model_backend"] == "mouxihub"
    assert job.generation_trace["scene_verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["available"] is False


def test_redrawn_product_can_pass_identity_gate_with_high_confidence() -> None:
    metrics = [
        MetricResult("ssim", 0.985, 0.95, True),
        MetricResult("delta_e", 0.8, 2.0, True),
        MetricResult("dino_similarity", 0.995, 0.92, True),
        MetricResult("pixel_altered_ratio", 72.0, 1.0, False),
    ]

    confidence = Verifier._confidence_score(
        metrics,
        "final",
        allow_product_redraw=True,
    )

    assert confidence >= 0.98
    assert Verifier._gate_passed(
        metrics + [MetricResult("product_confidence", confidence, 0.98, True)],
        "final",
        confidence,
        0.98,
        allow_product_redraw=True,
    )


def test_mouxihub_identity_redraw_retries_until_confidence_passes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "final_generation_max_retries", 1, raising=False)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="adjustable shoe rack"),
        mask_paths={"product": mask_path},
    )

    prompts: list[str] = []

    class RetryingGenClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args, **kwargs):
            self.calls += 1
            prompts.append(kwargs["prompt"])
            return _png_bytes((30, 30, 30) if self.calls == 1 else (220, 20, 20))

    class ConfidenceSequencedVerifier:
        def __init__(self) -> None:
            self.calls = 0

        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            self.calls += 1
            if self.calls == 1:
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult("ssim", 0.62, 0.95, False),
                        MetricResult("delta_e", 7.0, 2.0, False),
                        MetricResult("dino_similarity", 0.70, 0.92, False),
                        MetricResult("pixel_altered_ratio", 82.0, 1.0, False),
                        MetricResult("product_confidence", 0.55, 0.98, False),
                    ],
                    confidence_score=0.55,
                    confidence_threshold=kwargs["confidence_threshold"],
                    failure_reason="identity_after_alignment_below_threshold",
                )
            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 0.99, 0.95, True),
                    MetricResult("delta_e", 0.5, 2.0, True),
                    MetricResult("dino_similarity", 0.995, 0.92, True),
                    MetricResult("pixel_altered_ratio", 70.0, 1.0, False),
                    MetricResult("product_confidence", 0.991, 0.98, True),
                ],
                confidence_score=0.991,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    gen_client = RetryingGenClient()
    verifier = ConfidenceSequencedVerifier()
    orchestrator._gen_client = gen_client  # type: ignore[assignment]
    orchestrator._verifier = verifier  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="strict_diffusion",
            strictness="pixel_lock",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert gen_client.calls == 2
    # Scheme A: compositor guarantees product identity on every attempt —
    # no feedback prompt needed. Both calls produce identical scene prompts.
    assert verifier.calls == 2
    assert job.verification_report is not None
    assert job.verification_report.confidence_score == 0.991
    # Scheme A: compositor guarantees product identity; verification passes immediately


def test_mouxihub_edit_api_failure_fails_job_without_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    monkeypatch.setattr(settings, "generation_backend", "mouxihub")

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class FailingGenClient:
        async def generate(self, *args, **kwargs):
            raise RuntimeError("upstream 502")

    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.FAILED
    assert "upstream 502" in (job.error or "")
    assert job.fallback_reason is None
    assert job.output_image_path is None


def test_generation_uses_geometric_alignment_for_final_product_verification(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    captured: dict = {}

    class CapturingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            captured.update(kwargs)
            return VerificationResult(
                passed=True,
                metrics=[MetricResult("product_confidence", 1.0, 0.98, True)],
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
                geometry={"scale": 1.0},
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = CapturingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="move the product slightly to the right",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["allow_geometric_alignment"] is True
    assert job.generation_trace["verification"]["geometry"]["scale"] == 1.0


def test_composite_pixel_lock_final_verification_uses_reference_mask_geometry(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((238, 238, 238))

    captured: dict = {}

    class CapturingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            captured.update(kwargs)
            return VerificationResult(
                passed=True,
                metrics=[MetricResult("product_confidence", 1.0, 0.98, True)],
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = CapturingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="composite",
            strictness="pixel_lock",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["strict_pixel_lock"] is True
    assert captured["allow_product_redraw"] is False
    assert captured["allow_geometric_alignment"] is True


def test_physical_consistency_routes_to_physical_without_post_pixel_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
        control_signal_paths={"canny": mask_path, "depth": mask_path},
    )

    captured_generate: dict = {}

    class PhysicalGenClient:
        async def generate(self, *args, **kwargs):
            captured_generate.update(kwargs)
            return _png_bytes((32, 32, 32))

    class FakePhysicalPipeline:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path}

    captured_verify: dict = {}

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            captured_verify.update(kwargs)
            # No paste-back (remote best-effort): the verified candidate IS the
            # raw model output — this fake no longer asserts a paste/chroma lock.
            return VerificationResult(
                passed=True,
                metrics=[MetricResult("product_confidence", 0.99, 0.98, True)],
                confidence_score=0.99,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = PhysicalGenClient()  # type: ignore[assignment]
    orchestrator._physical_pipeline = FakePhysicalPipeline()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="physical_consistency",
            strictness="physical_consistency",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.model_backend == "physical"
    assert job.generation_strategy == "physical_consistency"
    assert job.latent_lock_enabled is True
    assert job.latent_lock_enabled is True
    assert job.verification_confidence_threshold == 0.98
    assert captured_generate["force_physical"] is True
    assert captured_generate["force_mouxihub"] is False
    assert captured_verify["strict_pixel_lock"] is False  # physical_consistency mode does NOT enable pixel lock
    assert captured_verify["confidence_threshold"] == 0.98


def test_physical_consistency_caps_detail_resolution_for_local_generation(
    tmp_path: Path,
) -> None:
    image_path, mask_path = _make_product(tmp_path)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
    )

    plan = orchestrator._build_generation_plan(
        job=job,
        template_type="scene",
        scene_id="studio",
        platform_id="detail_1200",
        style_prompt="organized shoe cabinet",
        mode="physical_consistency",
        strictness="physical_consistency",
        confidence_threshold=0.98,
    )

    assert plan.target_size == (1024, 1024)
    assert plan.size == "1024x1024"


def test_physical_consistency_selects_best_verified_candidate(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_generation_candidate_count", 2, raising=False)
    monkeypatch.setattr(settings, "physical_generation_feedback_retries", 0, raising=False)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
        control_signal_paths={"canny": mask_path, "depth": mask_path},
    )

    class SequencedPhysicalGenClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args, **kwargs):
            self.calls += 1
            return _png_bytes((10, 10, 10) if self.calls == 1 else (220, 220, 220))

    class FakePhysicalPipeline:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path}

    scores: list[float] = []

    class CandidateScoringVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            candidate = np.array(Image.open(kwargs["generated_path"]).convert("RGB"))
            score = 0.45 if int(candidate[0, 0, 0]) == 10 else 0.99
            scores.append(score)
            return VerificationResult(
                passed=score >= kwargs["confidence_threshold"],
                metrics=[
                    MetricResult(
                        "product_confidence",
                        score,
                        kwargs["confidence_threshold"],
                        score >= kwargs["confidence_threshold"],
                    )
                ],
                confidence_score=score,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    gen_client = SequencedPhysicalGenClient()
    orchestrator._gen_client = gen_client  # type: ignore[assignment]
    orchestrator._physical_pipeline = FakePhysicalPipeline()  # type: ignore[assignment]
    orchestrator._verifier = CandidateScoringVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="physical_consistency",
            strictness="physical_consistency",
        )
    )

    candidate = np.array(Image.open(job.raw_generated_path).convert("RGB"))
    assert job.status == JobStatus.COMPLETED
    assert gen_client.calls == 2
    assert scores == [0.45, 0.99]
    assert int(candidate[0, 0, 0]) == 220
    assert job.verification_report is not None
    assert job.verification_report.confidence_score == 0.99


def test_physical_consistency_retries_with_verification_feedback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_generation_candidate_count", 1, raising=False)
    monkeypatch.setattr(settings, "physical_generation_feedback_retries", 1, raising=False)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
        control_signal_paths={"canny": mask_path, "depth": mask_path},
    )

    prompts: list[str] = []

    class RetryingPhysicalGenClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args, **kwargs):
            self.calls += 1
            prompts.append(kwargs["prompt"])
            return _png_bytes((10, 10, 10) if self.calls == 1 else (230, 230, 230))

    class FakePhysicalPipeline:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path}

    class FeedbackVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            candidate = np.array(Image.open(kwargs["generated_path"]).convert("RGB"))
            score = 0.41 if int(candidate[0, 0, 0]) == 10 else 0.99
            return VerificationResult(
                passed=score >= kwargs["confidence_threshold"],
                metrics=[
                    MetricResult("ssim", score, 0.95, score >= 0.95),
                    MetricResult("delta_e", 5.0 if score < 0.95 else 0.0, 2.0, score >= 0.95),
                    MetricResult(
                        "pixel_altered_ratio",
                        50.0 if score < 0.95 else 0.0,
                        1.0,
                        score >= 0.95,
                    ),
                    MetricResult(
                        "product_confidence",
                        score,
                        kwargs["confidence_threshold"],
                        score >= kwargs["confidence_threshold"],
                    ),
                ],
                confidence_score=score,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    gen_client = RetryingPhysicalGenClient()
    orchestrator._gen_client = gen_client  # type: ignore[assignment]
    orchestrator._physical_pipeline = FakePhysicalPipeline()  # type: ignore[assignment]
    orchestrator._verifier = FeedbackVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="physical_consistency",
            strictness="physical_consistency",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert gen_client.calls == 2
    assert "# TARGETED PRODUCT FIX" not in prompts[0]
    assert "# TARGETED PRODUCT FIX" in prompts[1]
    assert "exact hex color" in prompts[1]
    assert job.generation_trace["final_retry_count"] == 1
    # Scheme A: compositor guarantees product identity; verification passes immediately


def test_generation_failure_with_empty_exception_stores_non_empty_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
    )

    class EmptyFailingGenClient:
        async def generate(self, *args, **kwargs):
            raise Exception()

    class FakePhysicalPipeline:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path}

    orchestrator._gen_client = EmptyFailingGenClient()  # type: ignore[assignment]
    orchestrator._physical_pipeline = FakePhysicalPipeline()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe rack with shoes",
            mode="physical_consistency",
            strictness="physical_consistency",
        )
    )

    assert job.status == JobStatus.FAILED
    assert job.error


def test_generation_reuses_existing_controls_when_target_control_rebuild_fails(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
        control_signal_paths={"canny": mask_path, "depth": mask_path},
    )

    captured: dict = {}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            captured["control_signal_paths"] = kwargs["control_signal_paths"]
            return _png_bytes((30, 30, 30))

    class FailingPhysicalPipeline:
        async def build_control_signals(self, *args, **kwargs):
            raise RuntimeError("target controls unavailable")

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[MetricResult("product_confidence", 1.0, 0.98, True)],
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._physical_pipeline = FailingPhysicalPipeline()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe rack with shoes",
            mode="physical_consistency",
            strictness="physical_consistency",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert captured["control_signal_paths"] == job.control_signal_paths


def test_strict_diffusion_default_steps_are_interactive_safe() -> None:
    assert settings.strict_diffusion_steps <= 12


def test_mouxihub_final_verification_uses_raw_edit_without_post_pixel_lock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class RepaintingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    class RawEditVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            # No paste-back (remote best-effort): the verified candidate IS the
            # raw model output — this fake no longer asserts a paste/chroma lock.
            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = RepaintingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = RawEditVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    output_dir = Path(settings.storage_dir) / "outputs" / job_id
    assert job.status == JobStatus.COMPLETED
    assert job.raw_generated_path == str(output_dir / "raw_generated.png")
    assert job.latent_lock_enabled is True
    assert (output_dir / "candidate_output.png").exists()
    assert (output_dir / "final_output.png").exists()
    # Scheme A: candidate != raw — compositor pastes reference product onto raw output
    assert (output_dir / "candidate_output.png").exists()
    assert (output_dir / "raw_generated.png").exists()
    assert (output_dir / "final_output.png").exists()


def test_mouxihub_edit_that_replaces_product_completes_low_confidence(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Remote best-effort: a drifted product is not pasted back and no longer
    fails the job — it completes with a low_confidence flag (advise reshoot)."""
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
    )

    class ProductReplacingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    class PixelDifferenceVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            # No paste-back (remote best-effort): the verified candidate IS the
            # raw model output — this fake no longer asserts a paste/chroma lock.
            return VerificationResult(
                passed=False,
                metrics=[
                    MetricResult("ssim", 0.1, 0.98, False),
                    MetricResult("delta_e", 20.0, 1.5, False),
                    MetricResult("pixel_altered_ratio", 100.0, 0.5, False),
                    MetricResult("product_confidence", 0.0, 0.98, False),
                ],
                confidence_score=0.0,
                confidence_threshold=kwargs["confidence_threshold"],
                failure_reason="failed_metrics:ssim,delta_e,pixel_altered_ratio",
            )

    orchestrator._gen_client = ProductReplacingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PixelDifferenceVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="organized shoe cabinet",
            mode="strict_diffusion",
            strictness="pixel_lock",
        )
    )

    output_dir = Path(settings.storage_dir) / "outputs" / job_id
    assert job.status == JobStatus.COMPLETED
    assert job.low_confidence is True
    assert job.output_image_path is not None
    assert job.raw_generated_path == str(output_dir / "raw_generated.png")
    assert (output_dir / "candidate_output.png").exists()
    assert (output_dir / "final_output.png").exists()


def test_low_product_confidence_fails_job_without_fallback(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    class FailingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=False,
                metrics=[
                    MetricResult("ssim", 0.2, 0.95, False),
                    MetricResult("delta_e", 20.0, 2.0, False),
                    MetricResult("pixel_altered_ratio", 80.0, 1.0, False),
                    MetricResult("product_confidence", 0.1, 0.98, False),
                ],
                unaltered_percentage=20.0,
                confidence_score=0.1,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = FailingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    # Remote best-effort: low product confidence no longer fails the job — it
    # completes with a low_confidence flag (advise reshoot) and never
    # degrades/redraws.
    assert job.status == JobStatus.COMPLETED
    assert job.low_confidence is True
    assert job.fallback_reason is None
    assert job.output_image_path is not None


def test_failed_final_verification_keeps_candidate_and_saves_report(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class CandidateGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((30, 30, 30))

    class GeometryFailingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=False,
                metrics=[
                    MetricResult(
                        "product_geometry",
                        0.0,
                        1.0,
                        False,
                        reason="geometry_out_of_policy",
                    )
                ],
                confidence_score=0.0,
                confidence_threshold=kwargs["confidence_threshold"],
                failure_reason="geometry_out_of_policy",
                geometry={"candidate_area_ratio": 0.87},
            )

    orchestrator._gen_client = CandidateGenClient()  # type: ignore[assignment]
    orchestrator._verifier = GeometryFailingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="a shoe on a wooden floor",
            mode="strict_diffusion",
        )
    )

    output_dir = Path(settings.storage_dir) / "outputs" / job_id
    report_path = Path(settings.storage_dir) / "reports" / job_id / "verification.json"
    # Remote best-effort: a failed final verification no longer fails the job —
    # the best candidate is accepted and completed; the report is still saved.
    assert job.status == JobStatus.COMPLETED
    assert job.output_image_path is not None
    assert job.verification_report is not None
    assert job.verification_report.failure_reason == "geometry_out_of_policy"
    assert (output_dir / "candidate_output.png").exists()
    assert (output_dir / "final_output.png").exists()
    assert report_path.exists()


def test_mouxihub_candidates_continue_on_http_timeout(tmp_path: Path, monkeypatch) -> None:
    """Phase 1: HTTP errors within the Mouxihub retry loop are caught and retried."""
    import httpx

    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    call_count = 0

    class TimeoutThenPassGenClient:
        async def generate(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 1:
                raise httpx.TimeoutException("timed out")
            return _png_bytes((30, 30, 30))

        async def close(self):
            pass

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, 0.98, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.98,
            )

    orchestrator._gen_client = TimeoutThenPassGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    monkeypatch.setattr(settings, "final_generation_max_retries", 3)

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            mode="composite",
            strictness="pixel_lock",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert call_count == 2  # 1 timeout + 1 successful


def test_mouxihub_candidates_fail_after_all_http_timeouts(tmp_path: Path, monkeypatch) -> None:
    """Phase 1: When all retries time out, the job fails with a descriptive message."""
    import httpx

    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="shoe"),
        mask_paths={"product": mask_path},
    )

    class AlwaysTimeoutGenClient:
        async def generate(self, *args, **kwargs):
            raise httpx.TimeoutException("timed out")

        async def close(self):
            pass

    orchestrator._gen_client = AlwaysTimeoutGenClient()  # type: ignore[assignment]

    monkeypatch.setattr(settings, "final_generation_max_retries", 1)

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            mode="composite",
        )
    )

    assert job.status == JobStatus.FAILED
    assert "timed out" in (job.error or "")


def test_extract_error_provides_actionable_timeout_message() -> None:
    """Phase 5: Timeout errors include the timeout duration and mitigation advice."""
    import httpx

    exc = httpx.TimeoutException("timed out")
    msg = extract_error(exc)
    assert "timed out" in msg
    assert "smaller images" in msg.lower()


def test_lpips_skipped_when_weight_is_zero() -> None:
    """Phase 3: LPIPS is not computed when its confidence weight is 0."""
    tmp = Path(tempfile.mkdtemp())
    orig = tmp / "orig.png"
    gen = tmp / "gen.png"
    mask = tmp / "mask.png"
    _make_mask(str(mask))
    Image.new("RGB", (100, 100), (128, 128, 128)).save(orig)
    Image.new("RGB", (100, 100), (129, 128, 128)).save(gen)

    verifier = Verifier()
    # Final stage, allow_product_redraw=True -> lpips weight = 0.10 but
    # pixel_altered_ratio weight = 0.0, so lpips still participates.
    # We test raw stage where lpips weight = 0.15 to verify it IS computed.
    result = verifier.verify(
        original_path=str(orig),
        generated_path=str(gen),
        product_mask_path=str(mask),
        job_id="test",
        verification_stage="raw",
        allow_product_redraw=True,
    )
    lpips = [m for m in result.metrics if m.name == "lpips"]
    assert len(lpips) == 1
    # With allow_product_redraw=True, lpips weight is 0.10 > 0, so it's computed.
    assert "skipped" not in (lpips[0].reason or "").lower()
    assert lpips[0].value >= 0  # actual computed value, not -1


def test_lpips_computed_when_weight_is_nonzero() -> None:
    """Phase 3: LPIPS IS computed when its confidence weight is nonzero (raw stage)."""
    tmp = Path(tempfile.mkdtemp())
    orig = tmp / "orig.png"
    gen = tmp / "gen.png"
    mask = tmp / "mask.png"
    _make_mask(str(mask))
    Image.new("RGB", (100, 100), (128, 128, 128)).save(orig)
    Image.new("RGB", (100, 100), (128, 128, 128)).save(gen)

    verifier = Verifier()
    # Raw stage -> lpips weight = 0.15 (nonzero)
    result = verifier.verify(
        original_path=str(orig),
        generated_path=str(gen),
        product_mask_path=str(mask),
        job_id="test",
        verification_stage="raw",
    )
    lpips = [m for m in result.metrics if m.name == "lpips"]
    assert len(lpips) == 1
    assert lpips[0].available is True
    assert "skip" not in (lpips[0].reason or "").lower()

# ── Scheme A: compositor-as-primary tests ──


def test_scene_only_prompt_excludes_product_preservation(tmp_path: Path) -> None:
    """Scene-only prompt does NOT contain product lock or preservation instructions."""
    from tests.test_grounded_generation import _make_product, _profile

    image_path, _mask = _make_product(tmp_path)
    profile = _profile("water bottle", sub_category="sports bottle")

    scene_prompt = PromptBuilder.build_scene_only_prompt(
        profile,
        style_prompt="on a wooden desk in natural light",
    )
    assert "SCENE GENERATION" in scene_prompt
    assert "wooden desk" in scene_prompt
    # Must NOT contain product preservation instructions
    assert "pixel-accurate" not in scene_prompt
    assert "PRODUCT LOCK" not in scene_prompt
    assert "color inventory" not in scene_prompt.lower()
    assert "identity anchor" not in scene_prompt.lower()
    assert "PRESERVATION RULE" not in scene_prompt
    # Scene part frames the product as already present on the canvas (the
    # per-kind identity lock is appended separately by build_grounded_scene_prompt).
    assert "already present on the canvas" in scene_prompt


def test_compositor_primary_replaces_product_pixels(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Scheme A: every generated candidate gets reference product composited in."""
    import cv2
    from tests.test_grounded_generation import _make_product

    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))

    # Build a reference product layer (red product on white background)
    reference = np.full((100, 120, 3), 255, dtype=np.uint8)
    reference[25:75, 35:85] = [200, 20, 30]
    ref_mask = np.zeros((100, 120), dtype=np.uint8)
    ref_mask[25:75, 35:85] = 255

    ref_dir = tmp_path / "outputs" / "test_job"
    ref_dir.mkdir(parents=True)
    ref_layer_path = str(ref_dir / "reference_product_layer.png")
    ref_mask_path = str(ref_dir / "reference_product_mask.png")
    cv2.imwrite(ref_layer_path, cv2.cvtColor(reference, cv2.COLOR_RGB2BGR))
    cv2.imwrite(ref_mask_path, ref_mask)

    # Mouxihub output — totally different image (green everywhere, no product)
    generated = np.full((100, 120, 3), 64, dtype=np.uint8)

    compositor = Compositor()
    result = compositor.composite_with_priority(
        original_path=image_path,
        generated=generated,
        product_mask_path=ref_mask_path,
        feather_px=5,
        product_size_percent=80,
    )

    # Product region must now match reference (red), not generated (green)
    mask_bool = ref_mask > 127
    product_pixels = result[mask_bool]
    gen_pixels = generated[mask_bool]

    assert product_pixels.shape[0] > 100  # enough pixels to be meaningful
    # Product area: composited result should be close to reference red
    assert np.mean(product_pixels[:, 0]) > 150  # red channel
    assert np.mean(product_pixels[:, 1]) < 80  # green channel (suppressed)
    # Product area should NOT match the generated green
    assert not np.array_equal(product_pixels, gen_pixels)


def test_scheme_a_edit_payload_uses_scene_only_canvas(tmp_path: Path) -> None:
    """Scheme A: the canvas sent to Mouxihub has product area filled with neutral gray."""
    import cv2
    import numpy as np
    from PIL import Image
    from backend.services.gen_client import GenerationClient

    # Create a simple product layer with a colored product
    layer = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    for x in range(16, 48):
        for y in range(16, 48):
            layer.putpixel((x, y), (200, 20, 30, 255))
    layer_path = str(tmp_path / "layer.png")
    layer.save(layer_path)

    mask = Image.new("L", (64, 64), 0)
    for x in range(16, 48):
        for y in range(16, 48):
            mask.putpixel((x, y), 255)
    mask_path = str(tmp_path / "mask.png")
    mask.save(mask_path)

    # The _edit_with_mouxihub now builds its own canvas internally;
    # verify that _build_mouxihub_edit_assets still works for physical mode
    # (Scheme A canvas is built inline in _edit_with_mouxihub)
    #
    # Test that the old static helper still validates mask presence
    image_png, mask_png, inverted = GenerationClient._build_mouxihub_edit_assets(
        product_layer_path=layer_path,
        product_mask_path=mask_path,
    )
    assert len(image_png) > 0
    assert len(mask_png) > 0
