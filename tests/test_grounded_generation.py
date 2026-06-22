from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path

import httpx
import numpy as np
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
from backend.models.verification import SceneVerificationResult
from backend.services.compositor import Compositor
from backend.services.gen_client import GenerationClient
from backend.services.generation_payload import GenerationPayload, GenerationPayloadBuilder
from backend.services.generation_router import GenerationBackendRouter
from backend.services.orchestrator import JobOrchestrator
from backend.services.physical_pipeline import PhysicalPipelineConfigurationError
from backend.services.product_profile import parse_product_profile
from backend.services.prompt_builder import PromptBuilder
from backend.services.prompt_intent import PromptIntentParser
from backend.services.reference_assets import ReferenceAssetBuilder
from backend.services.scene_verifier import SceneVerifier
from backend.services.segmenter import Segmenter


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
    assert "# META PROMPT: PRODUCT LOCK" in prompt
    assert "PRODUCT IDENTITY LOCK - NON NEGOTIABLE" in prompt
    assert "Preserve the same physical product" in prompt
    assert "# PRODUCT LOCK REASSERTION" in prompt
    assert "# LAYER 3: SCENE CONTEXT" in prompt
    assert "# USER PROMPT INTENT" in prompt
    assert "Original free prompt: premium metallic studio mood" in prompt
    assert "Style: premium" in prompt
    assert "must not change product shape" in prompt
    assert "Generate the complete requested scene" in prompt
    assert "those subjects and actions must be clearly visible" in prompt
    assert "Generate the environment/background only" not in prompt
    assert "exactly one product instance" in prompt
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

    assert "Detected lock family: storage / organizer" in prompt
    assert "Do not treat the product as the item it stores" in prompt
    assert "Detected lock family: footwear" not in prompt
    assert "Scene requirements:" in prompt
    assert "actual shoe cabinet or closet environment" in prompt
    assert "Include leather shoes" in prompt
    assert "one complete pair" in prompt
    assert "Product multiplicity allowed: true" in prompt
    assert "multiple same-product instances" in prompt
    assert "single studio product shot" in prompt


def test_product_lock_meta_prompt_specializes_for_varied_product_types() -> None:
    cases = [
        ("portable blender bottle", "Detected lock family: drinkware / bottle", "cap/lid geometry"),
        ("running shoe", "Detected lock family: footwear", "lace/strap positions"),
        ("canvas backpack", "Detected lock family: apparel / textile", "straps, handles"),
        ("wireless camera device", "Detected lock family: electronics / device", "screen/button/port/sensor placement"),
        ("cosmetic perfume bottle", "Detected lock family: cosmetic / container", "cap/pump/nozzle shape"),
        ("wooden toy", "Detected lock family: generic product", "outer contour"),
    ]

    builder = PromptBuilder()
    for product_type, family, invariant in cases:
        prompt = builder.build_product_lock_prompt(_profile(product_type))

        assert "# META PROMPT: PRODUCT LOCK" in prompt
        assert "# META PROMPT: PRODUCT-TYPE LOCK" in prompt
        assert family in prompt
        assert invariant in prompt
        assert "front logo badge" in prompt
        assert "ACME (front center)" in prompt
        assert "exactly one product instance" in prompt


def test_product_lock_meta_prompt_builds_adaptive_contract_from_profile() -> None:
    prompt = PromptBuilder().build_product_lock_prompt(_profile("foldable magnetic desk sculpture"))

    assert "# META PROMPT: ADAPTIVE PRODUCT LOCK CONTRACT" in prompt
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

    assert "# VERIFICATION FEEDBACK PROMPT PATCH" in feedback
    assert "Locked product category/subtype: running shoe" in feedback
    assert "Product-type invariants to recover" in feedback
    assert "toe box" in feedback
    assert "lace/strap positions" in feedback
    assert "Confidence repair target: raise product confidence from 0.165" in feedback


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

    assert "Adaptive lock revision: repair_2" in feedback
    assert "Adaptive product fingerprint to reinforce" in feedback
    assert "Color repair priority" in feedback
    assert "Geometry repair priority" in feedback
    assert "Pixel repair priority" in feedback
    assert "foldable magnetic desk sculpture" in feedback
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
        assert "Satisfy every parsed user prompt subject" in prompt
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
    assert "# CONSISTENCY ANCHOR" in captured["prompt"]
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
        async def post(self, endpoint, json=None, data=None, files=None):
            captured["endpoint"] = endpoint
            captured["payload"] = json
            captured["data"] = data
            captured["files"] = files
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
    assert exclusion["enabled"] is True
    assert exclusion["allowed_product_instances"] == 1
    assert exclusion["forbid_duplicate_products"] is True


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
    assert captured["endpoint"] == "/v1/images/edits"
    data = captured["data"]
    files = captured["files"]
    assert data["model"] == settings.gen_model_name
    assert data["size"] == "800x800"
    assert "# LOCAL GROUNDING MANIFEST" in data["prompt"]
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

    assert captured["endpoint"] == "/v1/images/edits"
    files = captured["files"]
    decoded = Image.open(io.BytesIO(files["reference_image"][1]))
    assert max(decoded.size) <= 512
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

    assert captured["endpoint"] == "/v1/images/generations"
    assert captured["payload"]["image"].startswith("data:image/jpeg;base64,")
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

    image_png, mask_png = GenerationClient._build_mouxihub_edit_assets(
        product_layer_path=str(layer_path),
        product_mask_path=str(mask_path),
    )

    edit_image = Image.open(io.BytesIO(image_png)).convert("RGBA")
    edit_mask = Image.open(io.BytesIO(mask_png)).convert("RGBA")

    assert edit_image.getpixel((0, 0)) == (255, 255, 255, 255)
    assert edit_image.getpixel((5, 5)) == (200, 20, 30, 255)
    assert edit_mask.getpixel((0, 11))[:3] == (255, 255, 255)
    assert edit_mask.getpixel((0, 11))[3] == 0
    assert edit_mask.getpixel((5, 5))[:3] == (0, 0, 0)
    assert edit_mask.getpixel((5, 5))[3] == 255
    assert edit_mask.getpixel((3, 5))[:3] == (0, 0, 0)
    assert edit_mask.getpixel((3, 5))[3] == 255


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

    cutouts, contact_sheet = ReferenceAssetBuilder().build_product_references(
        image_paths=[image_a, image_b],
        mask_groups=[
            {"product": mask_a},
            {"product": mask_b},
        ],
        job_id="job1",
    )

    assert len(cutouts) == 2
    assert contact_sheet is not None
    assert Path(contact_sheet).exists()
    assert Image.open(contact_sheet).size[0] > Image.open(cutouts[0]).size[0]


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


def test_strict_generation_does_not_fallback_to_composite(tmp_path: Path, monkeypatch) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", True)
    monkeypatch.setattr(settings, "generation_backend", "physical")
    monkeypatch.setattr(settings, "control_backend", "physical")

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

        async def close(self):
            pass

    class FailingGenClient:
        async def generate(self, *args, **kwargs):
            raise RuntimeError("physical generation failed")

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]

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
    assert "physical generation failed" in (job.error or "")
    assert job.fallback_reason is None
    assert job.output_image_path is None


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
    assert job.output_image_path is not None


def test_composite_mode_can_fallback_when_prompt_has_no_scene_intent(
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

    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="",
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.generation_strategy == "product_consistency_mouxihub_fallback"
    assert job.fallback_reason == "upstream 502"
    assert job.output_image_path is not None


def test_composite_fallback_scene_check_is_not_a_generation_gate(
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
        product_profile=ProductProfile(product_type="shoe rack"),
        mask_paths={"product": mask_path},
    )

    class FailingGenClient:
        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args, **kwargs):
            self.calls += 1
            raise RuntimeError("upstream overloaded")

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

    gen_client = FailingGenClient()
    orchestrator._gen_client = gen_client  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="lifestyle_home",
            platform_id="taobao_800",
            style_prompt="",
            mode="composite",
        )
    )

    assert gen_client.calls == 1
    assert job.status == JobStatus.COMPLETED
    assert job.fallback_reason == "upstream overloaded"
    assert not job.error
    assert job.generation_trace["fallback_reason"] == "upstream overloaded"
    assert job.generation_trace["scene_verification"]["available"] is False


def test_composite_mode_fails_instead_of_fallback_when_scene_intent_requires_generation(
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
        product_profile=ProductProfile(product_type="manicure set"),
        mask_paths={"product": mask_path},
    )

    class FailingGenClient:
        async def generate(self, *args, **kwargs):
            raise RuntimeError("upstream timeout")

    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="studio",
            platform_id="taobao_800",
            style_prompt="Mom trimming baby's nails with the product",
            mode="composite",
        )
    )

    assert job.status == JobStatus.FAILED
    assert job.fallback_reason is None
    assert job.output_image_path is None
    assert "upstream timeout" in (job.error or "")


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


def test_strict_generation_sends_physical_inputs_and_records_trace(tmp_path: Path, monkeypatch) -> None:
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
            if kwargs["verification_stage"] == "raw":
                assert kwargs["confidence_threshold"] == 0.35
            else:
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
    assert captured["force_physical"] is True
    assert captured["product_mask_path"].endswith("reference_product_mask.png")
    assert captured["product_layer_path"].endswith("reference_product_layer.png")
    assert captured["control_signal_paths"] == {
        "canny": mask_path,
        "depth": mask_path,
        "normal": mask_path,
    }
    assert job.generation_mode == "strict_diffusion"
    assert job.strictness == "pixel_lock"
    assert job.latent_lock_enabled is True
    assert job.post_pixel_lock_enabled is True
    assert job.product_lock_prompt is not None
    assert "# META PROMPT: PRODUCT LOCK" in job.generated_prompt
    assert job.verification_confidence_threshold == 0.91
    assert job.generation_trace["generation_mode"] == "strict_diffusion"
    assert job.generation_trace["latent_lock_enabled"] is True
    assert job.generation_trace["verification_confidence_threshold"] == 0.91
    assert job.generation_trace["raw_product_verification"]["confidence_score"] == 1.0
    assert job.generation_trace["prompt_version"] == "product_lock_v3_structured_intent"
    assert job.generation_trace["generation_retry_count"] == 0
    assert job.generation_trace["product_lock_prompt_hash"]
    assert job.generation_trace["scene_verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["available"] is False


def test_job_default_model_backend_is_mouxihub() -> None:
    from backend.models.job import Job

    job = Job(job_id="job1", image_paths=["x.png"])
    assert job.model_backend == "mouxihub"


def test_generation_repairs_prompt_after_repairable_raw_confidence_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "raw_product_confidence_threshold", 0.15)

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

    prompts: list[str] = []

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            prompts.append(kwargs["prompt"])
            return _png_bytes((40, 40, 40))

    class RepairableVerifier:
        def __init__(self) -> None:
            self.raw_calls = 0

        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            if kwargs["verification_stage"] == "raw":
                self.raw_calls += 1
                if self.raw_calls == 1:
                    return VerificationResult(
                        passed=False,
                        metrics=[
                            MetricResult("ssim", 0.60, 0.98, False),
                            MetricResult("delta_e", 5.0, 1.5, False),
                            MetricResult("pixel_altered_ratio", 10.0, 0.5, False),
                            MetricResult("product_confidence", 0.10, 0.15, False),
                        ],
                        unaltered_percentage=90.0,
                        confidence_score=0.10,
                        confidence_threshold=0.15,
                    )
                return VerificationResult(
                    passed=True,
                    metrics=[
                        MetricResult("ssim", 1.0, 0.98, True),
                        MetricResult("product_confidence", 0.90, 0.15, True),
                    ],
                    unaltered_percentage=100.0,
                    confidence_score=0.90,
                    confidence_threshold=0.15,
                )

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.98, True),
                    MetricResult("delta_e", 0.0, 1.5, True),
                    MetricResult("pixel_altered_ratio", 0.0, 0.5, True),
                    MetricResult("product_confidence", 1.0, 0.91, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=0.91,
            )

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = RepairableVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            mode="strict_diffusion",
            strictness="pixel_lock",
            confidence_threshold=0.91,
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert len(prompts) == 2
    assert "# VERIFICATION FEEDBACK PROMPT PATCH" not in prompts[0]
    assert "# VERIFICATION FEEDBACK PROMPT PATCH" in prompts[1]
    assert "Color lock:" in prompts[1]
    assert "Geometry lock:" in prompts[1]
    assert "Pixel lock:" in prompts[1]
    assert job.generated_prompt == prompts[1]
    assert job.generation_trace["generation_retry_count"] == 1
    assert "Confidence repair target" in job.generation_trace["verification_feedback_prompt"]
    assert job.generation_trace["raw_product_verification"]["confidence_score"] == 0.90
    assert len(job.product_lock_revisions) == 2
    assert job.product_lock_revisions[1]["stage"] == "raw"
    assert "Color lock:" in job.product_lock_revisions[1]["feedback_prompt"]
    assert job.generation_trace["product_lock_revisions"][1]["stage"] == "raw"
    assert job.generation_trace["raw_model_identity_threshold"] == 0.15


def test_low_raw_confidence_blocks_single_product_prompt_even_when_final_pixel_lock_would_pass(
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

    class PassingPhysicalControls:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path, "normal": mask_path}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((40, 40, 40))

    class RawFailsFinalPassesVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            if kwargs["verification_stage"] == "raw":
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult("ssim", 0.1307, 0.98, False),
                        MetricResult("delta_e", 16.8187, 1.5, False),
                        MetricResult("lpips", 0.5947, 0.03, False),
                        MetricResult("dino_similarity", 0.3025, 0.95, False),
                        MetricResult("pixel_altered_ratio", 85.9114, 0.5, False),
                        MetricResult("product_confidence", 0.1143, 0.35, False),
                    ],
                    unaltered_percentage=14.0886,
                    confidence_score=0.1143,
                    confidence_threshold=0.35,
                )

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.98, True),
                    MetricResult("delta_e", 0.0, 1.5, True),
                    MetricResult("pixel_altered_ratio", 0.0, 0.5, True),
                    MetricResult("product_confidence", 1.0, kwargs["confidence_threshold"], True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = RawFailsFinalPassesVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            mode="strict_diffusion",
            strictness="pixel_lock",
            confidence_threshold=0.91,
        )
    )

    assert job.status == JobStatus.FAILED
    assert "Generated raw product confidence 0.114 is below threshold 0.350" in (
        job.error or ""
    )
    assert job.raw_product_verification_report is not None
    assert job.raw_product_verification_report.passed is False
    assert job.raw_product_verification_report.confidence_score == 0.1143


def test_multiplicity_prompt_allows_final_pixel_lock_after_low_raw_confidence(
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
        product_profile=ProductProfile(
            product_type="Home Organization",
            sub_category="Shoe Rack / Shoe Organizer",
        ),
        mask_paths={"product": mask_path},
    )

    class PassingPhysicalControls:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path, "normal": mask_path}

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((40, 40, 40))

    class RawFailsFinalPassesVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            if kwargs["verification_stage"] == "raw":
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult("ssim", 0.5705, 0.98, False),
                        MetricResult("delta_e", 35.3684, 1.5, False),
                        MetricResult("lpips", 0.4621, 0.03, False),
                        MetricResult("dino_similarity", 0.3138, 0.95, False),
                        MetricResult("pixel_altered_ratio", 97.9424, 0.5, False),
                        MetricResult("product_confidence", 0.2085, 0.35, False),
                    ],
                    unaltered_percentage=2.0576,
                    confidence_score=0.2085,
                    confidence_threshold=0.35,
                )

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.98, True),
                    MetricResult("delta_e", 0.0, 1.5, True),
                    MetricResult("pixel_altered_ratio", 0.0, 0.5, True),
                    MetricResult("product_confidence", 1.0, kwargs["confidence_threshold"], True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = RawFailsFinalPassesVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="",
            platform_id="taobao_800",
            style_prompt=(
                "鞋柜里满是Shoe Organizer，Shoe Organizer鞋子摆放有序，"
                "第一层是一只皮鞋，第二层是另外一只皮鞋"
            ),
            mode="strict_diffusion",
            strictness="pixel_lock",
            confidence_threshold=0.91,
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.raw_product_verification_report is not None
    assert job.raw_product_verification_report.passed is False
    assert job.verification_report is not None
    assert job.verification_report.passed is True
    assert job.generation_trace["raw_product_verification"]["confidence_score"] == 0.2085
    assert job.generation_trace["prompt_intent"]["allows_product_multiplicity"] is True


def test_generation_repairs_prompt_after_final_confidence_failure(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path, mask_path = _make_product(tmp_path)
    monkeypatch.setattr(settings, "storage_dir", str(tmp_path))
    monkeypatch.setattr(settings, "physical_pipeline_required", False)
    monkeypatch.setattr(settings, "generation_backend", "mouxihub")
    monkeypatch.setattr(settings, "raw_product_confidence_threshold", 0.15)

    orchestrator = JobOrchestrator()
    job_id = orchestrator.create_job([image_path])
    job = orchestrator.get_job(job_id)
    assert job is not None
    job.update(
        status=JobStatus.ANALYZED,
        product_profile=ProductProfile(product_type="portable blender bottle"),
        mask_paths={"product": mask_path},
    )

    prompts: list[str] = []

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            prompts.append(kwargs["prompt"])
            return _png_bytes((40, 40, 40))

    class FinalRepairVerifier:
        def __init__(self) -> None:
            self.final_calls = 0
            self.raw_calls = 0

        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            if kwargs["verification_stage"] == "raw":
                self.raw_calls += 1
                return VerificationResult(
                    passed=True,
                    metrics=[
                        MetricResult("ssim", 1.0, 0.95, True),
                        MetricResult("product_confidence", 1.0, kwargs["confidence_threshold"], True),
                    ],
                    unaltered_percentage=100.0,
                    confidence_score=1.0,
                    confidence_threshold=kwargs["confidence_threshold"],
                )

            self.final_calls += 1
            if self.final_calls == 1:
                return VerificationResult(
                    passed=False,
                    metrics=[
                        MetricResult("ssim", 0.75, 0.95, False),
                        MetricResult("delta_e", 4.0, 2.0, False),
                        MetricResult("product_confidence", 0.165, 0.2, False),
                    ],
                    unaltered_percentage=85.0,
                    confidence_score=0.165,
                    confidence_threshold=0.2,
                )
            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("product_confidence", 0.91, 0.2, True),
                ],
                unaltered_percentage=100.0,
                confidence_score=0.91,
                confidence_threshold=0.2,
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    verifier = FinalRepairVerifier()
    orchestrator._verifier = verifier  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="lifestyle_home",
            platform_id="taobao_800",
            style_prompt="妈妈用 Portable Blender Bottle 给宝宝喂水，场面温馨",
            mode="composite",
            confidence_threshold=0.2,
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert len(prompts) == 2
    assert "# USER PROMPT INTENT" in prompts[0]
    assert "# VERIFICATION FEEDBACK PROMPT PATCH" not in prompts[0]
    assert "# VERIFICATION FEEDBACK PROMPT PATCH" in prompts[1]
    assert "Confidence repair target: raise product confidence from 0.165" in prompts[1]
    assert "Required subjects: Mom, Baby" in prompts[1]
    assert job.generation_trace["final_retry_count"] == 1
    assert job.generation_trace["verification"]["confidence_score"] == 0.91
    assert job.generation_trace["prompt_intent"]["subjects"] == ["Mom", "Baby"]
    assert verifier.raw_calls == 2
    assert len(job.product_lock_revisions) == 2
    assert job.product_lock_revisions[1]["stage"] == "final"
    assert "Confidence repair target" in job.product_lock_prompt
    assert job.generation_trace["product_lock_revisions"][1]["stage"] == "final"
    assert job.generation_trace["final_product_confidence_threshold"] == 0.2
    assert job.generation_trace["raw_model_identity_threshold"] == 0.15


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


def test_generation_ignores_scene_prompt_fulfillment_for_success_gate(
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
        product_profile=ProductProfile(product_type="portable blender bottle"),
        mask_paths={"product": mask_path},
    )

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            return _png_bytes((40, 40, 40))

    class PassingPhysicalControls:
        async def build_control_signals(self, *args, **kwargs):
            return {"canny": mask_path, "depth": mask_path, "normal": mask_path}

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.98, True),
                    MetricResult("product_confidence", 1.0, kwargs["confidence_threshold"], True),
                ],
                unaltered_percentage=100.0,
                confidence_score=1.0,
                confidence_threshold=kwargs["confidence_threshold"],
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]

    asyncio.run(
        orchestrator.run_generation(
            job_id,
            template_type="scene",
            scene_id="lifestyle_home",
            platform_id="taobao_800",
            style_prompt="mother feeding baby water with the product",
            mode="strict_diffusion",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert not job.error
    assert job.scene_verification_report is not None
    assert job.scene_verification_report.passed is True
    assert job.scene_verification_report.available is False
    assert "# SCENE FULFILLMENT FEEDBACK PROMPT PATCH" not in (job.generated_prompt or "")


def test_scene_fulfillment_failure_does_not_trigger_prompt_repair(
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
        product_profile=ProductProfile(product_type="portable blender bottle"),
        mask_paths={"product": mask_path},
    )

    prompts: list[str] = []

    class CapturingGenClient:
        async def generate(self, *args, **kwargs):
            prompts.append(kwargs["prompt"])
            return _png_bytes((40, 40, 40))

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[
                    MetricResult("ssim", 1.0, 0.95, True),
                    MetricResult("delta_e", 0.0, 2.0, True),
                    MetricResult("pixel_altered_ratio", 0.0, 1.0, True),
                    MetricResult("product_confidence", 1.0, kwargs["confidence_threshold"], True),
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
            scene_id="lifestyle_home",
            platform_id="taobao_800",
            style_prompt="Mom feeding water to baby with the Portable Blender Bottle",
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert len(prompts) == 1
    assert "# SCENE FULFILLMENT FEEDBACK PROMPT PATCH" not in prompts[0]
    assert job.generation_trace["scene_verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["available"] is False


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

    assert job.status == JobStatus.FAILED
    assert "product confidence" in (job.error or "")
    assert job.fallback_reason is None
    assert job.output_image_path is None
