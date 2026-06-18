from __future__ import annotations

import asyncio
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
from backend.services.orchestrator import JobOrchestrator
from backend.services.physical_pipeline import PhysicalPipelineConfigurationError
from backend.services.product_profile import parse_product_profile
from backend.services.prompt_builder import PromptBuilder
from backend.services.prompt_intent import PromptIntentParser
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
    assert "Canny Edge ControlNet, weight=1.0" in prompt
    assert prompt.index("# LAYER 3: SCENE CONTEXT") < prompt.index("# USER PROMPT INTENT")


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


def test_white_bg_generation_does_not_call_generation_client(tmp_path: Path, monkeypatch) -> None:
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

    class FailingGenClient:
        async def generate(self, *args, **kwargs):
            raise AssertionError("white_bg must not call image generation")

    class PassingVerifier:
        def verify(self, *args, **kwargs):
            from backend.models.verification import MetricResult, VerificationResult

            return VerificationResult(
                passed=True,
                metrics=[MetricResult("ssim", 1.0, 0.95, True)],
                unaltered_percentage=100.0,
            )

    orchestrator._gen_client = FailingGenClient()  # type: ignore[assignment]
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
    assert job.generation_strategy == "white_bg_composite"
    assert job.raw_generated_path is None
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
        async def post(self, endpoint, json):
            captured["endpoint"] = endpoint
            captured["payload"] = json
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


def test_composite_mode_can_fallback_when_using_mouxihub_backend(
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
            mode="composite",
        )
    )

    assert job.status == JobStatus.COMPLETED
    assert job.generation_strategy == "scene_composite_fallback"
    assert job.fallback_reason == "upstream 502"
    assert job.output_image_path is not None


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
                assert kwargs["confidence_threshold"] == 0.15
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

    class PassingSceneVerifier:
        async def verify(self, *args, **kwargs):
            return SceneVerificationResult(
                passed=True,
                score=1.0,
                reason="Scene prompt is visible.",
            )

    orchestrator._scene_verifier = PassingSceneVerifier()  # type: ignore[assignment]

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


def test_generation_repairs_prompt_after_repairable_raw_confidence_failure(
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


def test_low_raw_confidence_does_not_block_successful_final_pixel_lock(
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
                        MetricResult("product_confidence", 0.1143, 0.15, False),
                    ],
                    unaltered_percentage=14.0886,
                    confidence_score=0.1143,
                    confidence_threshold=0.15,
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

    assert job.status == JobStatus.COMPLETED
    assert job.generation_trace["raw_product_verification"]["passed"] is False
    assert job.generation_trace["raw_product_verification"]["confidence_score"] == 0.1143
    assert job.generation_trace["verification"]["passed"] is True
    assert job.generation_trace["generation_retry_count"] == 1


def test_generation_repairs_prompt_after_final_confidence_failure(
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

    class PassingSceneVerifier:
        async def verify(self, *args, **kwargs):
            return SceneVerificationResult(
                passed=True,
                score=1.0,
                reason="Scene prompt is visible.",
            )

    orchestrator._scene_verifier = PassingSceneVerifier()  # type: ignore[assignment]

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


def test_generation_completes_when_scene_prompt_is_not_fulfilled_but_product_passes(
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

    class FailingSceneVerifier:
        async def verify(self, *args, **kwargs):
            return SceneVerificationResult(
                passed=False,
                score=0.0,
                threshold=0.75,
                missing=["cup", "action of feeding with cup"],
                reason="Mother and baby are visible, but the cup feeding action is missing.",
            )

    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._physical_pipeline = PassingPhysicalControls()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]
    orchestrator._scene_verifier = FailingSceneVerifier()  # type: ignore[assignment]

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
    assert job.error is None
    assert job.scene_verification_report is not None
    assert job.scene_verification_report.passed is False
    assert job.scene_verification_report.missing == ["cup", "action of feeding with cup"]
    assert job.generation_trace["verification"]["passed"] is True
    assert job.generation_trace["scene_verification"]["passed"] is False


def test_scene_fulfillment_failure_is_diagnostic_not_regeneration_gate(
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

    class FailingSceneVerifier:
        def __init__(self) -> None:
            self.calls = 0

        async def verify(self, *args, **kwargs):
            self.calls += 1
            return SceneVerificationResult(
                passed=False,
                score=0.0,
                threshold=0.75,
                missing=["Mom", "Baby", "Feeding action"],
                reason="Only a portable water bottle on a table is visible.",
            )

    scene_verifier = FailingSceneVerifier()
    orchestrator._gen_client = CapturingGenClient()  # type: ignore[assignment]
    orchestrator._verifier = PassingVerifier()  # type: ignore[assignment]
    orchestrator._scene_verifier = scene_verifier  # type: ignore[assignment]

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
    assert scene_verifier.calls == 1
    assert job.generation_trace["scene_retry_count"] == 0
    assert job.generation_trace["scene_feedback_prompt"] == ""
    assert job.generation_trace["scene_verification"]["passed"] is False
