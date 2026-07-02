from __future__ import annotations

import base64
import io
import sys
import types
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import backend.strict_diffusion_service as strict_service
from backend.strict_diffusion_service import (
    GenerateRequest,
    StrictDiffusionEngine,
    StrictDiffusionUnavailable,
    app,
)


def _payload(image: Image.Image) -> dict[str, str]:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return {
        "mime_type": "image/png",
        "data": base64.b64encode(buf.getvalue()).decode("utf-8"),
    }


def test_controls_endpoint_returns_required_control_maps() -> None:
    image = Image.new("RGB", (32, 32), (255, 255, 255))
    image.paste((220, 20, 20), (10, 10, 22, 22))
    mask = Image.new("L", (32, 32), 0)
    mask.paste(255, (10, 10, 22, 22))

    response = TestClient(app).post(
        "/v1/product/controls",
        json={
            "job_id": "job",
            "image": _payload(image),
            "product_mask": _payload(mask.convert("RGB")),
        },
    )

    assert response.status_code == 200
    controls = response.json()["controls"]
    assert {"canny", "depth", "normal"}.issubset(controls)


def test_health_reports_unavailable_remote_model_cache(monkeypatch) -> None:
    monkeypatch.setenv("STRICT_DIFFUSION_MODEL_ID", "diffusers/missing-local-model")
    monkeypatch.setenv("STRICT_DIFFUSION_DEVICE", "cpu")

    response = TestClient(app).get("/v1/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "unavailable"
    assert payload["checks"]["model_cache"]["ok"] is False
    assert "local_files_only=True" in payload["checks"]["model_cache"]["detail"]


def test_generate_endpoint_runs_blocking_engine_in_threadpool(monkeypatch) -> None:
    calls: dict[str, object] = {}

    class FakeEngine:
        def generate(self, req: GenerateRequest) -> Image.Image:
            calls["generated_model"] = req.model
            return Image.new("RGB", (4, 4), (12, 34, 56))

    async def fake_run_in_threadpool(func, *args, **kwargs):
        calls["threadpool_func"] = getattr(func, "__name__", repr(func))
        return func(*args, **kwargs)

    monkeypatch.setattr(
        strict_service.StrictDiffusionEngine,
        "from_env",
        classmethod(lambda cls, requested_model: FakeEngine()),
    )
    monkeypatch.setattr(
        strict_service,
        "run_in_threadpool",
        fake_run_in_threadpool,
        raising=False,
    )

    response = TestClient(app).post(
        "/v1/product/generate",
        json={
            "model": "strict-model",
            "prompt": "prompt",
            "size": {"width": 4, "height": 4},
            "reference_image": _payload(Image.new("RGB", (4, 4))),
            "product_mask": _payload(Image.new("RGB", (4, 4))),
            "product_layer": _payload(Image.new("RGB", (4, 4))),
        },
    )

    assert response.status_code == 200
    assert calls["threadpool_func"] == "generate"
    assert calls["generated_model"] == "strict-model"


def test_generate_endpoint_returns_non_empty_detail_for_empty_exception(
    monkeypatch,
) -> None:
    class FailingEngine:
        def generate(self, req: GenerateRequest) -> Image.Image:
            raise Exception()

    async def fake_run_in_threadpool(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(
        strict_service.StrictDiffusionEngine,
        "from_env",
        classmethod(lambda cls, requested_model: FailingEngine()),
    )
    monkeypatch.setattr(
        strict_service,
        "run_in_threadpool",
        fake_run_in_threadpool,
        raising=False,
    )

    response = TestClient(app).post(
        "/v1/product/generate",
        json={
            "model": "strict-model",
            "prompt": "prompt",
            "size": {"width": 4, "height": 4},
            "reference_image": _payload(Image.new("RGB", (4, 4))),
            "product_mask": _payload(Image.new("RGB", (4, 4))),
            "product_layer": _payload(Image.new("RGB", (4, 4))),
        },
    )

    assert response.status_code == 500
    assert response.json()["detail"]


def test_strict_diffusion_default_inference_steps_are_interactive_safe(monkeypatch) -> None:
    monkeypatch.delenv("STRICT_DIFFUSION_STEPS", raising=False)

    assert StrictDiffusionEngine._inference_steps() == 10


def test_engine_availability_fails_before_pipeline_load_for_missing_local_model() -> None:
    engine = StrictDiffusionEngine(
        model_id="diffusers/missing-local-model",
        controlnet_ids={},
        ip_adapter_path="",
        device="cpu",
    )

    try:
        engine.ensure_available()
    except StrictDiffusionUnavailable as exc:
        assert "local_files_only=True" in str(exc)
    else:
        raise AssertionError("missing local model must make strict diffusion unavailable")


def test_health_reports_controlnet_and_ip_adapter_capabilities(tmp_path) -> None:
    model_dir = tmp_path / "sdxl"
    canny_dir = tmp_path / "controlnet-canny"
    ip_dir = tmp_path / "ip-adapter"
    ip_weight_dir = ip_dir / "sdxl_models"
    model_dir.mkdir()
    canny_dir.mkdir()
    ip_weight_dir.mkdir(parents=True)
    (ip_weight_dir / "ip-adapter_sdxl.safetensors").write_bytes(b"fake")

    engine = StrictDiffusionEngine(
        model_id=str(model_dir),
        controlnet_ids={
            "canny": str(canny_dir),
            "depth": str(tmp_path / "missing-depth"),
            "normal": "",
        },
        ip_adapter_path=str(ip_dir),
        ip_adapter_subfolder="sdxl_models",
        ip_adapter_weight_name="ip-adapter_sdxl.safetensors",
        device="cpu",
    )

    payload = engine.health()

    assert payload["capabilities"]["controlnets"]["canny"] == {
        "configured": True,
        "available": True,
        "enabled": True,
        "path": str(canny_dir),
    }
    assert payload["capabilities"]["controlnets"]["depth"]["configured"] is True
    assert payload["capabilities"]["controlnets"]["depth"]["available"] is False
    assert payload["capabilities"]["controlnets"]["depth"]["enabled"] is False
    assert payload["capabilities"]["controlnets"]["normal"]["configured"] is False
    assert payload["capabilities"]["ip_adapter"]["configured"] is True
    assert payload["capabilities"]["ip_adapter"]["available"] is True
    assert payload["capabilities"]["ip_adapter"]["enabled"] is True
    assert payload["capabilities"]["ip_adapter"]["weight_name"] == "ip-adapter_sdxl.safetensors"


def test_from_env_resolves_relative_model_paths_from_project_root(
    monkeypatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STRICT_DIFFUSION_MODEL_ID", "./storage/models/sdxl-inpainting")
    monkeypatch.setenv("STRICT_CONTROLNET_CANNY", "./storage/models/controlnet-canny-sdxl")
    monkeypatch.setenv("STRICT_CONTROLNET_DEPTH", "./storage/models/controlnet-depth-sdxl")
    monkeypatch.setenv("STRICT_CONTROLNET_NORMAL", "")
    monkeypatch.setenv("STRICT_IP_ADAPTER_PATH", "./storage/models/ip-adapter")

    engine = StrictDiffusionEngine.from_env("fallback-model")

    root = Path(__file__).resolve().parents[1]
    assert Path(engine.model_id).is_absolute()
    assert Path(engine.model_id) == root / "storage" / "models" / "sdxl-inpainting"
    assert Path(engine.controlnet_ids["canny"]).is_absolute()
    assert Path(engine.controlnet_ids["canny"]) == root / "storage" / "models" / "controlnet-canny-sdxl"
    assert Path(engine.controlnet_ids["depth"]).is_absolute()
    assert Path(engine.controlnet_ids["depth"]) == root / "storage" / "models" / "controlnet-depth-sdxl"
    assert Path(engine.ip_adapter_path).is_absolute()
    assert Path(engine.ip_adapter_path) == root / "storage" / "models" / "ip-adapter"


def test_build_pipeline_uses_base_inpaint_without_controlnets(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class FakePipe:
        def to(self, device: str) -> "FakePipe":
            captured["device"] = device
            return self

    class FakeBasePipeline:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured["pipeline"] = "base"
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs
            return FakePipe()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.StableDiffusionXLInpaintPipeline = FakeBasePipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={"canny": "", "depth": "", "normal": ""},
        ip_adapter_path="",
        device="cpu",
    )

    pipe = engine._build_pipeline(torch_dtype="float32")

    assert isinstance(pipe, FakePipe)
    assert captured["pipeline"] == "base"
    assert captured["model_id"] == "local-sdxl"
    assert captured["device"] == "cpu"
    assert "controlnet" not in captured["kwargs"]


def test_build_pipeline_uses_controlnet_inpaint_when_controlnets_configured(
    monkeypatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}
    canny_dir = tmp_path / "controlnet-canny"
    canny_dir.mkdir()

    class FakeControlNet:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured.setdefault("controlnets", []).append((model_id, kwargs))
            return f"controlnet:{model_id}"

    class FakePipe:
        def to(self, device: str) -> "FakePipe":
            captured["device"] = device
            return self

    class FakeControlNetPipeline:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured["pipeline"] = "controlnet"
            captured["model_id"] = model_id
            captured["kwargs"] = kwargs
            return FakePipe()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ControlNetModel = FakeControlNet
    fake_diffusers.StableDiffusionXLControlNetInpaintPipeline = FakeControlNetPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={"canny": str(canny_dir), "depth": "", "normal": ""},
        ip_adapter_path="",
        device="cpu",
    )

    pipe = engine._build_pipeline(torch_dtype="float32")

    assert isinstance(pipe, FakePipe)
    assert captured["pipeline"] == "controlnet"
    assert captured["model_id"] == "local-sdxl"
    assert captured["kwargs"]["controlnet"] == [f"controlnet:{canny_dir}"]
    assert captured["device"] == "cpu"
    assert captured["controlnets"] == [(str(canny_dir), {"torch_dtype": "float32", "local_files_only": True})]


def test_build_pipeline_loads_only_requested_available_controlnets(
    monkeypatch,
    tmp_path,
) -> None:
    captured: dict[str, object] = {}
    canny_dir = tmp_path / "controlnet-canny"
    normal_dir = tmp_path / "controlnet-normal"
    canny_dir.mkdir()
    normal_dir.mkdir()

    class FakeControlNet:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured.setdefault("controlnets", []).append((model_id, kwargs))
            return f"controlnet:{model_id}"

    class FakePipe:
        def to(self, device: str) -> "FakePipe":
            return self

    class FakeControlNetPipeline:
        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs):
            captured["kwargs"] = kwargs
            return FakePipe()

    fake_diffusers = types.ModuleType("diffusers")
    fake_diffusers.ControlNetModel = FakeControlNet
    fake_diffusers.StableDiffusionXLControlNetInpaintPipeline = FakeControlNetPipeline
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={
            "canny": str(canny_dir),
            "normal": str(normal_dir),
        },
        ip_adapter_path="",
        device="cpu",
    )

    engine._build_pipeline(torch_dtype="float32", controlnet_names=["normal"])

    assert captured["kwargs"]["controlnet"] == [f"controlnet:{normal_dir}"]
    assert captured["controlnets"] == [(str(normal_dir), {"torch_dtype": "float32", "local_files_only": True})]


def test_control_images_follow_configured_controlnet_order(tmp_path) -> None:
    canny_dir = tmp_path / "canny"
    normal_dir = tmp_path / "normal"
    canny_dir.mkdir()
    normal_dir.mkdir()
    canny = Image.new("RGB", (4, 4), (255, 0, 0))
    depth = Image.new("RGB", (4, 4), (0, 255, 0))
    normal = Image.new("RGB", (4, 4), (0, 0, 255))

    req = GenerateRequest(
        model="model",
        prompt="prompt",
        size={"width": 8, "height": 8},
        reference_image=_payload(Image.new("RGB", (4, 4))),
        product_mask=_payload(Image.new("RGB", (4, 4))),
        product_layer=_payload(Image.new("RGB", (4, 4))),
        controls={
            "canny": _payload(canny),
            "depth": _payload(depth),
            "normal": _payload(normal),
        },
    )
    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={
            "canny": str(canny_dir),
            "depth": "",
            "normal": str(normal_dir),
        },
        ip_adapter_path="",
        device="cpu",
    )

    images = engine._control_images(req, width=8, height=8)

    assert len(images) == 2
    assert images[0].size == (8, 8)
    assert images[1].size == (8, 8)
    assert images[0].getpixel((0, 0)) == (255, 0, 0)
    assert images[1].getpixel((0, 0)) == (0, 0, 255)


def test_controlnet_conditioning_scale_follows_available_controlnet_order(tmp_path) -> None:
    canny_dir = tmp_path / "canny"
    normal_dir = tmp_path / "normal"
    canny_dir.mkdir()
    normal_dir.mkdir()
    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={
            "canny": str(canny_dir),
            "depth": str(tmp_path / "missing-depth"),
            "normal": str(normal_dir),
        },
        ip_adapter_path="",
        device="cpu",
    )
    req = GenerateRequest(
        model="model",
        prompt="prompt",
        size={"width": 8, "height": 8},
        reference_image=_payload(Image.new("RGB", (4, 4))),
        product_mask=_payload(Image.new("RGB", (4, 4))),
        product_layer=_payload(Image.new("RGB", (4, 4))),
        controls={
            "canny": _payload(Image.new("RGB", (4, 4))),
            "depth": _payload(Image.new("RGB", (4, 4))),
            "normal": _payload(Image.new("RGB", (4, 4))),
        },
        constraints={
            "controlnets": {
                "canny": {"enabled": True, "weight": 0.9},
                "depth": {"enabled": True, "weight": 0.8},
                "normal": {"enabled": False, "weight": 0.7},
            }
        },
    )

    scales = engine._controlnet_conditioning_scale(req)

    assert scales == [0.9, 0.0]


def test_controlnet_conditioning_scale_excludes_missing_control_images(tmp_path) -> None:
    canny_dir = tmp_path / "canny"
    normal_dir = tmp_path / "normal"
    canny_dir.mkdir()
    normal_dir.mkdir()
    req = GenerateRequest(
        model="model",
        prompt="prompt",
        size={"width": 8, "height": 8},
        reference_image=_payload(Image.new("RGB", (4, 4))),
        product_mask=_payload(Image.new("RGB", (4, 4))),
        product_layer=_payload(Image.new("RGB", (4, 4))),
        controls={"normal": _payload(Image.new("RGB", (4, 4), (0, 0, 255)))},
        constraints={
            "controlnets": {
                "canny": {"enabled": True, "weight": 0.9},
                "normal": {"enabled": True, "weight": 0.7},
            }
        },
    )
    engine = StrictDiffusionEngine(
        model_id="local-sdxl",
        controlnet_ids={
            "canny": str(canny_dir),
            "normal": str(normal_dir),
        },
        ip_adapter_path="",
        device="cpu",
    )

    images = engine._control_images(req, width=8, height=8)
    scales = engine._controlnet_conditioning_scale(req)

    assert len(images) == 1
    assert scales == [0.7]


def test_post_pixel_lock_restores_product_pixels() -> None:
    generated = Image.new("RGB", (8, 8), (0, 0, 0))
    product_layer = Image.new("RGB", (8, 8), (200, 10, 10))
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255

    locked = StrictDiffusionEngine._post_pixel_lock(generated, product_layer, mask)
    locked_np = np.array(locked)

    assert np.array_equal(locked_np[mask > 127], np.array(product_layer)[mask > 127])
    assert np.array_equal(locked_np[mask <= 127], np.array(generated)[mask <= 127])


def test_inpaint_base_anchors_product_in_final_canvas() -> None:
    product_layer = Image.new("RGB", (8, 8), (0, 0, 0))
    product_layer.paste((200, 10, 10), (2, 2, 6, 6))
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255

    base = StrictDiffusionEngine._make_product_anchored_inpaint_base(
        product_layer,
        mask,
        background_rgb=(128, 128, 128),
    )
    base_np = np.array(base)

    assert np.array_equal(base_np[mask > 127], np.array(product_layer)[mask > 127])
    assert np.all(base_np[mask <= 127] == np.array([128, 128, 128]))


def test_scene_integrated_prompt_strips_product_lock_sections() -> None:
    long_prompt = "\n".join(
        [
            "# META PROMPT: PRODUCT LOCK",
            "preserve exact product geometry " * 120,
            "# PERSONALIZED PROMPT - MUST BE FULFILLED",
            "这是鞋架，节约空间，上面一只皮鞋，下面一只皮鞋",
            "# USER PROMPT INTENT",
            "setting: organized shoe cabinet / closet",
            "composition: paired shoes display",
            "style: warm home lighting",
            "# OUTPUT CONSTRAINTS",
            "output resolution: 1024x1024",
            "# VERIFICATION FEEDBACK PROMPT PATCH",
            "Pixel lock repair details " * 60,
        ]
    )

    prompt = StrictDiffusionEngine._scene_integrated_prompt(long_prompt)

    assert "# META PROMPT" not in prompt
    assert "# VERIFICATION FEEDBACK" not in prompt
    assert "preserve exact product geometry" not in prompt
    assert "organized shoe cabinet / closet" in prompt
    assert "paired shoes display" in prompt
    assert "warm home lighting" in prompt
    assert len(prompt.split()) <= 120


def test_scene_integration_shadow_stays_outside_product_mask() -> None:
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:22, 10:22] = 255

    shadow = StrictDiffusionEngine._contact_shadow(mask)

    assert shadow.max() > 0
    assert np.all(shadow[mask > 127] == 0)


def test_scene_integration_suppresses_product_halo_artifacts() -> None:
    generated = Image.new("RGB", (32, 32), (240, 240, 240))
    generated_np = np.array(generated)
    generated_np[6:24, 8:24] = [0, 0, 0]
    generated = Image.fromarray(generated_np)

    product_layer = Image.new("RGB", (32, 32), (0, 0, 0))
    product_layer.paste((200, 10, 10), (10, 8, 22, 22))
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[8:22, 10:22] = 255

    out = StrictDiffusionEngine._post_pixel_lock_with_scene_integration(
        generated,
        product_layer,
        mask,
    )
    out_np = np.array(out)

    assert np.array_equal(out_np[mask > 127], np.array(product_layer)[mask > 127])
    halo = np.zeros(mask.shape, dtype=bool)
    halo[6:8, 8:24] = True
    halo[22:24, 8:24] = True
    halo[6:24, 8:10] = True
    halo[6:24, 22:24] = True
    assert not np.any(np.all(out_np[halo] == np.array([0, 0, 0]), axis=1))


def test_generation_respects_disabled_post_composite_pixel_lock(monkeypatch) -> None:
    engine = StrictDiffusionEngine(
        model_id="local-model",
        controlnet_ids={},
        ip_adapter_path="",
        device="cpu",
    )
    product_layer = Image.new("RGB", (8, 8), (200, 10, 10))
    generated = Image.new("RGB", (8, 8), (20, 30, 40))
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 255

    called = False

    def fail_if_post_locked(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("post composite pixel lock must be disabled")

    monkeypatch.setattr(
        StrictDiffusionEngine,
        "_post_pixel_lock_with_scene_integration",
        fail_if_post_locked,
    )

    output = engine._finalize_generated_image(
        generated,
        product_layer,
        mask,
        constraints={"post_composite_pixel_lock": False},
    )

    output_np = np.array(output)
    assert called is False
    assert not np.array_equal(output_np[mask > 127], np.array(product_layer)[mask > 127])
