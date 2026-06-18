from __future__ import annotations

import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.strict_diffusion_service import (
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
