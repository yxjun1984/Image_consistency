"""Tests for scene-lighting fusion (docs/adr/0001) and the lighting-invariant
verifier path."""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import lab2rgb, rgb2lab

from backend.services import scene_lighting_fusion as slf
from backend.services.verifier import Verifier


def _solid(color, size=(64, 64)):
    return np.full((size[1], size[0], 3), color, dtype=np.uint8)


# ── core lock: chroma is preserved, low-freq L adapts within the guard ──

def test_fuse_locks_chroma_when_field_matches():
    ref = _solid((150, 110, 90))
    mask = np.ones(ref.shape[:2], dtype=bool)
    # Lighting field equal to the reference's own L → no shift, fused == ref.
    field = rgb2lab(ref.astype(np.float64) / 255.0)[..., 0].astype(np.float32)
    fused = slf.fuse_product_lighting(ref, field, mask, max_l_shift=25.0)

    ref_lab = rgb2lab(ref.astype(np.float64) / 255.0)
    fused_lab = rgb2lab(fused.astype(np.float64) / 255.0)
    assert np.allclose(fused_lab[..., 1], ref_lab[..., 1], atol=3.0)  # a
    assert np.allclose(fused_lab[..., 2], ref_lab[..., 2], atol=3.0)  # b


def test_fuse_shifts_L_toward_scene_but_bounded():
    ref = _solid((150, 110, 90))
    mask = np.ones(ref.shape[:2], dtype=bool)
    field = np.full(ref.shape[:2], 90.0, dtype=np.float32)  # bright scene
    fused = slf.fuse_product_lighting(ref, field, mask, max_l_shift=25.0)

    ref_L = rgb2lab(ref.astype(np.float64) / 255.0)[..., 0].mean()
    fused_L = rgb2lab(fused.astype(np.float64) / 255.0)[..., 0].mean()
    assert fused_L > ref_L                     # moved toward the brighter scene
    assert (fused_L - ref_L) <= 25.0 + 2.0     # bounded by the guard (+round-trip)


def test_max_l_shift_for_kinds():
    assert slf.max_l_shift_for_kinds(["transparent"]) == 12.0
    assert slf.max_l_shift_for_kinds(["fuzzy"]) == 32.0
    assert slf.max_l_shift_for_kinds(["rigid"]) == 25.0
    assert slf.max_l_shift_for_kinds([]) == slf._MAX_L_SHIFT
    assert slf.max_l_shift_for_kinds(None) == slf._MAX_L_SHIFT
    # multiple kinds → tightest (min) bound wins
    assert slf.max_l_shift_for_kinds(["fuzzy", "transparent"]) == 12.0


# ── selective cleanup: keep contact shadow, remove ghost product ──

def test_selective_cleanup_removes_ghost_keeps_shadow():
    scene = _solid((180, 180, 180), (80, 80))
    mask = np.zeros((80, 80), dtype=bool)
    mask[30:50, 30:50] = True
    # Saturated ghost product just left of the footprint (inside the ring).
    scene[35:45, 23:29] = (220, 20, 20)
    # Low-saturation dark contact shadow just below the footprint.
    scene[51:57, 32:48] = (90, 92, 90)

    out = slf.selective_cleanup(scene, mask)
    # Ghost pixels were inpainted away (changed)…
    assert not np.array_equal(out[35:45, 23:29], scene[35:45, 23:29])
    # …contact shadow pixels were preserved.
    assert np.array_equal(out[51:57, 32:48], scene[51:57, 32:48])


# ── lighting normalization removes low-frequency luminance ──

def test_lighting_normalize_removes_low_freq_luminance():
    base = _solid((150, 110, 90))
    mask = np.ones(base.shape[:2], dtype=bool)
    # Add a purely low-frequency brightness gradient to one copy.
    grad = np.linspace(-20.0, 20.0, base.shape[1]).astype(np.float32)
    lab = rgb2lab(base.astype(np.float64) / 255.0)
    lab[..., 0] = np.clip(lab[..., 0] + grad[None, :], 0.0, 100.0)
    bright = np.clip(lab2rgb(lab) * 255.0, 0, 255).astype(np.uint8)

    n1 = slf.lighting_normalize_lab(base, mask)
    n2 = slf.lighting_normalize_lab(bright, mask)

    orig_diff = np.abs(
        rgb2lab(base.astype(np.float64) / 255.0)[..., 0]
        - rgb2lab(bright.astype(np.float64) / 255.0)[..., 0]
    ).mean()
    norm_diff = np.abs(
        rgb2lab(n1.astype(np.float64) / 255.0)[..., 0]
        - rgb2lab(n2.astype(np.float64) / 255.0)[..., 0]
    ).mean()
    assert norm_diff < orig_diff * 0.6


# ── verifier: lighting-invariant tolerates luminance, still catches chroma ──

def _save(arr, path):
    Image.fromarray(arr).save(str(path))
    return str(path)


def _brightened(rgb, delta_L):
    lab = rgb2lab(rgb.astype(np.float64) / 255.0)
    lab[..., 0] = np.clip(lab[..., 0] + delta_L, 0.0, 100.0)
    return np.clip(lab2rgb(lab) * 255.0, 0, 255).astype(np.uint8)


def _delta_e(result):
    return [m for m in result.metrics if m.name == "delta_e"][0].value


def test_verifier_lighting_invariant_tolerates_luminance(tmp_path):
    orig = _solid((150, 110, 90), (80, 80))
    gen = _brightened(orig, 18.0)          # differs only in luminance
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 20:60] = 255

    op = _save(orig, tmp_path / "orig.png")
    gp = _save(gen, tmp_path / "gen.png")
    mp = _save(mask, tmp_path / "mask.png")

    common = dict(
        original_path=op,
        generated_path=gp,
        product_mask_path=mp,
        job_id="t",
        reference_product_path=op,
        reference_mask_path=mp,
        verification_stage="raw",
        allow_product_redraw=True,
    )
    de_raw = _delta_e(Verifier().verify(**common, lighting_invariant=False))
    de_norm = _delta_e(Verifier().verify(**common, lighting_invariant=True))

    assert de_norm < de_raw          # normalization removed the luminance gap
    assert de_norm < 3.0             # and drove it near zero


def test_verifier_lighting_invariant_still_catches_chroma_drift(tmp_path):
    orig = _solid((150, 110, 90), (80, 80))
    # Shift chroma (toward green) while keeping luminance similar.
    drifted = _solid((110, 150, 90), (80, 80))
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 20:60] = 255

    op = _save(orig, tmp_path / "o.png")
    gp = _save(drifted, tmp_path / "g.png")
    mp = _save(mask, tmp_path / "m.png")

    de_norm = _delta_e(
        Verifier().verify(
            original_path=op,
            generated_path=gp,
            product_mask_path=mp,
            job_id="t",
            reference_product_path=op,
            reference_mask_path=mp,
            verification_stage="raw",
            allow_product_redraw=True,
            lighting_invariant=True,
        )
    )
    assert de_norm > 3.0             # real colour drift is not hidden
