"""Scene-lighting fusion for product compositing (Layer 6).

Scheme A composites a pixel-exact product onto a generated scene. Pure hard-
replace produces the *Paste-On Look*: the product shares none of the scene's
lighting or contact shadow. This module implements the hybrid **core-lock +
shell lighting-fusion** strategy (see docs/adr/0001):

- Discriminative Core = chroma (LAB a,b) + high-frequency luminance detail —
  locked everywhere in the product.
- Adaptable Shell = low-frequency luminance — allowed to drift toward the
  scene's lighting, bounded by a per-kind L-shift guard.

The scene lighting is *ring-sampled*: the trusted generated pixels just outside
the product footprint are extrapolated inward, so the product absorbs the
scene's overall light level/direction without trusting any ghost product the
generator may have painted inside the footprint.

All functions are pure (no I/O) so they can be unit-tested directly.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

# Low-frequency Gaussian sigma as a fraction of the image short side.
_LOWFREQ_SIGMA_FRAC = 0.06
# Default bound on how far the shell's low-frequency L may drift (LAB units).
_MAX_L_SHIFT = 25.0
# Common luminance level that both images are restored to during lighting
# normalization, so only chroma + high-frequency detail remain comparable.
_NORM_L_LEVEL = 50.0
# HSV saturation (0-1) above which a ring pixel is treated as ghost product.
_GHOST_SAT_THRESH = 0.20
# Ring width (pixels) around the footprint used for selective cleanup.
_RING_DILATE_PX = 9
# Inpaint radius for lighting extrapolation and ghost removal.
_INPAINT_RADIUS = 8

# Per-kind L-shift guard. Pale / reflective products darken visibly under a
# large low-freq L drop, so they get a tighter bound; fuzzy / dark products
# tolerate more.
_KIND_MAX_L_SHIFT = {
    "transparent": 12.0,
    "text_logo": 18.0,
    "rigid": 25.0,
    "layered": 25.0,
    "generic": 25.0,
    "fuzzy": 32.0,
}


def max_l_shift_for_kinds(product_kinds: object) -> float:
    """Resolve the L-shift guard from a contract's product_kinds list.

    Pale/reflective kinds get the tightest bound (min across matched kinds);
    unknown or empty input falls back to the generic default.
    """
    if not isinstance(product_kinds, (list, tuple)) or not product_kinds:
        return _MAX_L_SHIFT
    matched = [
        _KIND_MAX_L_SHIFT[str(k)]
        for k in product_kinds
        if str(k) in _KIND_MAX_L_SHIFT
    ]
    return min(matched) if matched else _MAX_L_SHIFT


def _sigma_for(shape: tuple[int, int]) -> float:
    short_side = min(shape[0], shape[1])
    return max(1.0, short_side * _LOWFREQ_SIGMA_FRAC)


def _masked_lowpass(
    channel: np.ndarray, mask_float: np.ndarray, sigma: float
) -> np.ndarray:
    """Low-pass a channel using only masked pixels (ignores black background).

    A plain Gaussian blur near the product edge mixes in the reference layer's
    black background, biasing the low-frequency estimate. Normalising the
    blurred channel by the blurred mask keeps the estimate on-product.
    """
    weight = cv2.GaussianBlur(mask_float, (0, 0), sigmaX=sigma)
    weighted = cv2.GaussianBlur(channel * mask_float, (0, 0), sigmaX=sigma)
    return weighted / np.maximum(weight, 1e-6)


def lighting_normalize_lab(rgb: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Remove the image's own low-frequency luminance, keep chroma + detail.

    Used by both the verifier (to compare identity in a lighting-invariant way)
    and available for diagnostics. The DC level is restored to the masked mean
    so absolute exposure differences vanish while chroma and high-frequency
    structure (logo edges, texture) are preserved.
    """
    lab = rgb2lab(rgb.astype(np.float64) / 255.0)
    L = lab[..., 0].astype(np.float32)
    mask_float = mask_bool.astype(np.float32)
    sigma = _sigma_for(L.shape)
    L_low = _masked_lowpass(L, mask_float, sigma)
    # Restore to a COMMON fixed level (not each image's own mean) so two images
    # that differ only in luminance normalize to the same result.
    lab[..., 0] = np.clip(L - L_low + _NORM_L_LEVEL, 0.0, 100.0)
    out = lab2rgb(lab) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def extrapolate_lighting_field(
    generated_rgb: np.ndarray, mask_bool: np.ndarray
) -> np.ndarray:
    """Estimate the scene's low-frequency luminance over the product footprint.

    The footprint interior of the generated image is untrusted (possible ghost
    product). We inpaint the LAB-L channel over the footprint using the trusted
    surrounding ring, then heavily blur to get a smooth lighting field in LAB-L
    units [0, 100].
    """
    lab = rgb2lab(generated_rgb.astype(np.float64) / 255.0)
    L = lab[..., 0].astype(np.float32)
    fill_mask = (mask_bool.astype(np.uint8)) * 255
    L_8 = np.clip(L / 100.0 * 255.0, 0, 255).astype(np.uint8)
    if fill_mask.any():
        filled_8 = cv2.inpaint(L_8, fill_mask, _INPAINT_RADIUS, cv2.INPAINT_TELEA)
    else:
        filled_8 = L_8
    L_filled = filled_8.astype(np.float32) / 255.0 * 100.0
    sigma = _sigma_for(L.shape)
    return cv2.GaussianBlur(L_filled, (0, 0), sigmaX=sigma)


def fuse_product_lighting(
    reference_rgb: np.ndarray,
    lighting_field: np.ndarray,
    mask_bool: np.ndarray,
    max_l_shift: float = _MAX_L_SHIFT,
) -> np.ndarray:
    """Fuse the scene lighting into the product's shell, locking core identity.

    Keeps the reference chroma (a, b) and high-frequency luminance detail
    exactly; replaces only the low-frequency luminance with the scene's
    lighting field, bounded by ``max_l_shift``.
    """
    lab = rgb2lab(reference_rgb.astype(np.float64) / 255.0)
    L = lab[..., 0].astype(np.float32)
    mask_float = mask_bool.astype(np.float32)
    sigma = _sigma_for(L.shape)
    ref_low = _masked_lowpass(L, mask_float, sigma)
    ref_high = L - ref_low
    shift = np.clip(lighting_field - ref_low, -max_l_shift, max_l_shift)
    new_L = np.clip(ref_low + shift + ref_high, 0.0, 100.0)
    lab[..., 0] = new_L
    out = lab2rgb(lab) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def low_freq_l_mean(rgb: np.ndarray, mask_bool: np.ndarray) -> float:
    """Masked mean of the low-frequency L channel (for the verifier guard)."""
    lab = rgb2lab(rgb.astype(np.float64) / 255.0)
    L = lab[..., 0].astype(np.float32)
    if not mask_bool.any():
        return float(L.mean())
    sigma = _sigma_for(L.shape)
    L_low = _masked_lowpass(L, mask_bool.astype(np.float32), sigma)
    return float(L_low[mask_bool].mean())


def selective_cleanup(
    generated_rgb: np.ndarray, mask_bool: np.ndarray
) -> np.ndarray:
    """Suppress ghost product in the footprint ring while keeping contact shadow.

    The ring (dilated footprint minus footprint) may contain both the scene's
    contact shadow (keep) and a ghost product the generator invented (remove).
    Ghost pixels are heuristically the saturated / product-coloured ones; low-
    saturation dark pixels (shadow) are preserved.
    """
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (_RING_DILATE_PX * 2 + 1,) * 2
    )
    dilated = cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=1).astype(bool)
    ring = dilated & ~mask_bool
    if not ring.any():
        return generated_rgb.copy()

    hsv = cv2.cvtColor(generated_rgb, cv2.COLOR_RGB2HSV)
    saturation = hsv[..., 1].astype(np.float32) / 255.0
    ghost = ring & (saturation > _GHOST_SAT_THRESH)
    if not ghost.any():
        return generated_rgb.copy()
    return cv2.inpaint(
        generated_rgb, (ghost.astype(np.uint8)) * 255, _INPAINT_RADIUS, cv2.INPAINT_TELEA
    )
