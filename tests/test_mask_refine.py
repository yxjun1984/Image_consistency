"""Tests for GrabCut mask boundary refinement and its never-worsen guard."""

from __future__ import annotations

import numpy as np

from backend.services.mask_refine import refine_to_edges


def _white(size=120):
    return np.full((size, size, 3), 255, dtype=np.uint8)


def test_refine_empty_mask_returns_empty():
    img = _white(50)
    coarse = np.zeros((50, 50), dtype=bool)
    refined = refine_to_edges(img, coarse)
    assert refined.sum() == 0


def test_refine_high_contrast_keeps_product_never_grows():
    # Distinct red product on white; coarse mask is oversized by ~6px.
    img = _white(120)
    img[30:90, 30:90] = (200, 30, 30)
    coarse = np.zeros((120, 120), dtype=bool)
    coarse[24:96, 24:96] = True

    refined = refine_to_edges(img, coarse) > 0.5

    # The true product core stays covered regardless of whether GrabCut carved
    # the boundary or the guard kept the coarse mask.
    assert refined[45:75, 45:75].all()
    # Refinement must never grow the mask beyond the coarse input.
    assert refined.sum() <= int(coarse.sum())


def test_refine_low_contrast_guard_preserves_mask():
    # Metal-on-white analog: a barely-distinguishable product on white. GrabCut
    # cannot find the faint edge; the never-worsen guard must keep the mask
    # rather than collapse it.
    img = _white(100)
    img[30:70, 30:70] = (245, 245, 245)
    coarse = np.zeros((100, 100), dtype=bool)
    coarse[30:70, 30:70] = True

    refined = refine_to_edges(img, coarse) > 0.5
    # Not collapsed — retains at least the guard's coverage floor of the input.
    assert refined.sum() >= 0.6 * int(coarse.sum())
