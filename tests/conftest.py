"""Shared test fixtures."""

from __future__ import annotations

import pytest

from backend.config import settings


@pytest.fixture(autouse=True)
def _disable_scene_gate():
    """The scene-coherence soft gate makes a VLM call per candidate. Disable it by
    default so the suite is deterministic and offline; tests that exercise the
    scene gate re-enable it explicitly and inject a fake SceneVerifier.
    """
    prev = settings.scene_gate_enabled
    settings.scene_gate_enabled = False
    try:
        yield
    finally:
        settings.scene_gate_enabled = prev
