"""Tests for the remote best-effort consistency pivot (docs/adr/0003):
per-kind identity meta-prompt and candidate selection."""

from __future__ import annotations

from backend.models.verification import SceneVerificationResult, VerificationResult
from backend.services.orchestrator import JobOrchestrator
from backend.services.product_profile import parse_product_profile
from backend.services.prompt_builder import PromptBuilder


# ── per-kind identity meta-prompt ──

def _coffee_profile():
    return parse_product_profile(
        {
            "product_type": "coffee bag",
            "sub_category": "250g",
            "visual_features": {
                "dominant_colors": [
                    {"hex": "#3A2A1A", "color_name": "brown", "region": "body"}
                ],
                "materials": [{"type": "matte kraft", "region": "body"}],
                "logos_and_markings": [
                    {"content": "ACME COFFEE 250g", "position": "front center"}
                ],
            },
        }
    )


def test_grounded_prompt_injects_identity_and_verbatim_logo():
    out = PromptBuilder().build_grounded_scene_prompt(
        _coffee_profile(),
        style_prompt="on a rustic wooden table in a sunlit cafe",
        product_identity_contract={
            "product_kinds": ["text_logo"],
            "logo_text_regions": ["ACME COFFEE 250g"],
        },
    )
    assert "# SCENE GENERATION" in out              # scene part present
    assert "PRODUCT IDENTITY LOCK" in out           # identity block appended
    assert "#3A2A1A on body" in out                 # exact hex per region
    assert "matte kraft" in out                     # material
    assert '"ACME COFFEE 250g"' in out              # verbatim logo text
    assert "character-for-character" in out         # text-fidelity instruction
    assert "text fidelity is the top priority" in out  # per-kind (text_logo)
    assert "Negative:" in out                       # negative constraints


def test_grounded_prompt_per_kind_transparent():
    out = PromptBuilder().build_grounded_scene_prompt(
        _coffee_profile(),
        style_prompt="studio",
        product_identity_contract={"product_kinds": ["transparent"]},
    )
    assert "transparency" in out.lower()


def test_grounded_prompt_without_contract_still_locks_attributes():
    out = PromptBuilder().build_grounded_scene_prompt(
        _coffee_profile(), style_prompt="studio"
    )
    assert "PRODUCT IDENTITY LOCK" in out
    assert "#3A2A1A on body" in out


# ── candidate selection ──

def _vr(passed: bool, conf: float) -> VerificationResult:
    return VerificationResult(
        passed=passed, confidence_score=conf, confidence_threshold=0.98
    )


def _sr(passed: bool, score: float, available: bool = True) -> SceneVerificationResult:
    return SceneVerificationResult(passed=passed, score=score, available=available)


def test_better_candidate_none_best_is_always_better():
    assert JobOrchestrator._better_candidate(_vr(False, 0.1), None, None, None) is True


def test_better_candidate_identity_pass_dominates():
    # A passing-identity candidate beats a failing one even with worse everything.
    assert JobOrchestrator._better_candidate(
        _vr(True, 0.5), _sr(False, 0.1), _vr(False, 0.99), _sr(True, 0.9)
    ) is True


def test_better_candidate_then_scene_pass():
    # Identity tied (both pass) → prefer the scene-passing candidate.
    assert JobOrchestrator._better_candidate(
        _vr(True, 0.8), _sr(True, 0.5), _vr(True, 0.9), _sr(False, 0.9)
    ) is True


def test_better_candidate_tiebreak_by_combined_score():
    # Identity + scene both pass → higher combined (identity conf + scene score).
    assert JobOrchestrator._better_candidate(
        _vr(True, 0.9), _sr(True, 0.9), _vr(True, 0.8), _sr(True, 0.8)
    ) is True
    assert JobOrchestrator._better_candidate(
        _vr(True, 0.7), _sr(True, 0.7), _vr(True, 0.9), _sr(True, 0.9)
    ) is False
