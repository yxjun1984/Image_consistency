"""Scene prompt fulfillment verification."""

from __future__ import annotations

from backend.config import settings
from backend.models.verification import SceneVerificationResult
from backend.services.vlm_client import VLMClient


class SceneVerifier:
    """Checks whether the final image satisfies scene and user prompt intent."""

    def __init__(self, vlm: VLMClient | None = None, threshold: float = 0.75) -> None:
        self._vlm = vlm
        self._threshold = threshold

    async def verify(
        self,
        image_path: str,
        *,
        style_prompt: str,
        scene_name: str = "",
        scene_description: str = "",
    ) -> SceneVerificationResult:
        if not style_prompt.strip():
            return SceneVerificationResult(
                passed=True,
                score=1.0,
                threshold=self._threshold,
                reason="No personalized scene prompt was provided.",
            )
        if not settings.dashscope_api_key:
            return SceneVerificationResult(
                passed=True,
                score=0.0,
                threshold=self._threshold,
                reason="Scene verification skipped because DASHSCOPE_API_KEY is not configured.",
                available=False,
            )

        vlm = self._vlm or VLMClient()
        try:
            payload = await vlm.verify_scene_fulfillment(
                image_path,
                style_prompt=style_prompt,
                scene_name=scene_name,
                scene_description=scene_description,
            )
        except Exception as exc:
            return SceneVerificationResult(
                passed=True,
                score=0.0,
                threshold=self._threshold,
                reason=f"Scene verification unavailable: {exc}",
                available=False,
            )

        score = self._coerce_score(payload.get("score", 0.0))
        missing = payload.get("missing", [])
        if not isinstance(missing, list):
            missing = [str(missing)]
        reason = str(payload.get("reason", "")).strip()
        passed = bool(payload.get("passed", score >= self._threshold))
        passed = passed and score >= self._threshold
        return SceneVerificationResult(
            passed=passed,
            score=score,
            threshold=self._threshold,
            missing=[str(item) for item in missing if str(item).strip()],
            reason=reason,
            available=True,
        )

    @staticmethod
    def _coerce_score(value: object) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except Exception:
            return 0.0
