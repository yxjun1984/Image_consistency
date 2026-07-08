"""VLM client for product image analysis via Dashscope API.

Sends product images to qwen3.6-35b-a3b and returns structured JSON analysis.
Uses OpenAI-compatible chat completions format with vision support.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import httpx
from PIL import Image
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from backend.config import settings


def _encode_image(image_path: str, max_dim: int = 1536) -> str:
    """Read image, resize to max_dim, return base64 data URI.

    Args:
        image_path: Absolute path to the image file.
        max_dim: Maximum dimension in pixels (default 1536 for Qwen VL series).

    Returns:
        Base64 data URI string (data:image/jpeg;base64,...).
    """
    img = Image.open(image_path)

    # Convert RGBA/P to RGB
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")

    # Resize if larger than max_dim, keeping aspect ratio
    w, h = img.size
    if w > max_dim or h > max_dim:
        ratio = min(max_dim / w, max_dim / h)
        new_w = int(w * ratio)
        new_h = int(h * ratio)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _repair_vlm_json(raw: str) -> str:
    """Repair truncated JSON by closing unbalanced braces/brackets and unterminated strings.

    With response_format=json_object, qwen3.6 almost always produces valid JSON.
    The remaining failure mode is truncation when max_tokens cuts off mid-stream.
    """
    import re as _re

    text = raw.strip()
    if not text:
        return raw  # Return original so the caller sees the actual error

    # 1. Remove trailing commas before closing brackets/braces
    text = _re.sub(r",\s*([}\]])", r"\1", text)

    # 2. Close unterminated strings (missing trailing quote) at the very end
    text = _re.sub(
        r'"([^"\n\[\]{}]+)$',
        r'"\1"',
        text,
        flags=_re.MULTILINE,
    )

    # 3. Close unbalanced braces/brackets
    brace_count = text.count("{") - text.count("}")
    bracket_count = text.count("[") - text.count("]")
    if brace_count > 0 or bracket_count > 0:
        text = text.rstrip(", \t\n\r")
        text += "]" * bracket_count + "}" * brace_count

    return text


VLM_SYSTEM_PROMPT = """You are a product image analysis system that outputs only valid JSON.
Analyze the uploaded product image(s) with EXTREME precision.

IMPORTANT: Always output a single valid JSON object. Never truncate. Never write text outside the JSON.

{
  "product_profile": {
    "product_type": "primary category",
    "sub_category": "detailed sub-category",
    "brand_name": "if visible or null",
    "confidence": 0.0-1.0
  },
  "visual_features": {
    "dominant_colors": [{"color_name": "...", "hex": "#...", "region": "..."}],
    "materials": [{"type": "...", "region": "...", "properties": ["..."]}],
    "textures_and_patterns": [{"type": "...", "region": "...", "description": "..."}],
    "shape_descriptors": {
      "silhouette": "...",
      "key_proportions": "...",
      "distinctive_elements": ["..."]
    },
    "logos_and_markings": [{"type": "...", "position": "...", "size": "...", "content": "..."}]
  },
  "image_summaries": [
    {
      "source_image_index": 0,
      "summary": "brief description of everything visible in this source image",
      "primary_product_visible": true,
      "primary_product_view": "front view / side view / detail close-up / packaging view / usage view",
      "background_context": "plain studio, room, hand-held, tabletop, etc.",
      "product_bbox": [0.15, 0.10, 0.75, 0.90]
    }
  ],
  "detected_objects": [
    {
      "name": "specific visible object or subject",
      "category": "primary_product | product_part | accessory | packaging | prop | person_or_body_part | background_object | text_or_label | unknown",
      "role": "lock_primary_product | preserve_if_present | editable_scene_context | exclude_from_generation | reference_only",
      "description": "appearance, identity details, and relationship to the product",
      "location": "where it appears in the image",
      "attributes": ["color/material/shape/action details"],
      "source_image_index": 0,
      "confidence": 0.0-1.0
    }
  ],
  "image_relationships": [
    {
      "source_image_indices": [0, 1],
      "relationship_type": "same_product_different_view | detail_view | packaging_relation | accessory_relation | usage_relation | duplicate_or_variant | unrelated",
      "description": "how the images relate to each other",
      "shared_objects": ["objects that appear across these images"],
      "differences": ["important visual differences between images"],
      "generation_relevance": "how this relationship should affect product locking and later prompt editing"
    }
  ],
  "selling_points": [{"point": "...", "evidence": "...", "source_image_index": 0}],
  "use_scenarios": [
    {
      "scene": "...",
      "tags": ["..."],
      "suitable_lighting": "...",
      "suitable_composition": "..."
    }
  ],
  "must_preserve": {
    "colors": true,
    "shape": true,
    "textures": true,
    "patterns": true,
    "logos": true,
    "materials": true,
    "proportions": true
  }
}"""


class VLMClient:
    """Client for VLM-based product image analysis."""

    def __init__(self) -> None:
        self.base_url = settings.dashscope_base_url.rstrip("/")
        self.api_key = settings.dashscope_api_key
        self.model = settings.vlm_model_name
        self._client: httpx.AsyncClient | None = None
        # Cache feature check so we don't hit the API on every call
        self._json_mode_supported: bool | None = None

    @staticmethod
    def _response_format() -> dict[str, str]:
        """response_format=json_object for OpenAI-compatible APIs.

        Dashscope qwen3.6 supports this; if future providers don't, override.
        """
        return {"type": "json_object"}

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=180.0,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(
            (httpx.HTTPStatusError, httpx.TimeoutException, httpx.ConnectError)
        ),
    )
    async def analyze_images(self, image_paths: list[str]) -> dict:
        """Analyze product images and return structured JSON.

        Args:
            image_paths: List of absolute paths to product images.

        Returns:
            Parsed JSON dict matching the VLM prompt schema.

        Raises:
            httpx.HTTPStatusError: If the API returns a non-2xx status.
            httpx.TimeoutException: If the request times out.
            ValueError: If the response cannot be parsed as JSON.
        """
        # Build message content with images + text
        content: list[dict] = []

        for idx, path in enumerate(image_paths):
            content.append(
                {
                    "type": "text",
                    "text": (
                        f"Source image index {idx}. Use this index in "
                        "selling_points.source_image_index and trace visual evidence."
                    ),
                }
            )
            data_uri = _encode_image(path)
            content.append({"type": "image_url", "image_url": {"url": data_uri}})

        content.append({
            "type": "text",
            "text": (
                "Analyze the uploaded product image(s) and return the structured JSON "
                "as specified in the system prompt. Be extremely precise about colors, "
                "materials, textures, shapes, all visible objects, and relationships "
                "between multiple source images. Identify the primary product that must "
                "be pixel-locked later, separate it from accessories, packaging, props, "
                "people/body parts, and background objects, and describe whether each "
                "non-primary object should be preserved, editable scene context, excluded "
                "from generation, or only used as reference evidence."
                "\n\n"
                "product_bbox: for each image, output the normalized bounding box of the "
                "primary product as [x1, y1, x2, y2] where all values are in [0, 1]. "
                "The bbox must tightly enclose the product including all its parts. "
                "If the primary product is not visible, set product_bbox to null."
                "\n\n"
                "If you detect a SET / KIT / BUNDLE product (e.g. manicure set, "
                "tool kit, cosmetic collection, tea set, cutlery set), inventory EVERY "
                "visible item as a separate detected_objects entry with a clear name, "
                "even when the object role is unknown. The pipeline needs the full "
                "item list in order to auto-approve the identity contract."
            ),
        })

        messages = [
            {"role": "system", "content": VLM_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 8192,
            "response_format": self._response_format(),
        }

        client = await self._get_client()
        response = await client.post("/chat/completions", json=payload)

        if response.status_code != 200:
            detail = response.text[:500]
            raise httpx.HTTPStatusError(
                f"Dashscope API returned {response.status_code}: {detail}",
                request=response.request,
                response=response,
            )

        data = response.json()
        raw_content = data["choices"][0]["message"]["content"]

        # Attempt to parse JSON from response
        try:
            result = json.loads(raw_content)
        except json.JSONDecodeError as _json_err:
            # Try to extract JSON from markdown code block
            match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw_content, re.DOTALL)
            if match:
                try:
                    result = json.loads(match.group(1))
                except json.JSONDecodeError:
                    raise ValueError(
                        f"VLM returned non-JSON in code block: {match.group(1)[:500]}"
                    ) from _json_err
            else:
                # Last resort: try to fix truncated JSON
                repaired = _repair_vlm_json(raw_content)
                try:
                    result = json.loads(repaired)
                except json.JSONDecodeError:
                    raise ValueError(
                        f"VLM returned non-JSON response: {raw_content[:800]}"
                    ) from _json_err

        result["raw_vlm_response"] = raw_content
        return result

    async def verify_scene_fulfillment(
        self,
        image_path: str,
        *,
        style_prompt: str,
        scene_name: str = "",
        scene_description: str = "",
    ) -> dict:
        """Verify whether the final image satisfies the requested scene."""
        content = [
            {
                "type": "image_url",
                "image_url": {"url": _encode_image(image_path)},
            },
            {
                "type": "text",
                "text": (
                    "Evaluate whether this generated product image satisfies the requested "
                    "scene and user prompt. Respond with valid JSON only using this schema:\n"
                    "{\n"
                    '  "score": 0.0-1.0,\n'
                    '  "passed": true,\n'
                    '  "missing": ["missing required subject/action/object"],\n'
                    '  "reason": "brief explanation"\n'
                    "}\n\n"
                    f"Scene name: {scene_name or 'unspecified'}\n"
                    f"Scene description: {scene_description or 'unspecified'}\n"
                    f"User prompt: {style_prompt or 'unspecified'}\n\n"
                    "Judge concrete visual fulfillment, not product identity. For people-interaction "
                    "prompts, check whether the required people, action, and relationship are visible."
                ),
            },
        ]
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict visual scene verification system. Return JSON only.",
                },
                {"role": "user", "content": content},
            ],
            "temperature": 0.0,
            "max_tokens": 1024,
        }

        client = await self._get_client()
        response = await client.post("/chat/completions", json=payload)
        response.raise_for_status()
        raw_content = response.json()["choices"][0]["message"]["content"]
        try:
            return json.loads(raw_content)
        except json.JSONDecodeError:
            match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw_content, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            raise ValueError(f"VLM returned non-JSON scene verification: {raw_content[:500]}")

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
