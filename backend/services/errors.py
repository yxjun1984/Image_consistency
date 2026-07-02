"""Shared exception-to-message conversion for API and workflow boundaries."""

from __future__ import annotations

import httpx


def extract_error(exc: Exception) -> str:
    """Extract a readable error message from nested exceptions."""
    if hasattr(exc, "last_attempt") and exc.last_attempt is not None:  # type: ignore[attr-defined]
        cause = exc.last_attempt.exception()  # type: ignore[attr-defined]
        if cause is not None:
            return extract_error(cause)

    if hasattr(exc, "response") and exc.response is not None:
        try:
            body = exc.response.json()
            if "detail" in body:
                return str(body["detail"])
            if "message" in body:
                return str(body["message"])
            if "error" in body and isinstance(body["error"], dict):
                return str(body["error"].get("message", body["error"]))
            return str(body)
        except Exception:
            text = exc.response.text[:300].strip()
            if text:
                return text
            status_code = exc.response.status_code
            reason_phrase = exc.response.reason_phrase
            if reason_phrase:
                return f"Server error: {status_code} {reason_phrase}"
            return f"Server error: HTTP {status_code}"

    if isinstance(exc, httpx.TimeoutException):
        timeout_hint = ""
        try:
            timeout_hint = (
                f" (timeout: {exc.timeout}s)" if exc.timeout is not None else ""
            )
        except Exception:
            pass
        return (
            f"Request timed out{timeout_hint}; "
            "the image may be large or the network is slow. "
            "Try uploading smaller images (under 2048px per side) "
            "or reducing the complexity of the scene prompt."
        )
    if isinstance(exc, httpx.ConnectError):
        return f"Connection failed: {exc}"
    message = str(exc).strip()
    if message:
        return message[:300]
    return "Generation failed without an error message."

