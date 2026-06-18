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
            return exc.response.text[:300]

    if isinstance(exc, httpx.TimeoutException):
        return "Request timed out; the image may be large or the network is slow."
    if isinstance(exc, httpx.ConnectError):
        return f"Connection failed: {exc}"
    return str(exc)[:300]

