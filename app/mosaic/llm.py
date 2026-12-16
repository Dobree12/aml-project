"""Thin wrapper around the Anthropic SDK, shared by the LLM reasoner and the citation judge.

Credentials: run ``ant auth login`` once (or set ANTHROPIC_API_KEY); ``anthropic.Anthropic()``
picks them up. The model and effort can be overridden with MOSAIC_MODEL / MOSAIC_EFFORT.

Requests go through the beta endpoint with server-side refusal fallbacks enabled
(``fallbacks="default"``): if a safety classifier declines a request (medical content can trigger
them), the API re-runs it on a fallback model inside the same call instead of failing.
"""
from __future__ import annotations

import os
from typing import Any

DEFAULT_MODEL = os.environ.get("MOSAIC_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("MOSAIC_EFFORT", "high")
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def make_client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("The LLM reasoner needs the Anthropic SDK: pip install anthropic") from e
    return anthropic.Anthropic()


def create_message(client, **kwargs: Any):
    """``client.beta.messages.create`` with refusal fallbacks switched on."""
    kwargs.setdefault("model", DEFAULT_MODEL)
    return client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kwargs)


def final_text(response) -> str:
    """Concatenated text blocks of a response; raises if the whole fallback chain refused."""
    if getattr(response, "stop_reason", None) == "refusal":
        details = getattr(response, "stop_details", None)
        raise RuntimeError(f"model refused the request ({getattr(details, 'category', None)})")
    return "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
