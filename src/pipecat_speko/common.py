#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Wire helpers shared by the three Speko services."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .version import __version__

__all__ = [
    "DEFAULT_BASE_URL",
    "RouteInfo",
    "USER_AGENT",
    "parse_pcm_sample_rate",
    "parse_route_headers",
    "to_websocket_url",
    "wav_header",
]

DEFAULT_BASE_URL = "https://api.speko.dev"
USER_AGENT = f"pipecat-speko/{__version__}"

# `audio/pcm;rate=24000` - the gateway reports each provider's native output
# rate here rather than transcoding, so the rate is per response, not per
# service.
_RATE_RE = re.compile(r"rate=(\d+)")


@dataclass(frozen=True)
class RouteInfo:
    """Which upstream actually served a request.

    Read off the `X-Speko-*` response headers. Kept as a value object so a
    service can expose the last route for logs and metrics without the caller
    parsing headers.

    Attributes:
        provider: Upstream provider id, e.g. "cartesia".
        model: Upstream model id.
        failover_count: How many candidates were tried and failed before this
            one answered. 0 means the first choice worked.
        first_byte_ms: Gateway-measured time to the upstream's first audio byte.
            `None` when the response did not carry it.
        scores_run_id: Benchmark snapshot that produced the ranking.
    """

    provider: str = "unknown"
    model: str = "unknown"
    failover_count: int = 0
    first_byte_ms: int | None = None
    scores_run_id: str | None = None


def _int_or_none(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def parse_route_headers(headers: Mapping[str, Any]) -> RouteInfo:
    """Build a :class:`RouteInfo` from a response's headers.

    Args:
        headers: Any case-insensitive mapping, e.g. `aiohttp.ClientResponse.headers`.
    """

    def get(name: str) -> str | None:
        value = headers.get(name)
        return None if value is None else str(value)

    return RouteInfo(
        provider=get("X-Speko-Provider") or "unknown",
        model=get("X-Speko-Model") or "unknown",
        failover_count=_int_or_none(get("X-Speko-Failover-Count")) or 0,
        first_byte_ms=_int_or_none(get("X-Speko-First-Byte-Ms")),
        scores_run_id=get("X-Speko-Scores-Run-Id") or None,
    )


def parse_pcm_sample_rate(content_type: str | None) -> int | None:
    """Pull the sample rate out of a `audio/pcm;rate=24000` content type.

    Returns:
        The rate in Hz, or `None` when the header does not declare one.
    """
    if not content_type:
        return None
    match = _RATE_RE.search(content_type)
    return int(match.group(1)) if match else None


def to_websocket_url(base_url: str, path: str) -> str:
    """Turn an http(s) base URL plus a path into a ws(s) URL."""
    parts = urlsplit(base_url.rstrip("/"))
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    joined = f"{parts.path}{path}" if parts.path else path
    return urlunsplit((scheme, parts.netloc, joined, "", ""))


def wav_header(sample_rate: int, *, channels: int = 1, bits_per_sample: int = 16) -> bytes:
    """Build a 44-byte WAV header for a stream of unknown length.

    The streaming speech-to-text endpoint reads the header once to learn the
    byte rate, then treats everything after byte 44 as PCM. Length fields are
    therefore left at 0 - the stream ends when the socket says so, not when a
    declared length runs out.
    """
    byte_rate = sample_rate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    return b"".join(
        [
            b"RIFF",
            (0).to_bytes(4, "little"),
            b"WAVE",
            b"fmt ",
            (16).to_bytes(4, "little"),
            (1).to_bytes(2, "little"),  # PCM
            channels.to_bytes(2, "little"),
            sample_rate.to_bytes(4, "little"),
            byte_rate.to_bytes(4, "little"),
            block_align.to_bytes(2, "little"),
            bits_per_sample.to_bytes(2, "little"),
            b"data",
            (0).to_bytes(4, "little"),
        ]
    )
