#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Wire helpers shared by the three Speko services."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from .version import __version__

__all__ = [
    "DEFAULT_BASE_URL",
    "USER_AGENT",
    "RouteInfo",
    "parse_pcm_sample_rate",
    "parse_route_headers",
    "resolve_base_url",
    "service_url",
    "to_websocket_url",
    "wav_header",
]

DEFAULT_BASE_URL = "https://api.speko.ai/v1"
BASE_URL_ENV = "SPEKO_BASE_URL"
USER_AGENT = f"pipecat-speko/{__version__}"

# `audio/pcm;rate=24000` - the gateway reports each provider's native output
# rate here rather than transcoding, so the rate is per response, not per
# service.
_RATE_RE = re.compile(r"rate=(\d+)")


class _DefaultRoute(str):
    """Marker for a route omitted from legacy positional construction."""


_DEFAULT_ROUTE = _DefaultRoute("unknown/unknown")


@dataclass(frozen=True)
class RouteInfo:
    """Which upstream actually served a request.

    Read from `X-Route`, `X-Route-Reason`, `X-Speko-Failover-Count`, and
    `X-Speko-First-Byte-Ms`. Kept as a value object so a
    service can expose the last route for logs and metrics without the caller
    parsing headers.

    The first five fields retain their 0.1.1 positional order. New response
    metadata is appended so positional construction remains source compatible.

    Attributes:
        provider: Upstream provider id, e.g. "cartesia".
        model: Upstream model id.
        failover_count: How many candidates were tried and failed before this
            one answered. 0 means the first choice worked.
        first_byte_ms: Router-observed elapsed time at the adapter's response
            boundary. Direct streamed successes include the first upstream
            body frame; buffered or translated paths can include the completed
            upstream operation. `None` when the response did not carry it.
        scores_run_id: Legacy benchmark snapshot that produced the ranking.
        route: Raw `provider/model` value from `X-Route`.
        reason: Router explanation from `X-Route-Reason`.
    """

    # 0.1.1 public constructor order. Do not reorder these fields.
    provider: str = "unknown"
    model: str = "unknown"
    failover_count: int = 0
    first_byte_ms: int | None = None
    scores_run_id: str | None = None

    # Current response headers. Append future fields after these.
    route: str = _DEFAULT_ROUTE
    reason: str | None = None

    def __post_init__(self) -> None:
        """Derive appended route metadata for legacy positional callers."""
        if isinstance(self.route, _DefaultRoute):
            # Keep the private str subclass after derivation. dataclasses.replace
            # then carries provenance and can recompute the route when a legacy
            # provider or model field changes. Explicit raw route strings remain
            # untouched.
            object.__setattr__(
                self,
                "route",
                _DefaultRoute(f"{self.provider}/{self.model}"),
            )

    def __setstate__(self, state: object) -> None:
        """Migrate frozen 0.1 pickles that predate ``route`` and ``reason``.

        Pickle restores a regular dataclass through ``__dict__`` and bypasses
        ``__post_init__``. Historical payloads therefore need the appended
        defaults populated explicitly before route derivation runs.
        """
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported RouteInfo pickle state: {type(state).__name__}.")
        defaults: tuple[tuple[str, Any], ...] = (
            ("provider", "unknown"),
            ("model", "unknown"),
            ("failover_count", 0),
            ("first_byte_ms", None),
            ("scores_run_id", None),
            ("route", _DEFAULT_ROUTE),
            ("reason", None),
        )
        for name, default in defaults:
            object.__setattr__(self, name, state.get(name, default))
        self.__post_init__()

        # A subclass without its own __setstate__ delegates its complete
        # pickle state here. Restore fields that do not belong to RouteInfo as
        # well as the explicitly migrated base fields above; otherwise a
        # round-trip silently strips every subclass attribute.
        base_fields = {name for name, _default in defaults}
        for name, value in state.items():
            if name not in base_fields:
                object.__setattr__(self, name, value)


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
        # Both aiohttp's multidict and websockets' Headers preserve duplicate
        # fields, but expose them through different accessors. A duplicate
        # telemetry field is ambiguous and must be treated as absent rather
        # than silently trusting the first value.
        for accessor_name in ("getall", "get_all"):
            accessor = getattr(headers, accessor_name, None)
            if not callable(accessor):
                continue
            try:
                values = accessor(name)
            except LookupError:
                return None
            if len(values) != 1:
                return None
            return str(values[0])
        try:
            value = headers.get(name)
        except LookupError:
            # websockets.Headers rejects ambiguous duplicate values. Route
            # telemetry must never make an otherwise usable connection fail.
            return None
        return None if value is None else str(value)

    route_header = get("X-Route")
    legacy_provider = get("X-Speko-Provider")
    legacy_model = get("X-Speko-Model")
    if route_header:
        route_provider, separator, route_model = route_header.partition("/")
        provider = route_provider or legacy_provider or "unknown"
        model = route_model if separator and route_model else legacy_model or "unknown"
        route = route_header
    else:
        provider = legacy_provider or "unknown"
        model = legacy_model or "unknown"
        route = None
    return RouteInfo(
        provider=provider,
        model=model,
        failover_count=_int_or_none(get("X-Speko-Failover-Count")) or 0,
        first_byte_ms=_int_or_none(get("X-Speko-First-Byte-Ms")),
        scores_run_id=get("X-Speko-Scores-Run-Id") or None,
        **({"route": route} if route is not None else {}),
        reason=get("X-Route-Reason") or None,
    )


def resolve_base_url(base_url: str | None = None) -> str:
    """Resolve the API base, upgrading a legacy gateway root or prefix.

    `base_url` wins, then `SPEKO_BASE_URL`, then the production router. An
    override retains the 0.1 behavior and receives a final `/v1` path segment.
    A URL that already ends in `/v1` is left versioned, including one mounted
    below a custom reverse-proxy prefix.
    """
    selected = base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL
    parts = urlsplit(selected)
    path = parts.path.rstrip("/")
    if not path:
        path = "/v1"
    elif path.rsplit("/", 1)[-1] != "v1":
        path = f"{path}/v1"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def service_url(base_url: str, path: str) -> str:
    """Join a versioned API base and an endpoint path."""
    parts = urlsplit(base_url)
    joined = f"{parts.path.rstrip('/')}/{path.lstrip('/')}"
    return urlunsplit((parts.scheme, parts.netloc, joined, parts.query, parts.fragment))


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
    joined = f"{parts.path.rstrip('/')}/{path.lstrip('/')}"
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
