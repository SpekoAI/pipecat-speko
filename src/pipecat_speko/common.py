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
from dataclasses import dataclass, fields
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


def _pickle_state_parts(
    state: object,
    *,
    owner: str,
) -> tuple[dict[Any, Any], dict[str, Any]]:
    """Normalize the two state shapes produced for regular Python objects.

    Objects with only ``__dict__`` state are restored from a dictionary. A
    subclass that adds nonempty ``__slots__`` receives the standard
    ``(dict_state, slot_state)`` pair instead. Keep accepting the former custom
    state while rejecting malformed or ambiguous pairs before mutating the
    destination object. The channels stay separate because Python restores the
    instance dictionary first and slots second, so a valid repeated name has a
    shadow dictionary entry while the slot remains the effective attribute.
    """
    if isinstance(state, dict):
        dictionary_state = state
        slot_state: dict[Any, Any] = {}
    elif isinstance(state, tuple) and len(state) == 2:
        dictionary_state, slot_state = state
        if dictionary_state is None:
            dictionary_state = {}
        if not isinstance(dictionary_state, dict) or not isinstance(slot_state, dict):
            raise TypeError(
                f"Unsupported {owner} pickle state: expected a dictionary or "
                "a (dict | None, dict) pair."
            )
    else:
        raise TypeError(
            f"Unsupported {owner} pickle state: expected a dictionary or "
            "a (dict | None, dict) pair."
        )

    if any(not isinstance(name, str) for name in slot_state):
        raise TypeError(
            f"Unsupported {owner} pickle state: slot names must be strings."
        )
    return dictionary_state, slot_state


def _dataclass_pickle_state_parts(
    instance: object,
    state: list[Any],
    *,
    owner: str,
    base_type: type,
    current_base_fields: tuple[str, ...],
    legacy_base_fields: tuple[str, ...],
) -> tuple[dict[Any, Any], dict[str, Any], bool]:
    """Migrate frozen-slotted dataclass state emitted before name-keyed state.

    Python's frozen ``dataclass(slots=True)`` helper serializes a positional
    list. Appending fields to a base dataclass then shifts every downstream
    value on load. Only the two known base schemas are accepted here; future
    subclasses use the explicit name-keyed state methods injected below.
    """
    field_names = tuple(item.name for item in fields(instance))
    if field_names[: len(current_base_fields)] != current_base_fields:
        raise TypeError(
            f"Unsupported {owner} positional pickle state: unexpected dataclass fields."
        )
    try:
        base_index = type(instance).__mro__.index(base_type)
    except ValueError as error:
        raise TypeError(
            f"Unsupported {owner} positional pickle state: invalid base class."
        ) from error

    # Rebuild the released subclass tail from downstream declarations rather
    # than from current field positions. A 0.1 subclass could already define
    # a name later appended to the base class. Dataclasses move that override
    # into the base field's position today, but the historical payload kept it
    # after every 0.1 base field and in declaration order.
    current_field_set = set(field_names)
    legacy_subclass_fields: list[str] = []
    for subclass in reversed(type(instance).__mro__[:base_index]):
        annotations = subclass.__dict__.get("__annotations__", {})
        for name in annotations:
            if (
                name in current_field_set
                and name not in legacy_base_fields
                and name not in legacy_subclass_fields
            ):
                legacy_subclass_fields.append(name)

    legacy_names = legacy_base_fields + tuple(legacy_subclass_fields)
    if len(state) == len(legacy_names):
        # The positional current schema existed only on the unreleased 0.2
        # branch. Prefer the public 0.1 layout whenever lengths are ambiguous.
        names = legacy_names
        historical = True
    elif len(state) == len(field_names):
        names = field_names
        historical = False
    else:
        raise TypeError(
            f"Unsupported {owner} positional pickle state: got {len(state)} "
            f"values for {len(legacy_subclass_fields)} legacy subclass fields."
        )
    return {}, dict(zip(names, state, strict=True)), historical


def _restore_pickle_state_parts(
    instance: object,
    dictionary_state: dict[Any, Any],
    slot_state: dict[str, Any],
    *,
    owner: str,
) -> None:
    """Apply name-keyed state with the same dict-then-slots order as pickle."""
    instance_dictionary = getattr(instance, "__dict__", None)
    if not isinstance(instance_dictionary, dict):
        if dictionary_state:
            raise TypeError(f"Unsupported {owner} pickle state: object has no __dict__.")
    else:
        # Update the dictionary itself. ``object.__setattr__`` would treat a
        # legitimate dictionary key named ``__dict__`` as a request to replace
        # the complete instance dictionary.
        instance_dictionary.update(dictionary_state)
    for name, value in slot_state.items():
        object.__setattr__(instance, name, value)


_ROUTE_FIELDS = (
    "provider",
    "model",
    "failover_count",
    "first_byte_ms",
    "scores_run_id",
    "route",
    "reason",
)
_LEGACY_ROUTE_FIELDS = _ROUTE_FIELDS[:5]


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

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Keep future frozen-slotted subclasses on name-keyed pickle state."""
        super().__init_subclass__(**kwargs)
        if "__getstate__" not in cls.__dict__:
            cls.__getstate__ = getattr(cls, "__getstate__")  # type: ignore[method-assign]
        if "__setstate__" not in cls.__dict__:
            cls.__setstate__ = getattr(cls, "__setstate__")  # type: ignore[method-assign]

    def __getstate__(self) -> object:
        """Return Python's name-keyed dictionary and slot state."""
        return object.__getstate__(self)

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
        if isinstance(state, list) and type(self) is RouteInfo:
            raise TypeError(
                "Unsupported RouteInfo positional pickle state on the base class."
            )
        if isinstance(state, list):
            dictionary_state, slot_state, _historical = _dataclass_pickle_state_parts(
                self,
                state,
                owner="RouteInfo",
                base_type=RouteInfo,
                current_base_fields=_ROUTE_FIELDS,
                legacy_base_fields=_LEGACY_ROUTE_FIELDS,
            )
        else:
            dictionary_state, slot_state = _pickle_state_parts(
                state,
                owner="RouteInfo",
            )
        _restore_pickle_state_parts(
            self,
            dictionary_state,
            slot_state,
            owner="RouteInfo",
        )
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
            value = slot_state.get(name, dictionary_state.get(name, default))
            object.__setattr__(self, name, value)

        # A subclass without its own hook delegates here. Its dictionary and
        # slots are complete before the base invariant runs. Call the base
        # method directly so unpickling does not add subclass post-init side
        # effects that the released default pickle behavior never invoked.
        RouteInfo.__post_init__(self)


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
