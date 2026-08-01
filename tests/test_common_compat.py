#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Frozen value-object compatibility for response route metadata."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, fields, replace

import pytest
from multidict import CIMultiDict
from websockets.datastructures import Headers

from pipecat_speko import RouteInfo
from pipecat_speko import common as common_module
from pipecat_speko.common import (
    parse_route_headers,
    resolve_base_url,
    service_url,
    to_websocket_url,
)


@dataclass(frozen=True)
class ExtendedRouteInfo(RouteInfo):
    """Representative downstream extension that inherits pickle migration."""

    trace_id: str = "trace-default"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://router.test", "https://router.test/v1"),
        ("https://router.test/", "https://router.test/v1"),
        ("https://router.test/v1", "https://router.test/v1"),
        ("https://router.test/v1/", "https://router.test/v1"),
        ("https://router.test/proxy/v1/", "https://router.test/proxy/v1"),
        ("https://router.test/custom/api/", "https://router.test/custom/api/v1"),
        ("https://router.test/proxy/v1beta", "https://router.test/proxy/v1beta/v1"),
    ],
)
def test_resolve_base_url_supports_legacy_roots_and_prefixed_api_paths(raw, expected):
    assert resolve_base_url(raw) == expected


@pytest.mark.parametrize(
    ("environment_value", "expected"),
    [
        ("http://router.test:8000/", "http://router.test:8000/v1"),
        ("http://router.test:8000/v1/", "http://router.test:8000/v1"),
        ("http://router.test:8000/gateway/", "http://router.test:8000/gateway/v1"),
    ],
)
def test_resolve_base_url_applies_compatibility_to_environment(
    monkeypatch, environment_value, expected
):
    monkeypatch.setenv("SPEKO_BASE_URL", environment_value)
    assert resolve_base_url() == expected


@pytest.mark.parametrize(
    ("raw", "http_url", "websocket_url"),
    [
        (
            "https://router.test",
            "https://router.test/v1/synthesize",
            "wss://router.test/v1/transcribe/stream",
        ),
        (
            "https://router.test/v1/",
            "https://router.test/v1/synthesize",
            "wss://router.test/v1/transcribe/stream",
        ),
        (
            "http://router.test/proxy/api/",
            "http://router.test/proxy/api/v1/synthesize",
            "ws://router.test/proxy/api/v1/transcribe/stream",
        ),
    ],
)
def test_resolved_base_joins_service_and_websocket_paths_once(
    raw, http_url, websocket_url
):
    base = resolve_base_url(raw)
    assert service_url(base, "/synthesize") == http_url
    assert to_websocket_url(base, "/transcribe/stream") == websocket_url


def test_route_info_retains_legacy_positional_order_and_scores_run_id():
    route = RouteInfo("cartesia", "sonic-2", 2, 87, "scores-123")
    assert [item.name for item in fields(RouteInfo)][:5] == [
        "provider",
        "model",
        "failover_count",
        "first_byte_ms",
        "scores_run_id",
    ]
    assert route.provider == "cartesia"
    assert route.model == "sonic-2"
    assert route.failover_count == 2
    assert route.first_byte_ms == 87
    assert route.scores_run_id == "scores-123"
    assert route.route == "cartesia/sonic-2"
    assert route.reason is None


def test_route_info_appends_current_fields_after_legacy_fields():
    route = RouteInfo(
        "Cartesia",
        "sonic-3.5",
        1,
        42,
        "legacy-run",
        "Cartesia/sonic-3.5",
        "lowest latency",
    )
    assert route.route == "Cartesia/sonic-3.5"
    assert route.reason == "lowest latency"


def test_parse_route_headers_reads_current_and_legacy_metadata():
    route = parse_route_headers(
        {
            "X-Route": "Google Cloud/chirp-3",
            "X-Route-Reason": "quality",
            "X-Speko-Failover-Count": "3",
            "X-Speko-First-Byte-Ms": "91",
            "X-Speko-Scores-Run-Id": "scores-456",
        }
    )
    assert route == RouteInfo(
        provider="Google Cloud",
        model="chirp-3",
        failover_count=3,
        first_byte_ms=91,
        scores_run_id="scores-456",
        route="Google Cloud/chirp-3",
        reason="quality",
    )


def test_parse_route_headers_falls_back_to_legacy_provider_model_headers():
    route = parse_route_headers(
        {
            "X-Speko-Provider": "cartesia",
            "X-Speko-Model": "sonic-2",
            "X-Speko-Failover-Count": "not-an-int",
        }
    )
    assert route == RouteInfo("cartesia", "sonic-2", 0)
    assert replace(route, model="sonic-3").route == "cartesia/sonic-3"


def test_parse_route_headers_keeps_legacy_defaults_when_absent():
    assert parse_route_headers({}) == RouteInfo()


def test_parse_route_headers_ignores_ambiguous_duplicate_values():
    """Duplicate telemetry cannot abort a successful websocket handshake."""
    headers = Headers()
    headers["X-Route"] = "first/model"
    headers["X-Route"] = "second/model"
    headers["X-Route-Reason"] = "first"
    headers["X-Route-Reason"] = "second"

    assert parse_route_headers(headers) == RouteInfo()


def test_parse_route_headers_ignores_aiohttp_multidict_duplicates():
    """HTTP response telemetry has the same ambiguity rule as WebSockets."""
    headers = CIMultiDict()
    headers.add("X-Route", "first/model")
    headers.add("X-Route", "second/model")
    headers.add("X-Route-Reason", "first")
    headers.add("X-Route-Reason", "second")

    assert parse_route_headers(headers) == RouteInfo()


def test_legacy_derived_route_recomputes_on_dataclass_replace():
    route = RouteInfo("Google Cloud", "chirp-3")
    assert replace(route, model="chirp-4").route == "Google Cloud/chirp-4"
    assert replace(RouteInfo(), provider="Google Cloud", model="chirp-3").route == (
        "Google Cloud/chirp-3"
    )

    explicit = RouteInfo("Google Cloud", "chirp-3", route="raw/provider-route")
    assert replace(explicit, model="chirp-4").route == "raw/provider-route"


def test_historical_route_info_pickles_migrate_appended_fields(monkeypatch):
    @dataclass(frozen=True)
    class LegacyRouteInfo:
        provider: str = "unknown"
        model: str = "unknown"
        failover_count: int = 0
        first_byte_ms: int | None = None
        scores_run_id: str | None = None

    # Recreate the import identity held by real 0.1.1 payloads while producing
    # the fixtures, then restore the current class before unpickling them.
    LegacyRouteInfo.__module__ = common_module.__name__
    LegacyRouteInfo.__name__ = "RouteInfo"
    LegacyRouteInfo.__qualname__ = "RouteInfo"
    monkeypatch.setattr(common_module, "RouteInfo", LegacyRouteInfo)
    payloads = [
        pickle.dumps(
            LegacyRouteInfo("Google Cloud", "chirp-3", 2, 87, "scores-123"),
            protocol=protocol,
        )
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ]
    monkeypatch.setattr(common_module, "RouteInfo", RouteInfo)

    for payload in payloads:
        route = pickle.loads(payload)
        assert route == RouteInfo("Google Cloud", "chirp-3", 2, 87, "scores-123")
        assert route.route == "Google Cloud/chirp-3"
        assert route.reason is None
        assert replace(route, model="chirp-4").route == "Google Cloud/chirp-4"


def test_current_route_info_pickle_preserves_explicit_route():
    explicit = RouteInfo("Google Cloud", "chirp-3", route="raw/provider-route")
    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(explicit, protocol=protocol))
        assert restored == explicit
        assert replace(restored, model="chirp-4").route == "raw/provider-route"


def test_route_info_pickle_preserves_subclass_fields():
    extended = ExtendedRouteInfo(
        "Google Cloud",
        "chirp-3",
        route="raw/provider-route",
        trace_id="trace-123",
    )

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(extended, protocol=protocol))
        assert type(restored) is ExtendedRouteInfo
        assert restored == extended
        assert restored.trace_id == "trace-123"
        assert restored.route == "raw/provider-route"
