#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Frozen value-object compatibility for response route metadata."""

from __future__ import annotations

import copy
import pickle
import sys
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


class SlottedRouteInfo(RouteInfo):
    """Downstream route value with inherited dict state and required slots."""

    __slots__ = ("trace_id", "metadata")

    post_init_calls = 0

    def __init__(self, *args, trace_id: str, metadata: list[str], **kwargs):
        object.__setattr__(self, "trace_id", trace_id)
        object.__setattr__(self, "metadata", metadata)
        super().__init__(*args, **kwargs)

    def __post_init__(self) -> None:
        type(self).post_init_calls += 1
        if not self.trace_id:
            raise ValueError("trace_id is required")
        RouteInfo.__post_init__(self)


@dataclass(frozen=True, slots=True)
class DataclassSlottedRouteInfo(RouteInfo):
    """Frozen dataclass extension that would otherwise get positional state."""

    trace_id: str = "trace-default"
    metadata: tuple[str, ...] = ()

    post_init_calls = 0

    def __post_init__(self) -> None:
        type(self).post_init_calls += 1
        if not self.trace_id:
            raise ValueError("trace_id is required")
        RouteInfo.__post_init__(self)


@dataclass(frozen=True, slots=True)
class CollidingDataclassRouteInfo(RouteInfo):
    """Current form of a 0.1 subclass that used future base field names."""

    reason: str | None = "legacy-reason"
    route: str = "legacy/raw-route"

    def __post_init__(self) -> None:
        RouteInfo.__post_init__(self)


class CustomStateRouteInfo(RouteInfo):
    """Intermediate extension whose state hooks must survive descendants."""

    getstate_calls = 0
    setstate_calls = 0

    def __getstate__(self) -> object:
        type(self).getstate_calls += 1
        return {"wrapped_state": object.__getstate__(self)}

    def __setstate__(self, state: object) -> None:
        type(self).setstate_calls += 1
        if not isinstance(state, dict) or set(state) != {"wrapped_state"}:
            raise TypeError("Custom route state wrapper is required.")
        RouteInfo.__setstate__(self, state["wrapped_state"])


class CustomStateRouteInfoChild(CustomStateRouteInfo):
    """Ordinary grandchild inheriting custom state hooks."""


@dataclass(frozen=True, slots=True)
class CustomStateDataclassRouteChild(CustomStateRouteInfo):
    """Frozen-slotted grandchild inheriting custom state hooks."""

    marker: str = "custom-marker"

    def __post_init__(self) -> None:
        RouteInfo.__post_init__(self)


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


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_route_info_pickle_restores_dict_and_slots_without_reinitializing(protocol):
    extended = SlottedRouteInfo(
        "Google Cloud",
        "chirp-3",
        route="raw/provider-route",
        trace_id="trace-slotted",
        metadata=["original"],
    )
    extended.__dict__["trace_id"] = "dictionary-shadow"
    extended.__dict__["__dict__"] = {"must_not_replace": True}
    extended.__dict__[1] = "non-string dictionary keys are valid"
    dictionary_state, slot_state = extended.__reduce_ex__(protocol)[2]
    assert dictionary_state["route"] == "raw/provider-route"
    assert dictionary_state["trace_id"] == "dictionary-shadow"
    assert slot_state == {
        "trace_id": "trace-slotted",
        "metadata": ["original"],
    }

    post_init_calls = SlottedRouteInfo.post_init_calls
    restored = pickle.loads(pickle.dumps(extended, protocol=protocol))

    assert type(restored) is SlottedRouteInfo
    assert restored.trace_id == "trace-slotted"
    assert restored.metadata == ["original"]
    assert restored.__dict__["trace_id"] == "dictionary-shadow"
    assert restored.__dict__["__dict__"] == {"must_not_replace": True}
    assert restored.__dict__[1] == "non-string dictionary keys are valid"
    assert restored.route == "raw/provider-route"
    assert SlottedRouteInfo.post_init_calls == post_init_calls


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_frozen_slotted_dataclass_route_info_uses_name_keyed_state(protocol):
    extended = DataclassSlottedRouteInfo(
        "Google Cloud",
        "chirp-3",
        route="raw/provider-route",
        trace_id="trace-dataclass",
        metadata=("current",),
    )
    state = extended.__reduce_ex__(protocol)[2]
    assert not isinstance(state, list)
    post_init_calls = DataclassSlottedRouteInfo.post_init_calls

    restored = pickle.loads(pickle.dumps(extended, protocol=protocol))

    assert type(restored) is DataclassSlottedRouteInfo
    assert restored.trace_id == "trace-dataclass"
    assert restored.metadata == ("current",)
    assert restored.route == "raw/provider-route"
    assert DataclassSlottedRouteInfo.post_init_calls == post_init_calls


def test_route_info_copy_restores_slotted_subclass_state_without_reinitialization():
    extended = SlottedRouteInfo(
        "Google Cloud",
        "chirp-3",
        trace_id="trace-slotted",
        metadata=["original"],
    )
    post_init_calls = SlottedRouteInfo.post_init_calls

    shallow = copy.copy(extended)
    deep = copy.deepcopy(extended)

    assert shallow.trace_id == deep.trace_id == "trace-slotted"
    assert shallow.metadata is extended.metadata
    assert deep.metadata == extended.metadata
    assert deep.metadata is not extended.metadata
    assert SlottedRouteInfo.post_init_calls == post_init_calls


def test_frozen_slotted_dataclass_route_info_copy_uses_base_state_hooks():
    extended = DataclassSlottedRouteInfo(
        "Google Cloud",
        "chirp-3",
        trace_id="trace-dataclass",
        metadata=("current",),
    )
    post_init_calls = DataclassSlottedRouteInfo.post_init_calls

    shallow = copy.copy(extended)
    deep = copy.deepcopy(extended)

    assert shallow == deep == extended
    assert shallow.trace_id == deep.trace_id == "trace-dataclass"
    assert DataclassSlottedRouteInfo.post_init_calls == post_init_calls


@pytest.mark.parametrize(
    "route",
    [
        CustomStateRouteInfoChild("Google Cloud", "chirp-3"),
        CustomStateDataclassRouteChild(
            "Google Cloud",
            "chirp-3",
            marker="preserved",
        ),
    ],
)
@pytest.mark.parametrize("protocol", [0, pickle.HIGHEST_PROTOCOL])
def test_route_descendants_preserve_intermediate_custom_state_hooks(route, protocol):
    route_type = type(route)
    assert route_type.__dict__["__getstate__"] is CustomStateRouteInfo.__getstate__
    assert route_type.__dict__["__setstate__"] is CustomStateRouteInfo.__setstate__
    getstate_calls = route_type.getstate_calls
    setstate_calls = route_type.setstate_calls

    restored = pickle.loads(pickle.dumps(route, protocol=protocol))

    assert type(restored) is route_type
    assert restored.provider == "Google Cloud"
    assert restored.model == "chirp-3"
    if isinstance(restored, CustomStateDataclassRouteChild):
        assert restored.marker == "preserved"
    assert route_type.getstate_calls == getstate_calls + 1
    assert route_type.setstate_calls == setstate_calls + 1


def test_historical_slotted_route_pickles_restore_before_base_validation(monkeypatch):
    current_class = SlottedRouteInfo

    class LegacySlottedRouteInfo:
        __slots__ = ("trace_id", "metadata", "__dict__")

        def __init__(self) -> None:
            self.provider = "Google Cloud"
            self.model = "chirp-3"
            self.failover_count = 2
            self.first_byte_ms = 87
            self.scores_run_id = "scores-legacy"
            self.trace_id = "trace-legacy"
            self.metadata = ["legacy"]

    LegacySlottedRouteInfo.__module__ = __name__
    LegacySlottedRouteInfo.__name__ = "SlottedRouteInfo"
    LegacySlottedRouteInfo.__qualname__ = "SlottedRouteInfo"
    test_module = sys.modules[__name__]
    monkeypatch.setattr(test_module, "SlottedRouteInfo", LegacySlottedRouteInfo)
    payloads = [
        pickle.dumps(LegacySlottedRouteInfo(), protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(test_module, "SlottedRouteInfo", current_class)
    post_init_calls = current_class.post_init_calls

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.trace_id == "trace-legacy"
        assert restored.metadata == ["legacy"]
        assert restored.route == "Google Cloud/chirp-3"
        assert restored.reason is None
    assert current_class.post_init_calls == post_init_calls


def test_historical_frozen_slotted_dataclass_route_pickles_migrate(monkeypatch):
    current_class = DataclassSlottedRouteInfo

    @dataclass(frozen=True)
    class LegacyRouteInfoBase:
        provider: str = "unknown"
        model: str = "unknown"
        failover_count: int = 0
        first_byte_ms: int | None = None
        scores_run_id: str | None = None

    @dataclass(frozen=True, slots=True)
    class LegacyDataclassSlottedRouteInfo(LegacyRouteInfoBase):
        trace_id: str = "trace-legacy"
        metadata: tuple[str, ...] = ("legacy",)

    LegacyDataclassSlottedRouteInfo.__module__ = __name__
    LegacyDataclassSlottedRouteInfo.__name__ = "DataclassSlottedRouteInfo"
    LegacyDataclassSlottedRouteInfo.__qualname__ = "DataclassSlottedRouteInfo"
    legacy = LegacyDataclassSlottedRouteInfo(
        provider="Google Cloud",
        model="chirp-3",
        failover_count=2,
        first_byte_ms=87,
        scores_run_id="scores-legacy",
    )
    assert isinstance(legacy.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2], list)
    test_module = sys.modules[__name__]
    monkeypatch.setattr(
        test_module,
        "DataclassSlottedRouteInfo",
        LegacyDataclassSlottedRouteInfo,
    )
    payloads = [
        pickle.dumps(legacy, protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(test_module, "DataclassSlottedRouteInfo", current_class)
    post_init_calls = current_class.post_init_calls

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.trace_id == "trace-legacy"
        assert restored.metadata == ("legacy",)
        assert restored.route == "Google Cloud/chirp-3"
        assert restored.reason is None
    assert current_class.post_init_calls == post_init_calls


def test_historical_route_positional_state_prefers_legacy_collision_order(monkeypatch):
    current_class = CollidingDataclassRouteInfo

    @dataclass(frozen=True)
    class LegacyRouteInfoBase:
        provider: str = "unknown"
        model: str = "unknown"
        failover_count: int = 0
        first_byte_ms: int | None = None
        scores_run_id: str | None = None

    @dataclass(frozen=True, slots=True)
    class LegacyCollidingRouteInfo(LegacyRouteInfoBase):
        reason: str | None = "legacy-reason"
        route: str = "legacy/raw-route"

    LegacyCollidingRouteInfo.__module__ = __name__
    LegacyCollidingRouteInfo.__name__ = "CollidingDataclassRouteInfo"
    LegacyCollidingRouteInfo.__qualname__ = "CollidingDataclassRouteInfo"
    legacy = LegacyCollidingRouteInfo(provider="Google Cloud", model="chirp-3")
    legacy_state = legacy.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2]
    assert legacy_state[-2:] == ["legacy-reason", "legacy/raw-route"]
    test_module = sys.modules[__name__]
    monkeypatch.setattr(
        test_module,
        "CollidingDataclassRouteInfo",
        LegacyCollidingRouteInfo,
    )
    payloads = [
        pickle.dumps(legacy, protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(test_module, "CollidingDataclassRouteInfo", current_class)

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.provider == "Google Cloud"
        assert restored.model == "chirp-3"
        assert restored.reason == "legacy-reason"
        assert restored.route == "legacy/raw-route"


@pytest.mark.parametrize(
    "state",
    [
        None,
        (),
        ({},),
        ({}, {}, {}),
        ([], {}),
        ({}, []),
        ({}, {1: "invalid-slot-name"}),
        ["not", "a", "known", "dataclass", "schema"],
    ],
)
def test_route_info_pickle_rejects_malformed_or_ambiguous_state(state):
    uninitialized = object.__new__(RouteInfo)
    with pytest.raises(TypeError, match="pickle state|field names"):
        uninitialized.__setstate__(state)


def test_route_info_pickle_rejects_unknown_subclass_positional_schema():
    uninitialized = object.__new__(DataclassSlottedRouteInfo)
    with pytest.raises(TypeError, match="positional pickle state"):
        uninitialized.__setstate__(["too", "short"])
