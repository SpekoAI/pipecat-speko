#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Current router headers and the frozen 0.1.1 policy contract."""

from __future__ import annotations

import copy
import json
import pickle
import sys
from dataclasses import asdict, dataclass, field, fields, replace

import pytest

from pipecat_speko import SpekoPolicy, coerce_policy
from pipecat_speko import policy as policy_module
from pipecat_speko.common import DEFAULT_BASE_URL, resolve_base_url
from pipecat_speko.policy import Objective, OptimizeFor, Stage


class ExtendedSpekoPolicy(SpekoPolicy):
    """Representative downstream extension that inherits pickle migration."""

    def __init__(self, *, tenant_id: str, **kwargs):
        super().__init__(**kwargs)
        object.__setattr__(self, "tenant_id", tenant_id)


class SlottedSpekoPolicy(SpekoPolicy):
    """Downstream policy with both inherited dict state and required slots."""

    __slots__ = ("tenant_id", "metadata")

    post_init_calls = 0

    def __init__(self, *, tenant_id: str, metadata: list[str], **kwargs):
        object.__setattr__(self, "tenant_id", tenant_id)
        object.__setattr__(self, "metadata", metadata)
        super().__init__(**kwargs)

    def __post_init__(self) -> None:
        type(self).post_init_calls += 1
        if not self.tenant_id:
            raise ValueError("tenant_id is required")
        SpekoPolicy.__post_init__(self)


@dataclass(frozen=True, slots=True)
class DataclassSlottedSpekoPolicy(SpekoPolicy):
    """Frozen dataclass extension that would otherwise get positional state."""

    tenant_id: str = "tenant-default"
    metadata: tuple[str, ...] = ()

    post_init_calls = 0

    def __post_init__(self) -> None:
        type(self).post_init_calls += 1
        if not self.tenant_id:
            raise ValueError("tenant_id is required")
        SpekoPolicy.__post_init__(self)


@dataclass(frozen=True, slots=True)
class CollidingDataclassSpekoPolicy(SpekoPolicy):
    """Current form of a 0.1 subclass that used future base field names."""

    language_explicit: bool = False
    max_price: float | None = 0.25
    deny: tuple[str, ...] = ("OpenAI",)
    allow: tuple[str, ...] = ("Anthropic",)
    objective: Objective | None = "latency"

    def __post_init__(self) -> None:
        SpekoPolicy.__post_init__(self)


class CollidingRegularSpekoPolicy(SpekoPolicy):
    """Current identity for a regular 0.1 subclass with a future field name."""


class CustomStateSpekoPolicy(SpekoPolicy):
    """Intermediate extension whose state hooks must survive descendants."""

    getstate_calls = 0
    setstate_calls = 0

    def __getstate__(self) -> object:
        type(self).getstate_calls += 1
        return {"wrapped_state": object.__getstate__(self)}

    def __setstate__(self, state: object) -> None:
        type(self).setstate_calls += 1
        if not isinstance(state, dict) or set(state) != {"wrapped_state"}:
            raise TypeError("Custom policy state wrapper is required.")
        SpekoPolicy.__setstate__(self, state["wrapped_state"])


class CustomStateSpekoPolicyChild(CustomStateSpekoPolicy):
    """Ordinary grandchild inheriting custom state hooks."""


@dataclass(frozen=True, slots=True)
class CustomStateDataclassPolicyChild(CustomStateSpekoPolicy):
    """Frozen-slotted grandchild inheriting custom state hooks."""

    marker: str = "custom-marker"

    def __post_init__(self) -> None:
        SpekoPolicy.__post_init__(self)


def test_key_policy_is_the_zero_config_default_with_legacy_builders():
    policy = SpekoPolicy()
    assert policy.language == "en"
    assert policy.language_override is None
    assert policy.headers() == {}
    assert policy.intent() == {"language": "en", "region": "global"}
    assert policy.constraints() is None


def test_explicit_english_is_a_real_current_router_override():
    policy = SpekoPolicy(language="en")
    assert policy.language == "en"
    assert policy.language_override == "en"
    assert policy.headers() == {"X-Speko-Language": "en"}

    mapped = coerce_policy({"language": "en"})
    assert mapped.language_override == "en"
    assert mapped.headers() == {"X-Speko-Language": "en"}

    inherited = SpekoPolicy()
    assert inherited.language == policy.language == "en"
    assert inherited != policy


def test_dataclass_replace_preserves_an_implicit_language_default():
    updated = replace(SpekoPolicy(), objective="cost")
    assert updated.language == "en"
    assert updated.language_override is None
    assert updated.headers() == {"X-Speko-Objective": "cost"}
    assert updated != replace(updated, language="en")


def test_dataclass_mapping_round_trip_keeps_public_fields_only():
    inherited = SpekoPolicy()
    explicit = SpekoPolicy(language="en")

    assert set(asdict(inherited)) == {item.name for item in fields(SpekoPolicy)}
    assert coerce_policy(asdict(inherited)) == inherited
    assert coerce_policy(asdict(explicit)) == explicit


def test_json_mapping_round_trip_preserves_implicit_and_explicit_english():
    inherited = SpekoPolicy()
    explicit = SpekoPolicy(language="en")

    inherited_raw = json.loads(json.dumps(asdict(inherited)))
    explicit_raw = json.loads(json.dumps(asdict(explicit)))
    assert inherited_raw["language_explicit"] is False
    assert explicit_raw["language_explicit"] is True

    inherited_copy = coerce_policy(inherited_raw)
    explicit_copy = coerce_policy(explicit_raw)
    assert inherited_copy == inherited
    assert inherited_copy.headers() == {}
    assert explicit_copy == explicit
    assert explicit_copy.headers() == {"X-Speko-Language": "en"}


def test_serialized_language_provenance_rejects_inconsistent_values():
    with pytest.raises(ValueError, match="implicit English"):
        coerce_policy({"language": "fr-FR", "language_explicit": False})
    with pytest.raises(TypeError, match="boolean"):
        coerce_policy({"language": "en", "language_explicit": "false"})


def test_historical_policy_pickles_restore_language_as_explicit(monkeypatch):
    @dataclass(frozen=True)
    class LegacySpekoPolicy:
        language: str = "en"
        region: str = "global"
        optimize_for: str | None = None
        stt: tuple[str, ...] | None = None
        llm: tuple[str, ...] | None = None
        tts: tuple[str, ...] | None = None
        s2s: tuple[str, ...] | None = None
        extra_intent: dict = field(default_factory=dict)

    LegacySpekoPolicy.__module__ = policy_module.__name__
    LegacySpekoPolicy.__name__ = "SpekoPolicy"
    LegacySpekoPolicy.__qualname__ = "SpekoPolicy"
    monkeypatch.setattr(policy_module, "SpekoPolicy", LegacySpekoPolicy)
    payloads = [
        (
            pickle.dumps(LegacySpekoPolicy(), protocol=protocol),
            "en",
        )
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ] + [
        (
            pickle.dumps(LegacySpekoPolicy(language="fr-FR"), protocol=protocol),
            "fr-FR",
        )
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1)
    ]
    monkeypatch.setattr(policy_module, "SpekoPolicy", SpekoPolicy)

    for payload, language in payloads:
        restored = pickle.loads(payload)
        assert restored.language == language
        assert restored.language_explicit is True
        assert restored.language_override == language
        assert restored.headers() == {"X-Speko-Language": language}
    assert pickle.loads(payloads[0][0]) != SpekoPolicy()


def test_current_policy_pickle_and_copy_preserve_language_provenance():
    for policy in (SpekoPolicy(), SpekoPolicy(language="en")):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(policy, protocol=protocol))
            assert restored == policy
            assert restored.headers() == policy.headers()
        assert copy.copy(policy) == policy
        assert copy.deepcopy(policy) == policy


def test_policy_pickle_preserves_subclass_fields():
    extended = ExtendedSpekoPolicy(
        tenant_id="tenant-123",
        language="en",
        objective="latency",
    )

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        restored = pickle.loads(pickle.dumps(extended, protocol=protocol))
        assert type(restored) is ExtendedSpekoPolicy
        assert restored == extended
        assert restored.tenant_id == "tenant-123"
        assert restored.headers() == {
            "X-Speko-Objective": "latency",
            "X-Speko-Language": "en",
        }


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_policy_pickle_restores_dict_and_slot_state_without_subclass_reinitialization(
    protocol,
):
    extended = SlottedSpekoPolicy(
        tenant_id="tenant-slotted",
        metadata=["original"],
        language="en",
        objective="latency",
    )
    extended.__dict__["tenant_id"] = "dictionary-shadow"
    extended.__dict__["__dict__"] = {"must_not_replace": True}
    extended.__dict__[1] = "non-string dictionary keys are valid"
    dictionary_state, slot_state = extended.__reduce_ex__(protocol)[2]
    assert dictionary_state["objective"] == "latency"
    assert dictionary_state["tenant_id"] == "dictionary-shadow"
    assert slot_state == {
        "tenant_id": "tenant-slotted",
        "metadata": ["original"],
    }

    post_init_calls = SlottedSpekoPolicy.post_init_calls
    restored = pickle.loads(pickle.dumps(extended, protocol=protocol))

    assert type(restored) is SlottedSpekoPolicy
    assert restored.tenant_id == "tenant-slotted"
    assert restored.metadata == ["original"]
    assert restored.__dict__["tenant_id"] == "dictionary-shadow"
    assert restored.__dict__["__dict__"] == {"must_not_replace": True}
    assert restored.__dict__[1] == "non-string dictionary keys are valid"
    assert restored.headers() == {
        "X-Speko-Objective": "latency",
        "X-Speko-Language": "en",
    }
    assert SlottedSpekoPolicy.post_init_calls == post_init_calls


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_frozen_slotted_dataclass_policy_uses_name_keyed_state(protocol):
    extended = DataclassSlottedSpekoPolicy(
        objective="cost",
        tenant_id="tenant-dataclass",
        metadata=("current",),
    )
    state = extended.__reduce_ex__(protocol)[2]
    assert not isinstance(state, list)
    post_init_calls = DataclassSlottedSpekoPolicy.post_init_calls

    restored = pickle.loads(pickle.dumps(extended, protocol=protocol))

    assert type(restored) is DataclassSlottedSpekoPolicy
    assert restored.tenant_id == "tenant-dataclass"
    assert restored.metadata == ("current",)
    assert restored.objective == "cost"
    assert restored.headers() == {"X-Speko-Objective": "cost"}
    assert DataclassSlottedSpekoPolicy.post_init_calls == post_init_calls


def test_policy_copy_restores_slotted_subclass_state_without_reinitialization():
    extended = SlottedSpekoPolicy(
        tenant_id="tenant-slotted",
        metadata=["original"],
        objective="cost",
    )
    post_init_calls = SlottedSpekoPolicy.post_init_calls

    shallow = copy.copy(extended)
    deep = copy.deepcopy(extended)

    assert shallow.tenant_id == deep.tenant_id == "tenant-slotted"
    assert shallow.metadata is extended.metadata
    assert deep.metadata == extended.metadata
    assert deep.metadata is not extended.metadata
    assert SlottedSpekoPolicy.post_init_calls == post_init_calls


def test_frozen_slotted_dataclass_policy_copy_uses_base_state_hooks():
    extended = DataclassSlottedSpekoPolicy(
        objective="quality",
        tenant_id="tenant-dataclass",
        metadata=("current",),
    )
    post_init_calls = DataclassSlottedSpekoPolicy.post_init_calls

    shallow = copy.copy(extended)
    deep = copy.deepcopy(extended)

    assert shallow == deep == extended
    assert shallow.tenant_id == deep.tenant_id == "tenant-dataclass"
    assert DataclassSlottedSpekoPolicy.post_init_calls == post_init_calls


@pytest.mark.parametrize(
    "policy",
    [
        CustomStateSpekoPolicyChild(objective="latency"),
        CustomStateDataclassPolicyChild(objective="cost", marker="preserved"),
    ],
)
@pytest.mark.parametrize("protocol", [0, pickle.HIGHEST_PROTOCOL])
def test_policy_descendants_preserve_intermediate_custom_state_hooks(policy, protocol):
    policy_type = type(policy)
    assert policy_type.__dict__["__getstate__"] is CustomStateSpekoPolicy.__getstate__
    assert policy_type.__dict__["__setstate__"] is CustomStateSpekoPolicy.__setstate__
    getstate_calls = policy_type.getstate_calls
    setstate_calls = policy_type.setstate_calls

    restored = pickle.loads(pickle.dumps(policy, protocol=protocol))

    assert type(restored) is policy_type
    assert restored.objective == policy.objective
    if isinstance(restored, CustomStateDataclassPolicyChild):
        assert restored.marker == "preserved"
    assert policy_type.getstate_calls == getstate_calls + 1
    assert policy_type.setstate_calls == setstate_calls + 1


def test_historical_slotted_policy_pickles_restore_before_base_validation(monkeypatch):
    current_class = SlottedSpekoPolicy

    class LegacySlottedSpekoPolicy:
        __slots__ = ("tenant_id", "metadata", "__dict__")

        def __init__(self) -> None:
            self.language = "fr-FR"
            self.region = "global"
            self.optimize_for = None
            self.stt = None
            self.llm = None
            self.tts = None
            self.s2s = None
            self.extra_intent = {}
            self.tenant_id = "legacy-tenant"
            self.metadata = ["legacy"]

    LegacySlottedSpekoPolicy.__module__ = __name__
    LegacySlottedSpekoPolicy.__name__ = "SlottedSpekoPolicy"
    LegacySlottedSpekoPolicy.__qualname__ = "SlottedSpekoPolicy"
    test_module = sys.modules[__name__]
    monkeypatch.setattr(test_module, "SlottedSpekoPolicy", LegacySlottedSpekoPolicy)
    payloads = [
        pickle.dumps(LegacySlottedSpekoPolicy(), protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(test_module, "SlottedSpekoPolicy", current_class)
    post_init_calls = current_class.post_init_calls

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.tenant_id == "legacy-tenant"
        assert restored.metadata == ["legacy"]
        assert restored.language_override == "fr-FR"
        assert restored.headers() == {"X-Speko-Language": "fr-FR"}
    assert current_class.post_init_calls == post_init_calls


def test_historical_frozen_slotted_dataclass_policy_pickles_migrate(monkeypatch):
    current_class = DataclassSlottedSpekoPolicy

    @dataclass(frozen=True)
    class LegacySpekoPolicyBase:
        language: str = "en"
        region: str = "global"
        optimize_for: str | None = None
        stt: tuple[str, ...] | None = None
        llm: tuple[str, ...] | None = None
        tts: tuple[str, ...] | None = None
        s2s: tuple[str, ...] | None = None
        extra_intent: dict = field(default_factory=dict)

    @dataclass(frozen=True, slots=True)
    class LegacyDataclassSlottedSpekoPolicy(LegacySpekoPolicyBase):
        tenant_id: str = "legacy-tenant"
        metadata: tuple[str, ...] = ("legacy",)

    LegacyDataclassSlottedSpekoPolicy.__module__ = __name__
    LegacyDataclassSlottedSpekoPolicy.__name__ = "DataclassSlottedSpekoPolicy"
    LegacyDataclassSlottedSpekoPolicy.__qualname__ = "DataclassSlottedSpekoPolicy"
    legacy = LegacyDataclassSlottedSpekoPolicy(language="fr-FR")
    assert isinstance(legacy.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2], list)
    test_module = sys.modules[__name__]
    monkeypatch.setattr(
        test_module,
        "DataclassSlottedSpekoPolicy",
        LegacyDataclassSlottedSpekoPolicy,
    )
    payloads = [
        pickle.dumps(legacy, protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(test_module, "DataclassSlottedSpekoPolicy", current_class)
    post_init_calls = current_class.post_init_calls

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.tenant_id == "legacy-tenant"
        assert restored.metadata == ("legacy",)
        assert restored.language_override == "fr-FR"
        assert restored.objective is None
        assert restored.headers() == {"X-Speko-Language": "fr-FR"}
    assert current_class.post_init_calls == post_init_calls


def test_historical_policy_positional_state_prefers_legacy_collision_order(monkeypatch):
    current_class = CollidingDataclassSpekoPolicy

    @dataclass(frozen=True)
    class LegacySpekoPolicyBase:
        language: str = "en"
        region: str = "global"
        optimize_for: str | None = None
        stt: tuple[str, ...] | None = None
        llm: tuple[str, ...] | None = None
        tts: tuple[str, ...] | None = None
        s2s: tuple[str, ...] | None = None
        extra_intent: dict = field(default_factory=dict)

    @dataclass(frozen=True, slots=True)
    class LegacyCollidingPolicy(LegacySpekoPolicyBase):
        language_explicit: bool = False
        max_price: float | None = 0.25
        deny: tuple[str, ...] = ("OpenAI",)
        allow: tuple[str, ...] = ("Anthropic",)
        objective: str | None = "latency"

    LegacyCollidingPolicy.__module__ = __name__
    LegacyCollidingPolicy.__name__ = "CollidingDataclassSpekoPolicy"
    LegacyCollidingPolicy.__qualname__ = "CollidingDataclassSpekoPolicy"
    legacy = LegacyCollidingPolicy(language="fr-FR")
    legacy_state = legacy.__reduce_ex__(pickle.HIGHEST_PROTOCOL)[2]
    assert legacy_state[-5:] == [
        False,
        0.25,
        ("OpenAI",),
        ("Anthropic",),
        "latency",
    ]
    test_module = sys.modules[__name__]
    monkeypatch.setattr(
        test_module,
        "CollidingDataclassSpekoPolicy",
        LegacyCollidingPolicy,
    )
    payloads = [
        pickle.dumps(legacy, protocol=protocol)
        for protocol in (2, pickle.HIGHEST_PROTOCOL)
    ]
    monkeypatch.setattr(
        test_module,
        "CollidingDataclassSpekoPolicy",
        current_class,
    )

    for payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        # In 0.1 this colliding field was application state, not Speko's
        # provenance bit. Historical languages remain explicit on the wire.
        assert restored.language_explicit is True
        assert restored.max_price == 0.25
        assert restored.deny == ("OpenAI",)
        assert restored.allow == ("Anthropic",)
        assert restored.objective == "latency"
        assert restored.headers() == {
            "X-Speko-Objective": "latency",
            "X-Speko-Language": "fr-FR",
            "X-Speko-Allow": "Anthropic",
            "X-Speko-Deny": "OpenAI",
            "X-Speko-Max-Price": "0.25",
        }


def test_historical_regular_policy_collision_keeps_language_explicit(monkeypatch):
    current_class = CollidingRegularSpekoPolicy

    class LegacyCollidingRegularPolicy:
        def __init__(self, language: str) -> None:
            self.language = language
            self.region = "global"
            self.optimize_for = None
            self.stt = None
            self.llm = None
            self.tts = None
            self.s2s = None
            self.extra_intent = {}
            self.language_explicit = False

    LegacyCollidingRegularPolicy.__module__ = __name__
    LegacyCollidingRegularPolicy.__name__ = "CollidingRegularSpekoPolicy"
    LegacyCollidingRegularPolicy.__qualname__ = "CollidingRegularSpekoPolicy"
    test_module = sys.modules[__name__]
    monkeypatch.setattr(
        test_module,
        "CollidingRegularSpekoPolicy",
        LegacyCollidingRegularPolicy,
    )
    payloads = [
        (language, pickle.dumps(LegacyCollidingRegularPolicy(language), protocol=5))
        for language in ("en", "fr-FR")
    ]
    monkeypatch.setattr(test_module, "CollidingRegularSpekoPolicy", current_class)

    for language, payload in payloads:
        restored = pickle.loads(payload)
        assert type(restored) is current_class
        assert restored.language_explicit is True
        assert restored.language_override == language
        assert restored.headers() == {"X-Speko-Language": language}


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
def test_policy_pickle_rejects_malformed_or_ambiguous_state(state):
    uninitialized = object.__new__(SpekoPolicy)
    with pytest.raises(TypeError, match="pickle state|field names"):
        uninitialized.__setstate__(state)


def test_policy_pickle_rejects_unknown_subclass_positional_schema():
    uninitialized = object.__new__(DataclassSlottedSpekoPolicy)
    with pytest.raises(TypeError, match="positional pickle state"):
        uninitialized.__setstate__(["too", "short"])


def test_base_url_defaults_and_honors_environment(monkeypatch):
    monkeypatch.delenv("SPEKO_BASE_URL", raising=False)
    assert resolve_base_url() == DEFAULT_BASE_URL
    monkeypatch.setenv("SPEKO_BASE_URL", "http://router.test/v1/")
    assert resolve_base_url() == "http://router.test/v1"


def test_all_current_router_headers_are_serialized():
    policy = SpekoPolicy(
        language="nb-NO",
        objective="cost",
        allow=["Deepgram:nova-3", "Google Cloud"],
        deny=["Microsoft Azure:Neural HD"],
        max_price=0.012,
    )
    assert policy.headers() == {
        "X-Speko-Language": "nb-NO",
        "X-Speko-Objective": "cost",
        "X-Speko-Allow": "Deepgram:nova-3,Google Cloud",
        "X-Speko-Deny": "Microsoft Azure:Neural HD",
        "X-Speko-Max-Price": "0.012",
    }


@pytest.mark.parametrize("field_name", ["allow", "deny"])
def test_current_route_scalar_is_one_provider_value(field_name):
    policy = SpekoPolicy(**{field_name: "Google Cloud"})
    header = "X-Speko-Allow" if field_name == "allow" else "X-Speko-Deny"
    assert policy.headers() == {header: "Google Cloud"}
    assert getattr(policy, field_name) == ("Google Cloud",)

    mapped = coerce_policy({field_name: "Deepgram:nova-3"})
    assert mapped.headers() == {header: "Deepgram:nova-3"}
    assert getattr(mapped, field_name) == ("Deepgram:nova-3",)


@pytest.mark.parametrize(
    "candidate",
    [
        "bad,candidate",
        "bad\r\nX-Evil: yes",
        "bad\tname",
        " leading",
        "trailing ",
        ":model",
        "provider:",
        "provider:model:extra",
        "provider\N{SNOWMAN}",
    ],
)
@pytest.mark.parametrize("field_name", ["allow", "deny"])
def test_current_routes_reject_delimiter_and_header_injection_hazards(
    candidate, field_name
):
    with pytest.raises(ValueError, match="provider|safe ASCII"):
        SpekoPolicy(**{field_name: [candidate]})


def test_rejects_malformed_current_controls():
    with pytest.raises(ValueError, match="BCP-47"):
        SpekoPolicy(language="en_US")
    with pytest.raises(ValueError, match="objective"):
        SpekoPolicy(objective="fastest")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        SpekoPolicy(max_price=float("inf"))
    with pytest.raises(ValueError, match="finite"):
        SpekoPolicy(max_price=True)


def test_legacy_constructor_order_and_schema_are_preserved():
    legacy_values = (
        "es-MX",
        "eu",
        "accuracy",
        ["Deep Gram"],
        ["Open AI"],
        ["Eleven Labs"],
        ["Realtime Co"],
        {"audience": "medical"},
    )
    with pytest.warns(DeprecationWarning):
        policy = SpekoPolicy(*legacy_values)

    assert [item.name for item in fields(SpekoPolicy)][:8] == [
        "language",
        "region",
        "optimize_for",
        "stt",
        "llm",
        "tts",
        "s2s",
        "extra_intent",
    ]
    assert policy.language == "es-MX"
    assert policy.region == "eu"
    assert policy.optimize_for == "accuracy"
    assert policy.stt == ("Deep Gram",)
    assert policy.llm == ("Open AI",)
    assert policy.tts == ("Eleven Labs",)
    assert policy.s2s == ("Realtime Co",)
    assert policy.extra_intent == {"audience": "medical"}
    assert policy.intent() == {
        "language": "es-MX",
        "region": "eu",
        "optimizeFor": "accuracy",
        "audience": "medical",
    }
    assert policy.constraints() == {
        "allowedProviders": {
            "stt": ["Deep Gram"],
            "llm": ["Open AI"],
            "tts": ["Eleven Labs"],
            "s2s": ["Realtime Co"],
        }
    }
    assert policy.constraints(stage="tts") == {
        "allowedProviders": {"tts": ["Eleven Labs"]}
    }
    assert policy.headers(stage="tts") == {
        "X-Speko-Objective": "quality",
        "X-Speko-Language": "es-MX",
        "X-Speko-Allow": "Eleven Labs",
    }


def test_legacy_empty_lists_still_normalize_to_none():
    assert SpekoPolicy(stt=[]).stt is None
    assert SpekoPolicy(stt=()).constraints(stage="stt") is None


def test_legacy_objective_maps_to_current_header_and_conflicts_are_rejected():
    with pytest.warns(DeprecationWarning, match="optimize_for"):
        policy = SpekoPolicy(optimize_for="accuracy")
    assert policy.intent()["optimizeFor"] == "accuracy"
    assert policy.headers()["X-Speko-Objective"] == "quality"

    with pytest.raises(ValueError, match="different routing objectives"):
        SpekoPolicy(optimize_for="accuracy", objective="latency")


def test_unmappable_legacy_intent_fields_warn_and_remain_serializable():
    with pytest.warns(DeprecationWarning, match="region"):
        regional = SpekoPolicy(region="eu")
    assert regional.intent() == {"language": "en", "region": "eu"}
    assert regional.headers() == {}

    with pytest.warns(DeprecationWarning, match="extra_intent"):
        extended = SpekoPolicy(extra_intent={"audience": "medical"})
    assert extended.intent() == {
        "language": "en",
        "region": "global",
        "audience": "medical",
    }
    assert extended.headers() == {}


def test_current_objective_has_a_legacy_intent_translation():
    assert SpekoPolicy(objective="quality").intent() == {
        "language": "en",
        "region": "global",
        "optimizeFor": "accuracy",
    }


def test_differing_legacy_lists_require_a_stage_for_current_headers():
    with pytest.warns(DeprecationWarning):
        policy = SpekoPolicy(stt=["Deep Gram"], tts=["Eleven Labs"])
    with pytest.warns(DeprecationWarning, match=r"headers\(stage"):
        headers = policy.headers()
    assert "X-Speko-Allow" not in headers
    assert policy.headers(stage="stt")["X-Speko-Allow"] == "Deep Gram"
    assert policy.headers(stage="tts")["X-Speko-Allow"] == "Eleven Labs"


def test_one_legacy_list_can_translate_without_an_explicit_stage():
    with pytest.warns(DeprecationWarning):
        policy = SpekoPolicy(tts=["Google Cloud"])
    assert policy.headers()["X-Speko-Allow"] == "Google Cloud"


def test_legacy_header_translation_revalidates_csv_safety():
    with pytest.warns(DeprecationWarning):
        policy = SpekoPolicy(tts=["safe", "bad,candidate"])
    assert policy.constraints(stage="tts") == {
        "allowedProviders": {"tts": ["safe", "bad,candidate"]}
    }
    with pytest.raises(ValueError, match="safe ASCII"):
        policy.headers(stage="tts")


def test_coerce_accepts_current_and_legacy_mapping_spellings():
    with pytest.warns(DeprecationWarning):
        policy = coerce_policy(
            {
                "language": "es-MX",
                "optimizeFor": "latency",
                "allowedProviders": {
                    "stt": ["Deep Gram"],
                    "tts": ["Google Cloud"],
                },
                # Direct stage keys had precedence over allowedProviders in
                # 0.1.1 and retain that behavior.
                "tts": ["Eleven Labs"],
                "deny": ["Microsoft Azure"],
            }
        )
    assert policy.optimize_for == "latency"
    assert policy.stt == ("Deep Gram",)
    assert policy.tts == ("Eleven Labs",)
    assert policy.headers(stage="tts") == {
        "X-Speko-Objective": "latency",
        "X-Speko-Language": "es-MX",
        "X-Speko-Allow": "Eleven Labs",
        "X-Speko-Deny": "Microsoft Azure",
    }


def test_coerce_rejects_conflicting_objective_aliases():
    with pytest.raises(ValueError, match="disagree"):
        coerce_policy({"optimize_for": "cost", "optimizeFor": "latency"})


def test_coerce_keeps_legacy_non_mapping_allowed_providers_behavior():
    # 0.1.1 removed a non-mapping wire field and otherwise constructed the
    # policy. Preserve that permissive mapping behavior for stored config.
    assert coerce_policy({"allowedProviders": ["not-a-stage-map"]}) == SpekoPolicy()


def test_with_language_preserves_both_policy_generations():
    with pytest.warns(DeprecationWarning):
        original = SpekoPolicy(tts=["Eleven Labs"], objective="latency", deny=["Open AI"])
    with pytest.warns(DeprecationWarning):
        updated = original.with_language("fr-FR")
    assert updated.tts == original.tts
    assert updated.objective == "latency"
    assert updated.deny == ("Open AI",)
    assert updated.language == "fr-FR"


def test_policy_type_aliases_remain_importable():
    objective: Objective = "quality"
    legacy_objective: OptimizeFor = "accuracy"
    stage: Stage = "tts"
    assert (objective, legacy_objective, stage) == ("quality", "accuracy", "tts")


def test_coerce_rejects_nonsense():
    with pytest.raises(TypeError):
        coerce_policy(42)  # type: ignore[arg-type]
