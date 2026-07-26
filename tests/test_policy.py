#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The routing policy: validation at construction, correct serialisation."""

from __future__ import annotations

import pytest

from pipecat_speko import SpekoPolicy, coerce_policy


def test_intent_defaults():
    assert SpekoPolicy().intent() == {"language": "en", "region": "global"}


def test_intent_includes_the_objective_when_set():
    policy = SpekoPolicy(language="nb-NO", optimize_for="cost")
    assert policy.intent() == {"language": "nb-NO", "region": "global", "optimizeFor": "cost"}


def test_constraints_are_narrowed_per_stage():
    policy = SpekoPolicy(stt=["deepgram"], tts=["cartesia"])
    assert policy.constraints(stage="tts") == {"allowedProviders": {"tts": ["cartesia"]}}
    assert policy.constraints(stage="llm") is None
    assert policy.constraints() == {"allowedProviders": {"stt": ["deepgram"], "tts": ["cartesia"]}}


def test_rejects_a_malformed_language_tag():
    # Same rule the gateway applies, so the failure lands at process start
    # rather than on turn one of a live call.
    with pytest.raises(ValueError, match="BCP-47"):
        SpekoPolicy(language="en_US")


def test_rejects_an_unknown_objective():
    with pytest.raises(ValueError, match="optimize_for"):
        SpekoPolicy(optimize_for="fastest")  # type: ignore[arg-type]


def test_coerce_accepts_a_mapping_in_either_spelling():
    policy = coerce_policy(
        {"language": "es-MX", "optimizeFor": "latency", "allowedProviders": {"tts": ["cartesia"]}}
    )
    assert policy.language == "es-MX"
    assert policy.optimize_for == "latency"
    assert policy.tts == ("cartesia",)


def test_coerce_rejects_nonsense():
    with pytest.raises(TypeError):
        coerce_policy(42)  # type: ignore[arg-type]
