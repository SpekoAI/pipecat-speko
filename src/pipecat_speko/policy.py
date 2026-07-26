#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Routing policy shared by every Speko service.

A Speko request carries two routing objects:

* an **intent** (`X-Speko-Intent` header, or the `intent` body field) made of a
  BCP-47 language, a region and an optional objective; and
* **constraints** (`X-Speko-Constraints`, or the `constraints` body field)
  holding a per-stage provider allowlist.

`SpekoPolicy` is the single Python object that produces both, so the same
`policy=` kwarg means the same thing on the speech-to-text, LLM and
text-to-speech services (and on the LiveKit plugin, which takes the same
kwarg).

Values are validated here, in the constructor, rather than at the first turn:
the gateway rejects a malformed language tag or an unknown objective with a
400, and a 400 on turn one of a live call is a much worse place to learn about
a typo than process start.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

__all__ = ["OptimizeFor", "SpekoPolicy", "Stage", "coerce_policy"]

OptimizeFor = Literal["balanced", "accuracy", "latency", "cost"]
Stage = Literal["stt", "llm", "tts", "s2s"]

_OPTIMIZE_FOR: frozenset[str] = frozenset({"balanced", "accuracy", "latency", "cost"})

# Mirrors the server-side zod rule: `^[a-z]{2,3}(-[A-Z]{2})?$`. Kept identical
# on purpose - a client-side regex that is looser than the server's just moves
# the failure to the wire.
_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(-[A-Z]{2})?$")


def _frozen_list(value: Iterable[str] | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    items = tuple(str(v) for v in value)
    if not items:
        return None
    return items


@dataclass(frozen=True)
class SpekoPolicy:
    """How Speko should route one stage of a turn.

    Args:
        language: BCP-47 tag the router scores against, for example "en" or
            "es-MX". Must match `^[a-z]{2,3}(-[A-Z]{2})?$`.
        region: Routing region. "global" unless you have a reason.
        optimize_for: Objective the ranking optimises. One of "balanced",
            "accuracy", "latency", "cost". `None` leaves the account default.
        stt: Provider allowlist for speech-to-text. A single entry pins that
            provider.
        llm: Provider allowlist for the LLM stage.
        tts: Provider allowlist for text-to-speech.
        s2s: Provider allowlist for speech-to-speech.
        extra_intent: Escape hatch merged into the intent object. Use when the
            gateway grows a field this class has not caught up with.

    Example::

        policy = SpekoPolicy(language="es-MX", optimize_for="latency")
        tts = SpekoTTSService(api_key=..., policy=policy)
    """

    language: str = "en"
    region: str = "global"
    optimize_for: OptimizeFor | None = None
    stt: tuple[str, ...] | None = None
    llm: tuple[str, ...] | None = None
    tts: tuple[str, ...] | None = None
    s2s: tuple[str, ...] | None = None
    extra_intent: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate and normalise the policy at construction time."""
        if not _LANGUAGE_RE.match(self.language):
            raise ValueError(
                f"SpekoPolicy(language={self.language!r}) is not a BCP-47 tag the router "
                'accepts. Use a form like "en", "es-MX" or "nb-NO".'
            )
        if not self.region:
            raise ValueError('SpekoPolicy(region=...) must be a non-empty string, e.g. "global".')
        if self.optimize_for is not None and self.optimize_for not in _OPTIMIZE_FOR:
            raise ValueError(
                f"SpekoPolicy(optimize_for={self.optimize_for!r}) is not supported. "
                f"Choose one of {sorted(_OPTIMIZE_FOR)}."
            )
        # Normalise the allowlists to tuples so the dataclass stays hashable and
        # a caller passing a list does not end up with an unhashable policy.
        for name in ("stt", "llm", "tts", "s2s"):
            object.__setattr__(self, name, _frozen_list(getattr(self, name)))

    def intent(self) -> dict[str, Any]:
        """Build the intent object sent as `X-Speko-Intent` or `body.intent`."""
        payload: dict[str, Any] = {"language": self.language, "region": self.region}
        if self.optimize_for is not None:
            payload["optimizeFor"] = self.optimize_for
        payload.update(dict(self.extra_intent))
        return payload

    def constraints(self, *, stage: Stage | None = None) -> dict[str, Any] | None:
        """Build the constraints object, or `None` when nothing is constrained.

        Args:
            stage: When given, only that stage's allowlist is sent. Each service
                narrows to its own stage so a `tts` pin on a shared policy does
                not travel on a speech-to-text request.
        """
        stages: Sequence[Stage] = (stage,) if stage else ("stt", "llm", "tts", "s2s")
        allowed = {s: list(getattr(self, s)) for s in stages if getattr(self, s)}
        if not allowed:
            return None
        return {"allowedProviders": allowed}

    def with_language(self, language: str) -> SpekoPolicy:
        """Return a copy of this policy for a different language."""
        return replace(self, language=language)


def coerce_policy(value: SpekoPolicy | Mapping[str, Any] | None) -> SpekoPolicy:
    """Accept a policy, a plain mapping, or nothing, and return a policy.

    The mapping form exists so a policy can come straight out of JSON or a
    config file without importing this module.

    Raises:
        TypeError: If `value` is neither a `SpekoPolicy`, a mapping, nor `None`.
    """
    if value is None:
        return SpekoPolicy()
    if isinstance(value, SpekoPolicy):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        # Tolerate the wire spelling as well as the Python one.
        if "optimizeFor" in data and "optimize_for" not in data:
            data["optimize_for"] = data.pop("optimizeFor")
        allowed = data.pop("allowedProviders", None)
        if isinstance(allowed, Mapping):
            for stage in ("stt", "llm", "tts", "s2s"):
                if stage in allowed and stage not in data:
                    data[stage] = allowed[stage]
        return SpekoPolicy(**data)
    raise TypeError(
        f"policy= expects a SpekoPolicy, a mapping or None, got {type(value).__name__}."
    )
