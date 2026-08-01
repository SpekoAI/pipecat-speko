#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Request-level routing policy with 0.1 compatibility.

The current router accepts optional ``X-Speko-*`` request headers. API keys
carry the default policy, so :meth:`SpekoPolicy.headers` emits only effective
overrides. The 0.1 intent and per-stage constraint builders remain available
so an upgrade does not turn a valid configuration into a constructor error.
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from .common import (
    _dataclass_pickle_state_parts,
    _pickle_state_parts,
    _restore_pickle_state_parts,
)

__all__ = [
    "Objective",
    "OptimizeFor",
    "SpekoPolicy",
    "Stage",
    "coerce_policy",
]

Objective = Literal["balanced", "quality", "latency", "cost"]
OptimizeFor = Literal["balanced", "accuracy", "latency", "cost"]
Stage = Literal["stt", "llm", "tts", "s2s"]

_OBJECTIVES: frozenset[str] = frozenset({"balanced", "quality", "latency", "cost"})
_OPTIMIZE_FOR: frozenset[str] = frozenset({"balanced", "accuracy", "latency", "cost"})
_STAGES: tuple[Stage, ...] = ("stt", "llm", "tts", "s2s")

# Mirrors `router-core/src/gateway/proxy.rs`: 1-35 ASCII alphanumerics or `-`.
_LANGUAGE_RE = re.compile(r"^[A-Za-z0-9-]{1,35}$")


class _DefaultLanguage(str):
    """String sentinel whose repr preserves the historical ``'en'`` default."""


class _DefaultExtraIntent:
    """Sentinel whose repr matches a dataclass default factory."""

    def __repr__(self) -> str:
        return "<factory>"


_DEFAULT_LANGUAGE = _DefaultLanguage("en")
_DEFAULT_EXTRA_INTENT = _DefaultExtraIntent()

_POLICY_FIELDS = (
    "language",
    "region",
    "optimize_for",
    "stt",
    "llm",
    "tts",
    "s2s",
    "extra_intent",
    "objective",
    "allow",
    "deny",
    "max_price",
    "language_explicit",
)
_LEGACY_POLICY_FIELDS = _POLICY_FIELDS[:8]


def _legacy_list(value: Iterable[str] | None) -> tuple[str, ...] | None:
    """Apply the exact 0.1 empty-list normalization."""
    if value is None:
        return None
    items = tuple(str(item) for item in value)
    return items or None


def _route_list(value: str | Iterable[str] | None, *, field_name: str) -> tuple[str, ...]:
    """Validate values that will be joined into a comma-separated header.

    Provider display names may contain spaces. Commas would create an extra
    candidate, colons delimit the optional model, and controls/non-ASCII bytes
    cannot be represented safely in the HTTP header.
    """
    if value is None:
        return ()
    # ``str`` is iterable, but a scalar provider/model value is one route, not
    # a sequence of one-character routes. Accepting it as an iterable could
    # silently turn ``deny="deepgram"`` into an ineffective character list.
    items = (value,) if isinstance(value, str) else tuple(str(item) for item in value)
    for item in items:
        if (
            not item
            or item != item.strip()
            or "," in item
            or any(ord(character) < 0x20 or ord(character) > 0x7E for character in item)
        ):
            raise ValueError(
                f"SpekoPolicy({field_name}=...) entries must be safe ASCII "
                f"`provider` or `provider:model` values, got {item!r}."
            )
        provider, separator, model = item.partition(":")
        if (
            not provider
            or provider != provider.strip()
            or (separator and (not model or model != model.strip() or ":" in model))
        ):
            raise ValueError(
                f"SpekoPolicy({field_name}=...) entries must be `provider` or "
                f"`provider:model`, got {item!r}."
            )
    return items


def _deprecated(message: str) -> None:
    warnings.warn(message, DeprecationWarning, stacklevel=3)


def _legacy_objective(value: OptimizeFor) -> Objective:
    return "quality" if value == "accuracy" else value


def _legacy_intent_objective(value: Objective) -> OptimizeFor:
    return "accuracy" if value == "quality" else value


@dataclass(frozen=True, init=False, eq=False)
class SpekoPolicy:
    """Routing policy accepted by all Speko Pipecat services.

    The first eight fields intentionally retain the 0.1.1 positional order.
    New request-header fields are appended so old positional construction
    continues to bind to the same values.

    ``optimize_for`` and the stage-specific allowlists are deprecated aliases.
    They remain serializable through :meth:`intent` and :meth:`constraints`.
    For the current router, ``optimize_for=\"accuracy\"`` maps to the
    ``quality`` objective and :meth:`headers` can select a legacy allowlist with
    ``stage=``.
    """

    # 0.1.1 public constructor order. Do not reorder these fields.
    language: str = "en"
    region: str = "global"
    optimize_for: OptimizeFor | None = None
    stt: tuple[str, ...] | None = None
    llm: tuple[str, ...] | None = None
    tts: tuple[str, ...] | None = None
    s2s: tuple[str, ...] | None = None
    extra_intent: Mapping[str, Any] = field(default_factory=dict)

    # Current request-header controls. Append future fields after these.
    objective: Objective | None = None
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    max_price: float | None = None

    # Serialized provenance for the wire-significant distinction between the
    # historical implicit ``language="en"`` default and an explicit English
    # override. ``init=False`` keeps dataclasses.replace() able to infer a
    # newly supplied language, while the custom initializer accepts the field
    # when reconstructing an asdict()/JSON mapping.
    language_explicit: bool = field(default=False, init=False, repr=False)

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

    def __init__(
        self,
        language: str = _DEFAULT_LANGUAGE,
        region: str = "global",
        optimize_for: OptimizeFor | None = None,
        stt: Iterable[str] | None = None,
        llm: Iterable[str] | None = None,
        tts: Iterable[str] | None = None,
        s2s: Iterable[str] | None = None,
        extra_intent: Mapping[str, Any] = _DEFAULT_EXTRA_INTENT,  # type: ignore[assignment]
        objective: Objective | None = None,
        allow: str | Iterable[str] | None = (),
        deny: str | Iterable[str] | None = (),
        max_price: float | None = None,
        language_explicit: bool | None = None,
    ) -> None:
        """Initialize while distinguishing implicit from explicit English."""
        if language_explicit is not None and not isinstance(language_explicit, bool):
            raise TypeError("SpekoPolicy(language_explicit=...) must be a boolean.")
        explicit = (
            not isinstance(language, _DefaultLanguage)
            if language_explicit is None
            else language_explicit
        )
        if not explicit and str(language) != "en":
            raise ValueError(
                "SpekoPolicy(language_explicit=False) is valid only for the "
                "implicit English default."
            )

        # Keep the private str subclass in memory for dataclasses.replace().
        # The appended boolean field preserves the same distinction through
        # asdict(), JSON, and plain configuration mappings.
        object.__setattr__(self, "language", str(language) if explicit else _DEFAULT_LANGUAGE)
        object.__setattr__(self, "language_explicit", explicit)
        object.__setattr__(self, "region", region)
        object.__setattr__(self, "optimize_for", optimize_for)
        object.__setattr__(self, "stt", stt)
        object.__setattr__(self, "llm", llm)
        object.__setattr__(self, "tts", tts)
        object.__setattr__(self, "s2s", s2s)
        object.__setattr__(
            self,
            "extra_intent",
            {} if extra_intent is _DEFAULT_EXTRA_INTENT else extra_intent,
        )
        object.__setattr__(self, "objective", objective)
        object.__setattr__(self, "allow", allow)
        object.__setattr__(self, "deny", deny)
        object.__setattr__(self, "max_price", max_price)
        self.__post_init__()

    def __post_init__(self) -> None:
        """Validate and normalize the policy at construction time."""
        if not isinstance(self.language, str) or not _LANGUAGE_RE.fullmatch(self.language):
            raise ValueError(
                f"SpekoPolicy(language={self.language!r}) is not a BCP-47 tag the "
                "router accepts (1-35 ASCII letters, digits, or hyphens)."
            )
        if not isinstance(self.region, str) or not self.region:
            raise ValueError('SpekoPolicy(region=...) must be a non-empty string, e.g. "global".')
        if self.optimize_for is not None and self.optimize_for not in _OPTIMIZE_FOR:
            raise ValueError(
                f"SpekoPolicy(optimize_for={self.optimize_for!r}) is not supported. "
                f"Choose one of {sorted(_OPTIMIZE_FOR)}."
            )
        if self.objective is not None and self.objective not in _OBJECTIVES:
            raise ValueError(
                f"SpekoPolicy(objective={self.objective!r}) is not supported. "
                f"Choose one of {sorted(_OBJECTIVES)}."
            )
        if (
            self.optimize_for is not None
            and self.objective is not None
            and _legacy_objective(self.optimize_for) != self.objective
        ):
            raise ValueError(
                "SpekoPolicy optimize_for and objective select different routing objectives."
            )
        if not isinstance(self.extra_intent, Mapping):
            raise TypeError("SpekoPolicy(extra_intent=...) must be a mapping.")
        if self.max_price is not None and (
            isinstance(self.max_price, bool)
            or not isinstance(self.max_price, (int, float))
            or not math.isfinite(self.max_price)
            or self.max_price < 0
        ):
            raise ValueError("SpekoPolicy(max_price=...) must be finite and non-negative.")

        for name in _STAGES:
            object.__setattr__(self, name, _legacy_list(getattr(self, name)))
        object.__setattr__(self, "allow", _route_list(self.allow, field_name="allow"))
        object.__setattr__(self, "deny", _route_list(self.deny, field_name="deny"))

        if self.region != "global":
            _deprecated(
                "SpekoPolicy.region is retained for 0.1 intent serialization but the "
                "current request-header router has no region override."
            )
        if self.optimize_for is not None:
            _deprecated(
                "SpekoPolicy.optimize_for is deprecated; use objective instead "
                '("accuracy" maps to "quality").'
            )
        if any(getattr(self, stage) for stage in _STAGES):
            _deprecated(
                "SpekoPolicy stage allowlists are deprecated; use allow for current "
                "request headers. They remain available through constraints() and "
                "headers(stage=...)."
            )
        if self.extra_intent:
            _deprecated(
                "SpekoPolicy.extra_intent is retained for 0.1 intent serialization "
                "but has no generic current-header equivalent."
            )

    def __setstate__(self, state: object) -> None:
        """Migrate frozen 0.1 policy pickles into the current wire semantics.

        The 0.1 policy always carried its ``language`` value, including the
        default English value. Historical pickle states predate
        ``language_explicit`` and must therefore restore that language as an
        explicit current override rather than silently falling back to the API
        key policy.
        """
        if isinstance(state, list) and type(self) is SpekoPolicy:
            raise TypeError(
                "Unsupported SpekoPolicy positional pickle state on the base class."
            )
        if isinstance(state, list):
            (
                dictionary_state,
                slot_state,
                historical_positional,
            ) = _dataclass_pickle_state_parts(
                self,
                state,
                owner="SpekoPolicy",
                base_type=SpekoPolicy,
                current_base_fields=_POLICY_FIELDS,
                legacy_base_fields=_LEGACY_POLICY_FIELDS,
            )
        else:
            dictionary_state, slot_state = _pickle_state_parts(
                state,
                owner="SpekoPolicy",
            )
            historical_positional = False
        _restore_pickle_state_parts(
            self,
            dictionary_state,
            slot_state,
            owner="SpekoPolicy",
        )

        def value(name: str, default: Any = None) -> Any:
            return slot_state.get(name, dictionary_state.get(name, default))

        complete_current_state = all(
            name in slot_state or name in dictionary_state
            for name in _POLICY_FIELDS[8:]
        )
        historical = historical_positional or not complete_current_state
        language = value("language", _DEFAULT_LANGUAGE)
        language_explicit = (
            True
            if historical
            else value("language_explicit", False)
        )
        if language_explicit is not None and not isinstance(language_explicit, bool):
            raise TypeError("SpekoPolicy(language_explicit=...) must be a boolean.")
        explicit = (
            not isinstance(language, _DefaultLanguage)
            if language_explicit is None
            else language_explicit
        )
        if not explicit and str(language) != "en":
            raise ValueError(
                "SpekoPolicy(language_explicit=False) is valid only for the "
                "implicit English default."
            )

        # Restore raw base and subclass fields before validation. Calling the
        # public initializer here would dynamically dispatch a subclass
        # ``__post_init__`` while its required slots were still absent.
        object.__setattr__(
            self,
            "language",
            str(language) if explicit else _DEFAULT_LANGUAGE,
        )
        object.__setattr__(self, "language_explicit", explicit)
        object.__setattr__(self, "region", value("region", "global"))
        object.__setattr__(self, "optimize_for", value("optimize_for"))
        object.__setattr__(self, "stt", value("stt"))
        object.__setattr__(self, "llm", value("llm"))
        object.__setattr__(self, "tts", value("tts"))
        object.__setattr__(self, "s2s", value("s2s"))
        object.__setattr__(
            self,
            "extra_intent",
            value("extra_intent", {}),
        )
        object.__setattr__(self, "objective", value("objective"))
        object.__setattr__(self, "allow", value("allow", ()))
        object.__setattr__(self, "deny", value("deny", ()))
        object.__setattr__(self, "max_price", value("max_price"))

        # The complete subclass state is already restored. Validate only the
        # base invariants so unpickling does not add application post-init side
        # effects that the released default pickle behavior never invoked.
        SpekoPolicy.__post_init__(self)

    def _comparison_key(self) -> tuple[Any, ...]:
        """Dataclass values plus the wire-significant language explicitness."""
        return (
            self.language,
            self.language_explicit,
            self.region,
            self.optimize_for,
            self.stt,
            self.llm,
            self.tts,
            self.s2s,
            self.extra_intent,
            self.objective,
            self.allow,
            self.deny,
            self.max_price,
        )

    def __eq__(self, other: object) -> bool:
        """Compare every public field and whether English was explicit."""
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, SpekoPolicy)
        return self._comparison_key() == other._comparison_key()

    def __hash__(self) -> int:
        """Match the frozen dataclass hash contract for hashable field values."""
        return hash(self._comparison_key())

    def intent(self) -> dict[str, Any]:
        """Build the 0.1 intent object without changing its schema."""
        payload: dict[str, Any] = {"language": self.language, "region": self.region}
        objective = self.optimize_for
        if objective is None and self.objective is not None:
            objective = _legacy_intent_objective(self.objective)
        if objective is not None:
            payload["optimizeFor"] = objective
        payload.update(dict(self.extra_intent))
        return payload

    @property
    def language_override(self) -> str | None:
        """Language to send to the current router, or ``None`` for key policy.

        ``language`` itself retains the 0.1 default value ``"en"``. Services
        must use this property when deciding whether to put a language on the
        current request wire.
        """
        return self.language if self.language_explicit else None

    def constraints(self, *, stage: Stage | None = None) -> dict[str, Any] | None:
        """Build the 0.1 per-stage ``allowedProviders`` object."""
        if stage is not None and stage not in _STAGES:
            raise ValueError(f"Unknown Speko routing stage: {stage!r}.")
        stages: Sequence[Stage] = (stage,) if stage else _STAGES
        allowed = {name: list(getattr(self, name)) for name in stages if getattr(self, name)}
        return {"allowedProviders": allowed} if allowed else None

    def headers(
        self,
        *,
        stage: Stage | None = None,
        include_allow: bool = True,
    ) -> dict[str, str]:
        """Return current router headers for effective request overrides.

        ``stage`` translates the matching 0.1 allowlist. Without it, a single
        unambiguous legacy list is translated; differing per-stage lists are
        retained only by :meth:`constraints` rather than sent to the wrong
        service. Transports whose endpoint cannot honor ``X-Speko-Allow`` set
        ``include_allow=False`` so an ignored legacy value is never re-parsed
        under the newer comma-separated header grammar.
        """
        if stage is not None and stage not in _STAGES:
            raise ValueError(f"Unknown Speko routing stage: {stage!r}.")

        headers: dict[str, str] = {}
        objective = self.objective
        if objective is None and self.optimize_for is not None:
            objective = _legacy_objective(self.optimize_for)
        if objective is not None:
            headers["X-Speko-Objective"] = objective

        if self.language_override is not None:
            headers["X-Speko-Language"] = self.language_override

        if include_allow:
            effective_allow = self.allow
            if not effective_allow and stage is not None:
                effective_allow = getattr(self, stage) or ()
            elif not effective_allow and stage is None:
                legacy_lists = {
                    getattr(self, name) for name in _STAGES if getattr(self, name)
                }
                if len(legacy_lists) == 1:
                    effective_allow = next(iter(legacy_lists)) or ()
                elif len(legacy_lists) > 1:
                    _deprecated(
                        "Differing legacy stage allowlists require headers(stage=...); "
                        "no X-Speko-Allow header was emitted without a stage."
                    )
            if effective_allow:
                # Legacy constraint lists were JSON values, but translating one
                # to CSV must apply the current delimiter and header-safety
                # checks. Ignored transports skip this branch entirely.
                effective_allow = _route_list(
                    effective_allow,
                    field_name=stage if not self.allow and stage is not None else "allow",
                )
                headers["X-Speko-Allow"] = ",".join(effective_allow)
        if self.deny:
            headers["X-Speko-Deny"] = ",".join(self.deny)
        if self.max_price is not None:
            headers["X-Speko-Max-Price"] = str(self.max_price)
        return headers

    def with_language(self, language: str) -> SpekoPolicy:
        """Return a copy of this policy for a different language."""
        return replace(self, language=language)


def coerce_policy(value: SpekoPolicy | Mapping[str, Any] | None) -> SpekoPolicy:
    """Accept a policy, a plain mapping, or nothing, and return a policy.

    Mapping input retains the 0.1 aliases ``optimizeFor`` and
    ``allowedProviders``. Direct stage keys take precedence over the nested
    ``allowedProviders`` values, matching 0.1.1.
    """
    if value is None:
        return SpekoPolicy()
    if isinstance(value, SpekoPolicy):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        wire_objective = data.pop("optimizeFor", None)
        if wire_objective is not None:
            if "optimize_for" in data and data["optimize_for"] != wire_objective:
                raise ValueError("policy optimize_for and optimizeFor values disagree.")
            data.setdefault("optimize_for", wire_objective)

        allowed = data.pop("allowedProviders", None)
        if isinstance(allowed, Mapping):
            for stage in _STAGES:
                if stage in allowed and stage not in data:
                    data[stage] = allowed[stage]
        return SpekoPolicy(**data)
    raise TypeError(
        f"policy= expects a SpekoPolicy, a mapping or None, got {type(value).__name__}."
    )
