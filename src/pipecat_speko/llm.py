#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko LLM service for Pipecat.

Speaks the OpenAI chat-completions streaming wire format against Speko's
`/v1/chat/completions` router endpoint.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, ClassVar

import aiohttp
from loguru import logger
from pipecat.adapters.services.open_ai_adapter import OpenAILLMAdapter, is_given
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    FunctionCallFromLLM,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    StartFrame,
)
from pipecat.metrics.metrics import LLMTokenUsage
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import NOT_GIVEN, LLMSettings, _NotGiven, assert_given
from pipecat.utils.tracing.service_decorators import traced_llm

from .common import (
    USER_AGENT,
    RouteInfo,
    parse_route_headers,
    resolve_base_url,
    service_url,
)
from .policy import SpekoPolicy, coerce_policy

__all__ = ["SilentLLMError", "SpekoLLMService", "SpekoLLMSettings"]

_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_DEVELOPER_ROLE_PROVIDER_PREFIXES = ("openai:",)
_DEFAULT_STREAM_IDLE_TIMEOUT_S = 30.0
_DEFAULT_COMPLETION_TIMEOUT_S = 300.0
_MAX_NONSTREAM_RESPONSE_BYTES = 1024 * 1024
_MAX_SSE_LINE_BYTES = 1024 * 1024
_MAX_TOOL_CALLS = 32
_MAX_TOOL_CALL_ID_BYTES = 256
_MAX_TOOL_NAME_BYTES = 64
_MAX_TOOL_ARGUMENT_BYTES = 64 * 1024
_MAX_TOOL_OUTPUT_BYTES = 256 * 1024
_MAX_TOOL_FRAGMENTS = 4096
_MAX_STREAM_ERROR_DETAIL_CHARS = 500
_CONTENT_FILTER_ERROR_CODES = {
    "content_filter",
    "content_filtered",
    "content_policy_violation",
    "safety_filter",
}


def _reject_json_constant(value: str) -> None:
    """Reject JavaScript constants that RFC 8259 JSON does not permit."""
    raise ValueError(f"non-finite JSON constant {value}")


def _parse_finite_json_float(value: str) -> float:
    """Parse a JSON float without allowing exponent overflow to infinity."""
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number {value}")
    return parsed


class SilentLLMError(Exception):
    """A completion produced no meaningful text or tool output."""


class _ContentFilterError(RuntimeError):
    """The upstream terminally rejected a completion for safety reasons."""


class _ReceiveDeadlineElapsed(Exception):
    """A plugin-owned upstream receive budget elapsed."""


@dataclass
class _ToolCallBuffer:
    """Bounded fragments for one streamed function call."""

    call_id: str = ""
    name_parts: list[str] = field(default_factory=list)
    argument_parts: list[str] = field(default_factory=list)
    name_bytes: int = 0
    argument_bytes: int = 0


def _consume_future(future: asyncio.Future[Any]) -> None:
    """Retrieve a detached future result so asyncio does not report it later."""
    try:
        future.result()
    except BaseException:
        return


def _decode_error_body(response: aiohttp.ClientResponse, body: bytes) -> str:
    """Decode error detail without trusting a provider-declared codec name."""
    try:
        encoding = response.charset or "utf-8"
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


async def _cancel_receive_task(task: asyncio.Future[Any]) -> None:
    """Cancel one request-local receive without waiting on hostile awaitables."""
    if task.done():
        _consume_future(task)
        return
    task.add_done_callback(_consume_future)
    task.cancel()
    await asyncio.sleep(0)


async def _await_receive(awaitable: Awaitable[Any], timeout: float) -> Any:
    """Await I/O with an identifiable plugin deadline.

    ``asyncio.wait_for`` turns both its own expiry and an underlying
    ``TimeoutError`` into the same exception. Keeping an explicit task lets the
    caller label only an actual plugin-budget expiry as such.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except BaseException:
        await _cancel_receive_task(task)
        raise
    if task not in done:
        await _cancel_receive_task(task)
        raise _ReceiveDeadlineElapsed
    return task.result()


class _CompletionResponseGuard:
    """Own a response until it is handed to the completion consumer."""

    def __init__(
        self,
        raise_policy: bool
        | Callable[[aiohttp.ClientResponse], Awaitable[None]]
        | None,
    ) -> None:
        self._raise_policy = raise_policy
        self._response: aiohttp.ClientResponse | None = None
        self._discarded = False
        self._handed_off = False
        self.ready = asyncio.Event()

    async def capture(self, response: aiohttp.ClientResponse) -> None:
        """Capture after headers and before aiohttp's request-end traces."""
        self._response = response
        if self._discarded:
            response.close()
            raise asyncio.CancelledError

        if callable(self._raise_policy):
            await self._raise_policy(response)
        elif self._raise_policy:
            response.raise_for_status()

        if self._discarded:
            response.close()
            raise asyncio.CancelledError
        self.ready.set()

    def hand_off(
        self, response: aiohttp.ClientResponse | None = None
    ) -> aiohttp.ClientResponse:
        """Transfer response ownership to the caller."""
        selected = response or self._response
        if selected is None:
            raise RuntimeError("completion response capture finished without a response")
        self._handed_off = True
        return selected

    def _finish_task(self, task: asyncio.Future[aiohttp.ClientResponse]) -> None:
        try:
            response = task.result()
        except BaseException:
            return
        if not self._handed_off:
            response.close()

    def discard(self, task: asyncio.Future[aiohttp.ClientResponse]) -> None:
        """Close this request's response and cancel acquisition without joining."""
        self._discarded = True
        if self._response is not None:
            self._response.close()
        if task.done():
            self._finish_task(task)
        else:
            task.add_done_callback(self._finish_task)
            task.cancel()


class _CompletionResponseLease:
    """Proxy a response and retire its still-running aiohttp request task."""

    def __init__(
        self,
        response: aiohttp.ClientResponse,
        guard: _CompletionResponseGuard,
        request_task: asyncio.Future[aiohttp.ClientResponse],
    ) -> None:
        self._response = response
        self._guard = guard
        self._request_task = request_task
        self._released = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)

    async def __aenter__(self) -> _CompletionResponseLease:
        await self._response.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc, traceback) -> None:
        try:
            await self._response.__aexit__(exc_type, exc, traceback)
        finally:
            self._release()
            # Deliver cancellation to request-end traces without joining a
            # caller callback that chooses to suppress it.
            await asyncio.sleep(0)

    def _release(self) -> None:
        if self._released:
            return
        self._released = True
        self._guard.discard(self._request_task)

    def close(self) -> None:
        """Close the response and detach any unfinished request-end trace."""
        self._response.close()
        self._release()


def _utf8_size(value: str) -> int:
    """Return a bounded-material size even for decoded lone surrogates."""
    return len(value.encode("utf-8", errors="surrogatepass"))


def _supports_developer_role(model: Any) -> bool:
    """Use developer messages only for an explicitly compatible provider.

    The router can send auto, alias, and unqualified model ids to providers
    whose OpenAI-compatible APIs reject the newer developer role. Unknown ids
    therefore use the portable user role. Only an explicitly OpenAI-qualified
    id is allowed to retain developer messages.
    """
    if not isinstance(model, str):
        return False
    normalized = model.strip().lower()
    return normalized.startswith(_DEVELOPER_ROLE_PROVIDER_PREFIXES)


def _is_content_filter_error(error: Any) -> bool:
    """Recognize explicit provider safety codes without parsing prose."""
    if not isinstance(error, Mapping):
        return False
    for field_name in ("code", "type"):
        value = error.get(field_name)
        if isinstance(value, str):
            normalized = re.sub(r"[\s-]+", "_", value.strip().lower())
            if normalized in _CONTENT_FILTER_ERROR_CODES:
                return True
    return False


def _has_content_filter_signal(payload: Mapping[str, Any]) -> bool:
    """Whether the consumed first choice terminally reports a safety block.

    Inspect this before a generic top-level error. Providers may populate both
    envelopes, and safety must retain fatal precedence even when the first
    choice carries only an error code rather than ``finish_reason``.
    """
    choices = payload.get("choices")
    if not (
        isinstance(choices, list)
        and choices
        and isinstance(choices[0], Mapping)
    ):
        return False
    choice = choices[0]
    return choice.get("finish_reason") == "content_filter" or _is_content_filter_error(
        choice.get("error")
    )


@dataclass
class SpekoLLMSettings(LLMSettings):
    """Runtime-updatable settings for :class:`SpekoLLMService`.

    Parameters:
        model: Model id from ``GET /v1/models`` to pin, e.g.
            ``openai:gpt-4.1-mini``. "auto" (the default) leaves the choice
            to the router.
    """

    extra_body: dict[str, Any] | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)

    _aliases: ClassVar[dict[str, str]] = {}


class SpekoLLMService(LLMService[OpenAILLMAdapter]):
    """Chat completions routed by Speko.

    Emits the mandated frame sequence: `LLMFullResponseStartFrame`, then one
    `LLMTextFrame` per token, then `LLMFullResponseEndFrame` - the end frame in
    a `finally`, so a mid-stream failure still closes the turn instead of
    wedging the aggregator.

    Example::

        llm = SpekoLLMService(
            api_key=os.environ["SPEKO_API_KEY"],
            policy=SpekoPolicy(language="en"),
            settings=SpekoLLMService.Settings(model="auto"),
        )
    """

    Settings = SpekoLLMSettings
    _settings: SpekoLLMSettings

    adapter_class = OpenAILLMAdapter

    def __init__(
        self,
        *,
        api_key: str,
        policy: SpekoPolicy | Mapping[str, Any] | None = None,
        base_url: str | None = None,
        first_token_timeout_s: float | None = None,
        stream_idle_timeout_s: float = _DEFAULT_STREAM_IDLE_TIMEOUT_S,
        completion_timeout_s: float = _DEFAULT_COMPLETION_TIMEOUT_S,
        session_id: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: SpekoLLMSettings | None = None,
        **kwargs,
    ):
        """Initialize the Speko LLM service.

        Args:
            api_key: Speko API key.
            policy: Optional request-header overrides. With `None`, the API
                key's console-configured policy is used unchanged.
            base_url: Versioned API base. Defaults to `SPEKO_BASE_URL`, then
                `https://api.speko.ai/v1`.
            first_token_timeout_s: Seconds from request start to wait for the
                first meaningful text or tool-call fragment. Response headers
                and metadata-only SSE events remain inside this deadline. The
                base class turns a timeout into an `ErrorFrame`. `None` (the
                default) disables the deadline, but an empty completed stream
                is still an error.
            stream_idle_timeout_s: Maximum seconds without meaningful output
                from the upstream after a stream has begun producing it. This
                independent, sliding liveness bound defaults to 30 seconds and
                cannot be disabled.
            completion_timeout_s: Absolute upstream-receive budget through the
                clean DONE marker. This defaults to 300 seconds and prevents a
                slow but non-idle stream from keeping a turn open indefinitely.
                Local frame delivery, metrics, validation, and function
                handlers do not consume the budget.
            session_id: Optional `X-Session-Id` header value.
            aiohttp_session: Reuse an existing session. When omitted the service
                owns one, opened on `StartFrame` and closed at cleanup.
            settings: Runtime-updatable settings.
            **kwargs: Passed to
                :class:`~pipecat.services.llm_service.LLMService`.
        """
        # Store mode needs every field populated; the caller's object is a
        # sparse delta merged over it.
        default_settings = SpekoLLMSettings(
            model="auto",
            system_instruction=None,
            temperature=None,
            max_tokens=None,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=False,
            user_turn_completion_config=None,
            extra_body=None,
            extra={},
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        self._api_key = api_key
        self._policy = coerce_policy(policy)
        self._base_url = resolve_base_url(base_url)
        if first_token_timeout_s is not None and (
            isinstance(first_token_timeout_s, bool)
            or not isinstance(first_token_timeout_s, (int, float))
            or not math.isfinite(first_token_timeout_s)
            or first_token_timeout_s <= 0
        ):
            raise ValueError("first_token_timeout_s must be positive and finite, or None.")
        if (
            isinstance(stream_idle_timeout_s, bool)
            or not isinstance(stream_idle_timeout_s, (int, float))
            or not math.isfinite(stream_idle_timeout_s)
            or stream_idle_timeout_s <= 0
        ):
            raise ValueError("stream_idle_timeout_s must be positive and finite.")
        if (
            isinstance(completion_timeout_s, bool)
            or not isinstance(completion_timeout_s, (int, float))
            or not math.isfinite(completion_timeout_s)
            or completion_timeout_s <= 0
        ):
            raise ValueError("completion_timeout_s must be positive and finite.")
        self._first_token_timeout_s = first_token_timeout_s
        self._stream_idle_timeout_s = float(stream_idle_timeout_s)
        self._completion_timeout_s = float(completion_timeout_s)
        self._session_id = session_id
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None
        self._route: RouteInfo | None = None
        # Preserve the 0.1 one-argument override contract while allowing
        # concurrent one-shot inference calls to carry independent system
        # instructions without mutating service settings.
        self._completion_system_instruction: ContextVar[
            str | None | _NotGiven
        ] = ContextVar("speko_completion_system_instruction", default=NOT_GIVEN)

    def can_generate_metrics(self) -> bool:
        """Whether this service reports TTFB, processing and token metrics.

        Returns:
            True.
        """
        return True

    @property
    def policy(self) -> SpekoPolicy:
        """The routing policy this service sends with every completion."""
        return self._policy

    @property
    def route(self) -> RouteInfo | None:
        """Routing telemetry for the most recent completion, or `None` yet."""
        return self._route

    async def start(self, frame: StartFrame):
        """Open the HTTP session, if this service owns one."""
        await super().start(frame)
        if self._owns_session and self._session is None:
            self._session = aiohttp.ClientSession()

    async def stop(self, frame: EndFrame):
        """Close the owned HTTP session on a graceful end."""
        await super().stop(frame)
        await self._close_session()

    async def cancel(self, frame: CancelFrame):
        """Close the owned HTTP session on cancellation."""
        await super().cancel(frame)
        await self._close_session()

    async def cleanup(self):
        """Close the owned HTTP session at teardown."""
        await super().cleanup()
        await self._close_session()

    async def _close_session(self):
        if self._owns_session and self._session is not None:
            await self._session.close()
            self._session = None

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            **self._policy.headers(stage="llm"),
        }
        if self._session_id:
            headers["X-Session-Id"] = self._session_id
        return headers

    def build_completion_params(self, context) -> dict[str, Any]:
        """Build the JSON body for one streaming completion.

        Uses Pipecat's own `OpenAILLMAdapter` to turn the universal
        :class:`~pipecat.processors.aggregators.llm_context.LLMContext` into
        messages, tools and a tool choice. Speko routing overrides travel in
        HTTP headers, not in the OpenAI request body. Override this method to
        add provider-specific fields.

        Args:
            context: The LLM context for this turn.

        Returns:
            A JSON-serialisable request body.
        """
        adapter = self.get_llm_adapter()
        system_instruction = self._completion_system_instruction.get()
        if isinstance(system_instruction, _NotGiven):
            system_instruction = assert_given(self._settings.system_instruction)
        from_context = adapter.get_llm_invocation_params(
            context,
            system_instruction=system_instruction,
            # Pipecat 1.6's adapter performs this conversion in place on the
            # caller's message dictionaries. Copy below instead so a Speko
            # request never mutates a reusable LLMContext.
            convert_developer_to_user=False,
        )

        messages = [dict(message) for message in from_context["messages"]]
        model = self._settings.model or "auto"

        params: dict[str, Any] = {
            "model": model,
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": messages,
        }

        # The adapter returns openai's NOT_GIVEN sentinel when a field is unset;
        # that object is not JSON-serialisable, so it must not reach the body.
        if is_given(from_context["tools"]):
            params["tools"] = from_context["tools"]
        if is_given(from_context["tool_choice"]):
            params["tool_choice"] = from_context["tool_choice"]

        for name in (
            "temperature",
            "top_p",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "seed",
        ):
            value = getattr(self._settings, name, NOT_GIVEN)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                params[name] = value

        extra_body = self._settings.extra_body
        if isinstance(extra_body, dict):
            params.update(extra_body)
        params.update(self._settings.extra)

        # Public extra_body/extra overlays may intentionally replace the model.
        # Role compatibility must follow the model that will actually reach the
        # router, not the pre-overlay Settings value. Auto, routed provider
        # aliases, and unknown model ids use the common-denominator user role;
        # only explicitly OpenAI-qualified ids retain developer messages. Work
        # only on copied dictionaries so neither LLMContext nor Settings mutates.
        final_messages = params.get("messages")
        if not isinstance(final_messages, (list, tuple)):
            raise ValueError("completion messages must be a list or tuple of objects")
        normalize_developer = not _supports_developer_role(params.get("model"))
        normalized_messages: list[dict[str, Any]] = []
        for message in final_messages:
            if not isinstance(message, Mapping):
                raise ValueError("each completion message must be an object")
            normalized_message = dict(message)
            if normalize_developer and normalized_message.get("role") == "developer":
                normalized_message["role"] = "user"
            normalized_messages.append(normalized_message)
        params["messages"] = normalized_messages
        return params

    def _build_inference_completion_params(
        self,
        context: LLMContext,
        system_instruction: str | None,
    ) -> dict[str, Any]:
        """Call the public completion hook with its documented signature.

        Existing subclasses override ``build_completion_params(context)`` to
        extend the request body. Keep that hook to one positional argument and
        pass the one-shot instruction through request-local state instead of
        retrying after ``TypeError``. A genuine exception raised inside an
        override therefore propagates unchanged and the hook runs exactly
        once.
        """
        instruction_token = self._completion_system_instruction.set(
            system_instruction
        )
        try:
            return self.build_completion_params(context)
        finally:
            self._completion_system_instruction.reset(instruction_token)

    async def _stream_events(
        self,
        response: aiohttp.ClientResponse,
        deadline: float | None,
        completion_deadline: float,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield SSE events under upstream-receive liveness budgets.

        The budgets cover upstream reads plus SSE decode and protocol
        validation. Work the caller performs after a yielded event, including
        frame delivery, metrics, and tool-delta validation, is deliberately
        outside them.
        """
        produced_output = False
        output_idle_deadline: float | None = None
        saw_done = False
        lines = response.content.__aiter__()

        def enforce_receive_deadlines() -> float:
            now = time.monotonic()
            if now >= completion_deadline:
                raise self._completion_timeout()
            if produced_output:
                assert output_idle_deadline is not None
                if now >= output_idle_deadline:
                    raise SilentLLMError(
                        "stream stalled for more than "
                        f"{self._stream_idle_timeout_s:g}s after model output"
                    )
            elif deadline is not None and now >= deadline:
                raise self._first_output_timeout()
            return now

        while True:
            timeout_kind = "completion"
            read_deadline = completion_deadline
            if produced_output:
                assert output_idle_deadline is not None
                if output_idle_deadline < read_deadline:
                    read_deadline = output_idle_deadline
                    timeout_kind = "idle"
            elif (
                deadline is not None
                and deadline < read_deadline
            ):
                read_deadline = deadline
                timeout_kind = "first_output"

            read_timeout = read_deadline - time.monotonic()
            if read_timeout <= 0:
                if timeout_kind == "completion":
                    raise self._completion_timeout()
                if timeout_kind == "idle":
                    raise SilentLLMError(
                        "stream stalled for more than "
                        f"{self._stream_idle_timeout_s:g}s after model output"
                    )
                raise self._first_output_timeout()

            try:
                raw = await _await_receive(lines.__anext__(), read_timeout)
            except StopAsyncIteration:
                break
            except _ReceiveDeadlineElapsed as exc:
                if timeout_kind == "completion":
                    raise self._completion_timeout() from exc
                if timeout_kind == "idle":
                    raise SilentLLMError(
                        "stream stalled for more than "
                        f"{self._stream_idle_timeout_s:g}s after model output"
                    ) from exc
                raise self._first_output_timeout() from exc

            if len(raw) > _MAX_SSE_LINE_BYTES:
                raise RuntimeError(
                    f"Speko chat stream exceeded the {_MAX_SSE_LINE_BYTES}-byte event limit"
                )
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise RuntimeError("Speko chat stream returned non-UTF-8 data") from exc
            enforce_receive_deadlines()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                saw_done = True
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Speko chat stream returned invalid JSON: {payload[:200]}"
                ) from exc
            if not isinstance(event, Mapping):
                raise RuntimeError("Speko chat stream returned a non-object event")
            enforce_receive_deadlines()
            if _has_content_filter_signal(event):
                raise _ContentFilterError(
                    "Speko chat completion was blocked by the upstream content filter"
                )
            stream_error = event.get("error")
            if _is_content_filter_error(stream_error):
                raise _ContentFilterError(
                    "Speko chat completion was blocked by the upstream content filter"
                )
            if stream_error is not None:
                raise RuntimeError(
                    "Speko chat stream returned an error event: "
                    f"{self._stream_error_detail(stream_error)}"
                )
            event_has_output = self._event_has_output(event)
            # JSON decoding and protocol validation are part of receiving the
            # upstream stream, so enforce the active wall deadline before
            # handing the event to local Pipecat work.
            caller_started_at = enforce_receive_deadlines()
            yield dict(event)
            caller_elapsed = time.monotonic() - caller_started_at
            completion_deadline += caller_elapsed
            if deadline is not None:
                deadline += caller_elapsed
            if output_idle_deadline is not None:
                output_idle_deadline += caller_elapsed
            if event_has_output:
                produced_output = True
                output_idle_deadline = time.monotonic() + self._stream_idle_timeout_s

        if not produced_output:
            raise SilentLLMError("stream ended without text or tool output")
        if not saw_done:
            raise RuntimeError("Speko chat stream ended before the required [DONE] marker")

    @staticmethod
    def _stream_error_detail(error: Any) -> str:
        """Render a bounded diagnostic for a top-level SSE error object."""
        if isinstance(error, Mapping):
            parts = []
            for field_name in ("type", "code", "message"):
                value = error.get(field_name)
                if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    parts.append(f"{field_name}={value}")
            detail = ", ".join(parts) if parts else repr(dict(error))
        else:
            detail = str(error)
        if not detail:
            detail = "unspecified upstream error"
        return detail[:_MAX_STREAM_ERROR_DETAIL_CHARS]

    @staticmethod
    def _event_has_output(event: Mapping[str, Any]) -> bool:
        """Whether an SSE event starts usable text or a tool call."""
        choices = event.get("choices")
        if not isinstance(choices, list):
            return False

        if not choices or not isinstance(choices[0], Mapping):
            return False
        delta = choices[0].get("delta")
        if not isinstance(delta, Mapping):
            return False

        content = delta.get("content")
        if isinstance(content, str) and content.strip():
            return True

        refusal = delta.get("refusal")
        if isinstance(refusal, str) and refusal.strip():
            return True

        tool_calls = delta.get("tool_calls")
        if not isinstance(tool_calls, list):
            return False
        for call in tool_calls:
            if not isinstance(call, Mapping):
                continue
            function = call.get("function")
            if not isinstance(function, Mapping):
                continue
            name = function.get("name")
            arguments = function.get("arguments")
            if (isinstance(name, str) and name.strip()) or (
                isinstance(arguments, str) and arguments.strip()
            ):
                return True
        return False

    def _first_output_timeout(self) -> SilentLLMError:
        return SilentLLMError(
            f"no token within {self._first_token_timeout_s}s of the request"
        )

    def _completion_timeout(self) -> SilentLLMError:
        return SilentLLMError(
            f"completion exceeded the {self._completion_timeout_s:g}s absolute deadline"
        )

    def _prepare_completion_request(
        self,
        session: aiohttp.ClientSession,
        body: Mapping[str, Any],
    ) -> tuple[str, dict[str, str], Any]:
        """Prepare local URL, headers, and JSON before receive clocks start."""
        return (
            service_url(self._base_url, "chat/completions"),
            self._headers(),
            session.json_serialize(body),
        )

    async def _post_completion(
        self,
        session: aiohttp.ClientSession,
        body: Mapping[str, Any],
        deadline: float | None,
        completion_deadline: float,
        *,
        prepared_request: tuple[str, dict[str, str], Any] | None = None,
    ) -> _CompletionResponseLease:
        """Post a completion while keeping response headers inside the deadline."""
        setup_started_at = time.monotonic()
        request_url, request_headers, request_body = (
            prepared_request
            if prepared_request is not None
            else self._prepare_completion_request(session, body)
        )
        setup_elapsed = time.monotonic() - setup_started_at
        if prepared_request is None:
            # Direct internal callers may not prebuild the request. Keep their
            # local URL/header/JSON work out of the upstream receive budget.
            completion_deadline += setup_elapsed
            if deadline is not None:
                deadline += setup_elapsed

        request_deadline = completion_deadline
        timeout_kind = "completion"
        if deadline is not None and deadline < request_deadline:
            request_deadline = deadline
            timeout_kind = "first_output"
        remaining = request_deadline - time.monotonic()
        if remaining <= 0:
            if timeout_kind == "completion":
                raise self._completion_timeout()
            raise self._first_output_timeout()
        guard = _CompletionResponseGuard(session.raise_for_status)
        request_task = asyncio.ensure_future(
            session.post(
                request_url,
                data=request_body,
                headers=request_headers,
                raise_for_status=guard.capture,
                allow_redirects=False,
                # The service owns first-output, idle, and completion budgets.
                # A caller session's wall-clock total would otherwise keep
                # running while local Pipecat callbacks are deliberately paused.
                timeout=aiohttp.ClientTimeout(total=None),
            )
        )
        response_ready_task = asyncio.create_task(guard.ready.wait())
        try:
            done, _ = await asyncio.wait(
                {request_task, response_ready_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            if not response_ready_task.done():
                response_ready_task.add_done_callback(_consume_future)
                response_ready_task.cancel()
            guard.discard(request_task)
            raise

        if response_ready_task in done:
            _consume_future(response_ready_task)
            response = guard.hand_off()
            # Request-end traces are local observers. They must not consume the
            # upstream header budget or prevent use of an already-started
            # response. The lease cancels their request task after the response
            # body has been consumed, so one hung callback cannot accumulate
            # for every completion.
            return _CompletionResponseLease(response, guard, request_task)

        if request_task not in done:
            response_ready_task.add_done_callback(_consume_future)
            response_ready_task.cancel()
            guard.discard(request_task)
            if timeout_kind == "completion":
                raise self._completion_timeout()
            raise self._first_output_timeout()

        if not response_ready_task.done():
            response_ready_task.add_done_callback(_consume_future)
            response_ready_task.cancel()
        try:
            response = request_task.result()
        except BaseException:
            guard.discard(request_task)
            raise
        return _CompletionResponseLease(guard.hand_off(response), guard, request_task)

    async def _read_error_detail(
        self,
        response: aiohttp.ClientResponse,
        deadline: float | None,
        completion_deadline: float,
    ) -> str:
        """Read at most 500 error bytes, under a finite time bound."""
        if deadline is None:
            # With first-output timing disabled, never introduce a new
            # unbounded wait on an error path. Preserve detail only when it is
            # already buffered with the headers.
            try:
                raw = response.content.read_nowait(500)
            except (aiohttp.ClientError, RuntimeError):
                raw = b""
            if not raw:
                return "error body unavailable without waiting"
            return _decode_error_body(response, raw)

        timeout = min(deadline, completion_deadline) - time.monotonic()
        if timeout <= 0:
            return "error body omitted: first-output deadline elapsed"

        try:
            raw = await _await_receive(response.content.read(500), timeout)
        except _ReceiveDeadlineElapsed:
            return f"error body read timed out after {timeout:g}s"

        return _decode_error_body(response, raw)

    async def _read_json_response(
        self,
        response: aiohttp.ClientResponse,
        deadline: float | None,
        completion_deadline: float,
    ) -> Any:
        """Incrementally read one bounded non-streaming JSON response."""
        if (
            response.content_length is not None
            and response.content_length > _MAX_NONSTREAM_RESPONSE_BYTES
        ):
            raise RuntimeError(
                "Speko chat completion exceeded the "
                f"{_MAX_NONSTREAM_RESPONSE_BYTES}-byte response limit"
            )

        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            # Read one byte past the cap so a response exactly at the limit is
            # distinguishable from a longer response without trusting headers.
            read_size = min(64 * 1024, _MAX_NONSTREAM_RESPONSE_BYTES + 1 - total_bytes)
            read_deadline = completion_deadline
            timeout_kind = "completion"
            if deadline is not None and deadline < read_deadline:
                read_deadline = deadline
                timeout_kind = "first_output"
            remaining = read_deadline - time.monotonic()
            if remaining <= 0:
                if timeout_kind == "completion":
                    raise self._completion_timeout()
                raise self._first_output_timeout()
            try:
                chunk = await _await_receive(response.content.read(read_size), remaining)
            except _ReceiveDeadlineElapsed as exc:
                if timeout_kind == "completion":
                    raise self._completion_timeout() from exc
                raise self._first_output_timeout() from exc
            if not chunk:
                break
            chunks.append(chunk)
            total_bytes += len(chunk)
            if total_bytes > _MAX_NONSTREAM_RESPONSE_BYTES:
                raise RuntimeError(
                    "Speko chat completion exceeded the "
                    f"{_MAX_NONSTREAM_RESPONSE_BYTES}-byte response limit"
                )

        raw = b"".join(chunks)

        parse_deadline = completion_deadline
        timeout_kind = "completion"
        if deadline is not None and deadline < parse_deadline:
            parse_deadline = deadline
            timeout_kind = "first_output"
        if time.monotonic() >= parse_deadline:
            if timeout_kind == "completion":
                raise self._completion_timeout()
            raise self._first_output_timeout()

        try:
            payload = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Speko chat completion returned invalid JSON") from exc
        if time.monotonic() >= parse_deadline:
            if timeout_kind == "completion":
                raise self._completion_timeout()
            raise self._first_output_timeout()
        return payload

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
    ) -> str | None:
        """Run one non-streaming, out-of-pipeline Pipecat inference.

        A temporary session is used when the service has not been started and
        no session was injected. Persistent settings and the caller's context
        are never changed by per-call overrides or role normalization.
        """
        session = self._session
        owns_temporary_session = session is None
        if session is None:
            session = aiohttp.ClientSession()

        try:
            effective_instruction = (
                system_instruction
                if system_instruction is not None
                else assert_given(self._settings.system_instruction)
            )
            body = self._build_inference_completion_params(
                context,
                effective_instruction,
            )
            body["stream"] = False
            body.pop("stream_options", None)
            if max_tokens is not None:
                body["max_tokens"] = max_tokens
            prepared_request = self._prepare_completion_request(session, body)
            request_started_at = time.monotonic()
            deadline = (
                None
                if self._first_token_timeout_s is None
                else request_started_at + self._first_token_timeout_s
            )
            completion_deadline = request_started_at + self._completion_timeout_s

            response = await self._post_completion(
                session,
                body,
                deadline,
                completion_deadline,
                prepared_request=prepared_request,
            )
            headers_received_at = time.monotonic()
            async with response:
                self._route = parse_route_headers(response.headers)
                local_header_time = time.monotonic() - headers_received_at
                read_deadline = (
                    None if deadline is None else deadline + local_header_time
                )
                read_completion_deadline = completion_deadline + local_header_time
                if response.status != 200:
                    detail = await self._read_error_detail(
                        response, read_deadline, read_completion_deadline
                    )
                    raise RuntimeError(
                        f"Speko chat completion failed ({response.status}): {detail}"
                    )

                payload = await self._read_json_response(
                    response, read_deadline, read_completion_deadline
                )
                if not isinstance(payload, Mapping):
                    raise RuntimeError("Speko chat completion returned a non-object response")
                if _has_content_filter_signal(payload):
                    raise _ContentFilterError(
                        "Speko chat completion was blocked by the upstream content filter"
                    )
                response_error = payload.get("error")
                if _is_content_filter_error(response_error):
                    raise _ContentFilterError(
                        "Speko chat completion was blocked by the upstream content filter"
                    )
                if response_error is not None:
                    raise RuntimeError(
                        "Speko chat completion returned an error: "
                        f"{self._stream_error_detail(response_error)}"
                    )
                choices = payload.get("choices")
                if choices is None or choices == []:
                    return None
                if not isinstance(choices, list):
                    raise RuntimeError("Speko chat completion returned invalid choices")
                choice = choices[0]
                if not isinstance(choice, Mapping):
                    raise RuntimeError("Speko chat completion returned an invalid choice")
                finish_reason = choice.get("finish_reason")
                if finish_reason == "content_filter":
                    raise _ContentFilterError(
                        "Speko chat completion was blocked by the upstream content filter"
                    )
                choice_error = choice.get("error")
                if _is_content_filter_error(choice_error):
                    raise _ContentFilterError(
                        "Speko chat completion was blocked by the upstream content filter"
                    )
                if choice_error is not None:
                    raise RuntimeError(
                        "Speko chat completion returned a choice error: "
                        f"{self._stream_error_detail(choice_error)}"
                    )
                if finish_reason == "error":
                    raise RuntimeError("Speko chat completion ended with finish_reason=error")
                message = choice.get("message")
                if not isinstance(message, Mapping):
                    raise RuntimeError("Speko chat completion returned an invalid message")

                text_parts: list[str] = []
                for field_name in ("content", "refusal"):
                    value = message.get(field_name)
                    if value is not None and not isinstance(value, str):
                        raise RuntimeError(
                            "Speko chat completion returned invalid "
                            f"message.{field_name}"
                        )
                    if isinstance(value, str) and value.strip():
                        text_parts.append(value)
                return "".join(text_parts) if text_parts else None
        finally:
            if owns_temporary_session:
                await session.close()

    @staticmethod
    def _accumulate_tool_deltas(
        streamed_tool_calls: Any,
        tool_calls: dict[int, _ToolCallBuffer],
        stored_bytes: int,
        fragment_count: int,
    ) -> tuple[int, int]:
        """Validate and append one bounded batch of tool-call fragments."""
        if not isinstance(streamed_tool_calls, list):
            raise SilentLLMError("invalid tool-call delta: expected a list")
        if len(streamed_tool_calls) > 1 and any(
            not isinstance(call, Mapping) or call.get("index") is None
            for call in streamed_tool_calls
        ):
            raise SilentLLMError(
                "invalid tool-call delta: multiple calls require distinct indices"
            )

        event_indices: set[int] = set()
        for call in streamed_tool_calls:
            fragment_count += 1
            if fragment_count > _MAX_TOOL_FRAGMENTS:
                raise SilentLLMError(
                    f"invalid tool-call delta: exceeded {_MAX_TOOL_FRAGMENTS} fragments"
                )
            if not isinstance(call, Mapping):
                raise SilentLLMError("invalid tool-call delta: expected an object")

            explicit_index = call.get("index")
            index = 0 if explicit_index is None else explicit_index
            if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                raise SilentLLMError(f"invalid tool-call delta: bad index {index!r}")
            if index >= _MAX_TOOL_CALLS:
                raise SilentLLMError(
                    "invalid tool-call delta: "
                    f"index {index} exceeds maximum {_MAX_TOOL_CALLS - 1}"
                )
            if index in event_indices:
                raise SilentLLMError(f"invalid tool-call delta: duplicate index {index}")
            event_indices.add(index)

            call_id = call.get("id")
            if call_id is not None and (
                not isinstance(call_id, str) or not call_id.strip()
            ):
                raise SilentLLMError(f"invalid tool-call delta: bad id for index {index}")
            if isinstance(call_id, str) and _utf8_size(call_id) > _MAX_TOOL_CALL_ID_BYTES:
                raise SilentLLMError(
                    "invalid tool-call delta: "
                    f"id for index {index} exceeds {_MAX_TOOL_CALL_ID_BYTES} bytes"
                )

            function = call.get("function")
            if function is None:
                function = {}
            if not isinstance(function, Mapping):
                raise SilentLLMError(
                    f"invalid tool-call delta: bad function for index {index}"
                )
            name = function.get("name")
            if name is not None and not isinstance(name, str):
                raise SilentLLMError(
                    f"invalid tool-call delta: bad function name for index {index}"
                )
            arguments = function.get("arguments")
            if arguments is not None and not isinstance(arguments, str):
                raise SilentLLMError(
                    f"invalid tool-call delta: non-string arguments for index {index}"
                )

            slot = tool_calls.get(index)
            if explicit_index is None and slot is not None:
                starts_another_call = (
                    isinstance(call_id, str)
                    and call_id.strip()
                    and slot.call_id
                    and call_id != slot.call_id
                ) or (isinstance(name, str) and name.strip() and slot.name_parts)
                if starts_another_call:
                    raise SilentLLMError(
                        "invalid tool-call delta: repeated unindexed call start"
                    )
            if slot is None:
                if len(tool_calls) >= _MAX_TOOL_CALLS:
                    raise SilentLLMError(
                        f"invalid tool-call delta: exceeded {_MAX_TOOL_CALLS} calls"
                    )
                slot = _ToolCallBuffer()
                tool_calls[index] = slot

            if isinstance(call_id, str) and call_id.strip():
                if slot.call_id and slot.call_id != call_id:
                    raise SilentLLMError(
                        f"invalid tool-call delta: conflicting ids for index {index}"
                    )
                if not slot.call_id:
                    id_bytes = _utf8_size(call_id)
                    if stored_bytes + id_bytes > _MAX_TOOL_OUTPUT_BYTES:
                        raise SilentLLMError(
                            "invalid tool-call delta: exceeded "
                            f"{_MAX_TOOL_OUTPUT_BYTES} aggregate bytes"
                        )
                    slot.call_id = call_id
                    stored_bytes += id_bytes

            if isinstance(name, str) and name:
                name_bytes = _utf8_size(name)
                if slot.name_bytes + name_bytes > _MAX_TOOL_NAME_BYTES:
                    raise SilentLLMError(
                        "invalid tool-call delta: function name for index "
                        f"{index} exceeds {_MAX_TOOL_NAME_BYTES} bytes"
                    )
                if stored_bytes + name_bytes > _MAX_TOOL_OUTPUT_BYTES:
                    raise SilentLLMError(
                        "invalid tool-call delta: exceeded "
                        f"{_MAX_TOOL_OUTPUT_BYTES} aggregate bytes"
                    )
                slot.name_parts.append(name)
                slot.name_bytes += name_bytes
                stored_bytes += name_bytes

            if isinstance(arguments, str) and arguments:
                argument_bytes = _utf8_size(arguments)
                if slot.argument_bytes + argument_bytes > _MAX_TOOL_ARGUMENT_BYTES:
                    raise SilentLLMError(
                        "invalid tool-call delta: arguments for index "
                        f"{index} exceed {_MAX_TOOL_ARGUMENT_BYTES} bytes"
                    )
                if stored_bytes + argument_bytes > _MAX_TOOL_OUTPUT_BYTES:
                    raise SilentLLMError(
                        "invalid tool-call delta: exceeded "
                        f"{_MAX_TOOL_OUTPUT_BYTES} aggregate bytes"
                    )
                slot.argument_parts.append(arguments)
                slot.argument_bytes += argument_bytes
                stored_bytes += argument_bytes

        return stored_bytes, fragment_count

    @staticmethod
    def _build_function_calls(
        context: LLMContext, tool_calls: Mapping[int, _ToolCallBuffer]
    ) -> list[FunctionCallFromLLM]:
        """Validate every accumulated call before constructing any dispatch."""
        invalid_calls: list[str] = []
        explicit_ids: set[str] = set()
        validated: list[tuple[_ToolCallBuffer, str, Mapping[str, Any]]] = []

        for index, slot in sorted(tool_calls.items()):
            name = "".join(slot.name_parts)
            if not name.strip():
                invalid_calls.append(f"index {index} has no function name")
                continue
            if not _TOOL_NAME_RE.fullmatch(name):
                invalid_calls.append(f"index {index} has invalid function name {name!r}")
                continue
            try:
                arguments = json.loads(
                    "".join(slot.argument_parts) or "{}",
                    parse_constant=_reject_json_constant,
                    parse_float=_parse_finite_json_float,
                )
            except (json.JSONDecodeError, ValueError):
                invalid_calls.append(f"index {index} has invalid JSON arguments")
                continue
            if not isinstance(arguments, Mapping):
                invalid_calls.append(f"index {index} arguments are not an object")
                continue
            if slot.call_id:
                if slot.call_id in explicit_ids:
                    invalid_calls.append(f"duplicate tool-call id {slot.call_id!r}")
                    continue
                explicit_ids.add(slot.call_id)
            validated.append((slot, name, arguments))

        if invalid_calls:
            raise SilentLLMError("invalid tool call output: " + "; ".join(invalid_calls))

        calls: list[FunctionCallFromLLM] = []
        for slot, name, arguments in validated:
            tool_call_id = slot.call_id
            if not tool_call_id:
                tool_call_id = f"call_speko_{uuid.uuid4().hex}"
                logger.warning(
                    f"Speko LLM: upstream omitted a tool-call id; synthesized {tool_call_id}"
                )
            calls.append(
                FunctionCallFromLLM(
                    context=context,
                    tool_call_id=tool_call_id,
                    function_name=name,
                    arguments=arguments,
                )
            )
        return calls

    @traced_llm
    async def _process_context(self, context):
        """Run one completion and push its tokens downstream.

        Args:
            context: The LLM context for this turn.

        Raises:
            RuntimeError: If the gateway answers with a non-200.
            SilentLLMError: If the stream produces no meaningful model output.
        """
        if self._session is None:
            raise RuntimeError(f"{self} has no HTTP session; start() was not called.")

        adapter = self.get_llm_adapter()
        logger.debug(f"{self}: generating chat from {adapter.get_messages_for_logging(context)}")

        # Pipecat's metrics collector has no discard operation: once started,
        # stopping it always publishes a TTFB sample. Keep the request's wall
        # timestamp locally and activate the collector only when the stream has
        # produced usable model output. This preserves request-to-output timing
        # without turning empty or terminal-error attempts into latency data.
        ttfb_started_at = time.time()
        ttfb_reported = False

        async def report_ttfb_once(output_received_at: float) -> None:
            nonlocal ttfb_reported
            if ttfb_reported:
                return
            ttfb_reported = True
            await self.start_ttfb_metrics(start_time=ttfb_started_at)
            await self.stop_ttfb_metrics(end_time=output_received_at)

        body = self.build_completion_params(context)
        prepared_request = self._prepare_completion_request(self._session, body)
        request_started_at = time.monotonic()
        deadline = (
            None
            if self._first_token_timeout_s is None
            else request_started_at + self._first_token_timeout_s
        )
        completion_deadline = request_started_at + self._completion_timeout_s

        # Text and refusal deltas stream immediately. Tool calls remain buffered
        # so no external function can run before the upstream sends clean DONE.
        tool_calls: dict[int, _ToolCallBuffer] = {}
        tool_output_bytes = 0
        tool_fragment_count = 0
        first_tool_output_received_at: float | None = None
        response = await self._post_completion(
            self._session,
            body,
            deadline,
            completion_deadline,
            prepared_request=prepared_request,
        )
        headers_received_at = time.monotonic()

        async with response:
            # Record the latest response even when it is terminal. Missing
            # headers become unknown/unknown instead of leaving a prior
            # successful route attached to this failed turn.
            self._route = parse_route_headers(response.headers)
            if response.status != 200:
                local_header_time = time.monotonic() - headers_received_at
                detail = await self._read_error_detail(
                    response,
                    None if deadline is None else deadline + local_header_time,
                    completion_deadline + local_header_time,
                )
                raise RuntimeError(f"Speko chat completion failed ({response.status}): {detail}")
            logger.debug(
                f"{self}: route={self._route.route} reason={self._route.reason} "
                f"failovers={self._route.failover_count} "
                f"first_byte_ms={self._route.first_byte_ms}"
            )

            local_header_time = time.monotonic() - headers_received_at
            stream_deadline = (
                None if deadline is None else deadline + local_header_time
            )
            stream_completion_deadline = completion_deadline + local_header_time
            async for event in self._stream_events(
                response, stream_deadline, stream_completion_deadline
            ):
                # Capture arrival before any local validation, frame delivery,
                # metrics callback, or tool buffering. If this event proves to
                # contain usable output, TTFB excludes all of that local work.
                output_received_at = time.time()

                choices = event.get("choices")
                if choices is None:
                    choices = []
                if not isinstance(choices, list):
                    raise RuntimeError("Speko chat stream returned invalid choices")
                if choices:
                    choice = choices[0]
                    if not isinstance(choice, Mapping):
                        raise RuntimeError("Speko chat stream returned an invalid choice")
                    finish_reason = choice.get("finish_reason")
                    if finish_reason == "content_filter":
                        raise _ContentFilterError(
                            "Speko chat completion was blocked by the upstream content filter"
                        )
                    choice_error = choice.get("error")
                    if _is_content_filter_error(choice_error):
                        raise _ContentFilterError(
                            "Speko chat completion was blocked by the upstream content filter"
                        )
                    if choice_error is not None:
                        raise RuntimeError(
                            "Speko chat stream returned a choice error: "
                            f"{self._stream_error_detail(choice_error)}"
                        )
                    if finish_reason == "error":
                        raise RuntimeError(
                            "Speko chat stream ended with finish_reason=error"
                        )

                    delta = choice.get("delta")
                    if delta is None:
                        delta = {}
                    if not isinstance(delta, Mapping):
                        raise RuntimeError("Speko chat stream returned an invalid delta")

                    # Text and refusal fields are independent and remain live
                    # even when the same event also starts a tool call.
                    for field_name in ("content", "refusal"):
                        text = delta.get(field_name)
                        if text is not None and not isinstance(text, str):
                            raise RuntimeError(
                                f"Speko chat stream returned invalid delta.{field_name}"
                            )
                        if isinstance(text, str) and text:
                            if text.strip():
                                await report_ttfb_once(output_received_at)
                            await self._push_llm_text(text)

                    if "tool_calls" in delta and delta["tool_calls"] is not None:
                        tool_output_bytes, tool_fragment_count = (
                            self._accumulate_tool_deltas(
                                delta["tool_calls"],
                                tool_calls,
                                tool_output_bytes,
                                tool_fragment_count,
                            )
                        )
                        # Preserve the arrival time of the first meaningful
                        # tool fragment, but do not publish a latency sample
                        # yet. A tool call is usable only after every fragment
                        # validates, the stream reaches clean [DONE], and the
                        # complete name and JSON arguments can be dispatched.
                        # Text/refusal from a mixed event remains live and may
                        # already have reported the sample above.
                        if (
                            first_tool_output_received_at is None
                            and self._event_has_output(event)
                        ):
                            first_tool_output_received_at = output_received_at

                usage = event.get("usage")
                if isinstance(usage, Mapping):
                    await self.start_llm_usage_metrics(
                        LLMTokenUsage(
                            prompt_tokens=usage.get("prompt_tokens", 0),
                            completion_tokens=usage.get("completion_tokens", 0),
                            total_tokens=usage.get("total_tokens", 0),
                        )
                    )

        calls = self._build_function_calls(context, tool_calls) if tool_calls else []
        if calls:
            # Upstream liveness is complete at clean DONE. For user-visible
            # calls, Pipecat synchronously broadcasts the validated
            # FunctionCallsStartedFrame before it schedules local handlers and
            # returns here. That publication is the tool-output commit point;
            # handler execution remains under Pipecat's cancellation policy.
            await self.run_function_calls(calls)
            if first_tool_output_received_at is not None:
                await report_ttfb_once(first_tool_output_received_at)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Run a completion for every `LLMContextFrame`, pass everything else on.

        Args:
            frame: The frame to process.
            direction: Direction the frame is travelling.
        """
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            try:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.start_processing_metrics()
                await self._process_context(frame.context)
            except asyncio.CancelledError:
                raise
            except _ContentFilterError as exc:
                await self.push_error(
                    error_msg=f"Speko LLM safety filter blocked the completion: {exc}",
                    exception=exc,
                    fatal=True,
                )
            except SilentLLMError as exc:
                # Same class of failure as the text-to-speech first-byte
                # deadline: accepted, then silent. Non-fatal so a
                # ServiceSwitcher can fail over.
                await self.push_error(error_msg=f"Speko LLM returned no usable output: {exc}")
            except Exception as exc:  # noqa: BLE001 - service errors become ErrorFrames
                await self.push_error(error_msg=f"Error during completion: {exc}", exception=exc)
            finally:
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)
