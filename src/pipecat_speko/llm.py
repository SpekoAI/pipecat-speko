#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko LLM service for Pipecat.

Speaks the OpenAI chat-completions streaming wire format against a configurable
base URL, and carries the same `policy=` routing object as the speech services.

Status, stated plainly: Speko's public API ships `/v1/transcribe`,
`/v1/transcribe/stream`, `/v1/synthesize`, `/v1/voices` and
`/v1/routing/preview` today. **The OpenAI-compatible chat surface this service
targets is not live on api.speko.dev yet.** Until it is, point `base_url` at any
OpenAI-compatible endpoint and the service works unchanged - that is the whole
reason it speaks a standard wire format rather than a bespoke one.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping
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
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import NOT_GIVEN, LLMSettings, _NotGiven, assert_given
from pipecat.utils.tracing.service_decorators import traced_llm

from .common import DEFAULT_BASE_URL, USER_AGENT
from .policy import SpekoPolicy, coerce_policy

__all__ = ["SpekoLLMService", "SpekoLLMSettings", "SilentLLMError"]


class SilentLLMError(Exception):
    """A completion request was accepted but streamed no token in time."""


@dataclass
class SpekoLLMSettings(LLMSettings):
    """Runtime-updatable settings for :class:`SpekoLLMService`.

    Parameters:
        model: Model id to pin, e.g. "gpt-4o-mini". "auto" (the default) leaves
            the choice to the router.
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
        base_url: str = DEFAULT_BASE_URL,
        first_token_timeout_s: float | None = None,
        session_id: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        settings: SpekoLLMSettings | None = None,
        **kwargs,
    ):
        """Initialize the Speko LLM service.

        Args:
            api_key: Speko API key.
            policy: Routing policy. Accepts a :class:`SpekoPolicy` or a mapping.
            base_url: Gateway base URL. `/v1/chat/completions` is appended.
            first_token_timeout_s: Seconds to wait for the first streamed token
                before treating the upstream as silent and raising, which the
                base class turns into an `ErrorFrame`. `None` (the default)
                waits indefinitely, matching stock Pipecat behaviour.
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
        self._base_url = base_url.rstrip("/")

        # EXPERIMENTAL, AND IT REFUSES THE ONE ENDPOINT IT CANNOT SERVE.
        #
        # This service speaks the OpenAI chat-completions wire format. The Speko
        # gateway does not expose that surface: its LLM route is POST
        # /v1/complete (server-sent events), and every `chat/completions` string
        # in the platform is Speko calling OUT to a vendor. So constructing this
        # against the default base URL builds an object that looks operational
        # and cannot complete a single request.
        #
        # Failing here, loudly, beats failing on the first inference with a 404
        # a caller has to reverse engineer. A module comment is not enough: a
        # public class that appears to work is read as a defect no matter what
        # the docstring says.
        #
        # Pointing base_url at any other OpenAI-compatible endpoint is
        # supported and is what the tests do.
        if self._base_url == DEFAULT_BASE_URL.rstrip("/"):
            raise NotImplementedError(
                "SpekoLLMService cannot run against the Speko gateway: "
                f"{DEFAULT_BASE_URL} does not serve POST /v1/chat/completions. "
                "The gateway's LLM route is POST /v1/complete, which this service "
                "does not speak yet, so this class is experimental and unsupported "
                "in this release. Use SpekoSTTService and SpekoTTSService with the "
                "LLM of your choice, or pass base_url= pointing at an "
                "OpenAI-compatible endpoint you control."
            )
        if first_token_timeout_s is not None and first_token_timeout_s <= 0:
            raise ValueError("first_token_timeout_s must be positive, or None to disable it.")
        self._first_token_timeout_s = first_token_timeout_s
        self._session_id = session_id
        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None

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
        }
        if self._session_id:
            headers["X-Session-Id"] = self._session_id
        return headers

    def build_completion_params(self, context) -> dict[str, Any]:
        """Build the JSON body for one streaming completion.

        Uses Pipecat's own `OpenAILLMAdapter` to turn the universal
        :class:`~pipecat.processors.aggregators.llm_context.LLMContext` into
        messages, tools and a tool choice, then attaches the Speko routing
        policy. Override to add provider-specific fields.

        Args:
            context: The LLM context for this turn.

        Returns:
            A JSON-serialisable request body.
        """
        adapter = self.get_llm_adapter()
        from_context = adapter.get_llm_invocation_params(
            context,
            system_instruction=assert_given(self._settings.system_instruction),
            convert_developer_to_user=False,
        )

        params: dict[str, Any] = {
            "model": self._settings.model or "auto",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": from_context["messages"],
            # Speko routing travels beside the OpenAI fields, so a client that
            # only knows chat-completions still works and one that knows Speko
            # gets per-language ranking.
            "intent": self._policy.intent(),
        }

        constraints = self._policy.constraints(stage="llm")
        if constraints is not None:
            params["constraints"] = constraints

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
        return params

    async def _stream_events(
        self, response: aiohttp.ClientResponse, deadline: float | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed server-sent events, guarding the first one with a deadline."""
        produced = False
        lines = response.content.__aiter__()
        while True:
            try:
                if not produced and deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    raw = await asyncio.wait_for(lines.__anext__(), timeout=remaining)
                else:
                    raw = await lines.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                raise SilentLLMError(
                    f"no token within {self._first_token_timeout_s}s of the request"
                ) from exc

            line = raw.decode("utf-8").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                logger.warning(f"{self}: skipping unparseable SSE payload: {payload[:200]}")
                continue
            produced = True
            yield event

    @traced_llm
    async def _process_context(self, context):
        """Run one completion and push its tokens downstream.

        Args:
            context: The LLM context for this turn.

        Raises:
            RuntimeError: If the gateway answers with a non-200.
            SilentLLMError: If `first_token_timeout_s` elapses with no event.
        """
        if self._session is None:
            raise RuntimeError(f"{self} has no HTTP session; start() was not called.")

        adapter = self.get_llm_adapter()
        logger.debug(f"{self}: generating chat from {adapter.get_messages_for_logging(context)}")

        await self.start_ttfb_metrics()

        url = f"{self._base_url}/v1/chat/completions"
        body = self.build_completion_params(context)
        deadline = (
            None
            if self._first_token_timeout_s is None
            else time.monotonic() + self._first_token_timeout_s
        )

        # Tool-call fragments arrive spread across chunks and keyed by index.
        tool_calls: dict[int, dict[str, str]] = {}
        got_text = False

        async with self._session.post(url, json=body, headers=self._headers()) as response:
            if response.status != 200:
                detail = (await response.text())[:500]
                raise RuntimeError(f"Speko chat completion failed ({response.status}): {detail}")

            async for event in self._stream_events(response, deadline):
                usage = event.get("usage")
                if usage:
                    await self.start_llm_usage_metrics(
                        LLMTokenUsage(
                            prompt_tokens=usage.get("prompt_tokens", 0),
                            completion_tokens=usage.get("completion_tokens", 0),
                            total_tokens=usage.get("total_tokens", 0),
                        )
                    )

                choices = event.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                if delta.get("tool_calls"):
                    for call in delta["tool_calls"]:
                        index = call.get("index", 0)
                        slot = tool_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                        if call.get("id"):
                            slot["id"] = call["id"]
                        function = call.get("function") or {}
                        if function.get("name"):
                            slot["name"] += function["name"]
                        if function.get("arguments"):
                            slot["arguments"] += function["arguments"]
                    continue

                content = delta.get("content")
                if content:
                    if not got_text:
                        got_text = True
                        await self.stop_ttfb_metrics()
                    await self._push_llm_text(content)

        if tool_calls:
            await self.stop_ttfb_metrics()
            calls: list[FunctionCallFromLLM] = []
            for slot in tool_calls.values():
                if not slot["name"]:
                    continue
                try:
                    arguments = json.loads(slot["arguments"] or "{}")
                except json.JSONDecodeError:
                    logger.warning(f"{self}: unparseable tool arguments: {slot['arguments']!r}")
                    continue
                calls.append(
                    FunctionCallFromLLM(
                        context=context,
                        tool_call_id=slot["id"],
                        function_name=slot["name"],
                        arguments=arguments,
                    )
                )
            if calls:
                await self.run_function_calls(calls)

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
            except SilentLLMError as exc:
                # Same class of failure as the text-to-speech first-byte
                # deadline: accepted, then silent. Non-fatal so a
                # ServiceSwitcher can fail over.
                await self.push_error(error_msg=f"Speko LLM returned no tokens: {exc}")
            except Exception as exc:
                await self.push_error(error_msg=f"Error during completion: {exc}", exception=exc)
            finally:
                await self.stop_ttfb_metrics()
                await self.stop_processing_metrics()
                await self.push_frame(LLMFullResponseEndFrame())
        else:
            await self.push_frame(frame, direction)
