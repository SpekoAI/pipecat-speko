#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko text-to-speech service for Pipecat.

`POST /v1/synthesize` answers with chunked raw PCM (signed 16-bit, mono) and
reports the chosen provider on `X-Speko-*` response headers, so this is an HTTP
streaming service rather than a websocket one. `SpekoHttpTTSService` is
available as an alias for the Pipecat naming convention.

The interesting part is the first-byte deadline. See the module note below and
the README section "The zero-audio gap".
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import aiohttp
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import NOT_GIVEN, TTSSettings, _NotGiven
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts

from .common import (
    DEFAULT_BASE_URL,
    USER_AGENT,
    RouteInfo,
    parse_pcm_sample_rate,
    parse_route_headers,
)
from .policy import SpekoPolicy, coerce_policy

__all__ = [
    "SpekoHttpTTSService",
    "SpekoTTSService",
    "SpekoTTSSettings",
    "SilentUpstreamError",
]

# 1.5s is deliberately shorter than Pipecat's own 3.0s `pause_watchdog_timeout_s`
# (PR #5106): the watchdog is a last-resort unblocker that fires only when
# `pause_frame_processing=True`, whereas this deadline is the detector and runs
# on every request. Anything longer is audible dead air.
DEFAULT_FIRST_BYTE_TIMEOUT_S = 1.5


class SilentUpstreamError(Exception):
    """A synthesis request was accepted but produced no audio.

    Raised internally and converted into a non-fatal `ErrorFrame`, which is what
    `ServiceSwitcherStrategyFailover` watches for.
    """


@dataclass
class SpekoTTSSettings(TTSSettings):
    """Runtime-updatable settings for :class:`SpekoTTSService`.

    Parameters:
        model: Upstream model id to pin, e.g. "sonic-2". `None` lets the router
            choose from the benchmark ranking.
        voice: Voice id. `None` lets the router pick the provider default for
            the policy language.
        language: Synthesis language. Defaults to the policy language.
        speed: Speaking rate, 0.5 to 2.0. A bool is not a rate and is ignored.
        instructions: Free-text speaking-style directive. Applied only when the
            resolved model accepts instructions; a no-op otherwise.
        spoken_form: Deterministic spoken-form normalisation (markdown and URL
            stripping, number and currency spell-out) before synthesis.
    """

    speed: float | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    instructions: str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    spoken_form: bool | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)

    _aliases: ClassVar[dict[str, str]] = {"voice_id": "voice"}


class SpekoTTSService(TTSService):
    """Speech synthesis routed by Speko.

    Streams raw PCM out of `POST /v1/synthesize` and forwards each chunk the
    instant it arrives - no buffering and no re-encode, so the only latency the
    service adds over calling a provider directly is the network leg to the
    gateway.

    Event handlers (inherited): `on_connected`, `on_disconnected`,
    `on_connection_error`, `on_tts_request`.

    Example::

        tts = SpekoTTSService(
            api_key=os.environ["SPEKO_API_KEY"],
            policy=SpekoPolicy(language="en", optimize_for="latency"),
            settings=SpekoTTSService.Settings(voice="..."),
        )
    """

    Settings = SpekoTTSSettings
    _settings: SpekoTTSSettings

    def __init__(
        self,
        *,
        api_key: str,
        policy: SpekoPolicy | Mapping[str, Any] | None = None,
        base_url: str = DEFAULT_BASE_URL,
        first_byte_timeout_s: float | None = DEFAULT_FIRST_BYTE_TIMEOUT_S,
        session_id: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        settings: SpekoTTSSettings | None = None,
        **kwargs,
    ):
        """Initialize the Speko text-to-speech service.

        Args:
            api_key: Speko API key. Mint one at platform.speko.dev/api-keys.
            policy: Routing policy. Accepts a :class:`SpekoPolicy` or a mapping.
            base_url: Gateway base URL.
            first_byte_timeout_s: Seconds to wait for the first audio byte
                before declaring the upstream silent and emitting an
                `ErrorFrame`. `None` disables the deadline, which restores
                stock Pipecat behaviour - read the README before doing that.
            session_id: Optional value for the `X-Session-Id` header, so Speko
                usage rows line up with your own call ids.
            aiohttp_session: Reuse an existing session. When omitted the service
                owns one, opened on `StartFrame` and closed at cleanup.
            sample_rate: Output sample rate. Audio is resampled from the
                provider's native rate when they differ.
            settings: Runtime-updatable settings.
            **kwargs: Passed to :class:`~pipecat.services.tts_service.TTSService`.
        """
        # Store mode needs every field populated; the caller's object is a
        # sparse delta merged over it, so `Settings(voice=...)` does not blank
        # out the rest.
        default_settings = SpekoTTSSettings(
            model=None, voice=None, language=None, speed=None, instructions=None, spoken_form=None
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._policy = coerce_policy(policy)
        self._base_url = base_url.rstrip("/")
        self._session_id = session_id
        if first_byte_timeout_s is not None and first_byte_timeout_s <= 0:
            raise ValueError("first_byte_timeout_s must be positive, or None to disable it.")
        self._first_byte_timeout_s = first_byte_timeout_s

        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None
        # The response currently streaming audio. Held so an interruption can
        # close the socket immediately instead of draining audio nobody hears.
        self._active_response: aiohttp.ClientResponse | None = None
        # Set for the lifetime of one synthesis when the user barges in, so the
        # resulting short read is not misread as a provider failure.
        self._interrupted = False
        self._route: RouteInfo | None = None

    def can_generate_metrics(self) -> bool:
        """Whether this service reports TTFB and usage metrics.

        Returns:
            True. Enable them with
            `PipelineParams(enable_metrics=True, enable_usage_metrics=True)`.
        """
        return True

    @property
    def policy(self) -> SpekoPolicy:
        """The routing policy this service sends with every request."""
        return self._policy

    @property
    def route(self) -> RouteInfo | None:
        """Which upstream served the most recent synthesis, or `None` yet."""
        return self._route

    @property
    def first_byte_timeout_s(self) -> float | None:
        """Seconds allowed before a silent upstream is failed."""
        return self._first_byte_timeout_s

    def language_to_service_language(self, language: Language) -> str | None:
        """Speko takes BCP-47 tags directly, so the enum value passes through."""
        return str(language.value)

    async def start(self, frame: StartFrame):
        """Open the HTTP session, if this service owns one."""
        await super().start(frame)
        if self._owns_session and self._session is None:
            self._session = aiohttp.ClientSession()

    async def stop(self, frame: EndFrame):
        """Release any in-flight response on a graceful end."""
        await super().stop(frame)
        self._abort_active_response()

    async def cancel(self, frame: CancelFrame):
        """Release any in-flight response on cancellation."""
        await super().cancel(frame)
        self._abort_active_response()

    async def cleanup(self):
        """Close the owned HTTP session at teardown."""
        await super().cleanup()
        self._abort_active_response()
        if self._owns_session and self._session is not None:
            await self._session.close()
            self._session = None

    async def _handle_interruption(self, frame: InterruptionFrame, direction: FrameDirection):
        """Drop the upstream socket as soon as the user barges in.

        The base class clears queued audio and stops the audio-context task, but
        the HTTP response would otherwise keep streaming bytes that can never be
        played - which costs money and holds a connection. Closing it here makes
        barge-in cost one socket, not one whole utterance.
        """
        self._interrupted = True
        self._abort_active_response()
        await super()._handle_interruption(frame, direction)

    def _abort_active_response(self) -> None:
        response = self._active_response
        self._active_response = None
        if response is not None and not response.closed:
            # `close()` (not `release()`) so the connection is dropped rather
            # than drained and returned to the pool.
            response.close()

    def _build_payload(self, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "intent": self._policy.intent()}
        constraints = self._policy.constraints(stage="tts")
        if constraints is not None:
            payload["constraints"] = constraints

        settings = self._settings
        if settings.voice:
            payload["voice"] = settings.voice
        if settings.model:
            payload["model"] = settings.model
        # `bool` subclasses `int`, so an unguarded isinstance turns `speed=True`
        # into a silent 1.0 and `speed=False` into a 0.0 the gateway rejects.
        # `llm.py` already guards its numeric fields this way.
        if isinstance(settings.speed, (int, float)) and not isinstance(settings.speed, bool):
            payload["speed"] = float(settings.speed)
        if isinstance(settings.instructions, str) and settings.instructions:
            payload["instructions"] = settings.instructions
        if isinstance(settings.spoken_form, bool):
            payload["spokenForm"] = settings.spoken_form
        # The language on the settings object overrides the policy language for
        # this stage only, which is how you keep one policy for the turn and a
        # different voice language for the reply.
        if isinstance(settings.language, str) and settings.language:
            payload["intent"] = {**payload["intent"], "language": settings.language}
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self._session_id:
            headers["X-Session-Id"] = self._session_id
        return headers

    async def _deadline_guarded_chunks(
        self, response: aiohttp.ClientResponse, deadline: float | None
    ) -> AsyncIterator[bytes]:
        """Yield body chunks, failing loudly when the first one never arrives.

        Two failure modes, one guard:

        * **Silence.** The upstream holds the connection open and sends nothing.
          `asyncio.wait_for` trips at the deadline.
        * **Silent success.** The upstream closes the body cleanly with zero
          bytes - a 200 that carries no audio. The iterator ends, `produced`
          is still False, and we raise anyway.

        Raises:
            SilentUpstreamError: In either case.
        """
        iterator = response.content.iter_any()
        produced = False
        while True:
            try:
                if not produced and deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    chunk = await asyncio.wait_for(iterator.__anext__(), timeout=remaining)
                else:
                    chunk = await iterator.__anext__()
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                raise SilentUpstreamError(
                    f"no audio within {self._first_byte_timeout_s}s of the request "
                    f"(provider={self._route.provider if self._route else 'unknown'})"
                ) from exc
            if not chunk:
                continue
            if not produced:
                produced = True
                # First real audio byte: the turn is alive. Stop the TTFB clock
                # here rather than waiting for the frame to reach the audio
                # context, so the number is the upstream's, not the queue's.
                await self.stop_ttfb_metrics()
            yield chunk

        if not produced:
            raise SilentUpstreamError(
                "upstream completed the request with zero audio bytes "
                f"(provider={self._route.provider if self._route else 'unknown'})"
            )

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        """Synthesize `text` and stream it as audio frames.

        Args:
            text: Text to speak.
            context_id: Audio context these frames belong to.

        Yields:
            `TTSAudioRawFrame` per chunk, or a single non-fatal `ErrorFrame`
            when the upstream is silent or the gateway rejects the request.
            `TTSStartedFrame` and `TTSStoppedFrame` are pushed by the base class
            (`push_start_frame` and `push_stop_frames` are both on).
        """
        if self._session is None:
            yield ErrorFrame(error=f"{self} has no HTTP session; start() was not called.")
            return

        url = f"{self._base_url}/v1/synthesize"
        started = time.monotonic()
        deadline = (
            None if self._first_byte_timeout_s is None else started + self._first_byte_timeout_s
        )
        response: aiohttp.ClientResponse | None = None
        # Collected rather than yielded inline, so the interruption check below
        # is applied to every failure path in one place.
        error: str | None = None
        self._interrupted = False

        try:
            request = self._session.post(
                url, json=self._build_payload(text), headers=self._headers()
            )
            if deadline is None:
                response = await request
            else:
                # The deadline covers connect plus headers plus first byte. A
                # gateway that never answers is the same outage as one that
                # answers with silence.
                response = await asyncio.wait_for(request, timeout=deadline - time.monotonic())

            self._active_response = response

            if response.status != 200:
                body = (await response.text())[:500]
                yield ErrorFrame(error=f"Speko synthesize failed ({response.status}): {body}")
                return  # noqa: B012 - the finally below still releases the response

            self._route = parse_route_headers(response.headers)
            in_sample_rate = parse_pcm_sample_rate(
                response.headers.get("X-Speko-Audio-Format") or response.headers.get("Content-Type")
            )
            await self.start_tts_usage_metrics(text)
            logger.debug(
                f"{self}: synthesizing via {self._route.provider}/{self._route.model} "
                f"(failovers={self._route.failover_count})"
            )

            audio_frames = 0
            async for frame in self._stream_audio_frames_from_iterator(
                self._deadline_guarded_chunks(response, deadline),
                in_sample_rate=in_sample_rate,
                context_id=context_id,
            ):
                if isinstance(frame, TTSAudioRawFrame):
                    audio_frames += 1
                yield frame

            if audio_frames == 0:
                # Bytes arrived but nothing playable came out the other side.
                # The stream resampler holds back its warm-up samples, so a very
                # short utterance at a rate that does not match the pipeline can
                # end here. From the caller's seat that is the same outage as an
                # empty body, so it gets the same treatment rather than passing
                # as a completed turn.
                error = (
                    f"Speko synthesize produced no playable audio "
                    f"(provider={self._route.provider if self._route else 'unknown'}, "
                    f"upstream rate={in_sample_rate}, pipeline rate={self.sample_rate})"
                )

        except asyncio.TimeoutError:
            # The request itself never produced a response object.
            error = (
                f"Speko synthesize produced no response within "
                f"{self._first_byte_timeout_s}s; failing over."
            )
        except SilentUpstreamError as exc:
            # The #5026 shape: a request that succeeds and says nothing. Pipecat
            # failover is driven only by ErrorFrame, so this is the frame that
            # makes a silent upstream visible to ServiceSwitcherStrategyFailover
            # instead of leaving a dead call on the line.
            error = f"Speko synthesize returned no audio: {exc}"
        except asyncio.CancelledError:
            # Barge-in. Never swallowed: the base class needs the cancellation
            # to unwind the turn.
            raise
        except aiohttp.ClientError as exc:
            error = f"Speko synthesize transport error: {exc}"
        finally:
            self._active_response = None
            if response is not None and not response.closed:
                response.close()
            await self.stop_ttfb_metrics()

        if error is not None and not self._interrupted:
            # An utterance cut short by barge-in reads exactly like a dead
            # upstream from in here: the socket closes and the audio stops. It
            # is not a provider failure, and reporting it as one would fail over
            # to a healthy backup every time the user interrupts.
            #
            # Usually the question does not arise, because Pipecat cancels the
            # process task on interruption and this generator never resumes.
            # It does arise on the path where the base class only resets the
            # queue instead of cancelling - see the UninterruptibleFrame note in
            # `TTSService._handle_interruption` - so the flag is checked rather
            # than assumed.
            yield ErrorFrame(error=error)


#: Alias matching the Pipecat naming convention, where `*HttpTTSService` marks
#: the HTTP transport. Same class - `/v1/synthesize` is an HTTP endpoint, so
#: there is no websocket variant to distinguish it from.
SpekoHttpTTSService = SpekoTTSService
