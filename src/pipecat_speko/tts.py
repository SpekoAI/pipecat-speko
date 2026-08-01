#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko text-to-speech service for Pipecat.

`POST /v1/synthesize` answers with chunked raw PCM (signed 16-bit, mono) and
reports routing telemetry in `X-Route`, `X-Route-Reason`,
`X-Speko-Failover-Count`, and `X-Speko-First-Byte-Ms`, so this is an HTTP
streaming service rather than a websocket one. `SpekoHttpTTSService` is
available as an alias for the Pipecat naming convention.

The interesting part is the first-byte deadline. See the module note below and
the README section "First-byte protection and interruption".
"""

from __future__ import annotations

import asyncio
import math
import time
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import aiohttp
import numpy as np
from loguru import logger
from pipecat.audio.resamplers.soxr_stream_resampler import SOXRStreamAudioResampler
from pipecat.audio.utils import create_stream_resampler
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
    USER_AGENT,
    RouteInfo,
    parse_route_headers,
    resolve_base_url,
    service_url,
)
from .policy import SpekoPolicy, coerce_policy

__all__ = [
    "SilentUpstreamError",
    "SpekoHttpTTSService",
    "SpekoTTSService",
    "SpekoTTSSettings",
]

# 1.5s is deliberately shorter than Pipecat's own 3.0s `pause_watchdog_timeout_s`
# (PR #5106): the watchdog is a last-resort unblocker that fires only when
# `pause_frame_processing=True`, whereas this deadline is the detector and runs
# on every request. Anything longer is audible dead air.
DEFAULT_FIRST_BYTE_TIMEOUT_S = 1.5
# Once playback has started, an equally long gap is an upstream stall rather
# than a successful slow stream. This clock resets on each playable frame and
# can be disabled independently for callers that deliberately accept pauses.
DEFAULT_INTER_CHUNK_TIMEOUT_S = 1.5
# The v1 synthesize route's raw PCM contract is 24 kHz when its Content-Type
# omits a `rate` parameter. Treating an omitted rate as the pipeline rate would
# only relabel the samples, making 24 kHz audio play 3x slow at 8 kHz or 1.5x
# slow at 16 kHz.
DEFAULT_PCM_SAMPLE_RATE = 24000
MIN_PCM_SAMPLE_RATE = 8000
MAX_PCM_SAMPLE_RATE = 48000


class SilentUpstreamError(Exception):
    """A synthesis request was accepted but produced no audio.

    Raised internally and converted into a non-fatal `ErrorFrame`, which is what
    `ServiceSwitcherStrategyFailover` watches for.
    """


class StalledUpstreamError(Exception):
    """A synthesis emitted audio and then stopped making playable progress."""


class InvalidAudioResponseError(Exception):
    """A successful synthesis response did not satisfy the raw-PCM contract."""


class _TTSReceiveDeadlineElapsed(Exception):
    """A plugin-owned synthesis receive budget elapsed."""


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
    """Cancel request-local work without joining a hostile trace callback."""
    if task.done():
        _consume_future(task)
        return
    task.add_done_callback(_consume_future)
    task.cancel()
    await asyncio.sleep(0)


async def _await_receive(awaitable: Awaitable[Any], timeout: float) -> Any:
    """Await synthesis I/O under a hard plugin deadline."""
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except BaseException:
        await _cancel_receive_task(task)
        raise
    if task not in done:
        await _cancel_receive_task(task)
        raise _TTSReceiveDeadlineElapsed
    return task.result()


class _SynthesisResponseGuard:
    """Own a response until it is handed to the synthesis consumer."""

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
        """Capture after headers and before aiohttp request-end traces."""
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
        """Transfer response ownership to the synthesis consumer."""
        selected = response or self._response
        if selected is None:
            raise RuntimeError("synthesis response capture finished without a response")
        self._handed_off = True
        return selected

    def _finish_task(self, task: asyncio.Future[aiohttp.ClientResponse]) -> None:
        try:
            response = task.result()
        except BaseException:
            return
        if not self._handed_off:
            response.close()

    def observe(self, task: asyncio.Future[aiohttp.ClientResponse]) -> None:
        """Consume eventual trace completion without taking response ownership."""
        if task.done():
            self._finish_task(task)
        else:
            task.add_done_callback(self._finish_task)

    def discard(self, task: asyncio.Future[aiohttp.ClientResponse]) -> None:
        """Close the response and cancel acquisition without joining callbacks."""
        self._discarded = True
        if self._response is not None:
            self._response.close()
        if task.done():
            self._finish_task(task)
        else:
            task.add_done_callback(self._finish_task)
            task.cancel()


@dataclass
class SpekoTTSSettings(TTSSettings):
    """Runtime-updatable settings for :class:`SpekoTTSService`.

    Parameters:
        model: Upstream model id to pin, e.g. "sonic-3.5". `None` lets the router
            choose from the benchmark ranking.
        voice: Voice id. `None` lets the router pick the provider default for
            the policy language.
        language: Synthesis language. Defaults to the policy language.
        speed: Speaking rate, 0.5 to 2.0. A bool is not a rate and is ignored.
        instructions: Optional delivery direction forwarded to the router.
        spoken_form: Deprecated 0.1 compatibility setting. It is accepted but
            ignored because the current router has no spoken-form normalizer.
    """

    speed: float | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    instructions: str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    spoken_form: bool | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)

    _aliases: ClassVar[dict[str, str]] = {"voice_id": "voice"}


class SpekoTTSService(TTSService):
    """Speech synthesis routed by Speko.

    Streams raw PCM out of `POST /v1/synthesize`, aligns it into playable
    Pipecat frames, and resamples when the routed provider's native rate differs
    from the pipeline rate. Each playable frame is emitted as soon as that work
    completes.

    Event handlers (inherited): `on_connected`, `on_disconnected`,
    `on_connection_error`, `on_tts_request`.

    Example::

        tts = SpekoTTSService(
            api_key=os.environ["SPEKO_API_KEY"],
            policy=SpekoPolicy(language="en", objective="latency"),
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
        base_url: str | None = None,
        first_byte_timeout_s: float | None = DEFAULT_FIRST_BYTE_TIMEOUT_S,
        session_id: str | None = None,
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        settings: SpekoTTSSettings | None = None,
        inter_chunk_timeout_s: float | None = DEFAULT_INTER_CHUNK_TIMEOUT_S,
        **kwargs,
    ):
        """Initialize the Speko text-to-speech service.

        Args:
            api_key: Speko API key.
            policy: Optional request-header overrides. With `None`, the API
                key's console-configured policy is used unchanged.
            base_url: Versioned API base. Defaults to `SPEKO_BASE_URL`, then
                `https://api.speko.ai/v1`.
            first_byte_timeout_s: Seconds to wait for the first playable audio
                frame before declaring the upstream silent and emitting an
                `ErrorFrame`. `None` disables the deadline, which restores
                stock Pipecat behaviour - read the README before doing that.
            session_id: Optional value for the `X-Session-Id` header, so Speko
                usage rows line up with your own call ids.
            aiohttp_session: Reuse an existing session. When omitted the service
                owns one, opened on `StartFrame` and closed at cleanup.
            sample_rate: Output sample rate. Audio is resampled from the
                provider's native rate when they differ.
            settings: Runtime-updatable settings.
            inter_chunk_timeout_s: Seconds to wait between playable audio
                frames after playback starts. `None` disables only this stall
                bound; it does not change the first-output deadline.
            **kwargs: Passed to :class:`~pipecat.services.tts_service.TTSService`.
        """
        # Store mode needs every field populated; the caller's object is a
        # sparse delta merged over it, so `Settings(voice=...)` does not blank
        # out the rest.
        default_settings = SpekoTTSSettings(
            model=None,
            voice=None,
            language=None,
            speed=None,
            instructions=None,
            spoken_form=None,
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
        self._base_url = resolve_base_url(base_url)
        self._session_id = session_id
        for name, value in (
            ("first_byte_timeout_s", first_byte_timeout_s),
            ("inter_chunk_timeout_s", inter_chunk_timeout_s),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive, or None to disable it.")
        self._first_byte_timeout_s = first_byte_timeout_s
        self._inter_chunk_timeout_s = inter_chunk_timeout_s

        self._session = aiohttp_session
        self._owns_session = aiohttp_session is None
        # The response currently streaming audio. Held so an interruption can
        # close the socket immediately instead of draining audio nobody hears.
        self._active_response: aiohttp.ClientResponse | None = None
        # Set for the lifetime of one synthesis when the user barges in, so the
        # resulting short read is not misread as a provider failure.
        self._interrupted = False
        self._route: RouteInfo | None = None
        self._warned_spoken_form = False
        # Pipecat serializes every HTTP TTS context through one output FIFO.
        # Keep its predicted playback edge across adjacent run_tts() requests,
        # since a long prior sentence can still be playing while the next
        # sentence is synthesized.
        self._playback_buffered_until = 0.0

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

    @property
    def inter_chunk_timeout_s(self) -> float | None:
        """Seconds allowed between playable frames after output starts."""
        return self._inter_chunk_timeout_s

    def language_to_service_language(self, language: Language) -> str | None:
        """Speko takes BCP-47 tags directly, so the enum value passes through."""
        return str(language.value)

    async def start(self, frame: StartFrame):
        """Open the HTTP session, if this service owns one."""
        await super().start(frame)
        self._playback_buffered_until = 0.0
        if self._owns_session and self._session is None:
            self._session = aiohttp.ClientSession()

    async def stop(self, frame: EndFrame):
        """Release any in-flight response on a graceful end."""
        await super().stop(frame)
        self._abort_active_response()
        self._playback_buffered_until = 0.0

    async def cancel(self, frame: CancelFrame):
        """Release any in-flight response on cancellation."""
        await super().cancel(frame)
        self._abort_active_response()
        self._playback_buffered_until = 0.0

    async def cleanup(self):
        """Close the owned HTTP session at teardown."""
        await super().cleanup()
        self._abort_active_response()
        self._playback_buffered_until = 0.0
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
        self._playback_buffered_until = 0.0
        await super()._handle_interruption(frame, direction)

    def _abort_active_response(self) -> None:
        response = self._active_response
        self._active_response = None
        if response is not None and not response.closed:
            # `close()` (not `release()`) so the connection is dropped rather
            # than drained and returned to the pool.
            response.close()

    async def _keep_audio_context_alive(self, context_id: str) -> None:
        """Prevent Pipecat's idle watchdog from splitting live synthesis.

        Pipecat's audio-context watchdog measures time between queued frames,
        while this service's inter-chunk deadline also credits audio already
        queued for playback. A healthy provider can therefore pause longer
        than Pipecat's default three seconds without creating audible silence.
        Refresh the context while ``run_tts`` still owns the request; the
        request's first-output and inter-chunk clocks remain the bounds on the
        upstream, and the task is cancelled when that request exits.
        """
        timeout = self._stop_frame_timeout_s
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return

        interval = timeout / 2
        while self.audio_context_available(context_id):
            self._refresh_audio_context(context_id)
            await asyncio.sleep(interval)

    def _build_payload(self, text: str) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text}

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
        if isinstance(settings.spoken_form, bool) and not self._warned_spoken_form:
            warnings.warn(
                "SpekoTTSService.Settings(spoken_form=...) is deprecated and ignored; "
                "the v1 router does not support spoken-form normalization.",
                DeprecationWarning,
                stacklevel=2,
            )
            self._warned_spoken_form = True
        return payload

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            **self._policy.headers(stage="tts"),
        }
        if isinstance(self._settings.language, str) and self._settings.language:
            headers["X-Speko-Language"] = self._settings.language
        if self._session_id:
            headers["X-Session-Id"] = self._session_id
        return headers

    async def _audio_chunks(self, response: aiohttp.ClientResponse) -> AsyncIterator[bytes]:
        """Yield non-empty body chunks and reject a byte-empty success.

        Timing is intentionally enforced around the audio-frame generator, not
        here. Receiving bytes is not success when content handling, alignment,
        or a streaming resampler has not produced a playable frame yet.
        """
        produced = False
        async for chunk in response.content.iter_any():
            if not chunk:
                continue
            produced = True
            yield chunk

        if not produced:
            raise SilentUpstreamError(
                "upstream completed the request with zero audio bytes "
                f"(provider={self._route.provider if self._route else 'unknown'})"
            )

    def _first_playable_timeout(self) -> SilentUpstreamError:
        """Build the recoverable error used by every first-output wait path."""
        return SilentUpstreamError(
            f"no audio within {self._first_byte_timeout_s}s of the request; "
            "no playable audio frame was emitted "
            f"(provider={self._route.provider if self._route else 'unknown'})"
        )

    async def _next_timed_audio_frame(
        self,
        iterator: AsyncIterator[Frame],
        *,
        first_output: bool,
        deadline: float | None,
        buffered_audio_s: float = 0.0,
    ) -> Frame:
        """Read the next playable frame under the applicable output clock."""
        if first_output:
            timeout = None if deadline is None else deadline - time.monotonic()
            if timeout is not None and timeout <= 0:
                raise self._first_playable_timeout()
        else:
            timeout = (
                None
                if self._inter_chunk_timeout_s is None
                else self._inter_chunk_timeout_s + max(0.0, buffered_audio_s)
            )

        try:
            if timeout is None:
                return await iterator.__anext__()
            return await _await_receive(iterator.__anext__(), timeout)
        except _TTSReceiveDeadlineElapsed as exc:
            if first_output:
                raise self._first_playable_timeout() from exc
            raise StalledUpstreamError(
                "no playable audio after buffered playback plus "
                f"{self._inter_chunk_timeout_s}s of grace "
                f"(provider={self._route.provider if self._route else 'unknown'})"
            ) from exc

    async def _read_error_detail(
        self, response: aiohttp.ClientResponse, deadline: float | None
    ) -> str:
        """Read at most 500 error bytes without introducing an unbounded wait."""
        if deadline is None:
            # Disabling the audio deadline must not create an unrelated
            # infinite wait on a non-200 body. Keep detail only when it arrived
            # with the headers.
            try:
                body = response.content.read_nowait(500)
            except (aiohttp.ClientError, RuntimeError):
                body = b""
            if not body:
                return "error body unavailable without waiting"
            return _decode_error_body(response, body)

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return f"error body did not complete within {self._first_byte_timeout_s}s"

        try:
            body = await _await_receive(response.content.read(500), remaining)
        except _TTSReceiveDeadlineElapsed:
            return f"error body did not complete within {self._first_byte_timeout_s}s"

        return _decode_error_body(response, body)

    @staticmethod
    def _pcm_sample_rate(content_type: str | None) -> int:
        """Validate raw PCM metadata and resolve the provider sample rate."""
        media_type, *raw_parameters = (content_type or "").split(";")
        if media_type.strip().lower() != "audio/pcm":
            raise InvalidAudioResponseError(
                f"expected Content-Type audio/pcm, received {content_type or 'no Content-Type'}"
            )

        declared_rate: int | None = None
        for raw_parameter in raw_parameters:
            name, separator, raw_value = raw_parameter.strip().partition("=")
            if name.strip().lower() != "rate":
                continue
            if declared_rate is not None:
                raise InvalidAudioResponseError("Content-Type declares multiple PCM rates")
            value = raw_value.strip()
            if (
                not separator
                or not value
                or (value.startswith('"') and not value.endswith('"'))
                or (value.endswith('"') and not value.startswith('"'))
            ):
                raise InvalidAudioResponseError("Content-Type has an invalid PCM rate")
            if value.startswith('"'):
                value = value[1:-1]
            if not value.isascii() or not value.isdigit() or len(value) > 5:
                raise InvalidAudioResponseError("Content-Type has an invalid PCM rate")
            declared_rate = int(value)

        sample_rate = DEFAULT_PCM_SAMPLE_RATE if declared_rate is None else declared_rate
        if not MIN_PCM_SAMPLE_RATE <= sample_rate <= MAX_PCM_SAMPLE_RATE:
            raise InvalidAudioResponseError(
                f"PCM rate {sample_rate} Hz is outside the supported "
                f"{MIN_PCM_SAMPLE_RATE}-{MAX_PCM_SAMPLE_RATE} Hz range"
            )
        return sample_rate

    async def _post_synthesis(
        self,
        url: str,
        text: str,
        deadline: float | None,
    ) -> tuple[
        aiohttp.ClientResponse,
        _SynthesisResponseGuard,
        asyncio.Future[aiohttp.ClientResponse],
    ]:
        """Acquire response headers without joining caller trace callbacks."""
        if self._session is None:
            raise RuntimeError(f"{self} has no HTTP session; start() was not called.")

        guard = _SynthesisResponseGuard(self._session.raise_for_status)
        request_task = asyncio.ensure_future(
            self._session.post(
                url,
                json=self._build_payload(text),
                headers=self._headers(),
                allow_redirects=False,
                raise_for_status=guard.capture,
                # This service owns first-output and inter-chunk budgets. A
                # caller session's wall clock must not replace those clocks.
                timeout=aiohttp.ClientTimeout(total=None),
            )
        )
        response_ready_task = asyncio.create_task(guard.ready.wait())
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        try:
            done, _ = await asyncio.wait(
                {request_task, response_ready_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException:
            if not response_ready_task.done():
                response_ready_task.add_done_callback(_consume_future)
                response_ready_task.cancel()
            guard.discard(request_task)
            await asyncio.sleep(0)
            raise

        if response_ready_task in done:
            _consume_future(response_ready_task)
            response = guard.hand_off()
            guard.observe(request_task)
            return response, guard, request_task

        if request_task not in done:
            response_ready_task.add_done_callback(_consume_future)
            response_ready_task.cancel()
            guard.discard(request_task)
            await asyncio.sleep(0)
            raise _TTSReceiveDeadlineElapsed

        if not response_ready_task.done():
            response_ready_task.add_done_callback(_consume_future)
            response_ready_task.cancel()
        try:
            response = request_task.result()
        except BaseException:
            guard.discard(request_task)
            raise
        return guard.hand_off(response), guard, request_task

    def _flush_resampler_tail(
        self,
        resampler: Any,
        in_sample_rate: int | None,
    ) -> bytes:
        """Finish Pipecat's streaming SOXR response and return its held tail.

        Pipecat 1.6's generic iterator never marks the final SOXR chunk, so the
        VHQ filter can retain all of a short 24 kHz to 8 kHz utterance. Each
        synthesize response is an independent stream: flush it exactly once at
        EOF and clear the implementation state before the next response.

        Custom resamplers implementing only Pipecat's public ``resample``
        method are assumed not to buffer an inaccessible tail.
        """
        if not in_sample_rate or in_sample_rate == self.sample_rate:
            return b""
        if not isinstance(resampler, SOXRStreamAudioResampler):
            return b""
        stream = resampler._soxr_stream  # noqa: SLF001 - Pipecat 1.6 has no flush API
        if stream is None:
            return b""
        try:
            tail = stream.resample_chunk(np.empty(0, dtype=np.int16), last=True)
            return tail.astype(np.int16).tobytes()
        finally:
            # A ResampleStream cannot accept more input after last=True.
            resampler._soxr_stream = None  # noqa: SLF001
            resampler._in_rate = None  # noqa: SLF001
            resampler._out_rate = None  # noqa: SLF001

    async def _stream_audio_frames_with_eof_flush(
        self,
        iterator: AsyncIterator[bytes],
        *,
        in_sample_rate: int | None,
        context_id: str,
    ) -> AsyncGenerator[Frame, None]:
        """Resample one independent response and emit its final filter tail."""
        # Speko can route adjacent requests to providers with different native
        # rates. Pipecat's default SOXR object rejects a new rate pair after it
        # has been initialized, so each response needs its own stream state.
        # Preserve an explicitly injected custom resampler for tests or callers
        # that own its lifecycle.
        resampler = (
            create_stream_resampler()
            if isinstance(self._resampler, SOXRStreamAudioResampler)
            else self._resampler
        )
        buffer = bytearray()

        async for chunk in iterator:
            if self._interrupted:
                return
            buffer.extend(chunk)
            aligned_length = len(buffer) & ~1
            if aligned_length == 0:
                continue
            audio = bytes(buffer[:aligned_length])
            del buffer[:aligned_length]
            if in_sample_rate and in_sample_rate != self.sample_rate:
                audio = await resampler.resample(
                    audio,
                    in_sample_rate,
                    self.sample_rate,
                )
            if audio and not self._interrupted:
                yield TTSAudioRawFrame(
                    audio,
                    self.sample_rate,
                    1,
                    context_id=context_id,
                )

        if self._interrupted:
            return

        if buffer:
            if len(buffer) % 2:
                raise InvalidAudioResponseError(
                    "PCM16 body ended with an incomplete one-byte sample"
                )
            audio = bytes(buffer)
            if in_sample_rate and in_sample_rate != self.sample_rate:
                audio = await resampler.resample(
                    audio,
                    in_sample_rate,
                    self.sample_rate,
                )
            if audio and not self._interrupted:
                yield TTSAudioRawFrame(
                    audio,
                    self.sample_rate,
                    1,
                    context_id=context_id,
                )

        if self._interrupted:
            return
        tail = self._flush_resampler_tail(resampler, in_sample_rate)
        if tail and not self._interrupted:
            yield TTSAudioRawFrame(
                tail,
                self.sample_rate,
                1,
                context_id=context_id,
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

        url = service_url(self._base_url, "synthesize")
        started = time.monotonic()
        deadline = (
            None if self._first_byte_timeout_s is None else started + self._first_byte_timeout_s
        )
        response: aiohttp.ClientResponse | None = None
        response_guard: _SynthesisResponseGuard | None = None
        request_task: asyncio.Future[aiohttp.ClientResponse] | None = None
        # Collected rather than yielded inline, so the interruption check below
        # is applied to every failure path in one place.
        error: str | None = None
        self._interrupted = False
        # Pipecat's context watchdog has a fixed idle window (3s by default),
        # but Speko deliberately permits a longer network gap while already
        # queued PCM is still playing. Keep the existing start/stop context
        # alive for exactly the lifetime of this synthesis so a late healthy
        # chunk cannot escape its TTSStartedFrame/TTSStoppedFrame bracket.
        context_keepalive_task = asyncio.create_task(
            self._keep_audio_context_alive(context_id)
        )

        try:
            # The deadline starts before connect and stays active through
            # headers, response parsing, and the first playable frame. The
            # explicit task/guard keeps caller trace callbacks outside it.
            response, response_guard, request_task = await self._post_synthesis(
                url, text, deadline
            )

            self._active_response = response

            # Record the latest response even when it is terminal. Missing
            # headers become unknown/unknown instead of retaining stale
            # attribution from a prior successful synthesis.
            self._route = parse_route_headers(response.headers)
            if response.status != 200:
                body = await self._read_error_detail(response, deadline)
                if self._interrupted:
                    return
                yield ErrorFrame(error=f"Speko synthesize failed ({response.status}): {body}")
                return

            in_sample_rate = self._pcm_sample_rate(response.headers.get("Content-Type"))
            await self.start_tts_usage_metrics(text)
            logger.debug(
                f"{self}: route={self._route.route} reason={self._route.reason} "
                f"failovers={self._route.failover_count} "
                f"first_byte_ms={self._route.first_byte_ms}"
            )

            audio_frames = 0
            frame_iterator = self._stream_audio_frames_with_eof_flush(
                self._audio_chunks(response),
                in_sample_rate=in_sample_rate,
                context_id=context_id,
            )
            while True:
                if self._interrupted:
                    return
                try:
                    frame = await self._next_timed_audio_frame(
                        frame_iterator,
                        first_output=audio_frames == 0,
                        deadline=deadline,
                        buffered_audio_s=max(
                            0.0, self._playback_buffered_until - time.monotonic()
                        ),
                    )
                except StopAsyncIteration:
                    break
                if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                    audio_frames += 1
                    if audio_frames == 1:
                        # The first-output clock includes response parsing,
                        # sample alignment, and resampling. Raw bytes alone do
                        # not stop it; a transport-playable frame does.
                        await self.stop_ttfb_metrics()
                    # A large frame can contain seconds of audio already queued
                    # for playback. Give the provider that real playback credit
                    # before declaring the following network gap a stall.
                    queued_at = time.monotonic()
                    frame_duration_s = len(frame.audio) / (
                        2 * frame.sample_rate * frame.num_channels
                    )
                    self._playback_buffered_until = (
                        max(self._playback_buffered_until, queued_at) + frame_duration_s
                    )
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

        except _TTSReceiveDeadlineElapsed:
            # The request itself never produced a response object.
            error = (
                f"Speko synthesize produced no response within "
                f"{self._first_byte_timeout_s}s; failing over."
            )
        except InvalidAudioResponseError as exc:
            error = f"Speko synthesize returned an invalid audio response: {exc}"
        except SilentUpstreamError as exc:
            # The #5026 shape: a request that succeeds and says nothing. Pipecat
            # failover is driven only by ErrorFrame, so this is the frame that
            # makes a silent upstream visible to ServiceSwitcherStrategyFailover
            # instead of leaving a dead call on the line.
            error = f"Speko synthesize returned no audio: {exc}"
        except StalledUpstreamError as exc:
            error = f"Speko synthesize audio stream stalled: {exc}"
        except asyncio.CancelledError:
            # Barge-in. Never swallowed: the base class needs the cancellation
            # to unwind the turn.
            raise
        except aiohttp.ClientError as exc:
            error = f"Speko synthesize transport error: {exc}"
        finally:
            await _cancel_receive_task(context_keepalive_task)
            if self._active_response is response:
                self._active_response = None
            if response is not None and not response.closed:
                response.close()
            if response_guard is not None and request_task is not None:
                response_guard.discard(request_task)
                await asyncio.sleep(0)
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
