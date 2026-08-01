#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko speech-to-text service for Pipecat.

Speaks the `GET /v1/transcribe/stream` websocket protocol:

* client sends one TEXT frame `{"type": "config", "language": ..., ...}`
* client sends BINARY frames: a WAV header once, then continuous PCM
* client sends `{"type": "end"}` when the audio is done
* server sends TEXT frames `{"type": "ready" | "transcript" | "error" | "end"}`

Transcripts arrive on the receive loop rather than as return values, so
`run_stt` yields `None` and pushes frames asynchronously - the same shape the
first-party streaming services use.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import warnings
from collections.abc import AsyncGenerator, Awaitable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import websockets
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.settings import NOT_GIVEN, STTSettings, _NotGiven
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from websockets.asyncio.client import connect as _WebSocketConnect
from websockets.exceptions import SecurityError
from websockets.protocol import State
from websockets.uri import parse_uri

from .common import (
    USER_AGENT,
    RouteInfo,
    parse_route_headers,
    resolve_base_url,
    to_websocket_url,
    wav_header,
)
from .policy import SpekoPolicy, coerce_policy

__all__ = [
    "DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S",
    "SpekoSTTService",
    "SpekoSTTSettings",
]

# How long a graceful stop waits for the gateway to finish the stream after
# `{"type": "end"}`.
#
# Measured against api.speko.dev: the gateway answers `end` with the final
# transcript and then its own `end`, both ~209ms later (median of 14 sessions;
# 206-295ms). Sending `end` and closing the socket in the same breath therefore
# drops the last thing the user said, every time.
#
# 2.0s, not 0.3s, because this is a teardown safety ceiling rather than an
# estimate of the current fixed Deepgram route. It leaves room for network and
# deployment variance without turning a graceful close into an unbounded wait.
#
# It is a ceiling, not a cost: the wait ends the instant the gateway's `end`
# frame arrives, so the common case pays ~210ms and only a gateway that never
# answers pays the full 2.0s. The ceiling is where it is because the wait sits
# on the shutdown path, and past a couple of seconds a teardown stops reading
# as "closing" and starts reading as "hung".
DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S = 2.0
_CONTROL_TEARDOWN_TIMEOUT_S = 0.25


class _STTTeardownDeadlineElapsed(TimeoutError):
    """A teardown operation did not finish inside its shared wall clock."""


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    """Retire a detached, cancelled teardown task without warning noise."""
    try:
        task.result()
    except BaseException:
        return


async def _await_before_deadline(awaitable: Awaitable[Any], deadline: float) -> Any:
    """Await work until a monotonic deadline without joining cancellation."""
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait(
            {task},
            timeout=max(0.0, deadline - time.monotonic()),
        )
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(_consume_task_result)
        raise
    if task not in done:
        task.cancel()
        task.add_done_callback(_consume_task_result)
        raise _STTTeardownDeadlineElapsed
    return task.result()


async def _retire_task_before_deadline(
    task: asyncio.Task[Any], deadline: float
) -> None:
    """Cancel a background task without letting it extend teardown.

    Pipecat's general task manager uses ``wait_for`` when cancelling tasks.
    A third-party coroutine that suppresses ``CancelledError`` can make that
    wait exceed its nominal timeout. Teardown needs a hard wall clock, so this
    helper observes completion with ``asyncio.wait`` and detaches at the
    deadline instead of joining an uncooperative coroutine.
    """
    if task.done():
        _consume_task_result(task)
        return

    task.cancel()
    try:
        done, _ = await asyncio.wait(
            {task},
            timeout=max(0.0, deadline - time.monotonic()),
        )
    except asyncio.CancelledError:
        task.add_done_callback(_consume_task_result)
        raise
    if task not in done:
        task.add_done_callback(_consume_task_result)
        raise _STTTeardownDeadlineElapsed
    _consume_task_result(task)


async def _retire_awaitable_without_peer_wait(awaitable: Awaitable[Any]) -> None:
    """Give prompt cleanup one loop turn, then cancel and detach it.

    This is for a setup task that is already handling cancellation. It lets a
    local, non-blocking ``close()`` finish, but never joins a peer-controlled
    close handshake or a coroutine that suppresses its own cancellation.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        task.cancel()
        task.add_done_callback(_consume_task_result)
        raise
    if task.done():
        _consume_task_result(task)
        return
    task.cancel()
    task.add_done_callback(_consume_task_result)


class _AuthenticatedWebSocketConnect(_WebSocketConnect):
    """A WebSocket connector that keeps STT credentials on one origin.

    ``websockets`` 16 follows valid redirects by default. It strips a small
    credential set on cross-origin redirects, but doesn't strip Speko routing
    or session headers. An STT handshake is authenticated, so redirects may
    change only the path or query on the original scheme, host, and effective
    port.
    """

    def process_redirect(self, exc: Exception) -> Exception | str:
        """Allow same-origin redirects and reject every origin change."""
        old_uri = parse_uri(self.uri)
        original_headers = self.additional_headers
        redirect = super().process_redirect(exc)
        if not isinstance(redirect, str):
            return redirect

        new_uri = parse_uri(redirect)
        old_origin = (old_uri.secure, old_uri.host, old_uri.port)
        new_origin = (new_uri.secure, new_uri.host, new_uri.port)
        if old_origin != new_origin:
            # websockets 16 replaces additional_headers while stripping its
            # built-in credential names. Restore the untouched collection so
            # a rejected redirect cannot alter caller-owned connection state.
            self.additional_headers = original_headers
            return SecurityError(
                "refusing cross-origin WebSocket redirect from "
                f"{self.uri} to {redirect} for authenticated Speko STT"
            )
        return redirect


# Kept as a module-level seam because connection-lifecycle tests replace the
# connector with deterministic partial sockets.
websocket_connect = _AuthenticatedWebSocketConnect


@dataclass
class SpekoSTTSettings(STTSettings):
    """Runtime-updatable settings for :class:`SpekoSTTService`.

    Parameters:
        model: Ignored. The router's `/v1/transcribe/stream` config frame has
            no model field, and the current streaming route selects Deepgram
            directly instead of honoring `X-Speko-Allow`. Setting this field
            warns once rather than pretending an allowlist can replace the
            unsupported model pin.
        language: Provider-facing recognition language sent as
            `sttOptions.language`. Routing language remains the
            `X-Speko-Language` request header.
        keywords: Deprecated 0.1 compatibility field. Accepted so existing
            settings objects keep constructing, but ignored with a warning
            because the current router exposes no vocabulary-bias control.
        prompt: Deprecated 0.1 compatibility field. Accepted so existing
            settings objects keep constructing, but ignored with a warning
            because the current router exposes no realtime prompt control.
    """

    keywords: list[str] | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)
    prompt: str | None | _NotGiven = field(default_factory=lambda: NOT_GIVEN)

    _aliases: ClassVar[dict[str, str]] = {}


class SpekoSTTService(WebsocketSTTService):
    """Streaming transcription routed by Speko.

    Example::

        stt = SpekoSTTService(
            api_key=os.environ["SPEKO_API_KEY"],
            policy=SpekoPolicy(language="en"),
        )
    """

    Settings = SpekoSTTSettings
    _settings: SpekoSTTSettings

    def __init__(
        self,
        *,
        api_key: str,
        policy: SpekoPolicy | Mapping[str, Any] | None = None,
        base_url: str | None = None,
        interim_results: bool = True,
        confidence_threshold: float = 0.5,
        send_flush_on_speech_end: bool = False,
        keepalive_timeout: float | None = None,
        final_transcript_timeout_s: float | None = DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S,
        session_id: str | None = None,
        ttfs_p99_latency: float | None = None,
        sample_rate: int | None = None,
        settings: SpekoSTTSettings | None = None,
        **kwargs,
    ):
        """Initialize the Speko speech-to-text service.

        Args:
            api_key: Speko API key.
            policy: Optional request overrides. Streaming STT forwards only an
                explicit language. Objective and provider allowlists warn and
                are omitted because this endpoint always selects Deepgram;
                nonempty deny lists and any maximum price are rejected because
                silently ignoring either would violate a hard constraint.
            base_url: Versioned API base. Defaults to `SPEKO_BASE_URL`, then
                `https://api.speko.ai/v1`.
            interim_results: Ask for partial transcripts as words arrive, not
                only endpointed finals.
            confidence_threshold: Drop transcripts below this confidence.
                Providers that report no confidence send 1.0 and are unaffected.
                Set to 0 to keep everything.
            send_flush_on_speech_end: Compatibility-only legacy option. The
                production router recognizes `{"type": "end"}` rather than a
                flush control frame, so a true value is ignored with a
                deprecation warning.
            keepalive_timeout: Accepted for Pipecat constructor compatibility,
                but disabled with a warning. The streaming protocol has no
                out-of-band keepalive frame, so silence would be indistinguishable
                from caller audio after the one WAV header.
            final_transcript_timeout_s: Whole graceful-stop deadline in
                seconds, covering the `{"type": "end"}` send, final gateway
                response, and websocket close. Default 2.0; see
                `DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S`. `None` skips the final
                response wait while retaining a short local close bound.
                Cancellation never waits on peer-controlled I/O.
            session_id: Optional `X-Session-Id` header value.
            ttfs_p99_latency: Measured P99 seconds from speech end to final
                transcript, broadcast on `STTMetadataFrame` for the turn-stop
                strategy. Left unset because deployment and network latency
                still vary even though this endpoint currently selects
                Deepgram directly. Pipecat's 1.0s default is the safe assumption
                until you measure your own traffic.
            sample_rate: Input sample rate. Taken from the `StartFrame` when
                omitted.
            settings: Runtime-updatable settings.
            **kwargs: Passed to
                :class:`~pipecat.services.stt_service.WebsocketSTTService`.
        """
        # Store mode needs every field populated; the caller's object is a
        # sparse delta merged over it.
        default_settings = SpekoSTTSettings(
            model=None,
            language=None,
            keywords=None,
            prompt=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            # Pipecat's keepalive is raw silence. This endpoint treats every
            # binary byte after its one WAV header as caller audio, so there is
            # no protocol-safe place to inject it.
            keepalive_timeout=None,
            **kwargs,
        )

        self._api_key = api_key
        self._policy = coerce_policy(policy)
        self._base_url = resolve_base_url(base_url)
        self._ws_url = to_websocket_url(self._base_url, "transcribe/stream")
        self._interim_results = interim_results
        self._confidence_threshold = confidence_threshold
        self._warned_legacy_options: set[str] = set()
        self._warned_unsupported_options: set[str] = set()
        if keepalive_timeout is not None:
            self._warn_unsupported_option(
                "keepalive_timeout",
                "keepalive_timeout is disabled: /v1/transcribe/stream has no "
                "out-of-band keepalive frame, and injected silence would be "
                "indistinguishable from caller audio",
            )
        self._validate_streaming_policy()
        if send_flush_on_speech_end:
            self._warn_legacy_option(
                "send_flush_on_speech_end",
                "the current router does not expose the 0.1 flush control frame",
            )
        self._warn_legacy_setting("keywords", self._settings.keywords)
        self._warn_legacy_setting("prompt", self._settings.prompt)
        self._warn_ignored_stt_objective()
        self._warn_ignored_stt_allowlist()
        self._warn_ignored_setting("model", self._settings.model)
        if final_transcript_timeout_s is not None and (
            isinstance(final_transcript_timeout_s, bool)
            or not isinstance(final_transcript_timeout_s, (int, float))
            or not math.isfinite(final_transcript_timeout_s)
            or final_transcript_timeout_s <= 0
        ):
            raise ValueError(
                "final_transcript_timeout_s must be finite and positive, "
                "or None to skip the wait."
            )
        self._final_transcript_timeout_s = final_transcript_timeout_s
        self._session_id = session_id

        self._receive_task = None
        self._configured = False
        self._wav_header_sent = False
        # The WAV header and its first PCM payload are one wire transaction, so
        # concurrent caller sends cannot both observe an unsent header.
        self._audio_send_lock = asyncio.Lock()
        self._provider: str | None = None
        self._model: str | None = None
        self._route: RouteInfo | None = None
        # The language negotiated by the currently connected socket. Runtime
        # settings can change before Pipecat's turn-safe reconnect runs, so
        # transcript attribution must not read the desired setting directly.
        self._active_language: str | None = None
        # Set when the receive loop is over, whatever ended it. `stop()` waits
        # on this so a final transcript still in flight is not thrown away.
        self._stream_finished = asyncio.Event()
        # A graceful stop shares one deadline across its `end` send, final
        # transcript wait, and close handshake. Cancellation sets this to the
        # current instant so an uncooperative peer cannot delay teardown.
        self._teardown_deadline: float | None = None

    def can_generate_metrics(self) -> bool:
        """Whether this service reports TTFB and usage metrics.

        Returns:
            True.
        """
        return True

    @property
    def policy(self) -> SpekoPolicy:
        """The request policy validated for this streaming service."""
        return self._policy

    @property
    def provider(self) -> str | None:
        """Upstream provider the gateway selected, once `ready` has arrived."""
        return self._provider

    @property
    def route(self) -> RouteInfo | None:
        """Routing telemetry from the websocket handshake, or `None` yet."""
        return self._route

    def language_to_service_language(self, language: Language) -> str | None:
        """Speko takes BCP-47 tags directly, so the enum value passes through."""
        return str(language.value)

    async def _update_settings(self, delta: STTSettings) -> dict[str, Any]:
        """Apply runtime settings and reconnect when recognition language changes.

        Pipecat defers the reconnect until the current user turn ends when audio
        is in flight. Model changes remain local because this adapter's realtime
        wire protocol has no model field.
        """
        changed = await super()._update_settings(delta)
        for name in ("keywords", "prompt"):
            if name in changed:
                self._warn_legacy_setting(name, getattr(self._settings, name))
        if "model" in changed:
            self._warn_ignored_setting("model", self._settings.model)
        if "language" in changed:
            await self._request_reconnect()
        return changed

    def _warn_legacy_setting(self, name: str, value: Any) -> None:
        """Warn once when a removed 0.1 setting would otherwise be silent."""
        if value is None or value is NOT_GIVEN:
            return
        self._warn_legacy_option(
            f"settings.{name}",
            f"the current router does not expose a realtime {name} control",
        )

    def _warn_legacy_option(self, name: str, reason: str) -> None:
        """Emit one compatibility warning per service and legacy option."""
        if name in self._warned_legacy_options:
            return
        self._warned_legacy_options.add(name)
        warnings.warn(
            f"SpekoSTTService {name} is accepted for 0.1 compatibility but ignored: "
            f"{reason}.",
            DeprecationWarning,
            stacklevel=3,
        )

    def _validate_streaming_policy(self) -> None:
        """Reject constraints that the fixed-provider stream cannot enforce."""
        if self._policy.deny:
            raise ValueError(
                "SpekoSTTService cannot enforce a nonempty policy.deny: the "
                "current /v1/transcribe/stream Router always selects Deepgram "
                "and ignores X-Speko-Deny. Remove the constraint or use an "
                "endpoint that supports provider selection."
            )
        if self._policy.max_price is not None:
            raise ValueError(
                "SpekoSTTService cannot enforce policy.max_price: the current "
                "/v1/transcribe/stream Router always selects Deepgram and "
                "ignores X-Speko-Max-Price. Remove the constraint or use an "
                "endpoint that supports price constraints."
            )

    def _warn_ignored_stt_objective(self) -> None:
        """Warn once when an STT objective cannot influence the fixed route."""
        if self._policy.objective is None and self._policy.optimize_for is None:
            return
        self._warn_unsupported_option(
            "policy.objective",
            "policy objective is ignored: the current /v1/transcribe/stream "
            "Router always selects Deepgram and does not honor "
            "X-Speko-Objective, so the adapter will not send that header",
        )

    def _warn_ignored_stt_allowlist(self) -> None:
        """Warn once when a current or legacy STT allowlist cannot take effect."""
        if not self._policy.allow and not self._policy.stt:
            return
        self._warn_unsupported_option(
            "policy.allowlist",
            "policy allowlist is ignored: the current /v1/transcribe/stream "
            "Router always selects Deepgram and does not honor X-Speko-Allow, "
            "so the adapter will not send that header. Legacy policy.stt "
            "remains accepted for 0.1 construction compatibility",
        )

    def _warn_ignored_setting(self, name: str, value: Any) -> None:
        """Warn once when a supported settings shape has no streaming wire."""
        if value is None or value is NOT_GIVEN:
            return
        if name == "model":
            self._warn_unsupported_option(
                "settings.model",
                f"settings.model={value!r} is ignored: the streaming config has "
                "no model field and its Router always selects Deepgram rather "
                "than honoring X-Speko-Allow; no replacement allowlist pin will "
                "be attempted",
            )

    def _warn_unsupported_option(self, key: str, message: str) -> None:
        """Emit one runtime warning per unsupported option and service."""
        if key in self._warned_unsupported_options:
            return
        self._warned_unsupported_options.add(key)
        warnings.warn(
            f"SpekoSTTService {message}.",
            RuntimeWarning,
            stacklevel=3,
        )

    def _policy_headers(self) -> dict[str, str]:
        """Return only the explicit STT language override."""
        self._validate_streaming_policy()
        self._warn_ignored_stt_objective()
        self._warn_ignored_stt_allowlist()
        language = self._policy.language_override
        return {"X-Speko-Language": language} if language is not None else {}

    async def start(self, frame: StartFrame):
        """Open the streaming session."""
        await super().start(frame)
        try:
            await self._connect()
        except Exception as exc:  # noqa: BLE001 - report once, then preserve failure
            await self.push_error(
                error_msg=f"Unable to connect to Speko: {exc}",
                exception=exc,
            )
            raise

    async def stop(self, frame: EndFrame):
        """Finish the stream, collect the last transcript, then disconnect.

        A graceful end is the one teardown where something the user said is
        still in flight. The gateway finalizes on `{"type": "end"}` and answers
        ~210ms later, so sending `end` and closing the socket in the same breath
        loses the last turn. `cancel()` deliberately does not wait: the base
        class drops the session on the spot, which is what a cancellation is
        for.
        """
        timeout = self._final_transcript_timeout_s
        budget = timeout if timeout is not None else _CONTROL_TEARDOWN_TIMEOUT_S
        self._teardown_deadline = time.monotonic() + budget
        try:
            await self._finish_stream(
                deadline=self._teardown_deadline,
                wait_for_final=timeout is not None,
            )
        except asyncio.CancelledError:
            # Pipecat preempts an in-progress EndFrame task before it invokes
            # this service's `cancel()`. Convert that framework cancellation
            # into the same immediate local abort now; otherwise the `finally`
            # cleanup below could still spend the original graceful deadline.
            self._teardown_deadline = time.monotonic()
            self._disconnecting = True
            websocket = self._websocket
            if websocket is not None:
                self._abort_websocket(websocket)
            raise
        finally:
            # A failed or cancelled `end` send must not retain the live socket.
            # Preserve the original exception after the base lifecycle has had
            # its one guaranteed chance to disconnect.
            try:
                await super().stop(frame)
            finally:
                self._teardown_deadline = None

    async def cancel(self, frame: CancelFrame):
        """Abort the stream without waiting for peer-controlled I/O."""
        self._teardown_deadline = time.monotonic()
        self._disconnecting = True
        websocket = self._websocket
        if websocket is not None:
            # Break pending send/receive I/O before retiring their tasks. The
            # task coroutines still get cancelled below, but cancellation is
            # never trusted as the mechanism that releases network I/O.
            self._abort_websocket(websocket)
        try:
            await super().cancel(frame)
        finally:
            self._teardown_deadline = None

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Forward audio to the gateway.

        Args:
            audio: Raw 16-bit mono PCM at `self.sample_rate`.

        Yields:
            None. Transcripts arrive on the websocket receive loop and are
            pushed from there, which is the streaming contract - see
            `_receive_messages`.
        """
        await self.start_processing_metrics()
        if await self._send_audio(audio):
            yield None
        else:
            yield ErrorFrame(
                error="Speko transcription audio was not sent because the stream disconnected",
                processor=self,
            )

    #
    # Connection
    #

    async def _connect(self):
        previous_route = self._route
        previous_provider = self._provider
        previous_model = self._model
        try:
            await self._connect_websocket()
            await super()._connect()
            if self._websocket and not self._receive_task:
                self._receive_task = self.create_task(
                    self._receive_task_handler(self._report_error)
                )
        except BaseException:
            # A successful config send is still not a usable service until the
            # base keepalive and receive-loop setup complete. Treat the entire
            # sequence transactionally so task-creation failure or cancellation
            # cannot retain a configured socket with nobody reading it.
            try:
                await self._disconnect()
            except BaseException as cleanup_error:
                logger.warning(f"{self}: error rolling back failed connection: {cleanup_error}")
                await self._disconnect_websocket()
            self._route = previous_route
            self._provider = previous_provider
            self._model = previous_model
            raise

    async def _disconnect(self):
        await super()._disconnect()
        receive_task = self._receive_task
        self._receive_task = None
        if receive_task and receive_task is not asyncio.current_task():
            deadline = self._teardown_deadline
            if deadline is None:
                deadline = time.monotonic() + _CONTROL_TEARDOWN_TIMEOUT_S
            try:
                await _retire_task_before_deadline(receive_task, deadline)
            except _STTTeardownDeadlineElapsed:
                logger.warning(f"{self}: receive task exceeded its teardown budget")
                websocket = self._websocket
                if websocket is not None:
                    self._abort_websocket(websocket)
        await self._disconnect_websocket()

    async def _cancel_keepalive_task(self):
        """Retire keepalive inside the same hard teardown deadline."""
        keepalive_task = self._keepalive_task
        self._keepalive_task = None
        if keepalive_task is None or keepalive_task is asyncio.current_task():
            return

        teardown_deadline = self._teardown_deadline
        deadline = teardown_deadline
        if deadline is None:
            deadline = time.monotonic() + _CONTROL_TEARDOWN_TIMEOUT_S
        try:
            await _retire_task_before_deadline(keepalive_task, deadline)
        except _STTTeardownDeadlineElapsed:
            logger.warning(f"{self}: keepalive task exceeded its teardown budget")
            # During automatic reconnect Pipecat retires the old keepalive only
            # after opening the replacement socket. Never abort that new socket
            # for an old task; a real stop/cancel has an explicit shared deadline
            # and may safely abort the connection it is tearing down.
            if teardown_deadline is not None:
                websocket = self._websocket
                if websocket is not None:
                    self._abort_websocket(websocket)

    async def _try_reconnect(self, max_retries: int = 3, report_error=None) -> bool:
        """Buffer input across receive-loop reconnects and replay it in order."""
        if self._reconnecting:
            logger.warning(f"{self}: reconnect already in progress")
            return False

        self._reconnect_audio_buffer.clear()
        self._reconnecting = True
        success = False
        try:
            success = await super()._try_reconnect(
                max_retries=max_retries,
                report_error=report_error,
            )
            if success:
                await self._replay_reconnect_audio()
            elif self._reconnect_audio_buffer:
                count = len(self._reconnect_audio_buffer)
                # Stop buffering before reporting the loss. The callback is an
                # await boundary; audio arriving there must take run_stt's
                # fail-closed unconfigured path instead of entering a buffer
                # that this reconnect cycle is about to clear.
                self._reconnect_audio_buffer.clear()
                self._reconnecting = False
                error = ErrorFrame(
                    error=(
                        f"Speko transcription did not send {count} buffered audio "
                        f"frame{'s' if count != 1 else ''} because automatic "
                        "reconnection failed"
                    ),
                    processor=self,
                )
                await (report_error or self._report_error)(error)
            return success
        finally:
            self._reconnecting = False
            if not success:
                self._reconnect_audio_buffer.clear()

    async def _replay_reconnect_audio(self) -> None:
        """Drain all audio that arrived while automatic reconnect was active."""
        # Keep `_reconnecting` true while replaying. New input is appended to
        # the same buffer and picked up by the next loop, so it cannot overtake
        # older audio on the replacement socket.
        while self._reconnect_audio_buffer:
            pending = self._reconnect_audio_buffer[:]
            self._reconnect_audio_buffer.clear()
            for frame, _direction in pending:
                if self._muted:
                    continue
                self._last_audio_time = time.monotonic()
                self._user_id = frame.user_id if hasattr(frame, "user_id") else ""
                if not frame.audio:
                    logger.warning(
                        f"Empty buffered audio frame received for STT service: "
                        f"{self.name} {frame.num_frames}"
                    )
                    continue
                await self.process_generator(self.run_stt(frame.audio))

    def _reset_session_state(self):
        """Forget what is true of one connection only.

        The config frame and the WAV header are sent once per socket, so a
        reconnect has to send them again.
        """
        self._configured = False
        self._wav_header_sent = False
        self._active_language = None

    async def _connect_websocket(self):
        previous_route = self._route
        previous_provider = self._provider
        previous_model = self._model
        try:
            if self._open_socket() is not None:
                return

            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": USER_AGENT,
                **self._policy_headers(),
            }
            if self._session_id:
                headers["X-Session-Id"] = self._session_id

            logger.debug(f"{self}: connecting to {self._ws_url}")
            self._websocket = await websocket_connect(self._ws_url, additional_headers=headers)
            self._reset_session_state()

            response = getattr(self._websocket, "response", None)
            if response is not None:
                self._route = parse_route_headers(response.headers)
                self._provider = self._route.provider
                self._model = self._route.model
                logger.debug(
                    f"{self}: route={self._route.route} reason={self._route.reason} "
                    f"failovers={self._route.failover_count} "
                    f"first_byte_ms={self._route.first_byte_ms}"
                )

            await self._send_config()
            await self._call_event_handler("on_connected")
        except BaseException as setup_error:  # includes setup cancellation
            # A successful handshake is not a usable STT connection until its
            # config frame has been sent. Close a half-initialized socket and
            # restore the last completed route before propagating the original
            # exception to first-connect or reconnect error handling.
            websocket = self._websocket
            self._websocket = None
            self._reset_session_state()
            self._route = previous_route
            self._provider = previous_provider
            self._model = previous_model
            if websocket is not None:
                # Failed setup never owns caller audio, so abort it before the
                # first await after hiding the local socket. A concurrent
                # service cancellation therefore cannot miss a live transport.
                self._abort_websocket(websocket)
                if isinstance(setup_error, asyncio.CancelledError):
                    await _retire_awaitable_without_peer_wait(websocket.close())
                else:
                    deadline = self._teardown_deadline
                    if deadline is None:
                        deadline = time.monotonic() + _CONTROL_TEARDOWN_TIMEOUT_S
                    try:
                        await _await_before_deadline(websocket.close(), deadline)
                    except _STTTeardownDeadlineElapsed:
                        logger.warning(
                            f"{self}: partial websocket close exceeded its "
                            "teardown budget"
                        )
                    except asyncio.CancelledError:
                        self._abort_websocket(websocket)
                        raise
                    except BaseException as close_error:  # retain setup failure
                        logger.warning(
                            f"{self}: error closing a partially connected "
                            f"websocket: {close_error}"
                        )
            raise

    async def _disconnect_websocket(self):
        websocket = self._websocket
        self._websocket = None
        try:
            if websocket is not None:
                deadline = self._teardown_deadline
                if deadline is None:
                    deadline = time.monotonic() + _CONTROL_TEARDOWN_TIMEOUT_S
                try:
                    await _await_before_deadline(websocket.close(), deadline)
                except _STTTeardownDeadlineElapsed:
                    logger.warning(f"{self}: websocket close exceeded its teardown budget")
                    self._abort_websocket(websocket)
                except asyncio.CancelledError:
                    self._abort_websocket(websocket)
                    raise
        except Exception as exc:  # noqa: BLE001 - closing is best effort
            await self.push_error(error_msg=f"Error closing websocket: {exc}", exception=exc)
        finally:
            self._reset_session_state()
            await self._call_event_handler("on_disconnected")

    @staticmethod
    def _abort_websocket(websocket: Any) -> None:
        """Abort the underlying transport after a peer exceeds a local bound."""
        transport = getattr(websocket, "transport", None)
        abort = getattr(transport, "abort", None)
        if callable(abort):
            abort()

    def _config_frame(self) -> dict[str, Any]:
        settings = self._settings
        config: dict[str, Any] = {
            "type": "config",
            "interimResults": self._interim_results,
        }
        policy_language = self._policy.language_override
        if policy_language is not None:
            config["language"] = policy_language
        # The provider-facing settings override travels separately from the
        # language explicitly supplied through the shared policy object.
        if isinstance(settings.language, str) and settings.language:
            config["sttOptions"] = {"language": settings.language}
        if isinstance(settings.model, str) and settings.model:
            # Said out loud rather than dropped on the floor. The warning is
            # one per service even when a language update reconnects the socket.
            self._warn_ignored_setting("model", settings.model)
        return config

    async def _send_config(self):
        config = self._config_frame()
        websocket = self._open_socket()
        if websocket is None:
            raise ConnectionError(f"{self} websocket closed before STT configuration")
        # Unlike best-effort control messages during teardown, configuration is
        # part of establishing the connection. A failed send must abort setup.
        await websocket.send(json.dumps(config, separators=(",", ":")))
        stt_options = config.get("sttOptions")
        provider_language = (
            stt_options.get("language") if isinstance(stt_options, Mapping) else None
        )
        policy_language = config.get("language")
        self._active_language = (
            provider_language
            if isinstance(provider_language, str) and provider_language
            else policy_language
            if isinstance(policy_language, str) and policy_language
            else None
        )
        self._configured = True

    def _open_socket(self):
        """The websocket when it is usable for sending, otherwise `None`."""
        websocket = self._websocket
        if websocket is None or websocket.state is not State.OPEN:
            return None
        return websocket

    async def _send_json(self, payload: dict[str, Any]):
        websocket = self._open_socket()
        if websocket is None:
            return
        try:
            await websocket.send(json.dumps(payload, separators=(",", ":")))
        except websockets.exceptions.ConnectionClosed as exc:
            logger.warning(f"{self}: websocket closed while sending {payload.get('type')}: {exc}")

    def _create_keepalive_task(self):
        """Disable Pipecat's silence keepalive for this single-WAV stream."""
        self._keepalive_task = None

    def _is_keepalive_ready(self) -> bool:
        """Keepalive audio is never protocol-safe on this stream."""
        return False

    async def _send_keepalive(self, silence: bytes):
        """Ignore a defensive direct call without writing silence as speech."""
        _ = silence

    async def _send_audio(self, audio: bytes) -> bool:
        async with self._audio_send_lock:
            websocket = self._open_socket()
            if websocket is None or not self._configured:
                return False
            try:
                if not self._wav_header_sent:
                    # The gateway reads one WAV header per connection to learn
                    # the byte rate, then treats the rest of the stream as PCM.
                    await websocket.send(wav_header(self.sample_rate))
                    self._wav_header_sent = True
                await websocket.send(audio)
                return True
            except websockets.exceptions.ConnectionClosed as exc:
                logger.warning(f"{self}: websocket closed while sending audio: {exc}")
                return False

    async def _finish_stream(self, *, deadline: float, wait_for_final: bool):
        """Send `end` and optionally await final output inside one deadline."""
        websocket = self._open_socket()
        if websocket is None:
            return

        # The base class retries a receive loop that ends on its own. This one
        # is about to end because we asked it to, so the teardown is marked
        # intentional before `end` goes out - otherwise the gateway's reply to
        # our own `end` reads as a dropped connection and reopens the session.
        self._disconnecting = True
        # Defensive cleanup for a task installed by older code or a test. This
        # adapter never creates one because silence is caller-visible audio.
        await self._cancel_keepalive_task()
        self._stream_finished.clear()

        async def send_end_after_audio() -> None:
            # Serialize the terminal control frame behind any complete audio
            # transaction, including a header plus its first PCM payload.
            async with self._audio_send_lock:
                await websocket.send(json.dumps({"type": "end"}, separators=(",", ":")))

        try:
            await _await_before_deadline(send_end_after_audio(), deadline)
        except _STTTeardownDeadlineElapsed:
            logger.warning(f"{self}: `end` send exceeded the graceful-stop budget")
            self._abort_websocket(websocket)
            return
        except websockets.exceptions.ConnectionClosed as exc:
            logger.warning(f"{self}: websocket closed while sending end: {exc}")
            return

        receive_task = self._receive_task
        if not wait_for_final or receive_task is None or receive_task.done():
            # Nobody is reading the socket, so the reply has nowhere to land and
            # waiting for it would just burn the timeout.
            return

        try:
            await _await_before_deadline(self._stream_finished.wait(), deadline)
        except _STTTeardownDeadlineElapsed:
            logger.warning(
                f"{self}: gateway did not finish the stream within "
                f"the {self._final_transcript_timeout_s}s graceful-stop budget; "
                "closing anyway. "
                "A final transcript still in flight is lost."
            )

    #
    # Receive
    #

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        await self.stop_processing_metrics()

    def _language(self) -> Language | None:
        raw = self._active_language
        if not raw or raw == "auto":
            return None
        try:
            return Language(raw)
        except ValueError:
            return None

    async def _receive_messages(self):
        websocket = self._websocket
        if websocket is None:
            raise RuntimeError(f"{self} websocket is not connected")

        try:
            async for message in websocket:
                if isinstance(message, bytes):
                    continue
                try:
                    frame = json.loads(message)
                except (ValueError, RecursionError):
                    preview = message[:200]
                    suffix = "..." if len(message) > len(preview) else ""
                    logger.warning(
                        f"{self}: received an invalid JSON message: {preview!r}{suffix}"
                    )
                    continue
                if not isinstance(frame, dict):
                    logger.warning(
                        f"{self}: received a JSON message that is not an object: {frame!r}"
                    )
                    continue

                kind = frame.get("type")
                if kind == "ready":
                    provider = frame.get("provider")
                    model = frame.get("model")
                    self._provider = (
                        provider
                        if isinstance(provider, str) and provider
                        else self._route.provider
                        if self._route
                        else None
                    )
                    self._model = (
                        model
                        if isinstance(model, str) and model
                        else self._route.model
                        if self._route
                        else None
                    )
                    logger.debug(f"{self}: transcribing via {self._provider}/{self._model}")
                elif kind == "transcript":
                    await self._handle_transcript_frame(frame)
                elif kind == "error":
                    # Non-fatal on purpose: a ServiceSwitcher can fail over on it.
                    await self._report_error(
                        ErrorFrame(
                            error=(
                                f"Speko transcribe error ({frame.get('code')}): "
                                f"{frame.get('message')}"
                            ),
                            processor=self,
                        )
                    )
                elif kind == "end":
                    logger.debug(f"{self}: gateway ended the stream")
                    break
        finally:
            # In a `finally` so a socket that dies mid-stream releases a waiting
            # `stop()` immediately instead of making it serve the full timeout.
            self._stream_finished.set()

    async def _handle_transcript_frame(self, frame: dict[str, Any]):
        text = frame.get("text")
        if not isinstance(text, str) or not text.strip():
            if text is not None:
                logger.warning(f"{self}: ignoring transcript with invalid text: {text!r}")
            return

        confidence = frame.get("confidence")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            logger.warning(
                f"{self}: ignoring transcript with invalid confidence: {confidence!r}"
            )
            return
        if self._confidence_threshold > 0 and (
            confidence is not None and confidence < self._confidence_threshold
        ):
            logger.trace(f"{self}: dropping transcript below confidence threshold: {confidence}")
            return

        is_final_value = frame.get("isFinal", False)
        if not isinstance(is_final_value, bool):
            logger.warning(
                f"{self}: ignoring transcript with invalid isFinal: {is_final_value!r}"
            )
            return
        is_final = is_final_value
        language = self._language()
        frame_class = TranscriptionFrame if is_final else InterimTranscriptionFrame
        await self.push_frame(
            frame_class(text, self._user_id, time_now_iso8601(), language, result=frame)
        )
        if is_final:
            await self._handle_transcription(
                transcript=text,
                is_final=True,
                language=None if language is None else str(language.value),
            )
