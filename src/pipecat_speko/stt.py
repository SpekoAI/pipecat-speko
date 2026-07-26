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

import json
from collections.abc import AsyncGenerator, Mapping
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
    VADUserStoppedSpeakingFrame,
)
from pipecat.services.settings import NOT_GIVEN, STTSettings, _NotGiven
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt
from websockets.asyncio.client import connect as websocket_connect
from websockets.protocol import State

from .common import DEFAULT_BASE_URL, USER_AGENT, to_websocket_url, wav_header
from .policy import SpekoPolicy, coerce_policy

__all__ = ["SpekoSTTService", "SpekoSTTSettings"]


@dataclass
class SpekoSTTSettings(STTSettings):
    """Runtime-updatable settings for :class:`SpekoSTTService`.

    Parameters:
        model: Upstream model id to pin. `None` lets the router rank.
        language: Recognition language override. Defaults to the policy
            language. "auto" asks the provider to detect it.
        keywords: Vocabulary bias terms, mapped to each vendor's own knob.
        prompt: Conversational context forwarded to providers whose realtime
            model accepts a prompt. Ignored by the rest.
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
        base_url: str = DEFAULT_BASE_URL,
        interim_results: bool = True,
        confidence_threshold: float = 0.5,
        send_flush_on_speech_end: bool = True,
        session_id: str | None = None,
        ttfs_p99_latency: float | None = None,
        sample_rate: int | None = None,
        settings: SpekoSTTSettings | None = None,
        **kwargs,
    ):
        """Initialize the Speko speech-to-text service.

        Args:
            api_key: Speko API key.
            policy: Routing policy. Accepts a :class:`SpekoPolicy` or a mapping.
            base_url: Gateway base URL. The websocket URL is derived from it.
            interim_results: Ask for partial transcripts as words arrive, not
                only endpointed finals.
            confidence_threshold: Drop transcripts below this confidence.
                Providers that report no confidence send 1.0 and are unaffected.
                Set to 0 to keep everything.
            send_flush_on_speech_end: Send `{"type": "flush"}` when local VAD
                says the user stopped, so a flush-capable upstream finalizes on
                that decision instead of its own slower endpointing. Inert on
                providers and deployments where the gateway does not enable it.
            session_id: Optional `X-Session-Id` header value.
            ttfs_p99_latency: Measured P99 seconds from speech end to final
                transcript, broadcast on `STTMetadataFrame` for the turn-stop
                strategy. Left unset on purpose: Speko routes across providers,
                so a single figure would be a guess, and Pipecat's 1.0s default
                is the safe assumption until you measure your own policy. Pass
                your measured value to tighten the turn.
            sample_rate: Input sample rate. Taken from the `StartFrame` when
                omitted.
            settings: Runtime-updatable settings.
            **kwargs: Passed to
                :class:`~pipecat.services.stt_service.WebsocketSTTService`.
        """
        # Store mode needs every field populated; the caller's object is a
        # sparse delta merged over it.
        default_settings = SpekoSTTSettings(model=None, language=None, keywords=None, prompt=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        self._api_key = api_key
        self._policy = coerce_policy(policy)
        self._base_url = base_url.rstrip("/")
        self._ws_url = to_websocket_url(self._base_url, "/v1/transcribe/stream")
        self._interim_results = interim_results
        self._confidence_threshold = confidence_threshold
        self._send_flush_on_speech_end = send_flush_on_speech_end
        self._session_id = session_id

        self._receive_task = None
        self._configured = False
        self._wav_header_sent = False
        self._provider: str | None = None
        self._model: str | None = None

    def can_generate_metrics(self) -> bool:
        """Whether this service reports TTFB and usage metrics.

        Returns:
            True.
        """
        return True

    @property
    def policy(self) -> SpekoPolicy:
        """The routing policy this service sends with every session."""
        return self._policy

    @property
    def provider(self) -> str | None:
        """Upstream provider the gateway selected, once `ready` has arrived."""
        return self._provider

    def language_to_service_language(self, language: Language) -> str | None:
        """Speko takes BCP-47 tags directly, so the enum value passes through."""
        return str(language.value)

    async def start(self, frame: StartFrame):
        """Open the streaming session."""
        await super().start(frame)
        await self._connect()

    async def stop(self, frame: EndFrame):
        """Tell the gateway the audio is finished, then disconnect."""
        await self._send_end()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        """Drop the session without waiting for a final transcript."""
        await super().cancel(frame)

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
        await self._send_audio(audio)
        yield None

    async def _handle_vad_user_stopped_speaking(self, frame: VADUserStoppedSpeakingFrame):
        await super()._handle_vad_user_stopped_speaking(frame)
        if self._send_flush_on_speech_end:
            await self._send_json({"type": "flush"})

    #
    # Connection
    #

    async def _connect(self):
        await self._connect_websocket()
        await super()._connect()
        if self._websocket and not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self):
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                return

            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "User-Agent": USER_AGENT,
            }
            if self._session_id:
                headers["X-Session-Id"] = self._session_id

            logger.debug(f"{self}: connecting to {self._ws_url}")
            self._websocket = await websocket_connect(self._ws_url, additional_headers=headers)
            self._configured = False
            self._wav_header_sent = False

            await self._send_config()
            await self._call_event_handler("on_connected")
        except Exception as exc:
            self._websocket = None
            await self.push_error(error_msg=f"Unable to connect to Speko: {exc}", exception=exc)

    async def _disconnect_websocket(self):
        try:
            if self._websocket and self._websocket.state is State.OPEN:
                await self._websocket.close()
        except Exception as exc:
            await self.push_error(error_msg=f"Error closing websocket: {exc}", exception=exc)
        finally:
            self._websocket = None
            self._configured = False
            self._wav_header_sent = False
            await self._call_event_handler("on_disconnected")

    def _config_frame(self) -> dict[str, Any]:
        settings = self._settings
        config: dict[str, Any] = {
            "type": "config",
            "language": self._policy.language,
            "region": self._policy.region,
            "contentType": "audio/wav",
            "sampleRate": self.sample_rate,
            "encoding": "pcm_s16le",
            "interimResults": self._interim_results,
        }
        if self._policy.optimize_for is not None:
            config["optimizeFor"] = self._policy.optimize_for
        constraints = self._policy.constraints(stage="stt")
        if constraints is not None:
            config["constraints"] = constraints
        if isinstance(settings.keywords, list) and settings.keywords:
            config["keywords"] = list(settings.keywords)
        if isinstance(settings.prompt, str) and settings.prompt:
            config["prompt"] = settings.prompt
        # The provider-facing language override travels separately from the
        # routing language, which stays benchmark-valid for the selector.
        if isinstance(settings.language, str) and settings.language:
            config["sttOptions"] = {"language": settings.language}
        return config

    async def _send_config(self):
        await self._send_json(self._config_frame())
        self._configured = True

    async def _send_json(self, payload: dict[str, Any]):
        websocket = self._websocket
        if websocket is None or websocket.state is not State.OPEN:
            return
        try:
            await websocket.send(json.dumps(payload, separators=(",", ":")))
        except websockets.exceptions.ConnectionClosed as exc:
            logger.warning(f"{self}: websocket closed while sending {payload.get('type')}: {exc}")

    async def _send_end(self):
        await self._send_json({"type": "end"})

    async def _send_audio(self, audio: bytes):
        websocket = self._websocket
        if websocket is None or websocket.state is not State.OPEN or not self._configured:
            return
        try:
            if not self._wav_header_sent:
                # The gateway reads one WAV header per connection to learn the
                # byte rate, then treats the rest of the stream as PCM.
                await websocket.send(wav_header(self.sample_rate))
                self._wav_header_sent = True
            await websocket.send(audio)
        except websockets.exceptions.ConnectionClosed as exc:
            logger.warning(f"{self}: websocket closed while sending audio: {exc}")

    #
    # Receive
    #

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        await self.stop_processing_metrics()

    def _language(self) -> Language | None:
        raw = self._settings.language if isinstance(self._settings.language, str) else None
        raw = raw or self._policy.language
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

        async for message in websocket:
            if isinstance(message, bytes):
                continue
            try:
                frame = json.loads(message)
            except json.JSONDecodeError:
                logger.warning(f"{self}: received non-JSON message: {message!r}")
                continue

            kind = frame.get("type")
            if kind == "ready":
                self._provider = frame.get("provider")
                self._model = frame.get("model")
                logger.debug(f"{self}: transcribing via {self._provider}/{self._model}")
            elif kind == "transcript":
                await self._handle_transcript_frame(frame)
            elif kind == "error":
                # Non-fatal on purpose: a ServiceSwitcher can fail over on it.
                await self._report_error(
                    ErrorFrame(
                        error=f"Speko transcribe error ({frame.get('code')}): {frame.get('message')}",
                        processor=self,
                    )
                )
            elif kind == "end":
                logger.debug(f"{self}: gateway ended the stream")
                break

    async def _handle_transcript_frame(self, frame: dict[str, Any]):
        text = frame.get("text") or ""
        if not text.strip():
            return

        confidence = frame.get("confidence")
        if (
            self._confidence_threshold > 0
            and isinstance(confidence, (int, float))
            and confidence < self._confidence_threshold
        ):
            logger.trace(f"{self}: dropping transcript below confidence threshold: {confidence}")
            return

        is_final = bool(frame.get("isFinal"))
        language = self._language()
        if is_final:
            await self.push_frame(
                TranscriptionFrame(text, self._user_id, time_now_iso8601(), language, result=frame)
            )
            await self._handle_transcription(
                transcript=text,
                is_final=True,
                language=None if language is None else str(language.value),
            )
        else:
            await self.push_frame(
                InterimTranscriptionFrame(
                    text, self._user_id, time_now_iso8601(), language, result=frame
                )
            )
