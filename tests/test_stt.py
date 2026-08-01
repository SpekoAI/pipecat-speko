#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Streaming transcription over the gateway websocket."""

from __future__ import annotations

import asyncio
import warnings

import pytest
from aiohttp import web
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    STTUpdateSettingsFrame,
    TranscriptionFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.websocket_service import WebsocketService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus, SecurityError
from websockets.http11 import Response
from websockets.protocol import State

from pipecat_speko import SpekoPolicy, SpekoSTTService
from pipecat_speko.common import USER_AGENT
from pipecat_speko.stt import _AuthenticatedWebSocketConnect

from .mock_gateway import GatewayBehaviour

PCM = b"\x01\x02" * 160  # 10ms of 16 kHz mono s16le

TRANSCRIPTS = GatewayBehaviour(
    stt_transcripts=[
        {"text": "hola", "isFinal": False, "confidence": 0.91},
        {"text": "hola mundo", "isFinal": True, "confidence": 0.94},
    ]
)

TRANSCRIPTS_ON_AUDIO = GatewayBehaviour(
    stt_transcripts_on_audio=[
        {"text": "in flight", "isFinal": False, "confidence": 0.95},
    ]
)

REQUEST_ROUTING_HEADERS = (
    "X-Speko-Objective",
    "X-Speko-Language",
    "X-Speko-Allow",
    "X-Speko-Deny",
    "X-Speko-Max-Price",
)
APPLICATION_HANDSHAKE_HEADERS = (
    "Authorization",
    "User-Agent",
    "X-Session-Id",
    *REQUEST_ROUTING_HEADERS,
)

FULL_REQUEST_POLICY = SpekoPolicy(
    language="es-MX",
)
FULL_REQUEST_HEADERS = {
    "X-Speko-Language": "es-MX",
}


class FailingConfigWebSocket:
    """Open handshake whose first application send fails deterministically."""

    def __init__(self, message: str = "config send failed") -> None:
        self.state = State.OPEN
        self.response = None
        self.closed = False
        self._message = message

    async def send(self, payload: str | bytes) -> None:
        _ = payload
        raise RuntimeError(self._message)

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED


class OpenWebSocket:
    """Minimal already-open socket used as the old side of a reconnect."""

    def __init__(self) -> None:
        self.state = State.OPEN
        self.closed = False

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED


class RecordingWebSocket(OpenWebSocket):
    """Open socket that records exact text and binary wire order."""

    response = None

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[str | bytes] = []

    async def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)


class CancelledConfigWebSocket(OpenWebSocket):
    """Handshake cancelled while its mandatory config frame is in flight."""

    response = None

    async def send(self, payload: str | bytes) -> None:
        _ = payload
        raise asyncio.CancelledError


class CancelledConfigHangingCloseWebSocket(CancelledConfigWebSocket):
    """Cancelled config followed by a close that suppresses cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.aborted = False
        self.close_started = asyncio.Event()
        self.close_finished = asyncio.Event()
        self.release = asyncio.Event()
        self.transport = self

    async def close(self) -> None:
        self.close_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await self.release.wait()
        finally:
            self.closed = True
            self.state = State.CLOSED
            self.close_finished.set()

    def abort(self) -> None:
        self.aborted = True
        self.state = State.CLOSED


class FailingEndWebSocket(OpenWebSocket):
    """Open stream whose graceful end send fails or is cancelled."""

    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self._failure = failure

    async def send(self, payload: str | bytes) -> None:
        _ = payload
        raise self._failure


class ConfiguredWebSocket(OpenWebSocket):
    """Handshake that accepts its config but has no real receive transport."""

    response = None

    async def send(self, payload: str | bytes) -> None:
        _ = payload


def routing_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return only request-scoped routing controls from a handshake."""
    return {name: headers[name] for name in REQUEST_ROUTING_HEADERS if name in headers}


def application_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return the adapter-owned portion of a WebSocket handshake."""
    return {name: headers[name] for name in APPLICATION_HANDSHAKE_HEADERS if name in headers}


def build_stt(
    gateway, *, policy: SpekoPolicy | None = FULL_REQUEST_POLICY, **kwargs
) -> SpekoSTTService:
    """A service pointed at the mock gateway."""
    return SpekoSTTService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=policy,
        sample_rate=16000,
        **kwargs,
    )


def audio_frame(audio: bytes = PCM) -> InputAudioRawFrame:
    """One raw audio frame the STT base class will forward to `run_stt`."""
    return InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)


def redirect_response(location: str) -> InvalidStatus:
    """Build the redirect exception passed to websockets 16.1's policy hook."""
    return InvalidStatus(
        Response(
            307,
            "Temporary Redirect",
            Headers({"Location": location}),
        )
    )


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        (
            "/v1/transcribe/redirected",
            "wss://api.speko.ai/v1/transcribe/redirected",
        ),
        (
            "wss://api.speko.ai:443/v1/transcribe/redirected?edge=1",
            "wss://api.speko.ai:443/v1/transcribe/redirected?edge=1",
        ),
    ],
    ids=["relative-path", "explicit-default-port"],
)
def test_authenticated_connector_allows_only_same_origin_redirects(location, expected):
    """Path/query changes remain valid under websockets 16.1's redirect hook."""
    headers = {
        "Authorization": "Bearer sk-secret",
        "X-Session-Id": "session-secret",
        "X-Speko-Language": "en",
    }
    connector = _AuthenticatedWebSocketConnect(
        "wss://api.speko.ai/v1/transcribe/stream",
        additional_headers=headers,
    )

    assert connector.process_redirect(redirect_response(location)) == expected
    assert connector.additional_headers is headers


@pytest.mark.parametrize(
    "location",
    [
        "wss://redirect.example/v1/transcribe/stream",
        "wss://api.speko.ai:444/v1/transcribe/stream",
        "ws://api.speko.ai/v1/transcribe/stream",
        "//redirect.example/v1/transcribe/stream",
    ],
    ids=["host", "port", "scheme", "protocol-relative-host"],
)
def test_authenticated_connector_rejects_cross_origin_redirects(location):
    """No origin change can receive authentication, routing, or session headers."""
    headers = {
        "Authorization": "Bearer sk-secret",
        "X-Session-Id": "session-secret",
        "X-Speko-Language": "en",
    }
    connector = _AuthenticatedWebSocketConnect(
        "wss://api.speko.ai/v1/transcribe/stream",
        additional_headers=headers,
    )

    rejected = connector.process_redirect(redirect_response(location))

    assert isinstance(rejected, SecurityError)
    assert connector.additional_headers is headers


async def test_cross_origin_redirect_never_reaches_second_handshake():
    """A real 307 makes one authenticated request and zero redirected requests."""
    target_requests: list[dict[str, str]] = []

    async def target(request: web.Request) -> web.Response:
        target_requests.append(dict(request.headers))
        return web.Response(status=400)

    target_app = web.Application()
    target_app.router.add_get("/v1/transcribe/redirected", target)
    target_runner = web.AppRunner(target_app)
    await target_runner.setup()
    target_site = web.TCPSite(target_runner, "127.0.0.1", 0)
    await target_site.start()
    target_port = target_site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    source_requests: list[dict[str, str]] = []

    async def redirect(request: web.Request) -> web.Response:
        source_requests.append(dict(request.headers))
        raise web.HTTPTemporaryRedirect(
            location=f"ws://127.0.0.1:{target_port}/v1/transcribe/redirected"
        )

    source_app = web.Application()
    source_app.router.add_get("/v1/transcribe/stream", redirect)
    source_runner = web.AppRunner(source_app)
    await source_runner.setup()
    source_site = web.TCPSite(source_runner, "127.0.0.1", 0)
    await source_site.start()
    source_port = source_site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    stt = SpekoSTTService(
        api_key="sk-secret",
        base_url=f"http://127.0.0.1:{source_port}/v1",
        policy=SpekoPolicy(language="en"),
        session_id="session-secret",
        sample_rate=16000,
    )
    try:
        with pytest.raises(SecurityError, match="cross-origin WebSocket redirect"):
            await stt._connect_websocket()  # noqa: SLF001 - security boundary
    finally:
        await source_runner.cleanup()
        await target_runner.cleanup()

    assert len(source_requests) == 1
    assert source_requests[0]["Authorization"] == "Bearer sk-secret"
    assert source_requests[0]["X-Session-Id"] == "session-secret"
    assert source_requests[0]["X-Speko-Language"] == "en"
    assert target_requests == []
    assert stt._websocket is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_pushes_interim_then_final(gateway):
    """Interim transcripts precede the final one, both carrying the language."""
    stt = build_stt(gateway)

    received_down, _ = await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    interim = [f for f in received_down if isinstance(f, InterimTranscriptionFrame)]
    final = [
        f
        for f in received_down
        if isinstance(f, TranscriptionFrame) and not isinstance(f, InterimTranscriptionFrame)
    ]

    assert [f.text for f in interim] == ["hola"]
    assert [f.text for f in final] == ["hola mundo"]
    assert final[0].language == Language.ES_MX
    # The raw gateway frame travels on `result` for callers that want the
    # provider payload (word timings, for instance).
    assert final[0].result["confidence"] == 0.94

    # Audio was passed through downstream as well, which the transport needs.
    assert any(isinstance(f, InputAudioRawFrame) for f in received_down)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            stt_raw_wire_messages=[
                "1" * 5000,
                "[" * 2000 + "]" * 2000,
            ],
            stt_raw_messages=[
                None,
                [],
                "not-an-object",
                7,
                {"type": "transcript", "text": 7, "isFinal": True},
                {"type": "transcript", "text": "wrong final", "isFinal": "true"},
                {
                    "type": "transcript",
                    "text": "wrong confidence",
                    "isFinal": True,
                    "confidence": float("nan"),
                },
                {
                    "type": "transcript",
                    "text": "oversized confidence",
                    "isFinal": True,
                    "confidence": 10**1000,
                },
            ],
            stt_transcripts=[
                {"text": "valid after malformed", "isFinal": True, "confidence": 0.9}
            ],
        )
    ],
)
async def test_malformed_json_values_do_not_kill_the_receive_loop(gateway):
    """One malformed provider event cannot suppress later valid transcripts."""
    stt = build_stt(gateway)

    received_down, received_up = await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    finals = [
        frame
        for frame in received_down
        if isinstance(frame, TranscriptionFrame)
        and not isinstance(frame, InterimTranscriptionFrame)
    ]
    assert [frame.text for frame in finals] == ["valid after malformed"]
    assert not [frame for frame in received_up if isinstance(frame, ErrorFrame)]


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_sends_config_then_wav_header_then_pcm(gateway):
    """The gateway's wire order is respected: config, WAV header, PCM, end."""
    stt = build_stt(gateway)

    await run_test(
        stt,
        frames_to_send=[audio_frame(), audio_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    assert gateway.record.authorizations[0] == "Bearer sk-test"
    config = gateway.record.stt_configs[0]
    assert config["language"] == "es-MX"
    assert config["interimResults"] is True
    assert set(config) == {"type", "language", "interimResults"}
    assert "constraints" not in config
    headers = gateway.record.stt_headers[0]
    assert application_headers(headers) == {
        "Authorization": "Bearer sk-test",
        "User-Agent": USER_AGENT,
        **FULL_REQUEST_HEADERS,
    }

    # One 44-byte WAV header, then the PCM payloads.
    assert gateway.record.stt_audio_bytes == 44 + 2 * len(PCM)
    assert gateway.record.stt_client_frames[0] == "config"
    assert "end" in gateway.record.stt_client_frames


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_zero_config_sends_no_policy_or_language_override(gateway):
    """No override is invented for the current fixed-Deepgram stream."""
    stt = build_stt(gateway, policy=None)

    await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    headers = gateway.record.stt_headers[0]
    assert application_headers(headers) == {
        "Authorization": "Bearer sk-test",
        "User-Agent": USER_AGENT,
    }
    assert gateway.record.stt_configs[0] == {
        "type": "config",
        "interimResults": True,
    }


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_explicit_english_is_a_real_handshake_and_config_override(gateway):
    """An explicit 0.1 default remains distinguishable from zero-config."""
    stt = build_stt(gateway, policy=SpekoPolicy(language="en"))

    await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert gateway.record.stt_headers[0]["X-Speko-Language"] == "en"
    assert gateway.record.stt_configs[0] == {
        "type": "config",
        "language": "en",
        "interimResults": True,
    }


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_settings_language_is_separate_from_policy_language(gateway):
    """Recognition settings take precedence without claiming provider routing."""
    stt = build_stt(
        gateway,
        settings=SpekoSTTService.Settings(language="fr-FR"),
    )

    received_down, _ = await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    assert gateway.record.stt_configs[0] == {
        "type": "config",
        "language": "es-MX",
        "interimResults": True,
        "sttOptions": {"language": "fr-FR"},
    }
    headers = gateway.record.stt_headers[0]
    assert routing_headers(headers) == FULL_REQUEST_HEADERS
    final = [
        frame
        for frame in received_down
        if isinstance(frame, TranscriptionFrame)
        and not isinstance(frame, InterimTranscriptionFrame)
    ]
    assert final[0].language == Language.FR_FR


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_legacy_stt_allowlist_constructs_but_stays_off_stt_wire(gateway):
    """The 0.1 STT list remains accepted without pretending Router honors it."""
    with pytest.warns(DeprecationWarning, match="stage allowlists"):
        legacy_policy = SpekoPolicy(stt=["legacy-stt"], tts=["legacy-tts"])
    with pytest.warns(RuntimeWarning, match="does not honor X-Speko-Allow") as caught:
        stt = build_stt(gateway, policy=legacy_policy)

    await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    headers = gateway.record.stt_headers[0]
    assert "X-Speko-Allow" not in headers
    assert len(caught) == 1


@pytest.mark.parametrize(
    "legacy_route",
    ["old,provider", "provider:model:extra", "mockergr\u00e1m"],
    ids=["comma", "second-colon", "non-ascii"],
)
@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_ignored_legacy_stt_allowlist_never_uses_current_header_grammar(
    gateway, legacy_route
):
    """A valid 0.1 JSON value cannot fail while being omitted from STT."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        legacy_policy = SpekoPolicy(stt=[legacy_route])
        stt = build_stt(gateway, policy=legacy_policy)
        await run_test(
            stt,
            frames_to_send=[audio_frame(), SleepFrame(0.2)],
            expected_down_frames=None,
        )

    unsupported = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "does not honor X-Speko-Allow" in str(warning.message)
    ]
    assert len(unsupported) == 1
    assert "X-Speko-Allow" not in gateway.record.stt_headers[0]


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_current_stt_allowlist_warns_once_and_stays_off_wire(gateway):
    """The ignored current allowlist cannot look like a successful STT pin."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stt = build_stt(
            gateway,
            policy=SpekoPolicy(language="en", allow=["mockgram:realtime"]),
        )
        # Header generation occurs again on connection; it must not warn twice.
        assert "X-Speko-Allow" not in stt._policy_headers()  # noqa: SLF001
        await run_test(
            stt,
            frames_to_send=[audio_frame(), SleepFrame(0.2)],
            expected_down_frames=None,
        )

    allowlist_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "does not honor X-Speko-Allow" in str(warning.message)
    ]
    assert len(allowlist_warnings) == 1
    assert routing_headers(gateway.record.stt_headers[0]) == {
        "X-Speko-Language": "en"
    }
    assert gateway.record.stt_audio_bytes == 44 + len(PCM)


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_current_stt_objective_warns_once_and_stays_off_wire(gateway):
    """An ignored objective cannot look like a successful route preference."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stt = build_stt(
            gateway,
            policy=SpekoPolicy(language="en", objective="quality"),
        )
        # Header generation occurs again on connection; it must not warn twice.
        assert stt._policy_headers() == {"X-Speko-Language": "en"}  # noqa: SLF001
        await run_test(
            stt,
            frames_to_send=[audio_frame(), SleepFrame(0.2)],
            expected_down_frames=None,
        )

    objective_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "does not honor X-Speko-Objective" in str(warning.message)
    ]
    assert len(objective_warnings) == 1
    assert routing_headers(gateway.record.stt_headers[0]) == {
        "X-Speko-Language": "en"
    }
    assert gateway.record.stt_audio_bytes == 44 + len(PCM)


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_legacy_objective_and_allowlist_warn_once_and_stay_off_wire(gateway):
    """Mapping aliases cannot bypass fixed-route warning and omission rules."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stt = build_stt(
            gateway,
            policy={
                "language": "en",
                "optimizeFor": "latency",
                "allowedProviders": {"stt": ["Deepgram"]},
            },
        )
        await run_test(
            stt,
            frames_to_send=[audio_frame(), SleepFrame(0.2)],
            expected_down_frames=None,
        )

    runtime_messages = [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
    ]
    assert sum("X-Speko-Objective" in message for message in runtime_messages) == 1
    assert sum("X-Speko-Allow" in message for message in runtime_messages) == 1
    assert routing_headers(gateway.record.stt_headers[0]) == {
        "X-Speko-Language": "en"
    }
    assert gateway.record.stt_audio_bytes == 44 + len(PCM)


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        (
            SpekoPolicy(deny=["Deepgram"]),
            r"nonempty policy\.deny.*always selects Deepgram.*X-Speko-Deny",
        ),
        (
            {"deny": "Deepgram"},
            r"nonempty policy\.deny.*always selects Deepgram.*X-Speko-Deny",
        ),
        (
            SpekoPolicy(deny=["Another Provider"]),
            r"nonempty policy\.deny.*always selects Deepgram.*X-Speko-Deny",
        ),
        (
            SpekoPolicy(max_price=0.0125),
            r"policy\.max_price.*always selects Deepgram.*X-Speko-Max-Price",
        ),
        (
            {"max_price": 0.0},
            r"policy\.max_price.*always selects Deepgram.*X-Speko-Max-Price",
        ),
    ],
    ids=[
        "deny-deepgram",
        "deny-deepgram-mapping",
        "deny-other-provider",
        "maximum-price",
        "zero-maximum-price-mapping",
    ],
)
def test_unenforceable_stt_constraints_fail_before_websocket(
    monkeypatch, policy, message
):
    """Hard constraints fail closed before a socket can receive any header."""
    connection_attempts: list[object] = []

    async def connect(*args, **kwargs):
        connection_attempts.append((args, kwargs))
        raise AssertionError("websocket connector must not be called")

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", connect)

    with pytest.raises(ValueError, match=message):
        SpekoSTTService(
            api_key="sk-test",
            base_url="http://127.0.0.1:9/v1",
            policy=policy,
            sample_rate=16000,
        )

    assert connection_attempts == []


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
@pytest.mark.parametrize("policy", [SpekoPolicy(deny=[]), {"deny": []}])
async def test_empty_deny_is_not_a_constraint(gateway, policy):
    """An explicit empty list remains equivalent to no deny override."""
    stt = build_stt(gateway, policy=policy)

    await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert routing_headers(gateway.record.stt_headers[0]) == {}
    assert gateway.record.stt_audio_bytes == 44 + len(PCM)


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_01_settings_are_accepted_but_explicitly_ignored(gateway):
    """Removed 0.1 controls construct safely and cannot pretend to take effect."""
    with pytest.warns(DeprecationWarning) as caught:
        stt = build_stt(
            gateway,
            send_flush_on_speech_end=True,
            settings=SpekoSTTService.Settings(
                keywords=["Speko", "Pipecat"],
                prompt="This is a support call.",
            ),
        )

    messages = [str(warning.message) for warning in caught]
    assert any(
        "send_flush_on_speech_end" in message and "ignored" in message for message in messages
    )
    assert any("settings.keywords" in message and "ignored" in message for message in messages)
    assert any("settings.prompt" in message and "ignored" in message for message in messages)

    await run_test(
        stt,
        frames_to_send=[audio_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    config = gateway.record.stt_configs[0]
    assert "keywords" not in config
    assert "prompt" not in config
    assert "flush" not in gateway.record.stt_client_frames


async def test_runtime_01_setting_update_warns_without_reconnecting(gateway):
    """A live legacy-setting update is accepted, warned, and kept off the wire."""
    stt = build_stt(gateway)

    with pytest.warns(DeprecationWarning) as caught:
        keyword_change = await stt._update_settings(  # noqa: SLF001
            SpekoSTTService.Settings(keywords=["router"])
        )
        prompt_change = await stt._update_settings(  # noqa: SLF001
            SpekoSTTService.Settings(prompt="support context")
        )
        repeated_change = await stt._update_settings(  # noqa: SLF001
            SpekoSTTService.Settings(keywords=["router", "voice"])
        )

    messages = [str(warning.message) for warning in caught]
    assert sum("settings.keywords" in message for message in messages) == 1
    assert sum("settings.prompt" in message for message in messages) == 1
    assert keyword_change == {"keywords": None}
    assert prompt_change == {"prompt": None}
    assert repeated_change == {"keywords": ["router"]}
    assert stt._settings.keywords == ["router", "voice"]  # noqa: SLF001
    assert stt._settings.prompt == "support context"  # noqa: SLF001
    assert stt._need_reconnect is False  # noqa: SLF001 - no unsupported wire update


async def test_first_connect_config_failure_closes_partial_state(monkeypatch, gateway):
    """A handshake without a config send raises instead of looking connected."""
    partial = FailingConfigWebSocket()

    async def fail_after_handshake(*args, **kwargs):
        _ = args, kwargs
        return partial

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", fail_after_handshake)
    stt = build_stt(gateway)
    reported: list[tuple[str, Exception]] = []

    async def report_error(*, error_msg: str, exception: Exception) -> None:
        reported.append((error_msg, exception))

    monkeypatch.setattr(stt, "push_error", report_error)

    with pytest.raises(RuntimeError, match="config send failed"):
        await stt.start(StartFrame())

    assert len(reported) == 1
    assert "Unable to connect to Speko" in reported[0][0]
    assert str(reported[0][1]) == "config send failed"
    assert partial.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._receive_task is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001
    assert stt._wav_header_sent is False  # noqa: SLF001
    assert stt._active_language is None  # noqa: SLF001


async def test_cancelled_config_send_closes_partial_state(monkeypatch, gateway):
    """Cancellation cannot strand an open but unconfigured websocket."""
    partial = CancelledConfigWebSocket()

    async def cancel_after_handshake(*args, **kwargs):
        _ = args, kwargs
        return partial

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", cancel_after_handshake)
    stt = build_stt(gateway)

    with pytest.raises(asyncio.CancelledError):
        await stt._connect_websocket()  # noqa: SLF001 - setup cancellation boundary

    assert partial.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001
    assert stt._open_socket() is None  # noqa: SLF001


async def test_cancelled_config_send_never_joins_uncooperative_close(
    monkeypatch, gateway
):
    """Setup cancellation aborts the partial transport without peer waiting."""
    partial = CancelledConfigHangingCloseWebSocket()

    async def cancel_after_handshake(*args, **kwargs):
        _ = args, kwargs
        return partial

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", cancel_after_handshake)
    stt = build_stt(gateway)
    setup_task = asyncio.create_task(stt._connect_websocket())  # noqa: SLF001
    done, _ = await asyncio.wait({setup_task}, timeout=0.1)
    completed_inside_bound = setup_task in done
    if not completed_inside_bound:
        partial.release.set()
        await asyncio.gather(setup_task, return_exceptions=True)

    assert completed_inside_bound is True
    with pytest.raises(asyncio.CancelledError):
        setup_task.result()
    assert partial.aborted is True
    assert partial.close_started.is_set()
    assert stt._websocket is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001

    partial.release.set()
    await asyncio.wait_for(partial.close_finished.wait(), timeout=0.1)


async def test_opt_in_keepalive_is_disabled_without_writing_silence(gateway):
    """Pipecat silence can appear neither before RIFF nor amid caller PCM."""
    websocket = RecordingWebSocket()
    with pytest.warns(RuntimeWarning, match="keepalive_timeout is disabled"):
        stt = build_stt(gateway, keepalive_timeout=0.01)
    stt._websocket = websocket  # noqa: SLF001
    stt._sample_rate = 16000  # noqa: SLF001
    stt._configured = True  # noqa: SLF001

    silence = b"\x00\x00" * 1600
    stt._create_keepalive_task()  # noqa: SLF001 - inherited lifecycle hook
    await stt._send_keepalive(silence)  # noqa: SLF001 - defensive direct call
    assert await stt._send_audio(PCM) is True  # noqa: SLF001
    await stt._send_keepalive(silence)  # noqa: SLF001 - no midstream silence

    binary = [payload for payload in websocket.sent if isinstance(payload, bytes)]
    assert stt._keepalive_task is None  # noqa: SLF001
    assert stt._is_keepalive_ready() is False  # noqa: SLF001
    assert len(binary) == 2
    assert binary[0].startswith(b"RIFF")
    assert binary[1] == PCM


async def test_unconfigured_audio_surfaces_error_instead_of_silent_drop(gateway):
    """A reconnect gap is a pipeline error, never a successful empty result."""
    websocket = RecordingWebSocket()
    stt = build_stt(gateway)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = False  # noqa: SLF001 - model a socket mid-reconnect

    frames = [frame async for frame in stt.run_stt(PCM)]

    assert len(frames) == 1
    assert isinstance(frames[0], ErrorFrame)
    assert "audio was not sent" in frames[0].error
    assert frames[0].processor is stt
    assert websocket.sent == []


async def test_automatic_reconnect_buffers_and_replays_inflight_audio(
    monkeypatch, gateway
):
    """Receive-loop reconnect cannot silently discard audio from the pipeline."""
    reconnect_started = asyncio.Event()
    reconnect_release = asyncio.Event()

    async def reconnect_after_release(
        _self, max_retries=3, report_error=None
    ) -> bool:
        _ = max_retries, report_error
        reconnect_started.set()
        await reconnect_release.wait()
        return True

    monkeypatch.setattr(WebsocketService, "_try_reconnect", reconnect_after_release)
    websocket = RecordingWebSocket()
    stt = build_stt(gateway)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._sample_rate = 16000  # noqa: SLF001

    reconnect_task = asyncio.create_task(stt._try_reconnect())  # noqa: SLF001
    await reconnect_started.wait()
    first = b"\x01\x02" * 80
    second = b"\x03\x04" * 80
    live = b"\x05\x06" * 80
    await stt.process_audio_frame(audio_frame(first), FrameDirection.DOWNSTREAM)
    await stt.process_audio_frame(audio_frame(second), FrameDirection.DOWNSTREAM)
    assert websocket.sent == []

    reconnect_release.set()
    assert await reconnect_task is True
    await stt.process_audio_frame(audio_frame(live), FrameDirection.DOWNSTREAM)
    binary = [payload for payload in websocket.sent if isinstance(payload, bytes)]
    assert len(binary) == 4
    assert binary[0].startswith(b"RIFF")
    assert binary[1:] == [first, second, live]
    assert stt._reconnect_audio_buffer == []  # noqa: SLF001
    assert stt._reconnecting is False  # noqa: SLF001


async def test_failed_automatic_reconnect_reports_buffered_audio_loss(
    monkeypatch, gateway
):
    """Failed replay is fail-closed and identifies speech that was not sent."""
    reconnect_started = asyncio.Event()
    reconnect_release = asyncio.Event()

    async def fail_after_release(_self, max_retries=3, report_error=None) -> bool:
        _ = max_retries, report_error
        reconnect_started.set()
        await reconnect_release.wait()
        return False

    monkeypatch.setattr(WebsocketService, "_try_reconnect", fail_after_release)
    stt = build_stt(gateway)
    reported: list[ErrorFrame] = []
    pipeline_frames: list[ErrorFrame | None] = []

    async def capture_generator(generator) -> None:
        pipeline_frames.extend([frame async for frame in generator])

    async def report_error(frame: ErrorFrame) -> None:
        reported.append(frame)
        # Exercise the callback await boundary. This audio must receive its own
        # fail-closed error rather than enter the just-failed reconnect buffer.
        await stt.process_audio_frame(
            audio_frame(b"\x05\x06"), FrameDirection.DOWNSTREAM
        )

    monkeypatch.setattr(stt, "process_generator", capture_generator)
    reconnect_task = asyncio.create_task(
        stt._try_reconnect(report_error=report_error)  # noqa: SLF001
    )
    await reconnect_started.wait()
    await stt.process_audio_frame(audio_frame(b"\x01\x02"), FrameDirection.DOWNSTREAM)
    await stt.process_audio_frame(audio_frame(b"\x03\x04"), FrameDirection.DOWNSTREAM)

    reconnect_release.set()
    assert await reconnect_task is False
    assert len(reported) == 1
    assert "2 buffered audio frames" in reported[0].error
    assert "reconnection failed" in reported[0].error
    assert reported[0].processor is stt
    assert len(pipeline_frames) == 1
    assert isinstance(pipeline_frames[0], ErrorFrame)
    assert "audio was not sent" in pipeline_frames[0].error
    assert stt._reconnect_audio_buffer == []  # noqa: SLF001
    assert stt._reconnecting is False  # noqa: SLF001


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("end send failed"), asyncio.CancelledError()],
    ids=["error", "cancelled"],
)
async def test_failed_end_send_still_disconnects(failure, gateway):
    """Every graceful-stop failure still gives base teardown a disconnect."""
    websocket = FailingEndWebSocket(failure)
    stt = build_stt(gateway)
    stt._websocket = websocket  # noqa: SLF001 - seed an established stream
    stt._configured = True  # noqa: SLF001

    with pytest.raises(type(failure), match=None if isinstance(failure, asyncio.CancelledError) else "end send failed"):
        await stt.stop(EndFrame())

    assert websocket.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001


async def test_reconnect_config_failure_closes_old_and_partial_state(monkeypatch, gateway):
    """A failed replacement socket propagates and cannot complete reconnect."""
    old = OpenWebSocket()
    partial = FailingConfigWebSocket("replacement config failed")

    async def fail_replacement(*args, **kwargs):
        _ = args, kwargs
        return partial

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", fail_replacement)
    stt = build_stt(gateway)
    stt._websocket = old  # noqa: SLF001 - seed the old side of the reconnect
    stt._configured = True  # noqa: SLF001
    stt._wav_header_sent = True  # noqa: SLF001
    stt._active_language = "es-MX"  # noqa: SLF001
    stt._provider = "oldgram"  # noqa: SLF001
    stt._model = "old-model"  # noqa: SLF001

    with pytest.raises(RuntimeError, match="replacement config failed"):
        await stt._do_reconnect()  # noqa: SLF001 - lifecycle regression boundary

    assert old.closed is True
    assert partial.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._receive_task is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001
    assert stt._wav_header_sent is False  # noqa: SLF001
    assert stt._active_language is None  # noqa: SLF001
    assert stt._provider == "oldgram"  # noqa: SLF001 - no partial route metadata
    assert stt._model == "old-model"  # noqa: SLF001 - no partial route metadata
    assert stt._disconnecting is True  # noqa: SLF001 - reconnect did not succeed


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("receive task failed"), asyncio.CancelledError()],
    ids=["error", "cancelled"],
)
async def test_post_config_task_failure_rolls_back_first_connection(
    monkeypatch,
    gateway,
    failure,
):
    """Config success cannot survive a failed receive-loop setup."""
    partial = ConfiguredWebSocket()

    async def connect_configured(*args, **kwargs):
        _ = args, kwargs
        return partial

    def fail_task(coroutine, *args, **kwargs):
        _ = args, kwargs
        coroutine.close()
        raise failure

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", connect_configured)
    stt = build_stt(gateway)
    monkeypatch.setattr(stt, "create_task", fail_task)

    with pytest.raises(type(failure)):
        await stt._connect()  # noqa: SLF001 - transactional setup boundary

    assert partial.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._receive_task is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001


@pytest.mark.parametrize(
    "failure",
    [RuntimeError("replacement task failed"), asyncio.CancelledError()],
    ids=["error", "cancelled"],
)
async def test_post_config_task_failure_rolls_back_reconnect(
    monkeypatch,
    gateway,
    failure,
):
    """A configured replacement without a receive task is never committed."""
    old = OpenWebSocket()
    partial = ConfiguredWebSocket()

    async def connect_configured(*args, **kwargs):
        _ = args, kwargs
        return partial

    def fail_task(coroutine, *args, **kwargs):
        _ = args, kwargs
        coroutine.close()
        raise failure

    monkeypatch.setattr("pipecat_speko.stt.websocket_connect", connect_configured)
    stt = build_stt(gateway)
    stt._websocket = old  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._provider = "oldgram"  # noqa: SLF001
    stt._model = "old-model"  # noqa: SLF001
    monkeypatch.setattr(stt, "create_task", fail_task)

    with pytest.raises(type(failure)):
        await stt._do_reconnect()  # noqa: SLF001 - reconnect transaction

    assert old.closed is True
    assert partial.closed is True
    assert stt._websocket is None  # noqa: SLF001
    assert stt._receive_task is None  # noqa: SLF001
    assert stt._configured is False  # noqa: SLF001
    assert stt._provider == "oldgram"  # noqa: SLF001
    assert stt._model == "old-model"  # noqa: SLF001


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_runtime_language_change_reconnects_with_matching_attribution(gateway):
    """Only a real language change opens a new, consistently labelled stream."""
    stt = build_stt(
        gateway,
        settings=SpekoSTTService.Settings(language="es-MX"),
    )

    with pytest.warns(RuntimeWarning, match="settings.model='nova-3' is ignored") as caught:
        received_down, _ = await run_test(
            stt,
            frames_to_send=[
                STTUpdateSettingsFrame(delta=SpekoSTTService.Settings(model="nova-3")),
                STTUpdateSettingsFrame(delta=SpekoSTTService.Settings(language="es-MX")),
                STTUpdateSettingsFrame(delta=SpekoSTTService.Settings(language="fr-FR")),
                SleepFrame(0.4),
            ],
            expected_down_frames=None,
        )
    assert len(caught) == 1

    assert gateway.record.stt_configs == [
        {
            "type": "config",
            "language": "es-MX",
            "interimResults": True,
            "sttOptions": {"language": "es-MX"},
        },
        {
            "type": "config",
            "language": "es-MX",
            "interimResults": True,
            "sttOptions": {"language": "fr-FR"},
        },
    ]
    final = [
        frame
        for frame in received_down
        if isinstance(frame, TranscriptionFrame)
        and not isinstance(frame, InterimTranscriptionFrame)
    ]
    assert final
    assert final[-1].language == Language.FR_FR


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS_ON_AUDIO])
async def test_deferred_language_change_keeps_each_socket_attribution(gateway):
    """An old-socket transcript keeps its language until the turn-safe reconnect."""
    stt = build_stt(
        gateway,
        settings=SpekoSTTService.Settings(language="es-MX"),
    )

    received_down, _ = await run_test(
        stt,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            STTUpdateSettingsFrame(delta=SpekoSTTService.Settings(language="fr-FR")),
            audio_frame(),
            SleepFrame(0.2),
            UserStoppedSpeakingFrame(),
            audio_frame(),
            SleepFrame(0.2),
        ],
        expected_down_frames=None,
    )

    assert [config["sttOptions"]["language"] for config in gateway.record.stt_configs] == [
        "es-MX",
        "fr-FR",
    ]
    interim = [frame for frame in received_down if isinstance(frame, InterimTranscriptionFrame)]
    assert [frame.language for frame in interim] == [Language.ES_MX, Language.FR_FR]


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            stt_transcripts=[
                {"text": "mumble", "isFinal": True, "confidence": 0.21},
                {"text": "clear speech", "isFinal": True, "confidence": 0.88},
            ]
        )
    ],
)
async def test_drops_low_confidence_transcripts(gateway):
    """Below the confidence floor, a transcript is not worth a turn."""
    stt = build_stt(gateway, confidence_threshold=0.5)

    received_down, _ = await run_test(
        stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None
    )

    texts = [f.text for f in received_down if isinstance(f, TranscriptionFrame)]
    assert texts == ["clear speech"]


@pytest.mark.parametrize(
    "behaviour", [GatewayBehaviour(stt_error={"code": "NO_PROVIDER_AVAILABLE", "message": "none"})]
)
async def test_gateway_error_becomes_a_non_fatal_error_frame(gateway):
    """A gateway error is switchable, not fatal."""
    stt = build_stt(gateway)

    _, received_up = await run_test(
        stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "NO_PROVIDER_AVAILABLE" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is stt


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_a_model_pin_is_dropped_and_said_out_loud(gateway):
    """The transcribe stream takes no model pin, so the settings field warns.

    Verified against api.speko.dev: `model`, `modelId`, `sttOptions.model` and
    `constraints.allowedModels` all leave the selection at smallest/pulse and
    raise no error, including for a model id that does not exist. There is
    nothing to send a pin in. 0.1.0 documented `model` as a pin and then never
    read it, which is the worst of both - the caller believes the pin took.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stt = build_stt(gateway, settings=SpekoSTTService.Settings(model="nova-3"))
        # Reconnect-time config generation must not repeat the warning.
        stt._config_frame()  # noqa: SLF001
        await run_test(
            stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None
        )

    config = gateway.record.stt_configs[0]
    assert "model" not in config
    assert "model" not in config.get("sttOptions", {})
    model_warnings = [
        warning
        for warning in caught
        if issubclass(warning.category, RuntimeWarning)
        and "settings.model='nova-3' is ignored" in str(warning.message)
    ]
    assert len(model_warnings) == 1
    assert routing_headers(gateway.record.stt_headers[0]) == FULL_REQUEST_HEADERS


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_reports_the_selected_provider(gateway):
    """The `ready` frame's provider is exposed for logs and attribution."""
    stt = build_stt(gateway)
    await run_test(stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None)
    assert stt.provider == "mockgram"
    assert stt.route is not None
    assert stt.route.route == "mockgram/realtime"
    assert stt.route.model == "realtime"
