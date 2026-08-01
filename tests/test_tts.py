#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Synthesis: the happy path, the routing policy on the wire, and errors."""

from __future__ import annotations

import asyncio
import time

import aiohttp
import pytest
from aiohttp import web
from pipecat.frames.frames import (
    ErrorFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_speko import SpekoPolicy, SpekoTTSService
from pipecat_speko.common import RouteInfo
from pipecat_speko.tts import InvalidAudioResponseError, _TTSReceiveDeadlineElapsed

from .mock_gateway import GatewayBehaviour


class NoOutputResampler:
    """A custom resampler that consumes bytes but never makes playable audio."""

    async def resample(self, audio: bytes, in_rate: int, out_rate: int) -> bytes:
        _ = audio, in_rate, out_rate
        return b""


class _CancellationRaceResponse:
    """Minimal response acquired concurrently with cancellation."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _CancellationRaceSession:
    """Request awaitable that captures a response as cancellation lands."""

    def __init__(self, *, suppress_until_release: bool = False) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.response = _CancellationRaceResponse()
        self.raise_for_status = False
        self._suppress_until_release = suppress_until_release

    def post(self, *args, **kwargs):
        _ = args
        capture = kwargs["raise_for_status"]

        async def acquire():
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                if self._suppress_until_release:
                    await self.release.wait()
                try:
                    await capture(self.response)
                    return self.response
                finally:
                    self.finished.set()

        return acquire()


def build_tts(gateway, **kwargs) -> SpekoTTSService:
    """A service pointed at the mock gateway."""
    return SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=SpekoPolicy(language="es-MX", objective="latency", allow=["mockesia"]),
        settings=SpekoTTSService.Settings(voice="v-1", model="mock-2"),
        **kwargs,
    )


async def test_streams_audio_frames_in_order(gateway):
    """A healthy synthesis brackets audio with started and stopped frames."""
    tts = build_tts(gateway)

    received_down, _ = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Hola mundo.")],
        expected_down_frames=None,
        pipeline_params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )

    # Chunk boundaries are a property of the socket, not of the contract, so
    # assert the order of the frames that matter and the total audio.
    order = [
        type(f).__name__
        for f in received_down
        if isinstance(f, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
    ]
    assert order[0] == "TTSStartedFrame"
    assert order[-1] == "TTSStoppedFrame"
    assert "TTSAudioRawFrame" in order[1:-1]

    audio_frames = [f for f in received_down if isinstance(f, TTSAudioRawFrame)]
    assert sum(len(f.audio) for f in audio_frames) == 3 * 640
    assert all(f.sample_rate == tts.sample_rate for f in audio_frames)
    assert all(f.context_id for f in audio_frames)

    # Metrics are opt-in and this service opts in.
    assert tts.can_generate_metrics() is True
    ttfb = [
        d
        for f in received_down
        if isinstance(f, MetricsFrame)
        for d in f.data
        if isinstance(d, TTFBMetricsData)
    ]
    # The pipeline emits a zeroed metrics frame at start; the measurement we
    # care about is the one taken when the first playable frame was emitted.
    assert any(d.value > 0 for d in ttfb), "expected a non-zero TTFB measurement"


async def test_sends_routing_headers_and_standard_body(gateway):
    """Routing overrides use headers; synthesis settings stay in the body."""
    await run_test(
        build_tts(gateway),
        frames_to_send=[TTSSpeakFrame("Hola.")],
        expected_down_frames=None,
    )

    assert gateway.record.authorizations[0] == "Bearer sk-test"
    body = gateway.record.synthesize_bodies[0]
    assert body["text"].strip() == "Hola."
    assert "intent" not in body
    assert "constraints" not in body
    assert body["voice"] == "v-1"
    assert body["model"] == "mock-2"
    headers = gateway.record.synthesize_headers[0]
    assert headers["X-Speko-Language"] == "es-MX"
    assert headers["X-Speko-Objective"] == "latency"
    assert headers["X-Speko-Allow"] == "mockesia"


async def test_rejects_http_redirects_before_sensitive_headers_leave_origin():
    """A redirect target never receives Speko credentials or routing controls."""
    redirected_headers: list[dict[str, str]] = []

    async def capture_redirect(request: web.Request) -> web.Response:
        redirected_headers.append(dict(request.headers))
        return web.Response(status=200, body=b"audio")

    target_app = web.Application()
    target_app.router.add_post("/capture", capture_redirect)
    target_runner = web.AppRunner(target_app)
    await target_runner.setup()
    target_site = web.TCPSite(target_runner, "127.0.0.1", 0)
    await target_site.start()
    target_port = target_site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    async def redirect(_request: web.Request) -> web.Response:
        return web.Response(
            status=307,
            headers={"Location": f"http://127.0.0.1:{target_port}/capture"},
        )

    source_app = web.Application()
    source_app.router.add_post("/v1/synthesize", redirect)
    source_runner = web.AppRunner(source_app)
    await source_runner.setup()
    source_site = web.TCPSite(source_runner, "127.0.0.1", 0)
    await source_site.start()
    source_port = source_site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    try:
        tts = SpekoTTSService(
            api_key="sk-test",
            base_url=f"http://127.0.0.1:{source_port}/v1",
            session_id="session-test",
            policy=SpekoPolicy(allow=["mockesia"]),
        )
        _, received_up = await run_test(
            tts,
            frames_to_send=[TTSSpeakFrame("Do not forward this."), SleepFrame(0.1)],
            expected_down_frames=None,
        )

        errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
        assert errors
        assert "307" in errors[0].error
        assert redirected_headers == []
    finally:
        await source_runner.cleanup()
        await target_runner.cleanup()


@pytest.mark.parametrize("speed", [True, False])
async def test_a_bool_speed_is_not_a_speaking_rate(gateway, speed):
    """`bool` subclasses `int`, so an unguarded check ships `speed=True` as 1.0.

    Silently synthesizing at the wrong rate is worse than ignoring the field:
    the caller gets audio and no reason to look. `llm.py` already guards its
    numeric settings this way; this is the same rule on the same wire.
    """
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoTTSService.Settings(speed=speed),
    )
    await run_test(tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None)

    assert "speed" not in gateway.record.synthesize_bodies[0]


async def test_a_numeric_speed_does_reach_the_wire(gateway):
    """The guard rejects bools without rejecting ints."""
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoTTSService.Settings(speed=1),
    )
    await run_test(tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None)

    assert gateway.record.synthesize_bodies[0]["speed"] == 1.0


@pytest.mark.parametrize("spoken_form", [True, False])
async def test_preserves_0_1_tts_settings_without_leaking_unsupported_fields(
    gateway, spoken_form
):
    """Instructions stay supported; deprecated spoken-form mode is explicit and local."""
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoTTSService.Settings(
            instructions="Speak warmly and slowly.",
            spoken_form=spoken_form,
        ),
    )

    with pytest.warns(DeprecationWarning, match="spoken_form=.*deprecated and ignored"):
        await run_test(tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None)

    body = gateway.record.synthesize_bodies[0]
    assert body["instructions"] == "Speak warmly and slowly."
    assert "spokenForm" not in body
    assert "spoken_form" not in body


async def test_records_the_route_that_served_the_request(gateway):
    """The router's response telemetry is parsed into route attribution."""
    tts = build_tts(gateway)
    await run_test(tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None)

    assert tts.route is not None
    assert tts.route.provider == "mockesia"
    assert tts.route.model == "mock-2"
    assert tts.route.route == "mockesia/mock-2"
    assert tts.route.reason == "latency:score=0.873;lang=es-MX(measured);model-pin=applied"
    assert tts.route.failover_count == 1
    assert tts.route.first_byte_ms == 42


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            tts_sample_rate=16000, tts_chunks=8, tts_chunk_bytes=1600, tts_inter_chunk_delay_s=0.02
        )
    ],
)
async def test_resamples_to_the_pipeline_rate(gateway):
    """A provider streaming 16 kHz is resampled up to the service rate."""
    tts = build_tts(gateway, sample_rate=24000)

    received_down, _ = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.4)], expected_down_frames=None
    )

    audio_frames = [f for f in received_down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames, "expected audio"
    assert all(f.sample_rate == 24000 for f in audio_frames)
    # 16 kHz to 24 kHz is 1.5x the bytes, minus the resampler's warm-up tail.
    total = sum(len(f.audio) for f in audio_frames)
    assert total > 8 * 1600


@pytest.mark.parametrize(
    ("pipeline_rate", "expected_samples"),
    [(8000, 960), (16000, 1920)],
)
@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            tts_sample_rate=24000,
            tts_content_type="audio/pcm",
            tts_chunks=3,
            tts_chunk_bytes=1920,
        )
    ],
)
async def test_bare_pcm_is_resampled_from_24khz(
    gateway, pipeline_rate: int, expected_samples: int
):
    """Bare `audio/pcm` is the router's 24 kHz PCM, not pipeline-rate audio."""
    tts = build_tts(gateway, sample_rate=pipeline_rate)

    received_down, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None
    )

    assert not [f for f in received_up if isinstance(f, ErrorFrame)]
    audio_frames = [f for f in received_down if isinstance(f, TTSAudioRawFrame)]
    assert audio_frames
    assert all(frame.sample_rate == pipeline_rate for frame in audio_frames)
    assert all(frame.num_channels == 1 for frame in audio_frames)
    assert sum(len(frame.audio) // 2 for frame in audio_frames) == expected_samples


@pytest.mark.parametrize(
    "content_type",
    [
        "application/json",
        "audio/pcm;rate=1",
        "audio/pcm;rate=999999",
        "audio/pcm;rate=bogus",
    ],
)
async def test_rejects_invalid_audio_metadata(gateway, content_type: str):
    """A 200 is not playable audio unless its PCM contract is bounded."""
    gateway.behaviour.tts_content_type = content_type

    received_down, received_up = await run_test(
        build_tts(gateway),
        frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.1)],
        expected_down_frames=None,
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "invalid audio response" in errors[0].error
    assert errors[0].fatal is False
    assert not [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    ("content_type", "expected_rate"),
    [
        ("audio/pcm", 24000),
        ('Audio/PCM; Rate = "16000"', 16000),
        ("audio/pcm;rate=8000", 8000),
        ("audio/pcm;rate=48000", 48000),
    ],
)
def test_accepts_bounded_pcm_content_types(content_type: str, expected_rate: int):
    """Bare, quoted, case-insensitive, and boundary PCM rates are valid."""
    assert SpekoTTSService._pcm_sample_rate(content_type) == expected_rate  # noqa: SLF001


@pytest.mark.parametrize(
    "content_type",
    [
        None,
        "application/json",
        "audio/pcm;rate=0",
        "audio/pcm;rate=7999",
        "audio/pcm;rate=48001",
        "audio/pcm;rate=bogus",
        "audio/pcm;rate=16000;rate=24000",
        "audio/pcm;rate=\u0661\u0666\u0660\u0660\u0660",
        f"audio/pcm;rate={'1' * 5000}",
    ],
)
def test_rejects_unbounded_or_ambiguous_pcm_content_types(content_type: str | None):
    """Malformed metadata cannot trigger silent relabeling or resample growth."""
    with pytest.raises(InvalidAudioResponseError):
        SpekoTTSService._pcm_sample_rate(content_type)  # noqa: SLF001


@pytest.mark.parametrize(
    "behaviour", [GatewayBehaviour(tts_chunks=1, tts_chunk_bytes=1)]
)
async def test_rejects_an_incomplete_pcm16_sample(gateway):
    """A one-byte PCM16 body is corrupt audio, not a padded success."""
    received_down, received_up = await run_test(
        build_tts(gateway),
        frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.1)],
        expected_down_frames=None,
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "incomplete one-byte sample" in errors[0].error
    assert errors[0].fatal is False
    assert not [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    "behaviour", [GatewayBehaviour(tts_header_delay_s=1.0)]
)
async def test_first_byte_deadline_does_not_join_uncooperative_trace_callback(gateway):
    """Caller trace cleanup cannot extend the finite synthesis header budget."""
    trace = aiohttp.TraceConfig()
    callback_started = asyncio.Event()
    callback_release = asyncio.Event()
    callback_done = asyncio.Event()

    async def on_request_exception(session, trace_config_ctx, params):
        _ = session, trace_config_ctx, params
        callback_started.set()
        try:
            await callback_release.wait()
        except asyncio.CancelledError:
            await callback_release.wait()
        finally:
            callback_done.set()

    trace.on_request_exception.append(on_request_exception)
    async with aiohttp.ClientSession(
        trace_configs=[trace], timeout=aiohttp.ClientTimeout(total=None)
    ) as session:
        try:
            tts = build_tts(
                gateway,
                aiohttp_session=session,
                first_byte_timeout_s=0.05,
            )
            started_at = time.monotonic()
            frames = [frame async for frame in tts.run_tts("Hola.", "deadline-test")]
            elapsed = time.monotonic() - started_at

            errors = [frame for frame in frames if isinstance(frame, ErrorFrame)]
            assert len(errors) == 1
            assert "no response within 0.05s" in errors[0].error
            assert errors[0].fatal is False
            assert not [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]
            assert elapsed < 0.3
            await asyncio.wait_for(callback_started.wait(), timeout=0.2)
        finally:
            callback_release.set()
        await asyncio.wait_for(callback_done.wait(), timeout=0.2)


async def test_cancelled_response_acquisition_closes_a_raced_response(gateway):
    """Parent cancellation cannot strand a response acquired by the child."""
    session = _CancellationRaceSession()
    tts = build_tts(gateway, aiohttp_session=session)  # type: ignore[arg-type]
    task = asyncio.create_task(
        tts._post_synthesis(  # noqa: SLF001 - response ownership boundary
            f"{gateway.base_url}/synthesize", "Hola.", None
        )
    )
    await asyncio.wait_for(session.started.wait(), timeout=0.2)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.wait_for(session.finished.wait(), timeout=0.2)
    assert session.response.closed is True


async def test_deadline_guard_closes_a_response_captured_after_discard(gateway):
    """A cancellation-suppressing acquisition cannot leak a late response."""
    session = _CancellationRaceSession(suppress_until_release=True)
    tts = build_tts(gateway, aiohttp_session=session)  # type: ignore[arg-type]

    with pytest.raises(_TTSReceiveDeadlineElapsed):
        await tts._post_synthesis(  # noqa: SLF001 - response ownership boundary
            f"{gateway.base_url}/synthesize",
            "Hola.",
            time.monotonic() + 0.05,
        )

    session.release.set()
    await asyncio.wait_for(session.finished.wait(), timeout=0.2)
    assert session.response.closed is True


async def test_borrowed_session_raise_policy_is_preserved(gateway):
    """Response capture does not bypass an injected session's async policy."""
    statuses: list[int] = []

    async def record_status(response: aiohttp.ClientResponse) -> None:
        statuses.append(response.status)

    async with aiohttp.ClientSession(raise_for_status=record_status) as session:
        tts = build_tts(gateway, aiohttp_session=session)
        response, guard, request_task = await tts._post_synthesis(  # noqa: SLF001
            f"{gateway.base_url}/synthesize",
            "Hola.",
            time.monotonic() + 0.5,
        )
        response.close()
        guard.discard(request_task)
        await asyncio.sleep(0)

    assert statuses == [200]


async def test_request_end_trace_does_not_consume_the_header_budget(gateway):
    """Captured headers return immediately while a local end trace is blocked."""
    trace = aiohttp.TraceConfig()
    trace_started = asyncio.Event()
    trace_release = asyncio.Event()
    trace_done = asyncio.Event()

    async def on_request_end(session, trace_config_ctx, params):
        _ = session, trace_config_ctx, params
        trace_started.set()
        try:
            await trace_release.wait()
        finally:
            trace_done.set()

    trace.on_request_end.append(on_request_end)
    async with aiohttp.ClientSession(
        trace_configs=[trace], timeout=aiohttp.ClientTimeout(total=None)
    ) as session:
        tts = build_tts(gateway, aiohttp_session=session)
        started_at = time.monotonic()
        response, guard, request_task = await tts._post_synthesis(  # noqa: SLF001
            f"{gateway.base_url}/synthesize",
            "Hola.",
            started_at + 1.0,
        )
        elapsed = time.monotonic() - started_at

        assert trace_started.is_set()
        assert elapsed < 0.2
        response.close()
        guard.discard(request_task)
        await asyncio.wait_for(trace_done.wait(), timeout=0.2)
        trace_release.set()


async def test_adjacent_provider_rates_use_independent_resampler_state(gateway):
    """A routed service accepts a different native rate on its next response."""
    tts = build_tts(gateway, sample_rate=16000)
    tts._sample_rate = 16000  # noqa: SLF001 - isolate the response helper

    async def chunks():
        for _ in range(3):
            yield b"\x01\x00" * 960

    for native_rate in (24000, 22050):
        frames = [
            frame
            async for frame in tts._stream_audio_frames_with_eof_flush(  # noqa: SLF001
                chunks(),
                in_sample_rate=native_rate,
                context_id=f"rate-{native_rate}",
            )
        ]
        samples = sum(
            len(frame.audio) // 2
            for frame in frames
            if isinstance(frame, TTSAudioRawFrame)
        )
        expected = round(2880 * 16000 / native_rate)
        assert abs(samples - expected) <= 1


async def test_interruption_discards_a_buffered_resampler_tail(gateway):
    """EOF flushing cannot append stale audio after a barge-in reset."""
    tts = build_tts(gateway, sample_rate=8000)
    tts._sample_rate = 8000  # noqa: SLF001 - isolate the response helper
    tts._interrupted = False  # noqa: SLF001

    async def interrupted_chunks():
        yield b"\x01\x00" * 2880
        tts._interrupted = True  # noqa: SLF001 - barge in before EOF flush

    frames = [
        frame
        async for frame in tts._stream_audio_frames_with_eof_flush(  # noqa: SLF001
            interrupted_chunks(),
            in_sample_rate=24000,
            context_id="interrupted-tail",
        )
    ]

    assert not [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_sample_rate=16000, tts_chunks=1, tts_chunk_bytes=320)],
)
async def test_audio_that_resamples_to_nothing_is_an_error(gateway):
    """Bytes in, nothing playable out, is still an outage.

    The stream resampler holds its warm-up samples back, so a single very short
    chunk at a rate that does not match the pipeline yields no audio frames at
    all. That has to reach the pipeline as an ErrorFrame rather than as a
    completed, silent turn - the whole point of watching for silence is that it
    does not matter where in the chain the silence came from.
    """
    tts = build_tts(gateway, sample_rate=24000)
    tts._resampler = NoOutputResampler()  # noqa: SLF001

    received_down, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.4)], expected_down_frames=None
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "no playable audio" in errors[0].error
    assert errors[0].fatal is False
    assert not [f for f in received_down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_mode="error")])
async def test_non_200_becomes_a_non_fatal_error_frame(gateway):
    """A rejected request surfaces as a switchable ErrorFrame, not an exception."""
    tts = build_tts(gateway)
    tts._route = RouteInfo(route="old/route", provider="old", model="route")

    _, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "502" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert tts.route is not None
    assert tts.route.route == "unknown/unknown"
