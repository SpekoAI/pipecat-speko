#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Synthesis: the happy path, the routing policy on the wire, and errors."""

from __future__ import annotations

import pytest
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

from .mock_gateway import GatewayBehaviour


def build_tts(gateway, **kwargs) -> SpekoTTSService:
    """A service pointed at the mock gateway."""
    return SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=SpekoPolicy(language="es-MX", optimize_for="latency", tts=["mockesia"]),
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
    # care about is the one taken when the first audio byte arrived.
    assert any(d.value > 0 for d in ttfb), "expected a non-zero TTFB measurement"


async def test_sends_policy_and_settings_on_the_wire(gateway):
    """Intent, per-stage constraints, voice and model all reach the gateway."""
    await run_test(
        build_tts(gateway),
        frames_to_send=[TTSSpeakFrame("Hola.")],
        expected_down_frames=None,
    )

    assert gateway.record.authorizations[0] == "Bearer sk-test"
    body = gateway.record.synthesize_bodies[0]
    assert body["text"].strip() == "Hola."
    assert body["intent"] == {"language": "es-MX", "region": "global", "optimizeFor": "latency"}
    # Only the text-to-speech allowlist travels on a synthesis request.
    assert body["constraints"] == {"allowedProviders": {"tts": ["mockesia"]}}
    assert body["voice"] == "v-1"
    assert body["model"] == "mock-2"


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


async def test_records_the_route_that_served_the_request(gateway):
    """`X-Speko-*` response headers are parsed into the route attribution."""
    tts = build_tts(gateway)
    await run_test(tts, frames_to_send=[TTSSpeakFrame("Hola.")], expected_down_frames=None)

    assert tts.route is not None
    assert tts.route.provider == "mockesia"
    assert tts.route.model == "mock-2"
    assert tts.route.failover_count == 1
    assert tts.route.first_byte_ms == 42
    assert tts.route.scores_run_id == "run_mock"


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

    _, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Hola."), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "502" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
