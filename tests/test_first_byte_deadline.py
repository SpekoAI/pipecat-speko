#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""The first-byte deadline.

Pipecat issue #5026: a websocket text-to-speech service completed every context
with zero audio, no ErrorFrame was ever produced, and
`ServiceSwitcherStrategyFailover` therefore never fired - nine of nine calls
sat silent with a healthy fallback unused. These tests pin the two shapes of
that failure and prove each one produces a non-fatal ErrorFrame attributed to
the service, which is exactly what the switcher keys on.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from aiohttp import web
from pipecat.frames.frames import (
    ErrorFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_speko import SpekoTTSService

from .mock_gateway import GatewayBehaviour


class DelayedOutputResampler:
    """Receive bytes promptly but withhold playable output past the deadline."""

    async def resample(self, audio: bytes, in_rate: int, out_rate: int) -> bytes:
        _ = in_rate, out_rate
        await asyncio.sleep(0.25)
        return audio


def build_tts(gateway, **kwargs) -> SpekoTTSService:
    """A service pointed at the mock gateway, with a tight deadline."""
    kwargs.setdefault("first_byte_timeout_s", 0.4)
    return SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoTTSService.Settings(voice="v-1"),
        **kwargs,
    )


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_mode="silent")])
async def test_silent_upstream_fires_the_deadline(gateway):
    """Headers sent, body never written: the deadline detects it."""
    tts = build_tts(gateway)
    started = time.monotonic()

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(1.0)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "a silent upstream must produce an ErrorFrame"
    assert "no audio within 0.4s" in errors[0].error
    # Non-fatal and attributed: both are required by
    # ServiceSwitcher.push_frame before it will call handle_error.
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert not [f for f in received_down if isinstance(f, TTSAudioRawFrame)]
    # It gave up on its own clock rather than hanging on the upstream's.
    assert elapsed < 5.0


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_mode="empty")])
async def test_zero_audio_success_is_still_an_error(gateway):
    """A clean 200 carrying no audio is a failure, not a completed turn.

    This is the case the merged Pipecat remedy (PR #5106) does not detect: the
    context completes, so the pause watchdog is never even armed.
    """
    tts = build_tts(gateway)

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "a zero-audio success must produce an ErrorFrame"
    assert "zero audio bytes" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert not [f for f in received_down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_mode="error", tts_error_body_delay_s=2.0)],
)
async def test_non_200_error_body_obeys_the_request_deadline(gateway):
    """Non-200 headers do not grant an unbounded second wait for the body."""
    tts = build_tts(gateway, stop_frame_timeout_s=0.05)
    started = time.monotonic()

    _, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(0.8)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "a stalled error body must produce an ErrorFrame"
    assert "502" in errors[0].error
    assert "error body did not complete within 0.4s" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert elapsed < 1.5


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_mode="error", tts_error_body_delay_s=2.0)],
)
async def test_non_200_error_body_never_blocks_when_deadline_is_disabled(gateway):
    """Disabling audio timing does not make an error-detail read infinite."""
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        first_byte_timeout_s=None,
        stop_frame_timeout_s=0.05,
        settings=SpekoTTSService.Settings(voice="v-1"),
    )
    started = time.monotonic()

    _, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "a headers-only error must produce an ErrorFrame"
    assert "502" in errors[0].error
    assert "error body unavailable without waiting" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert elapsed < 1.0


@pytest.mark.parametrize("first_byte_timeout_s", [None, 0.4])
@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            tts_mode="error",
            tts_error_content_type="text/plain; charset=x-not-a-codec",
        )
    ],
)
async def test_non_200_unknown_charset_stays_recoverable(
    gateway, first_byte_timeout_s: float | None
):
    """Provider-controlled charset names cannot escape as decoder errors."""
    tts = build_tts(gateway, first_byte_timeout_s=first_byte_timeout_s)

    _, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "Speko synthesize failed (502)" in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_first_byte_delay_s=0.15)])
async def test_slow_but_alive_upstream_is_not_failed(gateway):
    """A first byte inside the budget streams normally. No false positives."""
    tts = build_tts(gateway)

    received_down, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Say something.")], expected_down_frames=None
    )

    assert not [f for f in received_up if isinstance(f, ErrorFrame)]
    assert [f for f in received_down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_sample_rate=16000, tts_chunks=1, tts_chunk_bytes=320)],
)
async def test_raw_bytes_do_not_clear_deadline_before_resampling_emits(gateway):
    """The deadline measures playable output, not receipt of an HTTP chunk."""
    tts = build_tts(
        gateway,
        first_byte_timeout_s=0.05,
        sample_rate=24000,
        stop_frame_timeout_s=0.15,
    )
    tts._resampler = DelayedOutputResampler()  # noqa: SLF001 - isolate timing boundary
    started = time.monotonic()

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "raw bytes without a playable frame must not satisfy the deadline"
    assert "no audio within 0.05s" in errors[0].error
    assert "no playable audio frame was emitted" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    assert not [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]
    assert elapsed < 0.7


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_chunks=2, tts_inter_chunk_delay_s=0.25)],
)
async def test_stall_after_first_playable_frame_is_bounded(gateway):
    """A route cannot hang forever after proving it can emit one frame."""
    tts = build_tts(
        gateway,
        sample_rate=24000,
        inter_chunk_timeout_s=0.05,
        # The context keepalive must not replace Speko's tighter stall bound.
        stop_frame_timeout_s=0.02,
    )
    started = time.monotonic()

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Start, then stall."), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    audio = [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(audio) == 1, "the first playable frame should still be delivered"
    assert errors, "a post-output stall must produce a recoverable ErrorFrame"
    assert "audio stream stalled" in errors[0].error
    assert "after buffered playback plus 0.05s of grace" in errors[0].error
    assert errors[0].fatal is False
    assert errors[0].processor is tts
    lifecycle = [
        frame
        for frame in received_down
        if isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame))
    ]
    assert isinstance(lifecycle[0], TTSStartedFrame)
    assert isinstance(lifecycle[-1], TTSStoppedFrame)
    assert sum(isinstance(frame, TTSStoppedFrame) for frame in lifecycle) == 1
    assert elapsed < 0.7


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            tts_chunks=2,
            tts_chunk_bytes=240000,
            tts_inter_chunk_delay_s=0.25,
        )
    ],
)
async def test_queued_audio_duration_extends_the_inter_chunk_budget(gateway):
    """A network pause is healthy while prior PCM is still playing."""
    tts = build_tts(
        gateway,
        sample_rate=24000,
        inter_chunk_timeout_s=0.05,
    )

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Queue a long frame."), SleepFrame(0.4)],
        expected_down_frames=None,
    )

    audio = [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]
    assert sum(len(frame.audio) for frame in audio) == 480000
    assert not [frame for frame in received_up if isinstance(frame, ErrorFrame)]


async def test_playback_credit_keeps_late_audio_inside_the_tts_bracket():
    """Five seconds of queued audio permits a 3.5s gap without an early stop."""

    async def synthesize(request: web.Request) -> web.StreamResponse:
        await request.json()
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "audio/pcm;rate=24000",
                "X-Route": "mockesia/mock-2",
            },
        )
        await response.prepare(request)
        # PCM16 mono at 24 kHz: 240,000 bytes is exactly five seconds.
        await response.write(b"\x11\x22" * 120000)
        # This exceeds Pipecat 1.6's default 3.0s stop-frame timeout, but is
        # healthy because the previously queued five seconds are still playing.
        await asyncio.sleep(3.5)
        await response.write(b"\x33\x44" * 160)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/synthesize", synthesize)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    try:
        tts = SpekoTTSService(
            api_key="sk-test",
            base_url=f"http://127.0.0.1:{port}/v1",
            sample_rate=24000,
            first_byte_timeout_s=0.4,
            inter_chunk_timeout_s=0.05,
        )
        received_down, received_up = await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("Keep the late chunk in this utterance."),
                SleepFrame(0.2),
            ],
            expected_down_frames=None,
        )
    finally:
        await runner.cleanup()

    lifecycle = [
        frame
        for frame in received_down
        if isinstance(
            frame,
            (TTSStartedFrame, TTSAudioRawFrame, TTSStoppedFrame),
        )
    ]
    audio = [frame for frame in lifecycle if isinstance(frame, TTSAudioRawFrame)]
    assert sum(len(frame.audio) for frame in audio) == 240320
    assert len([frame for frame in lifecycle if isinstance(frame, TTSStartedFrame)]) == 1
    assert len([frame for frame in lifecycle if isinstance(frame, TTSStoppedFrame)]) == 1
    assert isinstance(lifecycle[0], TTSStartedFrame)
    assert isinstance(lifecycle[-1], TTSStoppedFrame)
    assert all(isinstance(frame, TTSAudioRawFrame) for frame in lifecycle[1:-1])
    assert not [frame for frame in received_up if isinstance(frame, ErrorFrame)]


async def test_prior_request_audio_extends_the_next_requests_stall_budget():
    """Serialized audio credit survives adjacent requests in one spoken turn."""
    requests = 0

    async def synthesize(request: web.Request) -> web.StreamResponse:
        nonlocal requests
        requests += 1
        await request.json()
        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "audio/pcm;rate=24000",
                "X-Route": "mockesia/mock-2",
            },
        )
        await response.prepare(request)
        if requests == 1:
            await response.write(b"\x11\x22" * 120000)
        else:
            await response.write(b"\x11\x22" * 320)
            await asyncio.sleep(0.25)
            await response.write(b"\x11\x22" * 320)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/synthesize", synthesize)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    try:
        tts = SpekoTTSService(
            api_key="sk-test",
            base_url=f"http://127.0.0.1:{port}/v1",
            sample_rate=24000,
            first_byte_timeout_s=0.4,
            inter_chunk_timeout_s=0.05,
        )
        received_down, received_up = await run_test(
            tts,
            frames_to_send=[
                TTSSpeakFrame("First."),
                TTSSpeakFrame("Second."),
                SleepFrame(0.5),
            ],
            expected_down_frames=None,
        )
    finally:
        await runner.cleanup()

    audio = [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]
    assert requests == 2
    assert sum(len(frame.audio) for frame in audio) == 241280
    assert not [frame for frame in received_up if isinstance(frame, ErrorFrame)]


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(tts_chunks=2, tts_inter_chunk_delay_s=0.1)],
)
async def test_inter_chunk_deadline_can_be_disabled_independently(gateway):
    """Disabling the post-output clock does not disable first-output timing."""
    tts = build_tts(
        gateway,
        sample_rate=24000,
        inter_chunk_timeout_s=None,
    )

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("A deliberate pause."), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert len(
        [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]
    ) == 2
    assert not [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert tts.first_byte_timeout_s == 0.4
    assert tts.inter_chunk_timeout_s is None


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_first_byte_delay_s=0.2)])
async def test_disabling_inter_chunk_deadline_keeps_first_output_deadline(gateway):
    """`None` for the stall clock cannot silently disable first-output timing."""
    tts = build_tts(
        gateway,
        first_byte_timeout_s=0.05,
        inter_chunk_timeout_s=None,
        stop_frame_timeout_s=0.15,
    )

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Still bound the first output."), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors
    assert "no audio within 0.05s" in errors[0].error
    assert not [frame for frame in received_down if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_mode="silent", tts_silent_hold_s=1.0)])
async def test_deadline_can_be_disabled(gateway):
    """`first_byte_timeout_s=None` gives up the timeliness, not the detection.

    With the deadline off, the same silent upstream is only caught when it
    finally closes its body - here after a full second of dead air, and in
    production for as long as the provider holds the socket. The zero-audio
    check still fires, so the failure is never silent, but the caller has
    already heard the gap. That difference is the whole point of the deadline.
    """
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        first_byte_timeout_s=None,
        settings=SpekoTTSService.Settings(voice="v-1"),
    )

    started = time.monotonic()
    received_down, received_up = await run_test(
        tts,
        frames_to_send=[TTSSpeakFrame("Say something."), SleepFrame(1.4)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "the zero-audio check is independent of the deadline"
    assert "zero audio bytes" in errors[0].error
    assert "no audio within" not in errors[0].error
    assert not [f for f in received_down if isinstance(f, TTSAudioRawFrame)]
    # It waited on the upstream's clock (1.0s hold) rather than its own (0.4s).
    assert elapsed > 1.0


@pytest.mark.parametrize("timeout", [0, -0.1, float("nan"), float("inf"), True, "1"])
def test_deadline_must_be_finite_and_positive(timeout):
    """An ineffective first-output bound is rejected at construction."""
    with pytest.raises(ValueError, match="first_byte_timeout_s"):
        SpekoTTSService(api_key="sk-test", first_byte_timeout_s=timeout)


@pytest.mark.parametrize("timeout", [0, -0.1, float("nan"), float("inf"), True, "1"])
def test_inter_chunk_deadline_must_be_finite_and_positive_or_none(timeout):
    """An ineffective post-output bound is rejected at construction."""
    with pytest.raises(ValueError, match="inter_chunk_timeout_s"):
        SpekoTTSService(api_key="sk-test", inter_chunk_timeout_s=timeout)
