#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Graceful shutdown must not eat the last thing the user said.

The gateway finalizes on `{"type": "end"}` and answers afterwards, not before.
Measured against api.speko.dev over 14 sessions: the final transcript landed
209ms after the end frame (median; 206-295ms across smallest/pulse,
elevenlabs/scribe_v2_realtime and cartesia/ink-2), and the gateway's own `end`
followed it within 0.02ms. 0.1.0 sent `end` and tore the socket down in the
same breath, so every clean shutdown dropped the last turn.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from websockets.protocol import State

from pipecat_speko import SpekoSTTService

from .mock_gateway import GatewayBehaviour

PCM = b"\x01\x02" * 160  # 10ms of 16 kHz mono s16le

# The real gateway's measured worst case, so the test fails for the reason
# production would rather than on a hair-trigger margin.
REAL_FINALIZE_DELAY_S = 0.3

FINALIZES_ON_END = GatewayBehaviour(
    stt_transcripts=[{"text": "what is the", "isFinal": False, "confidence": 1}],
    stt_final_on_end={"text": "what is the capital of France", "isFinal": True, "confidence": 1},
    stt_end_finalize_delay_s=REAL_FINALIZE_DELAY_S,
)

NEVER_ANSWERS_END = GatewayBehaviour(stt_ignore_end=True)

# Exaggerated finalize delay, used only where a test asserts on the clock: the
# harness itself costs a few hundred milliseconds, so the signal has to be
# bigger than that noise to mean anything.
SLOW_FINALIZE_DELAY_S = 1.5
SLOW_TO_FINALIZE = GatewayBehaviour(
    stt_final_on_end={"text": "what is the capital of France", "isFinal": True, "confidence": 1},
    stt_end_finalize_delay_s=SLOW_FINALIZE_DELAY_S,
)


def build_stt(gateway, **kwargs) -> SpekoSTTService:
    """A service pointed at the mock gateway."""
    return SpekoSTTService(
        api_key="sk-test", base_url=gateway.base_url, sample_rate=16000, **kwargs
    )


def audio_frame() -> InputAudioRawFrame:
    """One raw audio frame the STT base class will forward to `run_stt`."""
    return InputAudioRawFrame(audio=PCM, sample_rate=16000, num_channels=1)


def finals(frames) -> list[str]:
    """Final transcripts only - `InterimTranscriptionFrame` subclasses the final one."""
    return [f.text for f in frames if type(f) is TranscriptionFrame]  # noqa: E721


@pytest.mark.parametrize("behaviour", [FINALIZES_ON_END])
async def test_final_transcript_produced_by_end_reaches_the_pipeline(gateway):
    """The regression: a transcript that arrives after `end` is still delivered."""
    stt = build_stt(gateway)

    received_down, _ = await run_test(
        stt, frames_to_send=[audio_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    assert "end" in gateway.record.stt_client_frames
    assert finals(received_down) == ["what is the capital of France"]


@pytest.mark.parametrize("behaviour", [FINALIZES_ON_END])
async def test_finishing_the_stream_does_not_reopen_the_session(gateway):
    """Our own flush is not a dropped connection.

    The receive loop ends when the gateway acknowledges `end`, and the base
    class retries a receive loop that ends on its own. Unless the teardown is
    marked intentional first, waiting for the reply reconnects and re-sends
    `config` - trading a lost transcript for a phantom session.
    """
    stt = build_stt(gateway)

    await run_test(stt, frames_to_send=[audio_frame(), SleepFrame(0.2)], expected_down_frames=None)

    assert len(gateway.record.stt_configs) == 1


@pytest.mark.parametrize("behaviour", [SLOW_TO_FINALIZE])
async def test_timeout_none_drops_the_late_transcript(gateway):
    """The opt-out is honest: the transcript the gateway was about to send is gone.

    No clock assertion here on purpose. This gateway is asleep in its `end`
    handler, so it cannot answer the websocket close frame either, and the
    close handshake spends the same 1.5s the wait would have. What `None`
    actually buys is measured in the next test, against a gateway that stays
    responsive.
    """
    stt = build_stt(gateway, final_transcript_timeout_s=None)

    received_down, _ = await run_test(
        stt, frames_to_send=[audio_frame(), SleepFrame(0.1)], expected_down_frames=None
    )

    assert "end" in gateway.record.stt_client_frames
    assert finals(received_down) == []


@pytest.mark.parametrize("behaviour", [NEVER_ANSWERS_END])
async def test_timeout_none_costs_nothing_where_the_default_would_wait(gateway):
    """The opt-out is measurable, not just documented.

    Both runs face a gateway that swallows `end` and keeps reading, so the
    close handshake is prompt either way and the only difference on the clock
    is the wait itself. Measuring the pair rather than an absolute means the
    harness overhead cancels out.
    """
    bound = 1.5
    frames = [audio_frame(), SleepFrame(0.1)]

    started = time.monotonic()
    await run_test(
        build_stt(gateway, final_transcript_timeout_s=None),
        frames_to_send=frames,
        expected_down_frames=None,
    )
    skipped = time.monotonic() - started

    started = time.monotonic()
    await run_test(
        build_stt(gateway, final_transcript_timeout_s=bound),
        frames_to_send=frames,
        expected_down_frames=None,
    )
    waited = time.monotonic() - started

    assert waited - skipped > bound * 0.5, (
        f"waited {waited:.2f}s vs skipped {skipped:.2f}s; the bound is not being spent"
    )
    assert skipped < bound, f"timeout=None spent {skipped:.2f}s waiting on something"


@pytest.mark.parametrize("behaviour", [SLOW_TO_FINALIZE])
async def test_the_wait_ends_on_the_gateway_not_on_the_clock(gateway):
    """The default is a ceiling, not a cost.

    The gateway takes 1.5s here and the bound is 10s, so a shutdown that pays
    anything close to the bound is waiting on a timer rather than on the
    acknowledgement.
    """
    stt = build_stt(gateway, final_transcript_timeout_s=10.0)

    started = time.monotonic()
    received_down, _ = await run_test(
        stt, frames_to_send=[audio_frame(), SleepFrame(0.1)], expected_down_frames=None
    )
    elapsed = time.monotonic() - started

    assert finals(received_down) == ["what is the capital of France"]
    assert elapsed < SLOW_FINALIZE_DELAY_S + 2.0, (
        f"shutdown took {elapsed:.2f}s; the wait should end when the gateway answers"
    )


@pytest.mark.parametrize("behaviour", [NEVER_ANSWERS_END])
async def test_the_wait_is_bounded_when_the_gateway_never_answers(gateway):
    """A gateway that swallows `end` costs the timeout, not the process."""
    stt = build_stt(gateway, final_transcript_timeout_s=0.3)

    started = time.monotonic()
    await run_test(stt, frames_to_send=[audio_frame(), SleepFrame(0.1)], expected_down_frames=None)
    elapsed = time.monotonic() - started

    assert "end" in gateway.record.stt_client_frames
    # 0.1s of sends plus the 0.3s bound, with room for the harness.
    assert elapsed < 2.0, f"shutdown took {elapsed:.2f}s; the wait is not bounded"


@pytest.mark.parametrize(
    "value",
    [0, -1, True, float("nan"), float("inf"), float("-inf"), "1"],
)
def test_final_transcript_timeout_must_be_finite_positive_number_or_none(value):
    """Invalid shutdown bounds fail before the service opens a socket."""
    with pytest.raises(ValueError, match="final_transcript_timeout_s"):
        SpekoSTTService(api_key="sk-test", final_transcript_timeout_s=value)


class HangingEndSendWebSocket:
    """Open peer whose end send ignores cancellation until released."""

    response = None

    def __init__(self) -> None:
        self.state = State.OPEN
        self.send_started = asyncio.Event()
        self.release = asyncio.Event()
        self.closed = False
        self.aborted = False
        self.transport = self

    async def send(self, payload: str | bytes) -> None:
        _ = payload
        self.send_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await self.release.wait()

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED

    def abort(self) -> None:
        self.aborted = True
        self.state = State.CLOSED


class HangingCloseWebSocket:
    """Open peer whose close handshake ignores cancellation."""

    response = None

    def __init__(self) -> None:
        self.state = State.OPEN
        self.release = asyncio.Event()
        self.closed = False
        self.aborted = False
        self.transport = self

    async def send(self, payload: str | bytes) -> None:
        _ = payload

    async def close(self) -> None:
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await self.release.wait()
        finally:
            self.closed = True
            self.state = State.CLOSED

    def abort(self) -> None:
        self.aborted = True
        self.state = State.CLOSED


class AbortableWebSocket:
    """Prompt fake socket whose transport records forced local aborts."""

    response = None

    def __init__(self) -> None:
        self.state = State.OPEN
        self.sent: list[str | bytes] = []
        self.closed = False
        self.aborted = False
        self.transport = self

    async def send(self, payload: str | bytes) -> None:
        self.sent.append(payload)

    async def close(self) -> None:
        self.closed = True
        self.state = State.CLOSED

    def abort(self) -> None:
        self.aborted = True
        self.state = State.CLOSED


async def ignore_one_cancellation(
    started: asyncio.Event,
    release: asyncio.Event,
    cancellation_caught: asyncio.Event | None = None,
) -> None:
    """Model a dependency task that catches cancellation and keeps waiting."""
    started.set()
    try:
        await asyncio.Future()
    except asyncio.CancelledError:
        if cancellation_caught is not None:
            cancellation_caught.set()
        await release.wait()


async def test_end_send_is_inside_the_graceful_stop_deadline(gateway):
    """A backpressured peer cannot delay stop before the final-wait clock."""
    websocket = HangingEndSendWebSocket()
    stt = build_stt(gateway, final_transcript_timeout_s=0.05)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001

    started = time.monotonic()
    await stt.stop(EndFrame())
    elapsed = time.monotonic() - started

    assert websocket.send_started.is_set()
    assert websocket.aborted is True
    assert websocket.closed is True
    assert elapsed < 0.3
    websocket.release.set()
    await asyncio.sleep(0)


async def test_websocket_close_is_inside_the_graceful_stop_deadline(gateway):
    """A peer that ignores close cannot outlive the advertised stop ceiling."""
    websocket = HangingCloseWebSocket()
    stt = build_stt(gateway, final_transcript_timeout_s=0.05)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001

    started = time.monotonic()
    await stt.stop(EndFrame())
    elapsed = time.monotonic() - started

    assert elapsed < 0.2
    assert websocket.aborted is True
    assert stt._websocket is None  # noqa: SLF001
    websocket.release.set()
    await asyncio.sleep(0)


async def test_cancellation_does_not_wait_for_an_uncooperative_close(gateway):
    """Cancellation aborts transport without joining a stuck close coroutine."""
    websocket = HangingCloseWebSocket()
    stt = build_stt(gateway)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001

    started = time.monotonic()
    await stt.cancel(CancelFrame())
    elapsed = time.monotonic() - started

    assert elapsed < 0.1
    assert websocket.aborted is True
    assert stt._websocket is None  # noqa: SLF001
    websocket.release.set()
    await asyncio.sleep(0)


async def test_graceful_stop_does_not_join_uncooperative_keepalive(gateway):
    """A keepalive send that suppresses cancellation cannot extend the bound."""
    websocket = AbortableWebSocket()
    started = asyncio.Event()
    release = asyncio.Event()
    keepalive_task = asyncio.create_task(ignore_one_cancellation(started, release))
    await started.wait()

    stt = build_stt(gateway, final_transcript_timeout_s=0.05)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._keepalive_task = keepalive_task  # noqa: SLF001

    started_at = time.monotonic()
    await stt.stop(EndFrame())
    elapsed = time.monotonic() - started_at

    assert elapsed < 0.2
    assert websocket.aborted is True
    assert stt._keepalive_task is None  # noqa: SLF001
    release.set()
    await asyncio.wait_for(keepalive_task, timeout=0.1)


async def test_cancel_does_not_join_uncooperative_receive_task(gateway):
    """A receive iterator that suppresses cancellation cannot delay cancel."""
    websocket = AbortableWebSocket()
    started = asyncio.Event()
    release = asyncio.Event()
    receive_task = asyncio.create_task(ignore_one_cancellation(started, release))
    await started.wait()

    stt = build_stt(gateway)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._receive_task = receive_task  # noqa: SLF001

    started_at = time.monotonic()
    await stt.cancel(CancelFrame())
    elapsed = time.monotonic() - started_at

    assert elapsed < 0.1
    assert websocket.aborted is True
    assert stt._receive_task is None  # noqa: SLF001
    release.set()
    await asyncio.wait_for(receive_task, timeout=0.1)


async def test_reconnect_cleanup_never_aborts_the_replacement_socket(gateway):
    """Retiring an old keepalive after reconnect cannot kill the new socket."""
    replacement = AbortableWebSocket()
    started = asyncio.Event()
    release = asyncio.Event()
    old_keepalive = asyncio.create_task(ignore_one_cancellation(started, release))
    await started.wait()

    stt = build_stt(gateway)
    stt._websocket = replacement  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._keepalive_task = old_keepalive  # noqa: SLF001

    await stt._cancel_keepalive_task()  # noqa: SLF001

    assert replacement.aborted is False
    assert replacement.state is State.OPEN
    release.set()
    await asyncio.wait_for(old_keepalive, timeout=0.1)


async def test_framework_preemption_turns_graceful_stop_into_immediate_abort(gateway):
    """Cancelling an in-flight EndFrame cannot retain its graceful deadline."""
    websocket = AbortableWebSocket()
    keepalive_started = asyncio.Event()
    keepalive_cancelled = asyncio.Event()
    keepalive_release = asyncio.Event()
    receive_started = asyncio.Event()
    receive_release = asyncio.Event()
    keepalive_task = asyncio.create_task(
        ignore_one_cancellation(
            keepalive_started,
            keepalive_release,
            keepalive_cancelled,
        )
    )
    receive_task = asyncio.create_task(
        ignore_one_cancellation(receive_started, receive_release)
    )
    await keepalive_started.wait()
    await receive_started.wait()

    stt = build_stt(gateway, final_transcript_timeout_s=2.0)
    stt._websocket = websocket  # noqa: SLF001
    stt._configured = True  # noqa: SLF001
    stt._keepalive_task = keepalive_task  # noqa: SLF001
    stt._receive_task = receive_task  # noqa: SLF001

    stop_task = asyncio.create_task(stt.stop(EndFrame()))
    await keepalive_cancelled.wait()
    started_at = time.monotonic()
    stop_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stop_task
    elapsed = time.monotonic() - started_at

    assert elapsed < 0.1
    assert websocket.aborted is True
    assert stt._websocket is None  # noqa: SLF001
    keepalive_release.set()
    receive_release.set()
    await asyncio.wait_for(keepalive_task, timeout=0.1)
    await asyncio.wait_for(receive_task, timeout=0.1)
