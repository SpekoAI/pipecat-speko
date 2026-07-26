#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Barge-in.

Two things have to be true when the user interrupts: no audio from the
interrupted utterance may reach the transport afterwards, and the upstream
socket must be dropped rather than drained - otherwise the call keeps paying
for audio nobody will hear and the connection is held for the duration.
"""

from __future__ import annotations

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_speko import SpekoTTSService

from .mock_gateway import GatewayBehaviour

# A long, slow utterance so the interrupt lands mid-stream.
SLOW = GatewayBehaviour(tts_chunks=40, tts_inter_chunk_delay_s=0.05)


def build_tts(gateway) -> SpekoTTSService:
    """A service pointed at the mock gateway."""
    return SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoTTSService.Settings(voice="v-1"),
    )


@pytest.mark.parametrize("behaviour", [SLOW])
async def test_interruption_stops_audio_and_drops_the_socket(gateway):
    """An InterruptionFrame mid-utterance ends the audio and closes the upstream."""
    tts = build_tts(gateway)

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("A long sentence that takes a while to speak."),
            SleepFrame(0.3),
            InterruptionFrame(),
            SleepFrame(0.4),
        ],
        expected_down_frames=None,
    )

    frames = [type(f).__name__ for f in received_down]
    assert "InterruptionFrame" in frames

    interrupt_at = frames.index("InterruptionFrame")
    audio_before = [f for f in received_down[:interrupt_at] if isinstance(f, TTSAudioRawFrame)]
    audio_after = [f for f in received_down[interrupt_at:] if isinstance(f, TTSAudioRawFrame)]

    assert audio_before, "expected audio to have started before the interrupt"
    assert not audio_after, "no audio from the interrupted utterance may survive the interrupt"

    # The mock would have sent 40 chunks if it had been left alone. The
    # upstream socket was dropped, not drained, so it stopped early and the
    # server saw the abort.
    assert gateway.record.synthesize_chunks_sent < 40
    assert gateway.record.synthesize_aborted is True
    # Cutting the response short must not be reported as a provider failure.
    assert not [f for f in received_up if isinstance(f, ErrorFrame)]


@pytest.mark.parametrize(
    "behaviour",
    # No audio at all before the interrupt lands, which is the case most likely
    # to be misread as a dead upstream.
    [GatewayBehaviour(tts_chunks=40, tts_first_byte_delay_s=0.5, tts_inter_chunk_delay_s=0.05)],
)
async def test_barge_in_before_any_audio_is_not_reported_as_a_failure(gateway):
    """A cut-short utterance must not fail over to a healthy backup.

    From inside `run_tts` a barge-in looks exactly like a dead upstream - the
    socket closes and no audio arrives. An `ErrorFrame` here would make
    `ServiceSwitcherStrategyFailover` switch providers every time the user
    interrupts, which is a worse bug than the one the deadline fixes.

    On this path Pipecat cancels the process task, so the generator never
    reaches its error branch; the service also carries an interrupted flag for
    the path where the base class resets the queue instead of cancelling. This
    test pins the outcome, not the mechanism.
    """
    tts = SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        first_byte_timeout_s=3.0,
        settings=SpekoTTSService.Settings(voice="v-1"),
    )

    received_down, received_up = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("Interrupted before the first byte."),
            SleepFrame(0.2),
            InterruptionFrame(),
            SleepFrame(0.4),
        ],
        expected_down_frames=None,
    )

    assert not [f for f in received_up if isinstance(f, ErrorFrame)]
    assert not [f for f in received_down if isinstance(f, TTSAudioRawFrame)]


@pytest.mark.parametrize("behaviour", [SLOW])
async def test_service_still_works_after_an_interruption(gateway):
    """The next utterance synthesizes normally once the barge-in is handled."""
    tts = build_tts(gateway)

    received_down, _ = await run_test(
        tts,
        frames_to_send=[
            TTSSpeakFrame("First, interrupted."),
            SleepFrame(0.2),
            InterruptionFrame(),
            SleepFrame(0.2),
            TTSSpeakFrame("Second, spoken."),
            SleepFrame(0.5),
        ],
        expected_down_frames=None,
    )

    frames = [type(f).__name__ for f in received_down]
    after_interrupt = frames[frames.index("InterruptionFrame") :]
    assert "TTSStartedFrame" in after_interrupt
    assert "TTSAudioRawFrame" in after_interrupt
    assert len(gateway.record.synthesize_bodies) == 2
