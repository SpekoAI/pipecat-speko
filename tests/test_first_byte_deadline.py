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

import time

import pytest
from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame, TTSSpeakFrame
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_speko import SpekoTTSService

from .mock_gateway import GatewayBehaviour


def build_tts(gateway, **kwargs) -> SpekoTTSService:
    """A service pointed at the mock gateway, with a tight deadline."""
    return SpekoTTSService(
        api_key="sk-test",
        base_url=gateway.base_url,
        first_byte_timeout_s=0.4,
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


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(tts_first_byte_delay_s=0.15)])
async def test_slow_but_alive_upstream_is_not_failed(gateway):
    """A first byte inside the budget streams normally. No false positives."""
    tts = build_tts(gateway)

    received_down, received_up = await run_test(
        tts, frames_to_send=[TTSSpeakFrame("Say something.")], expected_down_frames=None
    )

    assert not [f for f in received_up if isinstance(f, ErrorFrame)]
    assert [f for f in received_down if isinstance(f, TTSAudioRawFrame)]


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


def test_deadline_must_be_positive():
    """A zero or negative deadline is a configuration error, caught at build."""
    with pytest.raises(ValueError):
        SpekoTTSService(api_key="sk-test", first_byte_timeout_s=0)
