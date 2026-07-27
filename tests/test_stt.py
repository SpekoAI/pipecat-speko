#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Streaming transcription over the gateway websocket."""

from __future__ import annotations

import pytest
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language

from pipecat_speko import SpekoPolicy, SpekoSTTService

from .mock_gateway import GatewayBehaviour

PCM = b"\x01\x02" * 160  # 10ms of 16 kHz mono s16le

TRANSCRIPTS = GatewayBehaviour(
    stt_transcripts=[
        {"text": "hola", "isFinal": False, "confidence": 0.91},
        {"text": "hola mundo", "isFinal": True, "confidence": 0.94},
    ]
)


def build_stt(gateway, **kwargs) -> SpekoSTTService:
    """A service pointed at the mock gateway."""
    return SpekoSTTService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=SpekoPolicy(language="es-MX", stt=["mockgram"], tts=["mockesia"]),
        sample_rate=16000,
        **kwargs,
    )


def audio_frame() -> InputAudioRawFrame:
    """One raw audio frame the STT base class will forward to `run_stt`."""
    return InputAudioRawFrame(audio=PCM, sample_rate=16000, num_channels=1)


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
    assert config["sampleRate"] == 16000
    assert config["contentType"] == "audio/wav"
    assert config["interimResults"] is True
    # Only the speech-to-text allowlist travels on a transcription session.
    assert config["constraints"] == {"allowedProviders": {"stt": ["mockgram"]}}

    # One 44-byte WAV header, then the PCM payloads.
    assert gateway.record.stt_audio_bytes == 44 + 2 * len(PCM)
    assert gateway.record.stt_client_frames[0] == "config"
    assert "end" in gateway.record.stt_client_frames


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
    warnings: list[str] = []
    sink = logger.add(lambda message: warnings.append(message), level="WARNING")
    try:
        stt = build_stt(gateway, settings=SpekoSTTService.Settings(model="nova-3"))
        await run_test(
            stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None
        )
    finally:
        logger.remove(sink)

    config = gateway.record.stt_configs[0]
    assert "model" not in config
    assert "model" not in config.get("sttOptions", {})
    assert any("nova-3" in w and "ignored" in w for w in warnings), warnings


@pytest.mark.parametrize("behaviour", [TRANSCRIPTS])
async def test_reports_the_selected_provider(gateway):
    """The `ready` frame's provider is exposed for logs and attribution."""
    stt = build_stt(gateway)
    await run_test(stt, frames_to_send=[audio_frame(), SleepFrame(0.4)], expected_down_frames=None)
    assert stt.provider == "mockgram"
