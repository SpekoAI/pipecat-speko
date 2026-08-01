#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""A complete Pipecat voice agent with all three stages routed by Speko.

Install ``pipecat-speko[examples]`` before running this module. Daily remains a
separate opt-in dependency and is imported only when that transport is used.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipecat.runner.types import RunnerArguments
    from pipecat.transports.base_transport import BaseTransport

SYSTEM = (
    "You are a helpful assistant in a voice conversation. Your responses will be "
    "spoken aloud, so avoid emoji, bullet points, or other formatting that cannot "
    "be spoken. Respond in a creative, helpful and brief way."
)


def daily_params():
    """Return Daily parameters without making Daily a WebRTC dependency."""
    from pipecat.transports.daily.transport import DailyParams

    return DailyParams(audio_in_enabled=True, audio_out_enabled=True)


def webrtc_params():
    """Return WebRTC parameters without importing runner extras at module import."""
    from pipecat.transports.base_transport import TransportParams

    return TransportParams(audio_in_enabled=True, audio_out_enabled=True)


transport_params = {
    "daily": daily_params,
    "webrtc": webrtc_params,
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    """Wire the pipeline and run it."""
    from dotenv import load_dotenv
    from loguru import logger
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.frames.frames import LLMRunFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineParams, PipelineWorker
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.workers.runner import WorkerRunner

    from pipecat_speko import SpekoLLMService, SpekoSTTService, SpekoTTSService

    load_dotenv(override=True)
    logger.info("Starting bot")

    api_key = os.environ["SPEKO_API_KEY"]

    # No routing headers are needed: the API key carries the policy configured
    # in the Speko console.
    stt = SpekoSTTService(api_key=api_key)

    tts = SpekoTTSService(
        api_key=api_key,
        settings=SpekoTTSService.Settings(voice=os.environ.get("SPEKO_VOICE")),
        # Fail a provider that accepts a request and never produces audio.
        first_byte_timeout_s=1.5,
    )

    llm = SpekoLLMService(
        api_key=api_key,
        settings=SpekoLLMService.Settings(model="auto", system_instruction=SYSTEM),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Client connected")
        context.add_message(
            {"role": "developer", "content": "Please introduce yourself to the user."}
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await worker.cancel()

    @tts.event_handler("on_connection_error")
    async def on_tts_error(service: SpekoTTSService, error: str):
        logger.error(f"text-to-speech error on {service.route}: {error}")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments) -> None:
    """Entry point used by the Pipecat runner."""
    from pipecat.runner.utils import create_transport

    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


def main() -> None:
    """Start Pipecat's runner with this module registered as its bot."""
    from pipecat.runner.run import main as runner_main

    # Pipecat discovers ``bot`` on the executed ``__main__`` module. A generated
    # console-script wrapper has no such symbol, so expose it before the runner
    # configures routes. ``python -m`` and the source wrapper already have it.
    setattr(sys.modules["__main__"], "bot", bot)
    runner_main()


if __name__ == "__main__":
    main()
