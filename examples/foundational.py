#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""A voice agent whose speech-to-text and text-to-speech route through Speko.

This is Pipecat's own `examples/getting-started/06-voice-agent.py` with two
imports and two constructors changed. The `Pipeline([...])` list is
byte-identical to the upstream one.

The LLM is stock `OpenAILLMService`, deliberately. Speko routes the SPEECH
stages: one key instead of one per vendor, model selection per language, and
failover before the first audio byte. Bring whatever LLM you already run.

(`SpekoLLMService` exists in this package but is experimental and unsupported:
it speaks the OpenAI chat-completions format, which the Speko gateway does not
serve. Constructing it against the default base URL raises. It is not used
here, so this example runs end to end.)

This file imports more than the `pipecat-speko` runtime: a VAD, a WebRTC
transport, an LLM and Pipecat's dev runner. Those are the `examples` extra, and
they are not dependencies of the library.

Run it::

    pip install "pipecat-speko[examples]"
    export SPEKO_API_KEY=...
    export OPENAI_API_KEY=...
    python examples/foundational.py --transport webrtc

Then open the URL it prints. `--transport daily` needs one more package,
`pip install "pipecat-ai[daily]"`, and is imported only if you ask for it.

Tested with Pipecat 1.6.0.
"""

import os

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
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_speko import SpekoPolicy, SpekoSTTService, SpekoTTSService

load_dotenv(override=True)

SYSTEM = (
    "You are a helpful assistant in a voice conversation. Your responses will be "
    "spoken aloud, so avoid emoji, bullet points, or other formatting that cannot "
    "be spoken. Respond in a creative, helpful and brief way."
)


def daily_params():
    """Daily transport parameters.

    `daily-python` is imported here rather than at module scope, so running
    `--transport webrtc` does not require a package that path never touches.
    `create_transport` only calls the factory for the transport you asked for.
    """
    from pipecat.transports.daily.transport import DailyParams

    return DailyParams(audio_in_enabled=True, audio_out_enabled=True)


transport_params = {
    "daily": daily_params,
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Wire the pipeline and run it."""
    logger.info("Starting bot")

    api_key = os.environ["SPEKO_API_KEY"]

    # One policy for the whole turn. Each service sends only the part of it
    # that applies to its own stage, so a text-to-speech pin never travels on a
    # transcription request.
    policy = SpekoPolicy(language="en", optimize_for="latency")

    stt = SpekoSTTService(api_key=api_key, policy=policy)

    tts = SpekoTTSService(
        api_key=api_key,
        policy=policy,
        settings=SpekoTTSService.Settings(voice=os.environ.get("SPEKO_VOICE")),
        # A provider that accepts the request and then returns nothing is
        # failed here instead of hanging the pipeline. See the README section
        # "The zero-audio gap".
        first_byte_timeout_s=1.5,
    )

    # Stock Pipecat. Speko routes speech in and speech out; the reasoning leg
    # is whatever you already use.
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], model="gpt-4o-mini")

    # The system prompt moved here from the LLM constructor: stock
    # OpenAILLMService takes it on the context, not as a setting.
    context = LLMContext([{"role": "system", "content": SYSTEM}])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            stt,
            user_aggregator,  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            assistant_aggregator,  # Assistant spoken responses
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
        # `service.route` reports which upstream was serving when it broke.
        logger.error(f"text-to-speech error on {service.route}: {error}")

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Entry point used by the Pipecat runner."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
