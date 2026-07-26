#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Chat completions: frame order, tool calls, and the first-token deadline."""

from __future__ import annotations

import pytest
from pipecat.frames.frames import (
    ErrorFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

from pipecat_speko import SpekoLLMService, SpekoPolicy

from .mock_gateway import GatewayBehaviour


def build_llm(gateway, **kwargs) -> SpekoLLMService:
    """A service pointed at the mock gateway."""
    return SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=SpekoPolicy(language="en", llm=["mockai"]),
        settings=SpekoLLMService.Settings(model="auto"),
        **kwargs,
    )


def context_frame() -> LLMContextFrame:
    """One user turn."""
    context = LLMContext(messages=[{"role": "user", "content": "Say hello."}])
    return LLMContextFrame(context)


async def test_frame_order_is_start_tokens_end(gateway):
    """The mandated sequence, in order, once per context frame."""
    received_down, _ = await run_test(
        build_llm(gateway),
        frames_to_send=[context_frame()],
        expected_down_frames=[
            # Broadcast by LLMService at start, before any turn.
            LLMServiceMetadataFrame,
            LLMFullResponseStartFrame,
            LLMTextFrame,
            LLMTextFrame,
            LLMFullResponseEndFrame,
        ],
    )

    assert "".join(f.text for f in received_down if isinstance(f, LLMTextFrame)) == "Hello there"


async def test_sends_policy_beside_the_openai_fields(gateway):
    """The body is valid chat-completions, plus Speko routing."""
    await run_test(build_llm(gateway), frames_to_send=[context_frame()], expected_down_frames=None)

    body = gateway.record.chat_bodies[0]
    assert body["model"] == "auto"
    assert body["stream"] is True
    assert body["messages"][-1]["content"] == "Say hello."
    assert body["intent"] == {"language": "en", "region": "global"}
    assert body["constraints"] == {"allowedProviders": {"llm": ["mockai"]}}
    # The openai NOT_GIVEN sentinel must never reach the wire.
    assert "tools" not in body
    assert "tool_choice" not in body


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_call={"id": "call_1", "name": "get_weather", "arguments": '{"city":"SF"}'}
        )
    ],
)
async def test_tool_calls_are_reassembled_and_dispatched(gateway):
    """Streamed tool-call fragments become one registered function call."""
    llm = build_llm(gateway)
    seen: dict[str, object] = {}

    async def handler(params):
        seen["name"] = params.function_name
        seen["arguments"] = params.arguments
        await params.result_callback({"temp": 62})

    llm.register_function("get_weather", handler)

    await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )

    assert seen["name"] == "get_weather"
    assert seen["arguments"] == {"city": "SF"}


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_first_token_delay_s=2.0)])
async def test_first_token_deadline_surfaces_an_error(gateway):
    """A completion that streams nothing is an error, not a stalled turn."""
    llm = build_llm(gateway, first_token_timeout_s=0.3)

    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.6)], expected_down_frames=None
    )

    errors = [f for f in received_up if isinstance(f, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "no token within 0.3s" in errors[0].error
    assert errors[0].fatal is False
    # The turn still closes, so the assistant aggregator is not left open.
    assert any(isinstance(f, LLMFullResponseEndFrame) for f in received_down)


def test_default_base_url_refuses_to_construct():
    """The Speko gateway does not serve /v1/chat/completions, so say so at
    construction rather than on the first inference.

    This service speaks the OpenAI chat-completions wire format. The gateway's
    LLM route is POST /v1/complete; every `chat/completions` string in the
    platform is Speko calling out to a vendor, not a surface it exposes. A
    public class that builds cleanly and then 404s on the first turn reads as a
    defect, so the constructor refuses the one endpoint it cannot serve.

    Guarding the DEFAULT specifically: every other base_url is a caller
    pointing at their own OpenAI-compatible endpoint, which is supported and is
    what every other test in this file does.
    """
    with pytest.raises(NotImplementedError) as excinfo:
        SpekoLLMService(api_key="sk_live_test")

    message = str(excinfo.value)
    # The error has to name the missing surface and the working alternative, or
    # it just tells the caller "no".
    assert "/v1/chat/completions" in message
    assert "/v1/complete" in message
    assert "base_url" in message


def test_explicit_base_url_still_constructs():
    """The guard must not break the supported path: a caller's own
    OpenAI-compatible endpoint.
    """
    llm = SpekoLLMService(api_key="sk_live_test", base_url="http://127.0.0.1:9/v1-compatible")
    assert llm is not None
