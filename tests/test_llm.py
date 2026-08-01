#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Chat completions: frame order, tool calls, and the first-token deadline."""

from __future__ import annotations

import asyncio
import copy
import time

import aiohttp
import pytest
from aiohttp import web
from pipecat.frames.frames import (
    ErrorFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    MetricsFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.tests.utils import SleepFrame, run_test

import pipecat_speko.llm as llm_module
from pipecat_speko import SilentLLMError, SpekoLLMService, SpekoPolicy
from pipecat_speko.common import RouteInfo

from .mock_gateway import GatewayBehaviour


def build_llm(gateway, **kwargs) -> SpekoLLMService:
    """A service pointed at the mock gateway."""
    return SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        policy=SpekoPolicy(language="en", allow=["mockai"]),
        settings=SpekoLLMService.Settings(model="auto"),
        **kwargs,
    )


def context_frame() -> LLMContextFrame:
    """One user turn."""
    context = LLMContext(messages=[{"role": "user", "content": "Say hello."}])
    return LLMContextFrame(context)


def ttfb_measurements(frames) -> list[TTFBMetricsData]:
    """Return actual TTFB samples from a test pipeline's downstream frames."""
    return [
        datum
        for frame in frames
        if isinstance(frame, MetricsFrame)
        for datum in frame.data
        if isinstance(datum, TTFBMetricsData)
    ]


def fragmented_tool_argument_events(
    *, call_count: int, argument_bytes_per_call: int, chunk_bytes: int = 16 * 1024
) -> list[dict[str, object]]:
    """Build small SSE events whose accumulated tool arguments hit limits."""
    events: list[dict[str, object]] = []
    for index in range(call_count):
        remaining = argument_bytes_per_call
        first = True
        while remaining:
            size = min(chunk_bytes, remaining)
            function: dict[str, object] = {"arguments": "x" * size}
            call: dict[str, object] = {"index": index, "function": function}
            if first:
                call["id"] = f"call_{index}"
                function["name"] = f"tool_{index}"
                first = False
            events.append({"choices": [{"delta": {"tool_calls": [call]}}]})
            remaining -= size
    return events


class _CancellationRaceResponse:
    """Minimal response won concurrently with cancellation."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _CancellationRaceSession:
    """Request awaitable that returns its response while cancellation lands."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()
        self.response = _CancellationRaceResponse()
        self.raise_for_status = False

    @staticmethod
    def json_serialize(value):
        _ = value
        return "{}"

    def post(self, *args, **kwargs):
        _ = args, kwargs
        capture = kwargs["raise_for_status"]

        async def acquire():
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # Model the aiohttp race: the connector slot was acquired just
                # as the parent was canceled, so the child owns a response.
                try:
                    await capture(self.response)
                    return self.response
                finally:
                    self.finished.set()

        return acquire()


class _LateCaptureSession:
    """Acquisition that suppresses cancellation, then captures a response late."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.response = _CancellationRaceResponse()
        self.raise_for_status = False

    @staticmethod
    def json_serialize(value):
        _ = value
        return "{}"

    def post(self, *args, **kwargs):
        _ = args
        capture = kwargs["raise_for_status"]

        async def acquire():
            self.started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                await self.release.wait()
                try:
                    await capture(self.response)
                finally:
                    self.finished.set()

        return acquire()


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


async def test_sends_routing_as_headers_not_openai_body_fields(gateway):
    """The body stays standard chat-completions and routing uses headers."""
    await run_test(build_llm(gateway), frames_to_send=[context_frame()], expected_down_frames=None)

    body = gateway.record.chat_bodies[0]
    assert body["model"] == "auto"
    assert body["stream"] is True
    assert body["messages"][-1]["content"] == "Say hello."
    assert "intent" not in body
    assert "constraints" not in body
    headers = gateway.record.chat_headers[0]
    assert headers["X-Speko-Language"] == "en"
    assert headers["X-Speko-Allow"] == "mockai"
    # The openai NOT_GIVEN sentinel must never reach the wire.
    assert "tools" not in body
    assert "tool_choice" not in body


async def test_auto_routing_converts_developer_role_without_mutating_context(gateway):
    """Auto routing uses the role common denominator across candidate providers."""
    context = LLMContext(
        messages=[
            {"role": "developer", "content": "Keep answers short."},
            {"role": "user", "content": "Say hello."},
        ]
    )
    original_messages = copy.deepcopy(context.messages)

    await run_test(
        build_llm(gateway),
        frames_to_send=[LLMContextFrame(context)],
        expected_down_frames=None,
    )

    assert [message["role"] for message in gateway.record.chat_bodies[0]["messages"]] == [
        "user",
        "user",
    ]
    assert context.messages == original_messages


@pytest.mark.parametrize(
    ("model", "expected_role"),
    [
        ("auto", "user"),
        ("speko/auto", "user"),
        ("together:meta-llama/Llama-3.3-70B", "user"),
        ("togetherai:meta-llama/Llama-3.3-70B", "user"),
        ("cerebras:gemma-3-27b-it", "user"),
        ("openrouter:google/gemini-2.5-flash", "user"),
        ("openai/gpt-4.1", "user"),
        ("gpt-4.1", "user"),
        ("openai:gpt-4.1", "developer"),
        ("OPENAI:GPT-4.1", "developer"),
    ],
)
async def test_developer_role_uses_capability_safe_model_default(gateway, model, expected_role):
    """Only an explicit Speko OpenAI provider pin retains developer role."""
    context = LLMContext(
        messages=[{"role": "developer", "content": "Keep answers short."}]
    )
    original_messages = copy.deepcopy(context.messages)
    llm = SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(model=model),
    )

    body = llm.build_completion_params(context)

    assert body["messages"][0]["role"] == expected_role
    assert context.messages == original_messages


@pytest.mark.parametrize("overlay_field", ["extra_body", "extra"])
@pytest.mark.parametrize(
    ("settings_model", "wire_model", "expected_role"),
    [
        ("openai:gpt-4.1", "auto", "user"),
        ("openai:gpt-4.1", "speko/auto", "user"),
        ("openai:gpt-4.1", "together:meta-llama/Llama-3.3-70B", "user"),
        ("openai:gpt-4.1", "cerebras:gemma-3-27b-it", "user"),
        ("openai:gpt-4.1", "openrouter:google/gemini-2.5-flash", "user"),
        ("auto", "openai:gpt-4.1", "developer"),
    ],
)
async def test_developer_conversion_follows_final_overlaid_model(
    gateway,
    overlay_field,
    settings_model,
    wire_model,
    expected_role,
):
    """Compatibility follows the body after public Settings overlays."""
    context = LLMContext(
        messages=[
            {"role": "developer", "content": "Keep answers short."},
            {"role": "user", "content": "Say hello."},
        ]
    )
    original_messages = copy.deepcopy(context.messages)
    overlay = {overlay_field: {"model": wire_model}}
    llm = SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(model=settings_model, **overlay),
    )

    await run_test(
        llm,
        frames_to_send=[LLMContextFrame(context)],
        expected_down_frames=None,
    )

    body = gateway.record.chat_bodies[0]
    assert body["model"] == wire_model
    assert body["messages"][0]["role"] == expected_role
    assert context.messages == original_messages


async def test_developer_conversion_cannot_be_bypassed_by_tuple_message_overlay(gateway):
    overlaid_messages = (
        {"role": "developer", "content": "Keep answers short."},
        {"role": "user", "content": "Say hello."},
    )
    original_messages = copy.deepcopy(overlaid_messages)
    llm = SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(
            model="openai:gpt-4.1",
            extra_body={
                "model": "openrouter:google/gemini-2.5-flash",
                "messages": overlaid_messages,
            },
        ),
    )

    body = llm.build_completion_params(LLMContext(messages=[]))

    assert [message["role"] for message in body["messages"]] == ["user", "user"]
    assert overlaid_messages == original_messages


async def test_records_completion_route_headers(gateway):
    llm = build_llm(gateway)
    await run_test(llm, frames_to_send=[context_frame()], expected_down_frames=None)

    assert llm.route is not None
    assert llm.route.route == "mockai/mock-chat"
    assert llm.route.reason == "balanced:score=0.731;lang=en(measured);model-pin=none"
    assert llm.route.failover_count == 0
    assert llm.route.first_byte_ms == 17


@pytest.mark.parametrize(
    ("behaviour", "tool_name"),
    [
        (GatewayBehaviour(llm_chunks=["Hello"], llm_first_token_delay_s=0.02), None),
        (
            GatewayBehaviour(
                llm_refusal_chunks=["Request refused."],
                llm_first_token_delay_s=0.02,
            ),
            None,
        ),
        (
            GatewayBehaviour(
                llm_tool_call={
                    "id": "call_metrics",
                    "name": "metric_tool",
                    "arguments": "{}",
                },
                llm_first_token_delay_s=0.02,
            ),
            "metric_tool",
        ),
    ],
)
async def test_ttfb_reports_once_for_first_usable_model_output(
    gateway, behaviour, tool_name
):
    """Text, refusal, and valid tool output each produce one TTFB sample."""
    _ = behaviour
    llm = build_llm(gateway)
    if tool_name is not None:

        async def handler(params):
            await params.result_callback({"ok": True})

        llm.register_function(tool_name, handler)

    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.1)],
        expected_down_frames=None,
        pipeline_params=PipelineParams(
            enable_metrics=True,
            send_initial_empty_metrics=False,
        ),
    )

    measurements = ttfb_measurements(received_down)
    assert len(measurements) == 1
    assert measurements[0].value > 0
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(llm_empty_body=True),
        GatewayBehaviour(llm_metadata_only=True),
        GatewayBehaviour(llm_status=502),
        GatewayBehaviour(
            llm_sse_events=[
                {
                    "choices": [
                        {
                            "delta": {"content": "must not count"},
                            "finish_reason": "error",
                        }
                    ]
                }
            ]
        ),
    ],
)
async def test_ttfb_is_not_reported_without_usable_model_output(gateway):
    """Empty, metadata-only, HTTP-error, and terminal-error attempts do not count."""
    received_down, received_up = await run_test(
        build_llm(gateway),
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
        pipeline_params=PipelineParams(
            enable_metrics=True,
            send_initial_empty_metrics=False,
        ),
    )

    assert ttfb_measurements(received_down) == []
    assert any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    ("behaviour", "expected_error"),
    [
        (
            GatewayBehaviour(
                llm_tool_call={
                    "id": "call_bad_name",
                    "name": "bad name!",
                    "arguments": "{}",
                }
            ),
            "invalid function name",
        ),
        (
            GatewayBehaviour(
                llm_tool_call={
                    "id": "call_bad_json",
                    "name": "get_weather",
                    "arguments": "{",
                }
            ),
            "invalid JSON arguments",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_late_error",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {
                        "error": {
                            "code": "provider_error",
                            "message": "failed after tool output",
                        }
                    },
                ]
            ),
            "error event",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_without_done",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ],
                llm_omit_done=True,
            ),
            "required [DONE] marker",
        ),
    ],
)
async def test_tool_ttfb_requires_a_clean_dispatchable_stream(
    gateway, behaviour, expected_error
):
    """Invalid, late-error, and truncated tool streams never report TTFB."""
    _ = behaviour
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
        pipeline_params=PipelineParams(
            enable_metrics=True,
            send_initial_empty_metrics=False,
        ),
    )

    assert called is False
    assert ttfb_measurements(received_down) == []
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert expected_error in errors[0].error


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_call={
                "id": "call_valid_metrics",
                "name": "get_weather",
                "arguments": '{"city":"SF"}',
            },
            llm_first_token_delay_s=0.02,
        )
    ],
)
async def test_valid_tool_only_stream_reports_ttfb_after_dispatch(gateway, behaviour):
    """A clean, dispatchable tool-only stream reports its first-fragment TTFB."""
    _ = behaviour
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function("get_weather", handler)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
        pipeline_params=PipelineParams(
            enable_metrics=True,
            send_initial_empty_metrics=False,
        ),
    )

    assert called is True
    measurements = ttfb_measurements(received_down)
    assert len(measurements) == 1
    assert measurements[0].value > 0
    tool_started_index = next(
        index
        for index, frame in enumerate(received_down)
        if isinstance(frame, FunctionCallsStartedFrame)
    )
    ttfb_index = next(
        index
        for index, frame in enumerate(received_down)
        if isinstance(frame, MetricsFrame)
        and any(isinstance(datum, TTFBMetricsData) for datum in frame.data)
    )
    assert tool_started_index < ttfb_index
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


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


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_call={
                "id": "call_slow",
                "name": "slow_tool",
                "arguments": "{}",
            }
        )
    ],
)
async def test_post_done_tool_handler_is_outside_upstream_completion_budget(gateway):
    """A slow local tool cannot be mislabeled as an upstream completion timeout."""
    llm = build_llm(gateway, completion_timeout_s=0.1)
    called = False

    async def handler(params):
        nonlocal called
        await asyncio.sleep(0.2)
        called = True
        await params.result_callback({"ok": True})

    llm.register_function("slow_tool", handler)
    _, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )

    assert called is True
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "I will check. ",
                                "refusal": "Limited result. ",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_same_event",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city":"SF"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            ]
        )
    ],
)
async def test_same_event_text_refusal_and_tool_are_all_retained(gateway):
    """Co-occurring delta fields are independent, not mutually exclusive."""
    llm = build_llm(gateway)
    called: list[dict[str, object]] = []

    async def handler(params):
        called.append(dict(params.arguments))
        await params.result_callback({"temp": 62})

    llm.register_function("get_weather", handler)
    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    assert [
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ] == ["I will check. ", "Limited result. "]
    assert called == [{"city": "SF"}]
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    ("behaviour", "expected_text"),
    [
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {"choices": [{"delta": {"content": "must not escape"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_must_not_run",
                                            "function": {
                                                "name": "dangerous_action",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {
                        "error": {
                            "type": "upstream_error",
                            "code": 502,
                            "message": "provider failed after output",
                        }
                    },
                ]
            ),
            "must not escape",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "error": {
                            "code": "provider_error",
                            "message": "same-event failure",
                        },
                        "choices": [
                            {
                                "delta": {
                                    "content": "must not escape",
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_must_not_run",
                                            "function": {
                                                "name": "dangerous_action",
                                                "arguments": "{}",
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                ]
            ),
            "",
        ),
    ],
)
async def test_top_level_sse_error_blocks_tools_without_retracting_prior_text(
    gateway, expected_text
):
    """Late errors preserve streamed text but cannot dispatch buffered tools."""
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)
    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == expected_text
    assert called is False
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "error event" in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {
                    "error": None,
                    "choices": [{"delta": {"content": "valid despite null error"}}],
                }
            ]
        )
    ],
)
async def test_null_sse_error_field_is_not_a_failure(gateway):
    received_down, received_up = await run_test(
        build_llm(gateway), frames_to_send=[context_frame()], expected_down_frames=None
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "valid despite null error"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_calls=[
                {
                    "index": 0,
                    "id": "call_duplicate",
                    "name": "get_weather",
                    "arguments": '{"city":"SF"}',
                },
                {
                    "index": 1,
                    "id": "call_duplicate",
                    "name": "get_time",
                    "arguments": '{"city":"SF"}',
                },
            ]
        )
    ],
)
async def test_duplicate_explicit_tool_ids_reject_every_call_atomically(gateway):
    """Correlation IDs must be unique before any registered function is run."""
    llm = build_llm(gateway)
    called: list[str] = []

    async def handler(params):
        called.append(params.function_name)
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "duplicate tool-call id 'call_duplicate'" in errors[0].error
    assert errors[0].fatal is False
    assert called == []


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_calls=[
                {
                    "index": 0,
                    "id": "call_first",
                    "name": "get_weather",
                    "arguments": "{",
                },
                {
                    "index": 0,
                    "id": "call_second",
                    "arguments": '"city":"SF"}',
                },
            ],
            llm_tool_calls_separate_events=True,
        )
    ],
)
async def test_conflicting_explicit_id_for_one_tool_index_is_rejected(gateway):
    """One indexed call cannot change correlation identity between chunks."""
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "conflicting ids for index 0" in errors[0].error
    assert errors[0].fatal is False
    assert called is False


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_calls=[
                {"index": 0, "name": "get_weather", "arguments": '{"city":"SF"}'},
                {"index": 1, "name": "get_time", "arguments": '{"city":"SF"}'},
            ]
        )
    ],
)
async def test_missing_tool_call_ids_are_unique_and_correlate_frames(gateway):
    """Each malformed upstream call still gets a distinct Pipecat correlation key."""
    llm = build_llm(gateway)
    seen: list[tuple[str, str]] = []

    async def handler(params):
        seen.append((params.function_name, params.tool_call_id))
        await params.result_callback({"temp": 62})

    llm.register_function(None, handler)

    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )

    assert {name for name, _ in seen} == {"get_weather", "get_time"}
    tool_call_ids = {tool_call_id for _, tool_call_id in seen}
    assert len(tool_call_ids) == 2
    assert all(tool_call_id.startswith("call_speko_") for tool_call_id in tool_call_ids)
    correlated_ids = {
        frame.tool_call_id
        for frame in [*received_down, *received_up]
        if isinstance(frame, (FunctionCallInProgressFrame, FunctionCallResultFrame))
    }
    assert correlated_ids == tool_call_ids


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {"index": 0, "id": "call_1", "arguments": '{"city":"SF"}'}
                ]
            ),
            "has no function name",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {"index": 0, "id": "call_1", "name": "get_weather", "arguments": "{"}
                ]
            ),
            "has invalid JSON arguments",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {"index": 0, "id": "call_1", "name": "get_weather", "arguments": "[]"}
                ]
            ),
            "arguments are not an object",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {
                        "index": 0,
                        "id": "call_valid",
                        "name": "get_weather",
                        "arguments": '{"city":"SF"}',
                    },
                    {
                        "index": 1,
                        "id": "call_bad_name",
                        "name": "bad name!",
                        "arguments": "{}",
                    },
                ]
            ),
            "has invalid function name 'bad name!'",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {
                        "index": 0,
                        "id": "call_valid",
                        "name": "get_weather",
                        "arguments": '{"city":"SF"}',
                    },
                    {
                        "index": 1,
                        "id": "call_bad_arguments",
                        "name": "dangerous_action",
                        "arguments": 123,
                    },
                ]
            ),
            "non-string arguments for index 1",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {
                        "index": 0,
                        "id": "call_valid",
                        "name": "get_weather",
                        "arguments": '{"city":"SF"}',
                    },
                    {
                        "index": 1,
                        "id": "call_non_finite",
                        "name": "dangerous_action",
                        "arguments": '{"amount":NaN}',
                    },
                ]
            ),
            "has invalid JSON arguments",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {
                        "index": 0,
                        "id": "call_overflow",
                        "name": "dangerous_action",
                        "arguments": '{"amount":1e999}',
                    }
                ]
            ),
            "has invalid JSON arguments",
        ),
    ],
)
async def test_undispatchable_tool_output_fails_recoverably(gateway, message):
    """A tool fragment cannot turn into a silent successful completion at EOF."""
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"temp": 62})

    llm.register_function(None, handler)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert message in errors[0].error
    assert errors[0].fatal is False
    assert called is False


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {
                        "index": index,
                        "id": f"call_{index}",
                        "name": f"tool_{index}",
                        "arguments": "{}",
                    }
                    for index in range(33)
                ]
            ),
            "index 32 exceeds maximum 31",
        ),
        (
            GatewayBehaviour(
                llm_tool_call={
                    "index": 0,
                    "id": "call_name_limit",
                    "name": "n" * 65,
                    "arguments": "{}",
                }
            ),
            "function name for index 0 exceeds 64 bytes",
        ),
        (
            GatewayBehaviour(
                llm_tool_call={
                    "index": 0,
                    "id": "i" * 257,
                    "name": "tool",
                    "arguments": "{}",
                }
            ),
            "id for index 0 exceeds 256 bytes",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=fragmented_tool_argument_events(
                    call_count=1, argument_bytes_per_call=64 * 1024 + 1
                )
            ),
            "arguments for index 0 exceed 65536 bytes",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=fragmented_tool_argument_events(
                    call_count=5, argument_bytes_per_call=60 * 1024
                )
            ),
            "exceeded 262144 aggregate bytes",
        ),
    ],
)
async def test_tool_material_limits_fail_atomically(gateway, message):
    """Hostile tool output is rejected while still bounded and undispatched."""
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )

    assert called is False
    assert not any(isinstance(frame, LLMTextFrame) for frame in received_down)
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert message in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize(
    ("behaviour", "message"),
    [
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {"name": "get_weather", "arguments": '{"city":"SF"}'},
                    {"name": "get_time", "arguments": '{"city":"SF"}'},
                ]
            ),
            "multiple calls require distinct indices",
        ),
        (
            GatewayBehaviour(
                llm_tool_calls=[
                    {"name": "get_weather", "arguments": '{"city":"SF"}'},
                    {"name": "get_time", "arguments": '{"city":"SF"}'},
                ],
                llm_tool_calls_separate_events=True,
            ),
            "repeated unindexed call start",
        ),
    ],
)
async def test_multiple_tool_calls_without_indices_are_rejected(gateway, message):
    """Two unindexed calls must not be merged into one slot zero."""
    llm = build_llm(gateway)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert message in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_tool_calls=[
                {"name": "get_weather", "arguments": "{"},
                {"arguments": '"city":"SF"}'},
            ],
            llm_tool_calls_separate_events=True,
        )
    ],
)
async def test_unindexed_argument_fragments_for_one_call_are_reassembled(gateway):
    """Reject ambiguous starts without breaking continuation fragments."""
    llm = build_llm(gateway)
    seen: dict[str, object] = {}

    async def handler(params):
        seen["arguments"] = params.arguments
        await params.result_callback({"temp": 62})

    llm.register_function("get_weather", handler)

    await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )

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


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_header_delay_s=1.0)])
async def test_first_token_deadline_includes_response_headers(gateway):
    """A gateway that never returns headers cannot evade the first-output deadline."""
    llm = build_llm(gateway, first_token_timeout_s=0.1)

    started_at = time.monotonic()
    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )
    elapsed = time.monotonic() - started_at

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "no token within 0.1s" in errors[0].error
    assert errors[0].fatal is False
    assert elapsed < 0.7, f"header wait ignored the deadline and took {elapsed:.3f}s"
    assert any(isinstance(frame, LLMFullResponseEndFrame) for frame in received_down)


async def test_cancelled_response_acquisition_closes_a_raced_response(gateway):
    """Cancellation cannot strand a response acquired by the child task."""
    llm = build_llm(gateway, completion_timeout_s=2.0)
    session = _CancellationRaceSession()
    task = asyncio.create_task(
        llm._post_completion(  # noqa: SLF001 - connector ownership boundary
            session,  # type: ignore[arg-type]
            {"model": "auto"},
            None,
            time.monotonic() + 2.0,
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
    llm = build_llm(gateway, completion_timeout_s=0.05)
    session = _LateCaptureSession()

    with pytest.raises(SilentLLMError, match="absolute deadline"):
        await llm._post_completion(  # noqa: SLF001 - response ownership boundary
            session,  # type: ignore[arg-type]
            {"model": "auto"},
            None,
            time.monotonic() + 0.05,
        )

    assert session.started.is_set()
    session.release.set()
    await asyncio.wait_for(session.finished.wait(), timeout=0.2)
    assert session.response.closed is True


async def test_trace_end_work_is_outside_header_receive_budget(gateway):
    """A post-header trace cannot consume the receive clock or exhaust the pool."""
    trace = aiohttp.TraceConfig()
    trace_started = asyncio.Event()
    trace_release = asyncio.Event()
    trace_done = asyncio.Event()
    block_first_request = True

    async def on_request_end(session, trace_config_ctx, params):
        _ = session, trace_config_ctx, params
        nonlocal block_first_request
        if not block_first_request:
            return
        block_first_request = False
        trace_started.set()
        try:
            await trace_release.wait()
        finally:
            trace_done.set()

    trace.on_request_end.append(on_request_end)
    connector = aiohttp.TCPConnector(limit=1)
    async with aiohttp.ClientSession(
        connector=connector,
        trace_configs=[trace],
        timeout=aiohttp.ClientTimeout(total=None),
    ) as session:
        llm = build_llm(gateway, completion_timeout_s=1.0)
        started_at = time.monotonic()
        response = await llm._post_completion(  # noqa: SLF001 - ownership boundary
            session,
            {"model": "auto", "stream": True},
            None,
            time.monotonic() + 1.0,
        )
        elapsed = time.monotonic() - started_at
        assert trace_started.is_set()
        assert elapsed < 0.2
        response.close()
        await asyncio.wait_for(trace_done.wait(), timeout=0.2)
        assert not connector._acquired  # noqa: SLF001 - regression for leaked slot

        second_response = await asyncio.wait_for(
            llm._post_completion(  # noqa: SLF001 - prove one-slot pool is live
                session,
                {"model": "auto", "stream": True},
                None,
                time.monotonic() + 0.5,
            ),
            timeout=0.5,
        )
        second_response.close()
        trace_release.set()

    assert len(gateway.record.chat_bodies) == 2


async def test_completion_redirect_does_not_forward_credentials_or_policy(gateway):
    """LLM requests reject redirects before any sensitive headers can follow."""

    async def redirect(request):
        _ = request
        return web.Response(
            status=307,
            headers={"Location": f"{gateway.base_url}/chat/completions"},
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", redirect)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001
    try:
        llm = SpekoLLMService(
            api_key="sk-must-not-follow",
            base_url=f"http://127.0.0.1:{port}/v1",
            session_id="session-must-not-follow",
            policy=SpekoPolicy(language="en", allow=["mockai"]),
        )
        _, received_up = await run_test(
            llm,
            frames_to_send=[context_frame(), SleepFrame(0.1)],
            expected_down_frames=None,
        )
    finally:
        await runner.cleanup()

    assert gateway.record.chat_bodies == []
    assert gateway.record.chat_headers == []
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "failed (307)" in errors[0].error


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_header_delay_s=1.0)])
async def test_timeout_does_not_join_uncooperative_trace_exception_callback(gateway):
    """Caller trace cleanup cannot extend the service's finite receive budget."""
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
            llm = build_llm(gateway, completion_timeout_s=0.05)
            started_at = time.monotonic()
            with pytest.raises(SilentLLMError, match="absolute deadline"):
                await llm._post_completion(  # noqa: SLF001 - cleanup boundary
                    session,
                    {"model": "auto", "stream": True},
                    None,
                    time.monotonic() + 0.05,
                )
            elapsed = time.monotonic() - started_at

            assert elapsed < 0.3
            await asyncio.wait_for(callback_started.wait(), timeout=0.2)
        finally:
            callback_release.set()
        await asyncio.wait_for(callback_done.wait(), timeout=0.2)


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_metadata_only=True, llm_metadata_hold_s=1.0)],
)
async def test_metadata_only_events_do_not_satisfy_first_token_deadline(gateway):
    """Role and usage metadata are not usable model output."""
    llm = build_llm(gateway, first_token_timeout_s=0.1)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "no token within 0.1s" in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_second_choice_only=True, llm_metadata_hold_s=1.0)],
)
async def test_ignored_second_choice_does_not_satisfy_first_token_deadline(gateway):
    """Deadline detection must inspect exactly the choice the runtime consumes."""
    llm = build_llm(gateway, first_token_timeout_s=0.1)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.3)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "no token within 0.1s" in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[{"choices": [{"delta": {"content": "buffered"}}]}],
            llm_sse_hold_s=1.0,
        )
    ],
)
async def test_post_output_idle_timeout_is_independent_of_first_token_timeout(gateway):
    """A started stream cannot hold the turn forever when first timing is disabled."""
    llm = build_llm(
        gateway,
        first_token_timeout_s=None,
        stream_idle_timeout_s=0.1,
        completion_timeout_s=2.0,
    )
    started_at = time.monotonic()
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started_at

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "buffered"
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "stream stalled for more than 0.1s" in errors[0].error
    assert errors[0].fatal is False
    assert elapsed < 0.7


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [{"delta": {"content": "buffered"}}]},
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [], "usage": {"completion_tokens": 1}},
                {"choices": [{"delta": {"role": "assistant"}}]},
            ],
            llm_sse_event_delay_s=0.04,
        )
    ],
)
async def test_metadata_cannot_extend_post_output_idle_deadline(gateway):
    llm = build_llm(
        gateway, stream_idle_timeout_s=0.1, completion_timeout_s=2.0
    )
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "buffered"
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "stream stalled for more than 0.1s" in errors[0].error


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [{"delta": {"content": "one"}}]},
                {"choices": [{"delta": {"content": "two"}}]},
                {"choices": [{"delta": {"content": "three"}}]},
            ],
            llm_sse_event_delay_s=0.06,
        )
    ],
)
async def test_meaningful_output_resets_sliding_idle_deadline(gateway):
    received_down, received_up = await run_test(
        build_llm(gateway, stream_idle_timeout_s=0.1, completion_timeout_s=2.0),
        frames_to_send=[context_frame()],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "onetwothree"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {
                    "choices": [{"delta": {"content": "ready"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ]
        )
    ],
)
async def test_local_metrics_work_does_not_consume_upstream_liveness_budgets(
    gateway, monkeypatch
):
    """Metrics time is outside both idle and absolute upstream budgets."""
    llm = build_llm(
        gateway, stream_idle_timeout_s=0.1, completion_timeout_s=0.1
    )

    async def delayed_metrics(*args, **kwargs):
        _ = args, kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr(llm, "start_llm_usage_metrics", delayed_metrics)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "ready"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [], "usage": {"prompt_tokens": 1}},
                {"choices": [{"delta": {"content": "ready"}}]},
            ]
        )
    ],
)
async def test_local_metrics_do_not_consume_first_output_budget(gateway, monkeypatch):
    """A metadata callback cannot cause a false first-output timeout."""
    llm = build_llm(
        gateway,
        first_token_timeout_s=0.1,
        stream_idle_timeout_s=0.1,
        completion_timeout_s=0.1,
    )

    async def delayed_metrics(*args, **kwargs):
        _ = args, kwargs
        await asyncio.sleep(0.2)

    monkeypatch.setattr(llm, "start_llm_usage_metrics", delayed_metrics)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "ready"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [{"delta": {"content": str(index)}}]}
                for index in range(10)
            ],
            llm_sse_event_delay_s=0.04,
        )
    ],
)
async def test_absolute_completion_timeout_stops_slow_drip_output(gateway):
    llm = build_llm(
        gateway, stream_idle_timeout_s=0.1, completion_timeout_s=0.14
    )
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.35)],
        expected_down_frames=None,
    )

    text = "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    )
    assert text.startswith("0")
    assert text != "0123456789"
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "completion exceeded the 0.14s absolute deadline" in errors[0].error


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [], "metadata": "x" * (64 * 1024)} for _ in range(5)
            ]
            + [{"choices": [{"delta": {"content": "too late"}}]}]
        )
    ],
)
async def test_completion_budget_includes_sse_decode_and_validation(
    gateway, monkeypatch
):
    """Rapid metadata cannot evade liveness by spending time in local parsing."""
    original_loads = llm_module.json.loads

    def deliberately_costly_loads(payload, *args, **kwargs):
        parsed = original_loads(payload, *args, **kwargs)
        if len(payload) > 64 * 1024:
            time.sleep(0.01)
        return parsed

    monkeypatch.setattr(llm_module.json, "loads", deliberately_costly_loads)
    received_down, received_up = await run_test(
        build_llm(gateway, completion_timeout_s=0.025),
        frames_to_send=[context_frame(), SleepFrame(0.15)],
        expected_down_frames=None,
    )

    assert not any(isinstance(frame, LLMTextFrame) for frame in received_down)
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "completion exceeded the 0.025s absolute deadline" in errors[0].error


async def test_local_text_delivery_does_not_consume_upstream_completion_budget(
    gateway, monkeypatch
):
    """Slow downstream delivery cannot be mislabeled as an upstream timeout."""
    llm = build_llm(gateway, completion_timeout_s=0.1)
    original_push = llm._push_llm_text  # noqa: SLF001

    async def delayed_push(text):
        await asyncio.sleep(0.15)
        await original_push(text)

    monkeypatch.setattr(llm, "_push_llm_text", delayed_push)
    started_at = time.monotonic()
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.4)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started_at

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "Hello there"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)
    assert elapsed >= 0.3


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[{"choices": [{"delta": {"content": "ready"}}]}],
            llm_sse_hold_s=0.35,
        )
    ],
)
async def test_caller_session_total_does_not_count_local_frame_work(
    gateway, monkeypatch
):
    """A session wall timeout cannot undercut plugin receive-only budgets."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=0.1)) as session:
        llm = build_llm(
            gateway,
            aiohttp_session=session,
            stream_idle_timeout_s=0.5,
            completion_timeout_s=2.0,
        )
        original_push = llm._push_llm_text  # noqa: SLF001

        async def delayed_push(text):
            await asyncio.sleep(0.2)
            await original_push(text)

        monkeypatch.setattr(llm, "_push_llm_text", delayed_push)
        received_down, received_up = await run_test(
            llm,
            frames_to_send=[context_frame(), SleepFrame(0.6)],
            expected_down_frames=None,
        )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "ready"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[{"choices": [{"delta": {"content": "live"}}]}],
            llm_sse_hold_s=0.3,
        )
    ],
)
async def test_text_is_emitted_before_clean_done(gateway, monkeypatch):
    """Live text is not delayed by tool-call atomicity or the DONE marker."""
    llm = build_llm(
        gateway,
        first_token_timeout_s=0.1,
        stream_idle_timeout_s=0.5,
        completion_timeout_s=1.0,
    )
    original_push = llm._push_llm_text  # noqa: SLF001
    emitted = asyncio.Event()

    async def observed_push(text):
        await original_push(text)
        emitted.set()

    monkeypatch.setattr(llm, "_push_llm_text", observed_push)
    run_task = asyncio.create_task(
        run_test(llm, frames_to_send=[context_frame()], expected_down_frames=None)
    )
    try:
        await asyncio.wait_for(emitted.wait(), timeout=0.2)
        assert run_task.done() is False
        received_down, received_up = await asyncio.wait_for(run_task, timeout=1.0)
    finally:
        if not run_task.done():
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "live"
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {
                    "choices": [
                        {
                            "delta": {
                                "content": "buffered",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_without_done",
                                        "function": {
                                            "name": "must_not_run",
                                            "arguments": "{}",
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            ],
            llm_omit_done=True,
        )
    ],
)
async def test_eof_after_output_without_done_preserves_text_but_blocks_tools(gateway):
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)
    received_down, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "buffered"
    assert called is False
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "required [DONE] marker" in errors[0].error


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_refusal_chunks=["I cannot", " help with that."])],
)
async def test_refusal_only_stream_is_meaningful_text_output(gateway):
    """OpenAI refusal deltas are assistant output, not a silent-route failure."""
    received_down, received_up = await run_test(
        build_llm(gateway, first_token_timeout_s=0.1),
        frames_to_send=[context_frame()],
        expected_down_frames=None,
    )

    text = "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    )
    assert text == "I cannot help with that."
    response_frames = [
        frame
        for frame in received_down
        if isinstance(
            frame,
            (LLMFullResponseStartFrame, LLMTextFrame, LLMFullResponseEndFrame),
        )
    ]
    assert [type(frame) for frame in response_frames] == [
        LLMFullResponseStartFrame,
        LLMTextFrame,
        LLMTextFrame,
        LLMFullResponseEndFrame,
    ]
    assert not any(isinstance(frame, ErrorFrame) for frame in received_up)


@pytest.mark.parametrize(
    ("behaviour", "expected_text"),
    [
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {"choices": [{"delta": {}, "finish_reason": "content_filter"}]}
                ]
            ),
            "",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {"choices": [{"delta": {"content": "must not escape"}}]},
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_filtered",
                                            "function": {
                                                "name": "dangerous_action",
                                                "arguments": "{}",
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    {"choices": [{"delta": {}, "finish_reason": "content_filter"}]},
                ]
            ),
            "must not escape",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "choices": [
                            {
                                "delta": {"content": "same-event filtered text"},
                                "finish_reason": "content_filter",
                            }
                        ]
                    }
                ]
            ),
            "",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "error": {"code": "content_filter", "message": "blocked"},
                        "choices": [{"delta": {"content": "must not escape"}}],
                    }
                ]
            ),
            "",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "error": {"code": "provider_error", "message": "also failed"},
                        "choices": [
                            {
                                "error": {"code": "provider_error"},
                                "delta": {"content": "must not escape"},
                                "finish_reason": "content_filter",
                            }
                        ],
                    }
                ]
            ),
            "",
        ),
        (
            GatewayBehaviour(
                llm_sse_events=[
                    {
                        "error": {"code": "provider_error", "message": "also failed"},
                        "choices": [
                            {
                                "error": {"type": "content-policy-violation"},
                                "delta": {"content": "must not escape"},
                            }
                        ],
                    }
                ]
            ),
            "",
        ),
    ],
)
async def test_content_filter_is_fatal_and_blocks_tools_without_retracting_text(
    gateway, expected_text
):
    """Safety is fatal; prior text remains, while tools and same-event text do not."""
    llm = build_llm(gateway)
    called = False

    async def handler(params):
        nonlocal called
        called = True
        await params.result_callback({"ok": True})

    llm.register_function(None, handler)
    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == expected_text
    assert called is False
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "safety filter blocked" in errors[0].error
    assert errors[0].fatal is True
    assert any(isinstance(frame, LLMFullResponseEndFrame) for frame in received_down)


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [{"delta": {"content": "must not escape"}}]},
                {
                    "choices": [
                        {
                            "error": {"code": "provider_error", "message": "choice failed"},
                            "delta": {},
                        }
                    ]
                },
            ]
        ),
        GatewayBehaviour(
            llm_sse_events=[
                {"choices": [{"delta": {"content": "must not escape"}}]},
                {"choices": [{"delta": {}, "finish_reason": "error"}]},
            ]
        ),
    ],
)
async def test_choice_level_error_preserves_prior_streamed_text(gateway):
    received_down, received_up = await run_test(
        build_llm(gateway),
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "must not escape"
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert errors[0].fatal is False


@pytest.mark.parametrize("field_name", ["content", "refusal"])
async def test_malformed_text_delta_preserves_prior_streamed_output(gateway, field_name):
    gateway.behaviour.llm_sse_events = [
        {"choices": [{"delta": {"content": "must not escape"}}]},
        {"choices": [{"delta": {field_name: {"invalid": True}}}]},
    ]

    received_down, received_up = await run_test(
        build_llm(gateway),
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    assert "".join(
        frame.text for frame in received_down if isinstance(frame, LLMTextFrame)
    ) == "must not escape"
    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert f"invalid delta.{field_name}" in errors[0].error


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_metadata_only=True)])
async def test_metadata_only_200_stream_fails_without_a_configured_deadline(gateway):
    """A completed metadata-only stream is still a recoverable failure."""
    llm = build_llm(gateway)

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "stream ended without text or tool output" in errors[0].error
    assert errors[0].fatal is False


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_empty_body=True)])
async def test_empty_200_stream_fails_without_a_configured_deadline(gateway):
    """HTTP 200 plus EOF is recoverable failure, not a successful empty turn."""
    llm = build_llm(gateway)

    received_down, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "stream ended without text or tool output" in errors[0].error
    assert errors[0].fatal is False
    assert any(isinstance(frame, LLMFullResponseEndFrame) for frame in received_down)


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_status=502)])
async def test_terminal_error_replaces_previous_route(gateway):
    """A rejected completion cannot retain an earlier successful route."""
    llm = build_llm(gateway)
    llm._route = RouteInfo(route="old/route", provider="old", model="route")

    _, received_up = await run_test(
        llm, frames_to_send=[context_frame(), SleepFrame(0.2)], expected_down_frames=None
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "502" in errors[0].error
    assert llm.route is not None
    assert llm.route.route == "unknown/unknown"


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_status=502, llm_error_body_delay_s=1.0)],
)
async def test_non_200_error_body_read_is_time_and_size_bounded(gateway):
    """Headers from a failed route cannot lead to an unbounded body wait."""
    llm = build_llm(gateway, first_token_timeout_s=0.1)

    started_at = time.monotonic()
    _, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started_at

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "Speko chat completion failed (502)" in errors[0].error
    assert "error body read timed out" in errors[0].error
    assert errors[0].fatal is False
    assert elapsed < 0.7, f"error body read ignored its deadline and took {elapsed:.3f}s"


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_status=502, llm_error_body_delay_s=1.0)],
)
async def test_absolute_completion_deadline_caps_non_200_body_read(gateway):
    """A longer first-output budget cannot override the absolute request cap."""
    llm = build_llm(
        gateway, first_token_timeout_s=2.0, completion_timeout_s=0.1
    )
    started_at = time.monotonic()
    _, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started_at

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "error body read timed out" in errors[0].error
    assert elapsed < 0.7


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_status=502, llm_error_body_delay_s=1.0)],
)
async def test_non_200_never_waits_for_body_when_output_timeout_is_disabled(gateway):
    """Disabling first-output timing must not make the error path unbounded."""
    started_at = time.monotonic()
    _, received_up = await run_test(
        build_llm(gateway),
        frames_to_send=[context_frame(), SleepFrame(0.3)],
        expected_down_frames=None,
    )
    elapsed = time.monotonic() - started_at

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert errors, "expected an ErrorFrame upstream"
    assert "Speko chat completion failed (502)" in errors[0].error
    assert "error body unavailable without waiting" in errors[0].error
    assert errors[0].fatal is False
    assert elapsed < 0.7, f"error body read blocked for {elapsed:.3f}s"


@pytest.mark.parametrize("first_token_timeout_s", [None, 0.4])
@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_status=502,
            llm_error_content_type="text/plain; charset=x-not-a-codec",
        )
    ],
)
async def test_non_200_unknown_charset_stays_recoverable(
    gateway, first_token_timeout_s: float | None
):
    """Provider-controlled charset names cannot escape as decoder errors."""
    llm = build_llm(gateway, first_token_timeout_s=first_token_timeout_s)

    _, received_up = await run_test(
        llm,
        frames_to_send=[context_frame(), SleepFrame(0.2)],
        expected_down_frames=None,
    )

    errors = [frame for frame in received_up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "Speko chat completion failed (502)" in errors[0].error
    assert errors[0].fatal is False


async def test_run_inference_uses_non_stream_contract_and_closes_owned_session(
    gateway, monkeypatch
):
    """Out-of-pipeline inference applies per-call overrides without state mutation."""
    context = LLMContext(
        messages=[
            {"role": "developer", "content": "Persistent developer message."},
            {"role": "user", "content": "Answer once."},
        ]
    )
    original_messages = copy.deepcopy(context.messages)
    llm = SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(
            model="auto",
            max_tokens=99,
            system_instruction="Persistent instruction.",
        ),
    )
    owned_session = aiohttp.ClientSession()
    monkeypatch.setattr("pipecat_speko.llm.aiohttp.ClientSession", lambda: owned_session)

    result = await llm.run_inference(
        context,
        max_tokens=7,
        system_instruction="One-shot instruction.",
    )

    assert result == "Hello there"
    assert owned_session.closed is True
    body = gateway.record.chat_bodies[0]
    assert body["stream"] is False
    assert "stream_options" not in body
    assert body["max_tokens"] == 7
    assert body["messages"] == [
        {"role": "system", "content": "One-shot instruction."},
        {"role": "user", "content": "Persistent developer message."},
        {"role": "user", "content": "Answer once."},
    ]
    assert llm._settings.max_tokens == 99  # noqa: SLF001
    assert llm._settings.system_instruction == "Persistent instruction."  # noqa: SLF001
    assert context.messages == original_messages
    assert llm.route is not None
    assert llm.route.route == "mockai/mock-chat"


async def test_run_inference_preserves_legacy_completion_params_override(gateway):
    """A 0.1 subclass override keeps its one-argument call contract in 0.2."""

    class LegacyCompletionParamsService(SpekoLLMService):
        def build_completion_params(self, context):
            body = super().build_completion_params(context)
            body["legacy_extension"] = True
            return body

    llm = LegacyCompletionParamsService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(system_instruction="Persistent."),
    )

    result = await llm.run_inference(
        LLMContext(messages=[{"role": "user", "content": "Answer once."}]),
        system_instruction="One shot.",
    )

    assert result == "Hello there"
    body = gateway.record.chat_bodies[0]
    assert body["legacy_extension"] is True
    assert body["messages"][0] == {"role": "system", "content": "One shot."}
    assert llm._settings.system_instruction == "Persistent."  # noqa: SLF001


async def test_run_inference_does_not_mask_or_retry_override_type_error(
    gateway, monkeypatch
):
    """A real extension failure propagates rather than triggering a fallback call."""

    class BrokenCompletionParamsService(SpekoLLMService):
        build_attempts = 0

        def build_completion_params(self, context):
            _ = context
            self.build_attempts += 1
            raise TypeError("extension body failed")

    llm = BrokenCompletionParamsService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(system_instruction="Persistent."),
    )
    owned_session = aiohttp.ClientSession()
    monkeypatch.setattr("pipecat_speko.llm.aiohttp.ClientSession", lambda: owned_session)

    with pytest.raises(TypeError, match="extension body failed"):
        await llm.run_inference(
            LLMContext(messages=[{"role": "user", "content": "Answer once."}]),
            system_instruction="One shot.",
        )

    assert llm.build_attempts == 1
    assert owned_session.closed is True
    assert (
        llm._completion_system_instruction.get() is llm_module.NOT_GIVEN  # noqa: SLF001
    )


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_refusal_chunks=["Request refused."])],
)
async def test_run_inference_reuses_injected_session_and_extracts_refusal(gateway):
    """An injected session remains caller-owned and refusal text is returned."""
    session = aiohttp.ClientSession()
    try:
        llm = SpekoLLMService(
            api_key="sk-test",
            base_url=gateway.base_url,
            aiohttp_session=session,
            settings=SpekoLLMService.Settings(model="auto"),
        )

        result = await llm.run_inference(LLMContext(messages=[]))

        assert result == "Request refused."
        assert session.closed is False
    finally:
        await session.close()


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(
            llm_nonstream_payload={
                "choices": [
                    {"message": {"role": "assistant", "content": "x" * (1024 * 1024)}}
                ]
            },
            llm_nonstream_chunked=True,
        )
    ],
)
async def test_run_inference_incrementally_caps_chunked_success_body(gateway):
    """A chunked 200 cannot evade the one-MiB response allocation bound."""
    with pytest.raises(RuntimeError, match="1048576-byte response limit"):
        await build_llm(gateway).run_inference(LLMContext(messages=[]))


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"error": {"code": "provider_error", "message": "top-level failure"}},
            "returned an error",
        ),
        (
            {
                "choices": [
                    {
                        "error": {"code": "provider_error", "message": "choice failure"},
                        "message": {"content": "must not return"},
                    }
                ]
            },
            "returned a choice error",
        ),
        (
            {
                "choices": [
                    {
                        "finish_reason": "content_filter",
                        "message": {"content": "must not return"},
                    }
                ]
            },
            "blocked by the upstream content filter",
        ),
        (
            {
                "choices": [
                    {
                        "finish_reason": "error",
                        "message": {"content": "must not return"},
                    }
                ]
            },
            "finish_reason=error",
        ),
        (
            {
                "error": {"code": "content_filter", "message": "blocked"},
                "choices": [
                    {
                        "error": {"code": "provider_error"},
                        "finish_reason": "content_filter",
                        "message": {"content": "must not return"},
                    }
                ],
            },
            "blocked by the upstream content filter",
        ),
        (
            {
                "error": {"code": "provider_error", "message": "also failed"},
                "choices": [
                    {
                        "error": {"type": "content-policy-violation"},
                        "message": {"content": "must not return"},
                    }
                ],
            },
            "blocked by the upstream content filter",
        ),
        (
            {
                "choices": [
                    {
                        "error": {"type": "content-policy-violation"},
                        "message": {"content": "must not return"},
                    }
                ]
            },
            "blocked by the upstream content filter",
        ),
    ],
)
async def test_run_inference_rejects_terminal_error_envelopes(gateway, payload, message):
    gateway.behaviour.llm_nonstream_payload = payload

    with pytest.raises(RuntimeError, match=message):
        await build_llm(gateway).run_inference(LLMContext(messages=[]))


async def test_run_inference_accepts_null_error_fields(gateway):
    gateway.behaviour.llm_nonstream_payload = {
        "error": None,
        "choices": [
            {
                "error": None,
                "message": {"content": "valid response"},
            }
        ],
    }

    assert (
        await build_llm(gateway).run_inference(LLMContext(messages=[]))
        == "valid response"
    )


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(llm_nonstream_payload={"choices": []}),
        GatewayBehaviour(llm_nonstream_payload={"choices": None}),
        GatewayBehaviour(llm_nonstream_payload={}),
    ],
)
async def test_run_inference_returns_none_when_no_choice_is_generated(gateway):
    """The Pipecat contract uses None for a valid response with no generation."""
    result = await build_llm(gateway).run_inference(LLMContext(messages=[]))

    assert result is None


@pytest.mark.parametrize(
    "behaviour",
    [
        GatewayBehaviour(llm_nonstream_payload={"choices": {}}),
        GatewayBehaviour(llm_nonstream_payload={"choices": "invalid"}),
    ],
)
async def test_run_inference_rejects_malformed_choices(gateway):
    with pytest.raises(RuntimeError, match="returned invalid choices"):
        await build_llm(gateway).run_inference(LLMContext(messages=[]))


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"content": "Answer. ", "refusal": "Limited."}, "Answer. Limited."),
        ({"content": "   ", "refusal": "Request refused."}, "Request refused."),
        ({"content": "\t", "refusal": "\n"}, None),
    ],
)
async def test_run_inference_retains_meaningful_content_and_refusal(
    gateway, message, expected
):
    gateway.behaviour.llm_nonstream_payload = {"choices": [{"message": message}]}

    assert await build_llm(gateway).run_inference(LLMContext(messages=[])) == expected


@pytest.mark.parametrize(
    ("message", "field_name"),
    [
        ({"content": ["invalid"], "refusal": "must not mask it"}, "content"),
        ({"content": "must not mask it", "refusal": {"invalid": True}}, "refusal"),
        ({"content": 7}, "content"),
    ],
)
async def test_run_inference_rejects_malformed_text_fields(gateway, message, field_name):
    gateway.behaviour.llm_nonstream_payload = {"choices": [{"message": message}]}

    with pytest.raises(RuntimeError, match=rf"invalid message\.{field_name}"):
        await build_llm(gateway).run_inference(LLMContext(messages=[]))


@pytest.mark.parametrize(
    "behaviour",
    [GatewayBehaviour(llm_nonstream_payload={"choices": [{"message": []}]})],
)
async def test_run_inference_rejects_malformed_message_and_cleans_up(gateway, monkeypatch):
    """Malformed JSON shape is explicit failure and still closes owned resources."""
    llm = build_llm(gateway)
    owned_session = aiohttp.ClientSession()
    monkeypatch.setattr("pipecat_speko.llm.aiohttp.ClientSession", lambda: owned_session)

    with pytest.raises(RuntimeError, match="returned an invalid message"):
        await llm.run_inference(LLMContext(messages=[]))

    assert owned_session.closed is True


@pytest.mark.parametrize("behaviour", [GatewayBehaviour(llm_status=502)])
async def test_run_inference_closes_temporary_session_on_failure(gateway, monkeypatch):
    """A failed one-shot request cannot leak its temporary connector."""
    llm = SpekoLLMService(
        api_key="sk-test",
        base_url=gateway.base_url,
        settings=SpekoLLMService.Settings(model="auto"),
    )
    owned_session = aiohttp.ClientSession()
    monkeypatch.setattr("pipecat_speko.llm.aiohttp.ClientSession", lambda: owned_session)

    with pytest.raises(RuntimeError, match=r"failed \(502\)"):
        await llm.run_inference(LLMContext(messages=[]))

    assert owned_session.closed is True
