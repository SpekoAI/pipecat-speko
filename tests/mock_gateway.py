#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""A local stand-in for the Speko gateway.

Implements enough of the real wire protocol to exercise the services end to
end: the streaming speech-to-text websocket, the chunked-PCM synthesis
endpoint, and the OpenAI-compatible chat stream. Each route can be told to
misbehave in the exact ways production does - a socket that accepts a request
and then says nothing, a 200 with an empty body, a slow first byte.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from aiohttp import WSMsgType, web


@dataclass
class GatewayBehaviour:
    """Knobs that make the mock gateway fail the way the real one can.

    Attributes:
        tts_mode: "audio" streams PCM; "silent" holds the response open and
            sends nothing; "empty" returns 200 with a zero-byte body;
            "error" returns 502.
        tts_first_byte_delay_s: Seconds to wait before the first audio chunk.
        tts_header_delay_s: Seconds to wait before sending response headers.
        tts_silent_hold_s: How long "silent" mode holds the response open
            before closing it. The handler polls for client disconnect, so an
            aborted request frees the port immediately.
        tts_chunks: Number of PCM chunks to send.
        tts_chunk_bytes: Size of each chunk.
        tts_sample_rate: Rate advertised on the content type.
        tts_content_type: Optional exact content type override. The default
            advertises `tts_sample_rate`; `audio/pcm` exercises the router's
            bare 24 kHz PCM response.
        tts_inter_chunk_delay_s: Gap between chunks, used to keep a synthesis
            in flight long enough to interrupt it.
        tts_error_body_delay_s: Delay after non-200 headers before its body.
        tts_error_content_type: Exact non-200 Content-Type for decoder tests.
        stt_transcripts: Frames the websocket pushes after `ready`. Each is a
            dict merged over `{"type": "transcript"}`.
        stt_raw_messages: Exact JSON values pushed after `ready`, before normal
            transcripts. Used to prove malformed but valid JSON is isolated.
        stt_raw_wire_messages: Exact text frames pushed before parsed raw
            values. Used for valid JSON that Python intentionally refuses to
            materialize, such as overlong integers or excessive nesting.
        stt_transcripts_on_audio: Frames pushed after the first PCM payload on
            each socket, used to exercise turn-safe runtime reconnects.
        stt_error: When set, the websocket sends this error frame instead.
        stt_final_on_end: A transcript the gateway emits only in reply to
            `{"type": "end"}`, the way the real one finalizes on the flush.
            Merged over `{"type": "transcript"}`.
        stt_end_finalize_delay_s: How long the reply to `end` takes.
            api.speko.dev measured 209ms median, 295ms worst, across three
            providers.
        stt_ignore_end: Swallow `end` and hold the socket open, so the bounded
            wait in `stop()` is the only thing that ends the teardown.
        llm_chunks: Text deltas the chat stream emits.
        llm_status: HTTP status for chat completions. Non-200 responses carry
            no route headers, matching a terminal response with no attribution.
        llm_error_body_delay_s: Delay after non-200 headers before its body.
        llm_error_content_type: Exact non-200 Content-Type for decoder tests.
        llm_header_delay_s: Seconds to hold the request before response headers.
        llm_first_token_delay_s: Seconds before the first chat event.
        llm_empty_body: Return HTTP 200 with no SSE events.
        llm_metadata_only: Emit a role-only event, then no model output.
        llm_metadata_hold_s: Seconds to hold a metadata-only stream open.
        llm_second_choice_only: Put text in an ignored second choice.
        llm_refusal_chunks: Refusal deltas to emit instead of content deltas.
        llm_sse_events: Exact SSE JSON objects to emit, in order, instead of
            the generated content/refusal/tool events.
        llm_sse_event_delay_s: Delay after each exact SSE event.
        llm_sse_hold_s: Seconds to hold the socket after exact SSE events and
            before the terminal DONE marker.
        llm_omit_done: Close an exact-event stream without a DONE marker.
        llm_nonstream_payload: Exact JSON body for non-streaming completions.
        llm_nonstream_chunked: Send the non-stream payload without a
            Content-Length header.
        llm_tool_call: When set, the chat stream emits this tool call instead
            of text.
        llm_tool_calls: When set, emit these tool calls in one delta. This takes
            precedence over `llm_tool_call` and permits malformed test cases.
        llm_tool_calls_separate_events: Emit each configured call in its own delta.
    """

    tts_mode: str = "audio"
    tts_first_byte_delay_s: float = 0.0
    tts_header_delay_s: float = 0.0
    tts_silent_hold_s: float = 5.0
    tts_chunks: int = 3
    tts_chunk_bytes: int = 640
    tts_sample_rate: int = 24000
    tts_content_type: str | None = None
    tts_inter_chunk_delay_s: float = 0.0
    tts_error_body_delay_s: float = 0.0
    tts_error_content_type: str = "text/plain; charset=utf-8"
    stt_transcripts: list[dict[str, Any]] = field(default_factory=list)
    stt_raw_messages: list[Any] = field(default_factory=list)
    stt_raw_wire_messages: list[str] = field(default_factory=list)
    stt_transcripts_on_audio: list[dict[str, Any]] = field(default_factory=list)
    stt_error: dict[str, Any] | None = None
    stt_final_on_end: dict[str, Any] | None = None
    stt_end_finalize_delay_s: float = 0.0
    stt_ignore_end: bool = False
    llm_chunks: list[str] = field(default_factory=lambda: ["Hello", " there"])
    llm_status: int = 200
    llm_error_body_delay_s: float = 0.0
    llm_error_content_type: str = "text/plain; charset=utf-8"
    llm_header_delay_s: float = 0.0
    llm_first_token_delay_s: float = 0.0
    llm_empty_body: bool = False
    llm_metadata_only: bool = False
    llm_metadata_hold_s: float = 0.0
    llm_second_choice_only: bool = False
    llm_refusal_chunks: list[str] | None = None
    llm_sse_events: list[dict[str, Any]] | None = None
    llm_sse_event_delay_s: float = 0.0
    llm_sse_hold_s: float = 0.0
    llm_omit_done: bool = False
    llm_nonstream_payload: Any | None = None
    llm_nonstream_chunked: bool = False
    llm_tool_call: dict[str, Any] | None = None
    llm_tool_calls: list[dict[str, Any]] | None = None
    llm_tool_calls_separate_events: bool = False


@dataclass
class GatewayRecord:
    """What the gateway saw, so tests can assert on the request side too."""

    synthesize_bodies: list[dict[str, Any]] = field(default_factory=list)
    synthesize_headers: list[dict[str, str]] = field(default_factory=list)
    chat_bodies: list[dict[str, Any]] = field(default_factory=list)
    chat_headers: list[dict[str, str]] = field(default_factory=list)
    stt_configs: list[dict[str, Any]] = field(default_factory=list)
    stt_headers: list[dict[str, str]] = field(default_factory=list)
    stt_audio_bytes: int = 0
    stt_client_frames: list[str] = field(default_factory=list)
    authorizations: list[str] = field(default_factory=list)
    # Set when the client drops the synthesis socket mid-stream, which is what
    # a correct barge-in looks like from the server side.
    synthesize_aborted: bool = False
    synthesize_chunks_sent: int = 0
    llm_error_aborted: bool = False


class MockGateway:
    """An aiohttp app implementing the Speko routes used by this package."""

    def __init__(self, behaviour: GatewayBehaviour | None = None):
        """Initialize the mock gateway.

        Args:
            behaviour: Failure and timing knobs. Defaults to a healthy gateway.
        """
        self.behaviour = behaviour or GatewayBehaviour()
        self.record = GatewayRecord()
        self._runner: web.AppRunner | None = None
        self._port: int | None = None

    @property
    def base_url(self) -> str:
        """Base URL to hand to a service, e.g. `http://127.0.0.1:54321`."""
        if self._port is None:
            raise RuntimeError("gateway is not started")
        return f"http://127.0.0.1:{self._port}/v1"

    async def start(self) -> None:
        """Bind an ephemeral port and start serving."""
        app = web.Application()
        app.router.add_post("/v1/synthesize", self._synthesize)
        app.router.add_get("/v1/transcribe/stream", self._transcribe_stream)
        app.router.add_post("/v1/chat/completions", self._chat_completions)

        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self._port = site._server.sockets[0].getsockname()[1]  # noqa: SLF001

    async def stop(self) -> None:
        """Shut the server down."""
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._port = None

    #
    # Routes
    #

    async def _synthesize(self, request: web.Request) -> web.StreamResponse:
        self.record.authorizations.append(request.headers.get("Authorization", ""))
        self.record.synthesize_headers.append(dict(request.headers))
        self.record.synthesize_bodies.append(await request.json())
        behaviour = self.behaviour

        if behaviour.tts_header_delay_s:
            await asyncio.sleep(behaviour.tts_header_delay_s)

        if behaviour.tts_mode == "error":
            if not behaviour.tts_error_body_delay_s:
                return web.Response(
                    status=502,
                    body=b"upstream exploded",
                    headers={"Content-Type": behaviour.tts_error_content_type},
                )

            response = web.StreamResponse(
                status=502,
                headers={"Content-Type": behaviour.tts_error_content_type},
            )
            await response.prepare(request)
            await asyncio.sleep(behaviour.tts_error_body_delay_s)
            try:
                await response.write(b"upstream exploded")
                await response.write_eof()
            except ConnectionResetError:
                self.record.synthesize_aborted = True
            return response

        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": behaviour.tts_content_type
                or f"audio/pcm;rate={behaviour.tts_sample_rate}",
                "X-Route": "mockesia/mock-2",
                "X-Route-Reason": "latency:score=0.873;lang=es-MX(measured);model-pin=applied",
                "X-Speko-Failover-Count": "1",
                "X-Speko-First-Byte-Ms": "42",
            },
        )
        await response.prepare(request)

        if behaviour.tts_mode == "empty":
            # The #5026 shape: a clean 200 that carries no audio at all.
            await response.write_eof()
            return response

        if behaviour.tts_mode == "silent":
            # Headers sent, body never written. Hold until the client gives up,
            # polling so an aborted request does not pin the handler.
            deadline = asyncio.get_running_loop().time() + behaviour.tts_silent_hold_s
            while asyncio.get_running_loop().time() < deadline:
                transport = request.transport
                if transport is None or transport.is_closing():
                    self.record.synthesize_aborted = True
                    break
                await asyncio.sleep(0.05)
            return response

        try:
            if behaviour.tts_first_byte_delay_s:
                await asyncio.sleep(behaviour.tts_first_byte_delay_s)
            for index in range(behaviour.tts_chunks):
                if index and behaviour.tts_inter_chunk_delay_s:
                    await asyncio.sleep(behaviour.tts_inter_chunk_delay_s)
                # Non-zero samples so Pipecat's leading-silence scan sees audio.
                pcm = (b"\x11\x22" * ((behaviour.tts_chunk_bytes + 1) // 2))[
                    : behaviour.tts_chunk_bytes
                ]
                await response.write(pcm)
                self.record.synthesize_chunks_sent += 1
            await response.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            self.record.synthesize_aborted = True
            raise
        return response

    async def _transcribe_stream(self, request: web.Request) -> web.WebSocketResponse:
        self.record.authorizations.append(request.headers.get("Authorization", ""))
        self.record.stt_headers.append(dict(request.headers))
        websocket = web.WebSocketResponse()
        websocket.headers.update(
            {
                "X-Route": "mockgram/realtime",
                "X-Route-Reason": "streaming-stt;model-pin=none",
                "X-Speko-Failover-Count": "0",
            }
        )
        await websocket.prepare(request)

        binary_frames = 0
        sent_audio_transcripts = False
        async for message in websocket:
            if message.type == WSMsgType.BINARY:
                self.record.stt_audio_bytes += len(message.data)
                binary_frames += 1
                if (
                    binary_frames >= 2
                    and not sent_audio_transcripts
                    and self.behaviour.stt_transcripts_on_audio
                ):
                    sent_audio_transcripts = True
                    for transcript in self.behaviour.stt_transcripts_on_audio:
                        await websocket.send_json({"type": "transcript", **transcript})
                continue
            if message.type != WSMsgType.TEXT:
                continue

            frame = json.loads(message.data)
            kind = frame.get("type")
            self.record.stt_client_frames.append(kind)

            if kind == "config":
                self.record.stt_configs.append(frame)
                await websocket.send_json({"type": "ready", "provider": "mockgram"})
                if self.behaviour.stt_error is not None:
                    await websocket.send_json({"type": "error", **self.behaviour.stt_error})
                    continue
                for payload in self.behaviour.stt_raw_wire_messages:
                    await websocket.send_str(payload)
                for payload in self.behaviour.stt_raw_messages:
                    await websocket.send_str(json.dumps(payload))
                for transcript in self.behaviour.stt_transcripts:
                    await websocket.send_json({"type": "transcript", **transcript})
            elif kind == "end":
                if self.behaviour.stt_ignore_end:
                    continue
                if self.behaviour.stt_end_finalize_delay_s:
                    await asyncio.sleep(self.behaviour.stt_end_finalize_delay_s)
                if self.behaviour.stt_final_on_end is not None:
                    await websocket.send_json(
                        {"type": "transcript", **self.behaviour.stt_final_on_end}
                    )
                await websocket.send_json({"type": "end"})
                await websocket.close()

        return websocket

    async def _chat_completions(self, request: web.Request) -> web.StreamResponse:
        self.record.authorizations.append(request.headers.get("Authorization", ""))
        self.record.chat_headers.append(dict(request.headers))
        body = await request.json()
        self.record.chat_bodies.append(body)
        behaviour = self.behaviour

        if behaviour.llm_status != 200:
            if behaviour.llm_error_body_delay_s:
                response = web.StreamResponse(
                    status=behaviour.llm_status,
                    headers={"Content-Type": behaviour.llm_error_content_type},
                )
                await response.prepare(request)
                await asyncio.sleep(behaviour.llm_error_body_delay_s)
                try:
                    await response.write(b"upstream exploded")
                    await response.write_eof()
                except ConnectionResetError:
                    self.record.llm_error_aborted = True
                return response
            return web.Response(
                status=behaviour.llm_status,
                body=b"upstream exploded",
                headers={"Content-Type": behaviour.llm_error_content_type},
            )

        if behaviour.llm_header_delay_s:
            await asyncio.sleep(behaviour.llm_header_delay_s)

        route_headers = {
            "X-Route": "mockai/mock-chat",
            "X-Route-Reason": "balanced:score=0.731;lang=en(measured);model-pin=none",
            "X-Speko-Failover-Count": "0",
            "X-Speko-First-Byte-Ms": "17",
        }
        if body.get("stream") is False:
            if (
                behaviour.llm_nonstream_payload is not None
                and behaviour.llm_nonstream_chunked
            ):
                response = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/json", **route_headers},
                )
                await response.prepare(request)
                raw = json.dumps(behaviour.llm_nonstream_payload).encode()
                try:
                    for offset in range(0, len(raw), 32 * 1024):
                        await response.write(raw[offset : offset + 32 * 1024])
                    await response.write_eof()
                except ConnectionResetError:
                    pass
                return response
            if behaviour.llm_nonstream_payload is not None:
                return web.json_response(
                    behaviour.llm_nonstream_payload, headers=route_headers
                )
            message: dict[str, Any] = {
                "role": "assistant",
                "content": "".join(behaviour.llm_chunks),
            }
            if behaviour.llm_refusal_chunks is not None:
                message["content"] = None
                message["refusal"] = "".join(behaviour.llm_refusal_chunks)
            return web.json_response(
                {"choices": [{"message": message}]}, headers=route_headers
            )

        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                **route_headers,
            },
        )
        await response.prepare(request)

        if behaviour.llm_empty_body:
            await response.write_eof()
            return response

        if behaviour.llm_first_token_delay_s:
            await asyncio.sleep(behaviour.llm_first_token_delay_s)

        async def send(payload: dict[str, Any]) -> None:
            await response.write(f"data: {json.dumps(payload)}\n\n".encode())

        if behaviour.llm_sse_events is not None:
            try:
                for event in behaviour.llm_sse_events:
                    await send(event)
                    if behaviour.llm_sse_event_delay_s:
                        await asyncio.sleep(behaviour.llm_sse_event_delay_s)
                if behaviour.llm_sse_hold_s:
                    await asyncio.sleep(behaviour.llm_sse_hold_s)
                if not behaviour.llm_omit_done:
                    await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
            except ConnectionResetError:
                pass
            return response
        elif behaviour.llm_metadata_only:
            await send({"choices": [{"delta": {"role": "assistant"}}]})
            await send(
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 0, "total_tokens": 11},
                }
            )
            if behaviour.llm_metadata_hold_s:
                await asyncio.sleep(behaviour.llm_metadata_hold_s)
            try:
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
            except ConnectionResetError:
                pass
            return response
        elif behaviour.llm_second_choice_only:
            await send(
                {
                    "choices": [
                        {"delta": {"role": "assistant"}},
                        {"delta": {"content": "ignored"}},
                    ]
                }
            )
            if behaviour.llm_metadata_hold_s:
                await asyncio.sleep(behaviour.llm_metadata_hold_s)
            try:
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
            except ConnectionResetError:
                pass
            return response
        elif behaviour.llm_refusal_chunks is not None:
            for chunk in behaviour.llm_refusal_chunks:
                await send({"choices": [{"delta": {"refusal": chunk}}]})
        elif behaviour.llm_tool_calls is not None or behaviour.llm_tool_call is not None:
            if behaviour.llm_tool_calls is not None:
                raw_tool_calls = behaviour.llm_tool_calls
            else:
                assert behaviour.llm_tool_call is not None
                raw_tool_calls = [behaviour.llm_tool_call]
            tool_calls: list[dict[str, Any]] = []
            for raw_call in raw_tool_calls:
                tool_call: dict[str, Any] = {"function": {}}
                if raw_call.get("index") is not None:
                    tool_call["index"] = raw_call["index"]
                if raw_call.get("id") is not None:
                    tool_call["id"] = raw_call["id"]
                if raw_call.get("name") is not None:
                    tool_call["function"]["name"] = raw_call["name"]
                if raw_call.get("arguments") is not None:
                    tool_call["function"]["arguments"] = raw_call["arguments"]
                tool_calls.append(tool_call)
            tool_call_events = (
                [[tool_call] for tool_call in tool_calls]
                if behaviour.llm_tool_calls_separate_events
                else [tool_calls]
            )
            for tool_calls_event in tool_call_events:
                await send({"choices": [{"delta": {"tool_calls": tool_calls_event}}]})
        else:
            for chunk in behaviour.llm_chunks:
                await send({"choices": [{"delta": {"content": chunk}}]})

        await send(
            {
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            }
        )
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response
