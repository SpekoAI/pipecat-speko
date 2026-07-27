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
        tts_silent_hold_s: How long "silent" mode holds the response open
            before closing it. The handler polls for client disconnect, so an
            aborted request frees the port immediately.
        tts_chunks: Number of PCM chunks to send.
        tts_chunk_bytes: Size of each chunk.
        tts_sample_rate: Rate advertised on the content type.
        tts_inter_chunk_delay_s: Gap between chunks, used to keep a synthesis
            in flight long enough to interrupt it.
        stt_transcripts: Frames the websocket pushes after `ready`. Each is a
            dict merged over `{"type": "transcript"}`.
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
        llm_first_token_delay_s: Seconds before the first chat event.
        llm_tool_call: When set, the chat stream emits this tool call instead
            of text.
    """

    tts_mode: str = "audio"
    tts_first_byte_delay_s: float = 0.0
    tts_silent_hold_s: float = 5.0
    tts_chunks: int = 3
    tts_chunk_bytes: int = 640
    tts_sample_rate: int = 24000
    tts_inter_chunk_delay_s: float = 0.0
    stt_transcripts: list[dict[str, Any]] = field(default_factory=list)
    stt_error: dict[str, Any] | None = None
    stt_final_on_end: dict[str, Any] | None = None
    stt_end_finalize_delay_s: float = 0.0
    stt_ignore_end: bool = False
    llm_chunks: list[str] = field(default_factory=lambda: ["Hello", " there"])
    llm_first_token_delay_s: float = 0.0
    llm_tool_call: dict[str, Any] | None = None


@dataclass
class GatewayRecord:
    """What the gateway saw, so tests can assert on the request side too."""

    synthesize_bodies: list[dict[str, Any]] = field(default_factory=list)
    chat_bodies: list[dict[str, Any]] = field(default_factory=list)
    stt_configs: list[dict[str, Any]] = field(default_factory=list)
    stt_audio_bytes: int = 0
    stt_client_frames: list[str] = field(default_factory=list)
    authorizations: list[str] = field(default_factory=list)
    # Set when the client drops the synthesis socket mid-stream, which is what
    # a correct barge-in looks like from the server side.
    synthesize_aborted: bool = False
    synthesize_chunks_sent: int = 0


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
        return f"http://127.0.0.1:{self._port}"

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
        self.record.synthesize_bodies.append(await request.json())
        behaviour = self.behaviour

        if behaviour.tts_mode == "error":
            return web.Response(status=502, text="upstream exploded")

        response = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": f"audio/pcm;rate={behaviour.tts_sample_rate}",
                "X-Speko-Provider": "mockesia",
                "X-Speko-Model": "mock-2",
                "X-Speko-Audio-Format": f"audio/pcm;rate={behaviour.tts_sample_rate}",
                "X-Speko-Failover-Count": "1",
                "X-Speko-First-Byte-Ms": "42",
                "X-Speko-Scores-Run-Id": "run_mock",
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
                await response.write(b"\x11\x22" * (behaviour.tts_chunk_bytes // 2))
                self.record.synthesize_chunks_sent += 1
            await response.write_eof()
        except (ConnectionResetError, asyncio.CancelledError):
            self.record.synthesize_aborted = True
            raise
        return response

    async def _transcribe_stream(self, request: web.Request) -> web.WebSocketResponse:
        self.record.authorizations.append(request.headers.get("Authorization", ""))
        websocket = web.WebSocketResponse()
        await websocket.prepare(request)

        async for message in websocket:
            if message.type == WSMsgType.BINARY:
                self.record.stt_audio_bytes += len(message.data)
                continue
            if message.type != WSMsgType.TEXT:
                continue

            frame = json.loads(message.data)
            kind = frame.get("type")
            self.record.stt_client_frames.append(kind)

            if kind == "config":
                self.record.stt_configs.append(frame)
                await websocket.send_json(
                    {"type": "ready", "provider": "mockgram", "model": "mock-rt"}
                )
                if self.behaviour.stt_error is not None:
                    await websocket.send_json({"type": "error", **self.behaviour.stt_error})
                    continue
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
        self.record.chat_bodies.append(await request.json())
        behaviour = self.behaviour

        response = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)

        if behaviour.llm_first_token_delay_s:
            await asyncio.sleep(behaviour.llm_first_token_delay_s)

        async def send(payload: dict[str, Any]) -> None:
            await response.write(f"data: {json.dumps(payload)}\n\n".encode())

        if behaviour.llm_tool_call is not None:
            await send(
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": behaviour.llm_tool_call["id"],
                                        "function": {
                                            "name": behaviour.llm_tool_call["name"],
                                            "arguments": behaviour.llm_tool_call["arguments"],
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                }
            )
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
