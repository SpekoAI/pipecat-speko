# pipecat-speko

Speko services for [Pipecat](https://github.com/pipecat-ai/pipecat). Route
speech-to-text, LLM, and text-to-speech calls through one API while keeping the
rest of the pipeline unchanged.

Tested with Pipecat 1.6.x. Requires `pipecat-ai>=1.6.0,<1.7` and Python 3.11-3.13.
Speko is not affiliated with Pipecat; this community integration is maintained
by Speko.

## Install

```bash
pip install pipecat-speko
```

The runnable WebRTC example needs Pipecat's transport, VAD, and runner
dependencies:

```bash
pip install "pipecat-speko[examples]"
export SPEKO_API_KEY=...
pipecat-speko-foundational --transport webrtc
```

The example is part of the installed wheel, so the command works outside a
source checkout. The equivalent module form is
`python -m pipecat_speko.examples.foundational --transport webrtc`. From a
source checkout, `python examples/foundational.py --transport webrtc` remains
available as a thin wrapper around the same packaged implementation.

The Daily transport is loaded only when requested. To use it, also install
`pipecat-ai[daily]>=1.6.0,<1.7` and run with `--transport daily`.

## Use the policy already configured on the key where supported

This is the normal path for LLM and TTS. The API key carries the routing policy
selected in the Speko console, so the plugin sends no request overrides. The
current streaming STT endpoint is the fixed-Deepgram exception documented
below and cannot inherit key-stored selection constraints:

```python
import os

from pipecat_speko import SpekoLLMService, SpekoSTTService, SpekoTTSService

api_key = os.environ["SPEKO_API_KEY"]

stt = SpekoSTTService(api_key=api_key)
llm = SpekoLLMService(api_key=api_key)
tts = SpekoTTSService(api_key=api_key)
```

The production API base is `https://api.speko.ai/v1`. For compatibility with
0.1 deployments, an explicit base or `SPEKO_BASE_URL` may be either a legacy
root such as `http://127.0.0.1:8000` or a versioned base such as
`http://127.0.0.1:8000/v1`; the plugin appends exactly one final `/v1` segment.
Path prefixes are preserved, so `/proxy` becomes `/proxy/v1`, while `/v1beta`
becomes `/v1beta/v1` rather than being mistaken for the v1 API.

## Request overrides

`SpekoPolicy` represents request headers that override the key policy. Every
field is optional; unset fields continue to come from the key:

```python
from pipecat_speko import SpekoPolicy, SpekoTTSService

tts = SpekoTTSService(
    api_key=api_key,
    policy=SpekoPolicy(
        objective="latency",
        language="es-MX",
        allow=["cartesia:sonic-3.5", "inworld"],
        max_price=40.0,
    ),
)
```

The mapping is exact:

| Python field | HTTP header | Accepted value |
| --- | --- | --- |
| `objective` | `X-Speko-Objective` | `latency`, `cost`, `quality`, `balanced` |
| `language` | `X-Speko-Language` | BCP-47, at most 35 ASCII letters, digits, or hyphens |
| `allow` | `X-Speko-Allow` | `provider` or `provider:model`, comma-separated |
| `deny` | `X-Speko-Deny` | `provider` or `provider:model`, comma-separated |
| `max_price` | `X-Speko-Max-Price` | finite, non-negative; STT USD/minute, LLM USD/1M tokens, TTS USD/1M characters |

Those headers apply only where the endpoint's selector honors them. The
current streaming STT endpoint is a fixed Deepgram route and therefore has the
stricter behavior documented under "Streaming STT routing status" below.

There are no `X-Speko-Intent` or `X-Speko-Constraints` JSON headers and no
`intent` or `constraints` body fields. Use only an ID that
`GET https://api.speko.ai/v1/models` returns with `routable: true`; published
rows marked `routable: false` can be neither selected nor pinned.

Provider display names in `allow` and `deny` may contain spaces. Commas,
control characters, non-ASCII bytes, and malformed `provider:model` values are
rejected before an HTTP request is made.

## Upgrading from 0.1.1

The 0.1.1 constructor order and public compatibility fields remain available:
`language`, `region`, `optimize_for`, `stt`, `llm`, `tts`, `s2s`, and
`extra_intent`. Mapping input also accepts `optimizeFor` and
`allowedProviders`. The legacy `intent()` and `constraints()` methods keep
their prior shapes. Deprecated fields warn instead of failing construction;
`optimize_for="accuracy"` maps to the current `quality` objective, and the LLM
and TTS services translate their matching legacy stage allowlists to
`X-Speko-Allow`. Streaming STT accepts both the current `policy.allow` and
legacy `policy.stt` fields for construction compatibility, but warns once and
omits them because its current Router endpoint does not honor provider
allowlists. It likewise warns and omits a routing objective. A nonempty STT
deny list or any STT maximum price is rejected at construction because silently
ignoring either hard constraint would be unsafe.

The current Router header contract has no honest equivalent for a custom
`region` or arbitrary `extra_intent`. Those values are therefore preserved
only in `intent()` and are not silently put on the current wire. This package
does not provide an S2S service, although the legacy `s2s` constraint remains
serializable.

`SpekoPolicy().language` still compares equal to `"en"` for source
compatibility, but the implicit default sends no language override. That leaves
the key policy in control for LLM and TTS; fixed-route streaming STT does not
read it. `SpekoPolicy(language="en")` is explicit and sends English. Services
use `language_override` when deciding whether a language belongs on the current
wire. `asdict()` and JSON policy mappings include the appended
`language_explicit` boolean so this distinction survives persisted
configuration round trips. Historical 0.1 pickles have no explicitness bit;
when loaded, their stored language is treated as explicit, preserving the wire
behavior of the version that created them.

`RouteInfo` also retains its 0.1.1 positional order:
`provider`, `model`, `failover_count`, `first_byte_ms`, and `scores_run_id`.
The current `route` and `reason` fields are appended. Both current `X-Route`
metadata and legacy `X-Speko-Provider` / `X-Speko-Model` headers are parsed;
0.1.1 pickles populate the appended fields when they are loaded.

The STT `keywords` and `prompt` settings and
`send_flush_on_speech_end` argument remain accepted for construction
compatibility. The current streaming Router exposes none of those controls,
so non-default use emits a one-time `DeprecationWarning` and is ignored.

## Streaming STT routing status

The plugin keeps request policy and provider configuration separate. During
the WebSocket upgrade it sends `Authorization`, `User-Agent`, and only an
explicit `X-Speko-Language` policy override. A current `policy.allow` or legacy
`policy.stt` allowlist produces one shared warning; a current or legacy routing
objective and `settings.model` each produce their own one-time warning. All are
omitted rather than pretending to influence the fixed route. A nonempty
`policy.deny` or any `policy.max_price`, including zero, raises `ValueError`
while the service is constructed, before a WebSocket can open or audio can be
sent. The endpoint cannot enforce either hard constraint, so continuing would
be a policy violation.

`policy.language` is also sent as the config-frame `language` only when it was
explicitly set. `settings.language` is the provider-facing
`sttOptions.language` and takes precedence for recognition. With no policy or
settings override, the adapter sends neither a routing header nor a language
config, so it does not invent an English preference. A runtime
settings-language change reconnects at a safe turn boundary, and transcripts
remain labelled with the language negotiated by their own socket while that
reconnect is deferred.

There is one current Router limitation outside this package. The checked-in
`/v1/transcribe/stream` implementation does not use the API key policy or
`X-Speko-*` headers to select an STT provider: it selects Deepgram directly,
and an omitted config language defaults to English. Explicit config or
`sttOptions.language` still reaches that provider. Until the Router endpoint
uses the normal key-policy selector, zero-config streaming STT cannot inherit
key-stored provider or language policy end to end. The adapter can reject only
hard constraints passed through its explicit `policy=` argument; it cannot
inspect a deny list or price ceiling stored on the API key, so do not rely on
key-stored STT selection constraints with this endpoint yet.

Authenticated WebSocket redirects are accepted only when they keep the same
scheme, host, and effective port. A cross-origin redirect is rejected before
the credentials or Speko policy headers can be forwarded.

## TTS settings compatibility

`SpekoTTSService.Settings(instructions=...)` remains supported and forwards
`instructions` to `/v1/synthesize`. The 0.1 `spoken_form` setting remains
accepted so existing constructors do not break, but the v1 Router has no
spoken-form normalizer. The plugin therefore omits it from the wire and emits
one `DeprecationWarning` per service instance when it is set. Normalize text in
the application before synthesis if that behavior is required.

A bare `Content-Type: audio/pcm` response follows the Router's 24 kHz raw-PCM
contract. The plugin treats it as 24 kHz and resamples it to the pipeline rate,
including 8 kHz and 16 kHz pipelines. Resampler state is isolated per response
so adjacent providers may use different native rates, and the buffered filter
tail is flushed at EOF so short utterances are not truncated. A declared
`rate` parameter takes precedence and must be an ASCII integer from 8000 to
48000 Hz. A successful response with another media type, malformed metadata,
or an out-of-range rate becomes a non-fatal `ErrorFrame`; arbitrary response
bytes are never relabeled as audio.

## Route telemetry

HTTP services expose the most recent response as `service.route`:

```python
tts.route.route           # "Cartesia/sonic-3.5"
tts.route.reason          # "latency:score=0.873;lang=en(measured);model-pin=none"
tts.route.failover_count  # 0
tts.route.first_byte_ms   # 184
```

These values come from `X-Route`, `X-Route-Reason`,
`X-Speko-Failover-Count`, and `X-Speko-First-Byte-Ms`. They are logged at
debug level for every response. `SpekoSTTService.route` exposes websocket
handshake telemetry and `provider` remains available for Pipecat attribution.
The current streaming-STT upgrade reports only `X-Route`; successful HTTP
responses generally report the complete set. Ambiguous duplicate telemetry
headers are ignored rather than allowed to abort an otherwise usable route.

`X-Route` uses the display-cased `Provider/model` form. The colon-separated
`provider:model` form is an input for allow and deny constraints, not the
response-header format. `first_byte_ms` is elapsed time observed by the router
at that adapter's response boundary. Direct streamed successes include the
first upstream body frame; buffered or translated paths can include the
completed upstream operation. Do not compare it as one uniform cross-adapter
latency metric.

## First-byte protection and interruption

`SpekoTTSService` defaults `first_byte_timeout_s` to 1.5 seconds. The deadline
continues through response headers, content handling, alignment, resampling,
and buffering until the first playable Pipecat audio frame exists. A request
that connects but produces no playable audio becomes a non-fatal `ErrorFrame`,
which allows Pipecat's service switcher to act instead of leaving the call
silent. `inter_chunk_timeout_s` independently defaults to 1.5 seconds and
applies after audio already queued for playback has been exhausted, so a large
healthy PCM frame does not create a false mid-utterance failover. Set either
value to `None` only when that specific wait may be unbounded. The plugin owns
these clocks even when a caller injects an aiohttp session: session trace
callbacks are not allowed to extend the upstream deadline.

`SpekoLLMService` offers the parallel `first_token_timeout_s` guard. Its clock
starts before the HTTP request and response headers, then continues through
comments, role deltas, usage metadata, and whitespace until the first usable
text or tool-call fragment. It is off by default to match stock Pipecat
behavior. A completed 200 response with no usable text or tool call is still a
non-fatal `ErrorFrame`, even when the deadline is disabled. Once output starts,
a sliding `stream_idle_timeout_s` defaults to 30 seconds; every completion also
has a 300-second absolute upstream-receive budget in `completion_timeout_s`.
These clocks cover gateway reads plus SSE decoding and protocol validation.
They pause during downstream frame delivery, metrics, tool-delta handling, and
function handlers, and end at a clean `[DONE]` marker. A slow drip, metadata
flood, or truncated connection therefore cannot keep a turn alive or
masquerade as success without mislabeling slow downstream work as an upstream
timeout.

Developer-role messages are preserved only for an explicit `openai:` model
pin. They are copied and converted to user messages for `auto`, unqualified
model IDs, provider aliases, and unknown IDs because those routes may reach a
provider that rejects the newer role. The caller's reusable `LLMContext` is not
mutated.
OpenAI refusal deltas are meaningful assistant output, stop the first-token
clock, and are emitted as normal text frames. `run_inference()` uses the same
request conversion and route telemetry with Pipecat's non-streaming inference
contract, with an incremental 1 MiB response limit.

Tool calls without upstream IDs receive unique local IDs so Pipecat can
correlate progress and result frames. Malformed names, indices, or JSON
arguments, including duplicate explicit IDs, fail atomically as non-fatal
errors; no partial tool-call batch is dispatched. Text, refusals, and tool
fragments that share one SSE event are all retained. SSE lines, call counts,
tool fragments, identifiers, names, arguments, and aggregate tool data are
bounded. Non-streaming success bodies are limited to 1 MiB. Non-200 response
details are limited to 500 bytes and a finite wait, even when the first-token
deadline is disabled.

Text and refusal deltas are emitted immediately with their original frame
granularity. Tool calls alone remain buffered and are validated and dispatched
only after a clean `[DONE]`. A late top-level or choice error therefore cannot
retract text already delivered, but it prevents every buffered tool from
running and emits an error. An error or safety signal in the same SSE event is
validated before that event's text is emitted. Terminal `content_filter`
results are fatal; other malformed or provider-error envelopes remain
recoverable.

LLM completion and TTS synthesis requests do not follow HTTP redirects. This
keeps the Speko API key, routing policy, session headers, and user content on
the configured origin and makes a 3xx a visible request error instead of
silently changing the upstream endpoint.

On barge-in, the TTS service closes the in-flight response rather than draining
audio nobody will hear. The first-output deadline ends at the first playable
frame, after which the independent inter-chunk deadline protects the rest of
the utterance.

## Shutdown and the final transcript

The gateway finalizes a transcription stream in reply to `{"type":"end"}`.
Version 0.1.0 sent `end` and closed the socket immediately, which could drop the
last thing the user said.

`SpekoSTTService.stop()` gives the whole graceful shutdown one
`final_transcript_timeout_s` deadline (default 2.0 seconds): sending `end`,
receiving the final gateway response, and closing the websocket all share that
single wall clock. The bound is a ceiling, not a fixed delay; shutdown continues
as soon as the gateway acknowledges the end. Set
`final_transcript_timeout_s=None` to skip the final-response wait while keeping
a short local close bound. `cancel()` aborts immediately without waiting on the
peer.

Pipecat's optional silence keepalive is deliberately disabled for this service,
with a warning if `keepalive_timeout` is set. The stream has no out-of-band
keepalive frame: every binary byte after its one WAV header is caller audio, so
injecting silence would alter the transcription input. Audio that arrives
during an automatic receive-loop reconnect is buffered and replayed in order
before new live audio can overtake it. If reconnection fails, the adapter emits
an error that identifies the buffered audio it could not send.

## Framework shape

| Service | Pipecat base | Router endpoint |
| --- | --- | --- |
| `SpekoSTTService` | `WebsocketSTTService` | `wss://api.speko.ai/v1/transcribe/stream` |
| `SpekoLLMService` | `LLMService` | `POST /v1/chat/completions` |
| `SpekoTTSService` | `TTSService` | `POST /v1/synthesize` |

`SpekoHttpTTSService` is an alias for `SpekoTTSService`.

## Development

```bash
pip install -e ".[dev]"
python -m pytest
```

The test suite uses a local mock router and has a bounded timeout so a broken
stream teardown fails instead of hanging CI. Pull requests and branch pushes
build the sdist first and the wheel from that sdist, then clean-install and test
both artifacts on Python 3.11, 3.12, and 3.13 against Pipecat 1.6.0 and the
latest compatible 1.6.x release. The minor-specific upper bound is deliberate:
the package uses Pipecat 1.6 private compatibility hooks and does not claim a
future minor before testing it. The build backend is locked to Hatchling 1.31.0.
Two isolated builds use the tested commit timestamp as `SOURCE_DATE_EPOCH` and
must produce byte-identical wheel and sdist files before either artifact can
reach the compatibility matrix or PyPI job. Strict metadata validation installs
Twine and its full transitive graph from the locked, hash-checked requirements,
runs only against disposable artifact copies, and verifies the candidate
artifact hashes before and after the check.

## Licence

BSD-2-Clause. See `LICENSE`.
