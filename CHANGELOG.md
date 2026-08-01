# Changelog

All notable changes to `pipecat-speko` are recorded here.

## [0.2.0] - unreleased

### Changed

- Point the default API base at `https://api.speko.ai/v1`. Accept legacy root
  or path-prefix values from explicit `base_url` and `SPEKO_BASE_URL`, appending
  one exact final `/v1` segment without duplicating an existing version.
- Promote `SpekoLLMService` to the supported OpenAI-compatible
  `/v1/chat/completions` router endpoint, so STT, LLM, and TTS all use Speko.
- Replace the retired JSON intent/constraints contract with the router's
  objective, language, allow, deny, and maximum-price HTTP headers.
- Make an empty `SpekoPolicy` send no overrides, preserving the routing policy
  configured on the API key.
- Restore the complete 0.1.1 `SpekoPolicy` surface and constructor order.
  `region`, `optimize_for`/`optimizeFor`, `stt`/`llm`/`tts`/`s2s`,
  `extra_intent`, `allowedProviders`, `intent()`, and `constraints()` remain
  accepted; deprecated legacy fields warn, and `optimize_for="accuracy"` maps
  to the current `quality` objective.
- Distinguish key-policy defaults from explicit language overrides:
  `SpekoPolicy().language` remains `"en"` for 0.1 compatibility but sends no
  language, while `SpekoPolicy(language="en")` sends `X-Speko-Language: en`;
  preserve that distinction across `asdict()` and JSON mappings with the
  appended `language_explicit` field, and treat languages restored from
  historical pickles without that field as explicit to preserve their original
  wire behavior.
- Accept scalar or iterable `allow`/`deny` values and spaces in provider display
  names while rejecting CSV delimiters, malformed `provider:model` values,
  non-ASCII bytes, and control characters before they reach an HTTP header.
- Restore `RouteInfo`'s 0.1.1 positional field order and `scores_run_id`; append
  `route` and `reason`, parse current and legacy route headers, and migrate
  historical five-field pickles when they are loaded.
- Propagate only an explicit streaming-STT language override, reconnect safely
  for runtime language changes, and keep transcript attribution tied to the
  language negotiated by each socket. Warn once and omit routing objectives,
  current or legacy provider allowlists, and `settings.model`, because the
  current stream endpoint always selects Deepgram. Reject a nonempty deny list
  or any maximum price before opening a socket because that fixed route cannot
  enforce either hard constraint.
- Reject cross-origin authenticated WebSocket redirects before credentials or
  Speko policy headers can be forwarded; allow only same-origin redirects and
  require `websockets>=16.1,<17`.
- Close partially initialized STT sockets and propagate first-connect and
  reconnect setup failures. Retain the 0.1 `keywords`, `prompt`, and flush
  options as warning-only compatibility inputs because the current Router has
  no corresponding controls.
- Disable Pipecat's silence keepalive for STT because the single-WAV streaming
  protocol cannot distinguish it from caller audio. Buffer and replay audio
  across automatic receive-loop reconnects, explicitly report buffered speech
  that cannot be replayed, and bound the complete graceful-stop path (end send,
  final response, and close) with one deadline. Cancellation now aborts an
  uncooperative peer immediately.
- Isolate malformed, overlong, or excessively nested STT JSON values and
  invalid transcript fields so one bad provider event cannot terminate the
  receive loop or suppress later valid transcripts.
- Extend the LLM first-output deadline across connection setup, response
  headers, and metadata-only SSE events. Empty or metadata-only 200 streams now
  fail recoverably even with the deadline disabled. Add a 30-second sliding
  post-output idle deadline, a 300-second absolute upstream-receive budget, and
  require explicit `[DONE]` termination. Include SSE decode and protocol
  validation in the receive budget while pausing it during downstream frame
  delivery, metrics, tool-delta handling, and function handlers.
- Preserve developer-role messages only for explicit `openai:` model pins;
  convert copied messages to the common-denominator user role for automatic,
  aliased, unqualified, or unknown routes. Emit refusal-only streams as
  meaningful text and implement Pipecat's non-streaming `run_inference()`
  contract without mutating persistent settings or caller contexts.
- Keep the documented one-argument `build_completion_params(context)` override
  hook compatible during non-streaming inference, without retrying or masking a
  `TypeError` raised inside an application override.
- Report LLM TTFB only for the first usable text, refusal, or structurally valid
  tool output. Empty, metadata-only, and terminal-error attempts no longer
  publish synthetic latency samples.
- Stream LLM text and refusal deltas immediately while buffering only tool calls
  until a clean stream terminus. Retain mixed fields from the same event; late
  top-level or choice errors preserve already-emitted text but prevent all tool
  dispatch. Treat terminal `content_filter` as fatal and keep other
  malformed/provider errors recoverable.
- Bound SSE lines, tool calls and fragments, tool identifiers, names,
  arguments, aggregate tool data, non-streaming success bodies, and non-200
  error reads.
- Reject LLM HTTP redirects before credentials, routing policy, or session
  headers can be forwarded, and keep caller-session wall timeouts from
  consuming receive-only budgets during downstream work. Retire aiohttp
  request-end trace tasks when each response is consumed so a stalled caller
  callback cannot accumulate one task per completion.
- Reject TTS HTTP redirects before credentials, routing policy, session
  headers, or synthesis text can be forwarded to another origin.
- Synthesize unique IDs for tool calls that omit them and reject malformed or
  ambiguous tool output, including duplicate explicit IDs, atomically instead
  of completing an empty or partial successful turn.
- Preserve the 0.1 TTS settings surface: `instructions` is forwarded through
  `/v1/synthesize`, while deprecated `spoken_form` remains accepted but is
  ignored with a one-time `DeprecationWarning` because the v1 Router does not
  expose spoken-form normalization.
- Preserve pickle and copy compatibility for downstream `SpekoPolicy` and
  `RouteInfo` subclasses with inherited dictionaries, nonempty slots, and
  frozen slotted dataclasses across protocols 0-5. Migrate historical 0.1
  positional state without invoking subclass post-init hooks.
- Bound non-200 TTS error reads and interpret bare `audio/pcm` as the Router's
  24 kHz PCM contract. Use independent resampler state per routed response and
  flush its EOF tail before completing the utterance.
- Require successful TTS responses to declare bounded 8-48 kHz `audio/pcm`
  metadata before any bytes become audio and reject an incomplete final PCM16
  sample instead of padding corrupt input. Enforce request and body deadlines
  with non-joining task cancellation so injected aiohttp trace callbacks cannot
  extend the failover clock, while preserving borrowed-session response policy.
- Keep the TTS first-output deadline active through alignment, resampling, and
  buffering until a playable audio frame is produced. Add an independent,
  sliding `inter_chunk_timeout_s` (default 1.5 seconds) for later audio stalls,
  applied after previously queued PCM playback duration is exhausted, including
  audio queued by an earlier request in the same serialized spoken turn.
- Keep Pipecat's audio context alive only while a TTS synthesis request is
  active, so queued-playback credit can safely span gaps longer than Pipecat's
  three-second idle watchdog without emitting `TTSStoppedFrame` before late
  healthy audio. Speko's first-output and inter-chunk deadlines still bound
  provider stalls.
- Parse and expose `X-Route`, `X-Route-Reason`,
  `X-Speko-Failover-Count`, and `X-Speko-First-Byte-Ms` on service instances
  and debug logs. Treat duplicate ambiguous telemetry headers as absent instead
  of aborting an otherwise usable response or websocket.
- Require Python 3.11-3.13 and `pipecat-ai>=1.6.0,<1.7`, matching the tested
  service contracts and private compatibility hooks instead of claiming
  untested future Pipecat minors. Bound the other direct runtime and
  development dependencies.
- Package the foundational example as an importable module and installed
  `pipecat-speko-foundational` command, while retaining lazy loading of the
  optional Daily transport.
- Gate pull requests and branch pushes on clean wheel and sdist installs across
  Python 3.11/3.12/3.13 and minimum/latest Pipecat 1.6.x. Lock Hatchling 1.31.0,
  require two isolated builds with a fixed `SOURCE_DATE_EPOCH` to produce
  byte-identical artifacts, install Twine's complete transitive graph from the
  locked and hash-checked dependency set, validate disposable artifact copies
  with pre/post candidate hashes, bootstrap uv from a platform-specific
  hash-verified wheel, and keep PyPI OIDC confined to the minimal job that
  publishes the already tested artifact.

Release this version from the canonical repository after merge by pushing the
`v0.2.0` tag. The trusted-publishing workflow verifies the tag, tests the
package, builds the wheel from the sdist, checks metadata, and publishes signed
artifacts.

## [0.1.1] - 2026-07-26

Bug fixes found by running a real Pipecat agent against the live gateway. No
API removals; `final_transcript_timeout_s` is the one addition.

### Fixed

- **A graceful shutdown no longer drops the final transcript.** `stop()` sent
  `{"type": "end"}` and closed the socket in the same breath. Measured against
  api.speko.dev, the gateway finalizes *in reply to* `end` and answers 209ms
  later (median of 14 sessions; 206-295ms across smallest/pulse,
  elevenlabs/scribe_v2_realtime and cartesia/ink-2), so every clean shutdown
  lost the last thing the user said. `stop()` now waits for the gateway to
  finish the stream, bounded by the new `final_transcript_timeout_s` (default
  2.0s; `None` restores the 0.1.0 behaviour). `cancel()` still does not wait.
- **`examples/foundational.py` runs after a clean install.** It imported
  `python-dotenv`, `fastapi`, `daily-python` and Pipecat's runner while the
  package declared none of them. There is now an `examples` extra
  (`pip install "pipecat-speko[examples]"`), and the Daily transport is
  imported inside its factory, so `--transport webrtc` no longer needs
  `daily-python`.
- **`settings.model` on speech-to-text no longer lies.** The docstring
  described a model pin that `_config_frame()` never sent. The gateway's
  transcribe stream accepts no model field at all - `model`, `modelId`,
  `sttOptions.model` and `constraints.allowedModels` are all ignored, verified
  against api.speko.dev including for a model id that does not exist - so the
  field is documented as ignored and setting it logs a warning. Pin the
  provider outside this streaming endpoint instead: current 0.2 streaming STT
  also warns and omits provider allowlists and objectives because the Router
  does not honor them. It rejects deny lists and price ceilings rather than
  silently violating them. Text-to-speech honors `model` and is unchanged.
- **A bool is no longer accepted as a text-to-speech `speed`.** `bool`
  subclasses `int`, so `speed=True` was silently sent as 1.0. It is now
  ignored, matching the guard `llm.py` already applied to its numeric fields.
- Removed the `SpekoSTTService.cancel()` override, which only called `super()`
  while its docstring described behaviour it did not implement. The base class
  already disconnects immediately, which is what cancellation means.

### Changed

- `CHANGELOG.md` said 0.1.0 was "unreleased" and "Not yet published to PyPI"
  inside the released 0.1.0.

## [0.1.0] - 2026-07-26

Initial release.

### Added

- `SpekoSTTService` on `WebsocketSTTService`, speaking the gateway's
  `/v1/transcribe/stream` protocol: config frame, WAV header, PCM, `end`.
  Pushes `InterimTranscriptionFrame` and `TranscriptionFrame` from the receive
  loop, with a confidence floor and an optional flush on local end-of-speech.
- `SpekoTTSService` (alias `SpekoHttpTTSService`) on `TTSService`, streaming
  chunked PCM from `POST /v1/synthesize` with no buffering or re-encode.
- `SpekoLLMService` on `LLMService`, streaming OpenAI-format chat completions
  and emitting the mandated `LLMFullResponseStartFrame` / `LLMTextFrame` /
  `LLMFullResponseEndFrame` sequence, including tool-call reassembly.
- A first-byte deadline on synthesis (`first_byte_timeout_s`, default 1.5s) and
  a zero-audio-completion check, both surfaced as non-fatal `ErrorFrame`s so
  `ServiceSwitcherStrategyFailover` can act. See the README section
  "First-byte protection and interruption".
- `first_token_timeout_s` on the LLM service, off by default.
- Barge-in that closes the in-flight upstream response instead of draining it.
- TTFB, processing and usage metrics on all three services, plus per-request
  route attribution from the `X-Speko-*` response headers.
- `SpekoPolicy`, the shared `policy=` routing object, validated at construction.
