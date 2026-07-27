# Changelog

All notable changes to `pipecat-speko` are recorded here.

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
  provider instead: `SpekoPolicy(stt=["elevenlabs"])`. Text-to-speech honours
  `model` and is unchanged.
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
  `ServiceSwitcherStrategyFailover` can act. See the README section "The
  zero-audio gap".
- `first_token_timeout_s` on the LLM service, off by default.
- Barge-in that closes the in-flight upstream response instead of draining it.
- TTFB, processing and usage metrics on all three services, plus per-request
  route attribution from the `X-Speko-*` response headers.
- `SpekoPolicy`, the shared `policy=` routing object, validated at construction.
