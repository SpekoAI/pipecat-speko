# Changelog

All notable changes to `pipecat-speko` are recorded here.

## [0.1.0] - unreleased

Initial release. Not yet published to PyPI.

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
