#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko speech-to-text and text-to-speech services for Pipecat.

Two constructors, and the `Pipeline([...])` list does not change. Bring your
own LLM: Speko routes the speech stages.

Example::

    from pipecat_speko import SpekoSTTService, SpekoTTSService

    stt = SpekoSTTService(api_key=os.environ["SPEKO_API_KEY"])
    tts = SpekoTTSService(
        api_key=os.environ["SPEKO_API_KEY"],
        settings=SpekoTTSService.Settings(voice="..."),
    )

`SpekoLLMService` is also importable but is EXPERIMENTAL and UNSUPPORTED in
this release. It speaks the OpenAI chat-completions wire format, and the Speko
gateway does not serve that surface - its LLM route is POST /v1/complete.
Constructing it against the default base URL raises immediately rather than
failing on the first inference. It works against any OpenAI-compatible
endpoint you pass via `base_url=`.

Tested with Pipecat 1.6.0.
"""

from .common import RouteInfo
from .llm import SilentLLMError, SpekoLLMService, SpekoLLMSettings
from .policy import SpekoPolicy, coerce_policy
from .stt import DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S, SpekoSTTService, SpekoSTTSettings
from .tts import (
    DEFAULT_FIRST_BYTE_TIMEOUT_S,
    SilentUpstreamError,
    SpekoHttpTTSService,
    SpekoTTSService,
    SpekoTTSSettings,
)
from .version import __version__

__all__ = [
    "DEFAULT_FINAL_TRANSCRIPT_TIMEOUT_S",
    "DEFAULT_FIRST_BYTE_TIMEOUT_S",
    "RouteInfo",
    "SilentLLMError",
    "SilentUpstreamError",
    "SpekoHttpTTSService",
    "SpekoLLMService",
    "SpekoLLMSettings",
    "SpekoPolicy",
    "SpekoSTTService",
    "SpekoSTTSettings",
    "SpekoTTSService",
    "SpekoTTSSettings",
    "__version__",
    "coerce_policy",
]
