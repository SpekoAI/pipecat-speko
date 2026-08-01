#
# Copyright (c) 2026, Speko Group, Inc.
#
# SPDX-License-Identifier: BSD-2-Clause
#

"""Speko speech-to-text, LLM, and text-to-speech services for Pipecat.

Three imports and three constructors; the `Pipeline([...])` list does not
change.

Example::

    from pipecat_speko import SpekoLLMService, SpekoSTTService, SpekoTTSService

    stt = SpekoSTTService(api_key=os.environ["SPEKO_API_KEY"])
    llm = SpekoLLMService(api_key=os.environ["SPEKO_API_KEY"])
    tts = SpekoTTSService(
        api_key=os.environ["SPEKO_API_KEY"],
        settings=SpekoTTSService.Settings(voice="..."),
    )

With no `policy=`, LLM and TTS use the API key's console-configured routing
policy. The current streaming STT endpoint is a documented fixed-Deepgram
exception. Tested with Pipecat 1.6.x.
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
