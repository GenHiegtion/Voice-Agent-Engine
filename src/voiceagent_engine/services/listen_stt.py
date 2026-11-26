"""Listen-only STT: transcribe each speech segment and send it to the client.

Used by the web app's chatbot assistant (``mode: "stt"``): the bot only hears the
learner and returns what it heard; the assistant's answer comes from the main API.
"""

import logging
from collections.abc import AsyncGenerator

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.utils.time import time_now_iso8601

from voiceagent_engine.adapters.base import AdapterError, SttClient
from voiceagent_engine.core.models import Lang
from voiceagent_engine.services.lesson_stt import to_language

logger = logging.getLogger(__name__)


def parse_language(value: object) -> Lang | None:
    """``"en"`` / ``"vi"`` force that language; anything else (``"auto"``) detects it."""
    try:
        return Lang(str(value).lower())
    except ValueError:
        return None


class ListenSTTService(SegmentedSTTService):
    """One STT call per VAD segment; empty or failed results are dropped."""

    def __init__(self, *, stt: SttClient, language: Lang | None, **kwargs: object) -> None:
        """``language=None`` lets the STT server detect the language."""
        super().__init__(**kwargs)
        self._stt = stt
        self._language = language

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe the segment and yield a final TranscriptionFrame."""
        try:
            result = await self._stt.transcribe(audio, language=self._language)
        except AdapterError as e:
            logger.warning("Listen-only STT failed: %s", e)
            return
        if result.text.strip():
            yield TranscriptionFrame(
                result.text,
                self._user_id,
                time_now_iso8601(),
                language=to_language(result.lang),
            )
