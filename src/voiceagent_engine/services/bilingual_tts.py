"""TTS service that speaks each segment in its language with one multilingual TTS model."""

import logging
from collections.abc import AsyncGenerator

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.tts_service import TTSService

from voiceagent_engine.adapters.base import TtsClient
from voiceagent_engine.core.models import Lang, parse_text_type, wrap_in_tag
from voiceagent_engine.services.audio_cache import AudioCache

logger = logging.getLogger(__name__)

CACHE_CHUNK_SECONDS = 0.1


class BilingualTTSService(TTSService):
    """Speak ``AggregatedTextFrame`` / ``TTSSpeakFrame`` whose ``text_type`` names the language.

    ``text_type`` is ``"vi"``, ``"en"`` or ``"en_slow"`` (see core.models). In Pipecat
    1.14 ``run_tts`` is consumed inside ``process_frame`` for the frame being
    processed, so remembering that frame's language right before delegating to
    the base class is race-free. ``tests/services/test_bilingual_tts.py`` guards
    this assumption when upgrading Pipecat.

    Spoken text is pushed back as ``TTSTextFrame`` wrapped in its language tag, so
    the assistant context keeps the ``<vi>``/``<en>`` format the LLM must produce.
    """

    def __init__(
        self,
        *,
        client: TtsClient,
        cache: AudioCache,
        slow_rate: float,
        **kwargs: object,
    ) -> None:
        """Create the service with the TTS client and the session's audio cache."""
        super().__init__(**kwargs)
        self._client = client
        self._cache = cache
        self._slow_rate = slow_rate
        self._current: tuple[Lang, bool] = (Lang.VI, False)

    def can_generate_metrics(self) -> bool:
        """Report TTFB and usage metrics."""
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Remember the language of the text about to be synthesized."""
        if isinstance(frame, (AggregatedTextFrame, TTSSpeakFrame)):
            parsed = parse_text_type(frame.text_type)
            if parsed is None:
                logger.warning("TTS text without language text_type %r; using vi", frame.text_type)
                parsed = (Lang.VI, False)
            self._current = parsed
        await super().process_frame(frame, direction)

    async def push_frame(
        self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        """Re-wrap spoken text in its language tag before it reaches the context."""
        if isinstance(frame, TTSTextFrame) and (parsed := parse_text_type(frame.text_type)):
            frame.text = wrap_in_tag(frame.text, *parsed)
        await super().push_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize one segment in its language (cache first)."""
        lang, slow = self._current
        cached = self._cache.get(lang, text, slow)
        if cached is not None:
            await self.stop_ttfb_metrics()
            chunk = int(CACHE_CHUNK_SECONDS * self.sample_rate) * 2
            for start in range(0, len(cached), chunk):
                yield TTSAudioRawFrame(
                    cached[start : start + chunk], self.sample_rate, 1, context_id=context_id
                )
            return

        speed = self._slow_rate if slow else 1.0
        await self.start_tts_usage_metrics(text)
        async for audio in self._client.stream(text, lang=lang, speed=speed):
            if audio:
                await self.stop_ttfb_metrics()
                yield TTSAudioRawFrame(audio, self.sample_rate, 1, context_id=context_id)
