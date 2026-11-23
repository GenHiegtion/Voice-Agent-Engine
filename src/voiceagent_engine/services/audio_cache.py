"""In-memory cache of synthesized audio for fixed sentences (model sentences, fillers)."""

import logging
from collections.abc import Iterable

from voiceagent_engine.adapters.base import AdapterError, TtsClient
from voiceagent_engine.core.language_detect import normalize_words
from voiceagent_engine.core.models import Lang, Segment

logger = logging.getLogger(__name__)

CacheKey = tuple[str, str, bool]


def cache_key(lang: Lang, text: str, slow: bool) -> CacheKey:
    """Key that ignores case, spacing and punctuation differences."""
    return (str(lang), " ".join(normalize_words(text)), slow)


class AudioCache:
    """PCM16 audio keyed by (language, normalized text, slow)."""

    def __init__(self) -> None:
        """Create an empty cache."""
        self._audio: dict[CacheKey, bytes] = {}

    def __len__(self) -> int:
        """Number of cached sentences."""
        return len(self._audio)

    def get(self, lang: Lang, text: str, slow: bool) -> bytes | None:
        """Cached audio, or None."""
        return self._audio.get(cache_key(lang, text, slow))

    def put(self, lang: Lang, text: str, slow: bool, audio: bytes) -> None:
        """Store audio for a sentence."""
        self._audio[cache_key(lang, text, slow)] = audio

    async def warm(self, segments: Iterable[Segment], client: TtsClient, slow_rate: float) -> None:
        """Synthesize and store each segment; failures are logged and skipped."""
        for segment in segments:
            if self.get(segment.lang, segment.text, segment.slow) is not None:
                continue
            speed = slow_rate if segment.slow else 1.0
            try:
                chunks = [
                    chunk
                    async for chunk in client.stream(segment.text, lang=segment.lang, speed=speed)
                ]
            except AdapterError:
                logger.warning("Could not pre-generate audio for %r", segment.text, exc_info=True)
                continue
            self.put(segment.lang, segment.text, segment.slow, b"".join(chunks))
