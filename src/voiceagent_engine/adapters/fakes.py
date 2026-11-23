"""In-process fakes of the model servers, for development and tests before real wiring."""

import asyncio
import math
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.core.models import Lang, PronResult, SttResult, WordScore

FAKE_SECONDS_PER_CHAR = 0.06
FAKE_CHUNK_SECONDS = 0.04
FAKE_TONE_HZ = {Lang.VI: 330.0, Lang.EN: 440.0}
FAKE_TONE_AMPLITUDE = 3000


@dataclass
class FakeSttClient:
    """Returns a scripted result per language hint (None = auto-detect); records calls."""

    results: dict[Lang | None, SttResult] = field(default_factory=dict)
    latency_s: float = 0.0
    calls: list[tuple[Lang | None, bool]] = field(default_factory=list)

    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult:
        """Return the scripted result for ``language`` (empty English text by default)."""
        self.calls.append((language, verbatim))
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        return self.results.get(language, SttResult(text="", lang=Lang.EN, confidence=0.0))


@dataclass
class FakePronClient:
    """Scores every word with the same accuracy, optionally slow or failing."""

    accuracy: float = 80.0
    latency_s: float = 0.0
    fail: bool = False
    calls: list[str] = field(default_factory=list)

    async def assess(self, audio_wav: bytes, *, reference: str) -> PronResult:
        """Return a uniform score for each word of ``reference``."""
        self.calls.append(reference)
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
        if self.fail:
            raise AdapterError(f"fake pronunciation failure for {reference!r}")
        words = tuple(WordScore(word, self.accuracy) for word in reference.split())
        return PronResult(accuracy=self.accuracy, words=words)


@dataclass
class FakeTtsClient:
    """Speaks a tone (pitch depends on language) whose length follows the text length."""

    sample_rate: int = 24000
    calls: list[tuple[str, Lang, float]] = field(default_factory=list)
    on_call: Callable[[str, Lang], None] | None = None

    async def stream(self, text: str, *, lang: Lang, speed: float = 1.0) -> AsyncIterator[bytes]:
        """Yield PCM16 mono chunks of a sine tone."""
        self.calls.append((text, lang, speed))
        if self.on_call:
            self.on_call(text, lang)
        total = int(len(text) * FAKE_SECONDS_PER_CHAR / speed * self.sample_rate)
        chunk = int(FAKE_CHUNK_SECONDS * self.sample_rate)
        step = 2 * math.pi * FAKE_TONE_HZ[lang] / self.sample_rate
        for start in range(0, total, chunk):
            samples = range(start, min(start + chunk, total))
            yield b"".join(
                int(FAKE_TONE_AMPLITUDE * math.sin(step * n)).to_bytes(2, "little", signed=True)
                for n in samples
            )
            await asyncio.sleep(0)
