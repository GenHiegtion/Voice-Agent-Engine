"""Interfaces to the team's model servers (STT, pronunciation, TTS).

Each feature is one multilingual model. Real HTTP clients implement these Protocols;
the pipeline only depends on them, so swapping a model never touches pipeline code.
"""

from collections.abc import AsyncIterator
from typing import Protocol

from voiceagent_engine.core.models import Lang, PronResult, SttResult


class AdapterError(Exception):
    """A model server call failed (network, timeout, bad response)."""


class SttClient(Protocol):
    """Batch multilingual speech-to-text: one call per complete utterance."""

    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult:
        """Transcribe a WAV utterance. Raises AdapterError on failure.

        Args:
            audio_wav: The utterance as a WAV file (16-bit mono).
            language: Force this language, or None to let the model detect it
                (the result's ``lang`` then reports what it detected).
            verbatim: Keep disfluencies and grammar errors as spoken instead of
                letting the model normalise them (used to judge the user's answers).
        """
        ...


class PronClient(Protocol):
    """Pronunciation assessment against a reference sentence."""

    async def assess(self, audio_wav: bytes, *, reference: str) -> PronResult:
        """Score the utterance word by word. Raises AdapterError on failure."""
        ...


class TtsClient(Protocol):
    """Streaming multilingual text-to-speech producing PCM16 mono at the configured rate."""

    def stream(self, text: str, *, lang: Lang, speed: float = 1.0) -> AsyncIterator[bytes]:
        """Yield raw PCM chunks; stopping iteration must cancel generation server-side."""
        ...
