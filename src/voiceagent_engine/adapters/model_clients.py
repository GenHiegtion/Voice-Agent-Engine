"""Real clients for the team's model servers.

- STT and pronunciation: Audio-Engine (``POST /stt``, ``POST /assess``).
- TTS: Multilingual-Voice-Engine (``POST /v1/audio/speech``): streamed raw PCM at
  normal speed, a whole WAV when the segment must be slowed down.

Each client only maps requests and responses; auth, timeouts and retries live in
``ModelHttp``.
"""

import io
import logging
import wave
from collections.abc import AsyncIterator
from typing import Any

import httpx

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModelEndpoint
from voiceagent_engine.core.models import Lang, PronResult, SttResult, WordConfidence, WordScore

logger = logging.getLogger(__name__)

STT_PATH = "/stt"
ASSESS_PATH = "/assess"
SPEECH_PATH = "/v1/audio/speech"
# Audio-Engine reports per-word probability only for Whisper; Qwen3-ASR gives none.
UNKNOWN_WORD_CONFIDENCE = 1.0
# Sample rate Multilingual-Voice-Engine (VoxCPM2) produces; it does not resample.
VOICE_ENGINE_SAMPLE_RATE = 48000
NORMAL_SPEED = 1.0
PCM16_SAMPLE_WIDTH = 2
# Size of the chunks a whole (slowed-down) WAV is split into before yielding.
WAV_CHUNK_SECONDS = 0.1


def _json(response: httpx.Response, endpoint: ModelEndpoint) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as e:
        raise AdapterError(f"{endpoint.name}: response is not JSON") from e
    if not isinstance(body, dict):
        raise AdapterError(f"{endpoint.name}: unexpected response shape")
    return body


def _wav_file(audio_wav: bytes) -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("utterance.wav", audio_wav, "audio/wav")}


def parse_stt(body: dict[str, Any]) -> SttResult:
    """Map Audio-Engine's Transcript JSON to SttResult."""
    words = tuple(
        WordConfidence(
            word=str(w.get("word", "")).strip(),
            confidence=(
                float(w["probability"])
                if w.get("probability") is not None
                else UNKNOWN_WORD_CONFIDENCE
            ),
        )
        for w in body.get("words") or []
        if str(w.get("word", "")).strip()
    )
    if words:
        confidence = sum(w.confidence for w in words) / len(words)
    else:
        confidence = float(body.get("language_probability", 0.0)) if body.get("text") else 0.0
    return SttResult(
        text=str(body.get("text", "")).strip(),
        lang=str(body.get("language", "")),
        confidence=confidence,
        words=words,
    )


def parse_assess(body: dict[str, Any]) -> PronResult:
    """Map Audio-Engine's /assess JSON to PronResult.

    Newer Audio-Engine versions send ``score`` (0–100) and a short ``error`` per word;
    older ones only ``ok`` / ``tip``, so derive a rough score from those.
    """
    words = []
    for w in body.get("words") or []:
        if "score" in w:
            score = float(w["score"])
        elif (phonemes := w.get("phonemes")) and "score" in phonemes:
            score = float(phonemes["score"])
        else:
            score = 100.0 if w.get("ok") else 0.0
        error = w.get("error") or (None if w.get("ok") else (w.get("tip") or None))
        words.append(WordScore(word=str(w.get("word", "")), score=score, error=error))
    return PronResult(accuracy=float(body.get("score", 0.0)), words=tuple(words))


def wav_to_pcm16(wav_bytes: bytes, *, sample_rate: int, endpoint: ModelEndpoint) -> bytes:
    """Raw PCM16 mono frames of a WAV file; AdapterError if its format is not that."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
            frames = wav.readframes(wav.getnframes())
    except (wave.Error, EOFError) as e:
        raise AdapterError(f"{endpoint.name}: response is not a readable WAV file") from e
    if (channels, width, rate) != (1, PCM16_SAMPLE_WIDTH, sample_rate):
        raise AdapterError(
            f"{endpoint.name}: expected 16-bit mono WAV at {sample_rate} Hz, got "
            f"{channels} channel(s), {width * 8}-bit at {rate} Hz"
        )
    return frames


class AudioEngineSttClient:
    """SttClient over Audio-Engine ``POST /stt`` (multipart WAV)."""

    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint):
        """Use ``endpoint`` (Audio-Engine base URL) through the shared transport."""
        self._http = http
        self._endpoint = endpoint

    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult:
        """Transcribe one utterance; ``language=None`` asks Audio-Engine to detect it.

        ``verbatim`` has no server-side switch yet: Whisper already keeps most
        disfluencies and grammar errors as spoken.
        """
        response = await self._http.post(
            self._endpoint,
            path=STT_PATH,
            files=_wav_file(audio_wav),
            params={"language": language.value if language else "auto"},
        )
        return parse_stt(_json(response, self._endpoint))


class AudioEnginePronClient:
    """PronClient over Audio-Engine ``POST /assess?target=...``."""

    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint):
        """Use ``endpoint`` (Audio-Engine base URL) through the shared transport."""
        self._http = http
        self._endpoint = endpoint

    async def assess(self, audio_wav: bytes, *, reference: str) -> PronResult:
        """Score the utterance against ``reference`` word by word."""
        response = await self._http.post(
            self._endpoint,
            path=ASSESS_PATH,
            files=_wav_file(audio_wav),
            params={"target": reference},
        )
        return parse_assess(_json(response, self._endpoint))


class VoiceEngineTtsClient:
    """TtsClient over Multilingual-Voice-Engine's OpenAI-style speech endpoint.

    Normal speed streams raw PCM16 mono. The server's streaming path ignores
    ``speed``, so slowed-down segments (``<en slow>``) ask for a whole WAV, which
    the server time-stretches, then split it into PCM chunks. Those segments are
    short model sentences and usually already pre-synthesized into the cache.
    The server produces the model's own rate (48 kHz for VoxCPM2), so
    ``VA_TTS_SAMPLE_RATE`` must match it.
    """

    def __init__(
        self,
        http: ModelHttp,
        endpoint: ModelEndpoint,
        *,
        voices: dict[Lang, str | None] | None = None,
        sample_rate: int = VOICE_ENGINE_SAMPLE_RATE,
    ):
        """``voices`` maps a language to a voice description (None = server default)."""
        self._http = http
        self._endpoint = endpoint
        self._voices = voices or {}
        self._sample_rate = sample_rate

    def request_body(self, text: str, lang: Lang, speed: float) -> dict[str, Any]:
        """JSON body for one segment: streamed PCM at normal speed, else a whole WAV."""
        streaming = speed == NORMAL_SPEED
        body: dict[str, Any] = {
            "input": text,
            # Only picks the server's sentence-splitting rules; the model detects language.
            "language": lang.value,
            "response_format": "pcm" if streaming else "wav",
            "stream": streaming,
            "speed": speed,
        }
        if voice := self._voices.get(lang):
            body["voice"] = voice
        return body

    async def stream(
        self, text: str, *, lang: Lang, speed: float = NORMAL_SPEED
    ) -> AsyncIterator[bytes]:
        """Yield PCM16 chunks, each a whole number of samples."""
        body = self.request_body(text, lang, speed)
        if not body["stream"]:
            async for chunk in self._slowed(body):
                yield chunk
            return
        leftover = b""
        async for chunk in self._http.stream(self._endpoint, path=SPEECH_PATH, json=body):
            data = leftover + chunk
            cut = len(data) - len(data) % PCM16_SAMPLE_WIDTH
            leftover = data[cut:]
            if cut:
                yield data[:cut]

    async def _slowed(self, body: dict[str, Any]) -> AsyncIterator[bytes]:
        response = await self._http.post(self._endpoint, path=SPEECH_PATH, json=body)
        pcm = wav_to_pcm16(response.content, sample_rate=self._sample_rate, endpoint=self._endpoint)
        chunk = int(WAV_CHUNK_SECONDS * self._sample_rate) * PCM16_SAMPLE_WIDTH
        for start in range(0, len(pcm), chunk):
            yield pcm[start : start + chunk]
