"""Real clients for the team's model servers.

- STT and pronunciation: a speech service (``POST /stt``, ``POST /assess``).
- TTS: a voice-cloning service (``POST /clone``) that speaks in the voice of a
  reference clip sent with every request: NDJSON-streamed PCM at normal speed, a
  whole WAV when the segment must be slowed down.

Each client only maps requests and responses; auth, timeouts and retries live in
``ModelHttp``.
"""

import base64
import binascii
import contextlib
import io
import json
import logging
import wave
from collections.abc import AsyncIterator
from typing import Any

import httpx

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModelEndpoint
from voiceagent_engine.core.models import (
    Lang,
    PronResult,
    SttResult,
    VoiceProfile,
    WordConfidence,
    WordScore,
)

logger = logging.getLogger(__name__)

STT_PATH = "/stt"
ASSESS_PATH = "/assess"
CLONE_PATH = "/clone"
# The speech service reports per-word probability only for Whisper; Qwen3-ASR gives none.
UNKNOWN_WORD_CONFIDENCE = 1.0
# Sample rate the voice-cloning TTS service produces; it does not resample.
CLONE_SAMPLE_RATE = 48000
NORMAL_SPEED = 1.0
PCM16_SAMPLE_WIDTH = 2
# Size of the chunks a whole (slowed-down) WAV is split into before yielding.
WAV_CHUNK_SECONDS = 0.1
# The service only changes speed for whole-file requests, which it caps at this length.
MAX_WHOLE_FILE_CHARS = 500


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
    """Map the speech service's transcript JSON to SttResult."""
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
    """Map the speech service's /assess JSON to PronResult.

    Newer speech service versions send ``score`` (0–100) and a short ``error`` per word;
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


class HttpSttClient:
    """SttClient over the speech service ``POST /stt`` (multipart WAV)."""

    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint):
        """Use ``endpoint`` (speech service base URL) through the shared transport."""
        self._http = http
        self._endpoint = endpoint

    async def transcribe(
        self, audio_wav: bytes, *, language: Lang | None = None, verbatim: bool = False
    ) -> SttResult:
        """Transcribe one utterance; ``language=None`` asks the server to detect it.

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


class HttpPronClient:
    """PronClient over the speech service ``POST /assess?target=...``."""

    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint):
        """Use ``endpoint`` (speech service base URL) through the shared transport."""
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


def _ndjson_message(line: bytes, endpoint: ModelEndpoint) -> dict[str, Any]:
    try:
        message = json.loads(line)
    except ValueError as e:
        raise AdapterError(f"{endpoint.name}: stream line is not JSON") from e
    if not isinstance(message, dict):
        raise AdapterError(f"{endpoint.name}: unexpected stream message shape")
    return message


def _b64decode(value: object, what: str, endpoint: ModelEndpoint) -> bytes:
    if not isinstance(value, str):
        raise AdapterError(f"{endpoint.name}: {what} is missing")
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as e:
        raise AdapterError(f"{endpoint.name}: {what} is not valid Base64") from e


class VoiceCloneTtsClient:
    """TtsClient over the voice-cloning service ``POST /clone``, in one reference voice.

    Every request carries the voice's reference clip; the service caches it by
    content, so repeating it costs upload time only. Normal speed streams NDJSON
    messages: ``meta`` (sample rate), ``audio`` (Base64 PCM16 mono), then ``done``
    or ``error``. The service changes speed only for whole-file requests, so
    slowed-down segments (``<en slow>``) get a WAV back and are split into chunks;
    they are short model sentences, usually pre-synthesized into the cache anyway.
    """

    def __init__(
        self,
        http: ModelHttp,
        endpoint: ModelEndpoint,
        *,
        voice: VoiceProfile,
        sample_rate: int = CLONE_SAMPLE_RATE,
    ):
        """Speak in ``voice``; ``sample_rate`` is what the pipeline expects."""
        self._http = http
        self._endpoint = endpoint
        self._voice = voice
        self._sample_rate = sample_rate

    def request_body(self, text: str, lang: Lang, speed: float) -> dict[str, Any]:
        """JSON body for one segment: streamed at normal speed, else a whole file."""
        streaming = speed == NORMAL_SPEED or len(text) > MAX_WHOLE_FILE_CHARS
        body: dict[str, Any] = {
            "text": text,
            "ref_audio_base64": self._voice.ref_audio_base64,
            "language": lang.value,
            "stream": streaming,
        }
        if self._voice.prompt_text:
            body["prompt_text"] = self._voice.prompt_text
        if not streaming:
            body["speed"] = speed
        return body

    async def stream(
        self, text: str, *, lang: Lang, speed: float = NORMAL_SPEED
    ) -> AsyncIterator[bytes]:
        """Yield PCM16 mono chunks, each a whole number of samples."""
        body = self.request_body(text, lang, speed)
        if not body["stream"]:
            async for chunk in self._whole_file(body):
                yield chunk
            return
        if speed != NORMAL_SPEED:
            logger.warning(
                "%s: %d-char segment is too long to slow down; speaking it at normal speed",
                self._endpoint.name,
                len(text),
            )
        async with contextlib.aclosing(self._messages(body)) as messages:
            async for message in messages:
                kind = message.get("type")
                if kind == "meta":
                    self._check_rate(message.get("sample_rate"))
                elif kind == "audio":
                    pcm = _b64decode(message.get("chunk"), "audio chunk", self._endpoint)
                    if len(pcm) % PCM16_SAMPLE_WIDTH:
                        raise AdapterError(f"{self._endpoint.name}: audio chunk has a half sample")
                    if pcm:
                        yield pcm
                elif kind == "done":
                    return
                elif kind == "error":
                    raise AdapterError(
                        f"{self._endpoint.name}: synthesis failed: "
                        f"{message.get('error_code')}: {message.get('message')}"
                    )
        raise AdapterError(f"{self._endpoint.name}: stream ended without a done message")

    def _check_rate(self, rate: object) -> None:
        if rate != self._sample_rate:
            raise AdapterError(
                f"{self._endpoint.name}: service streams {rate} Hz but VA_TTS_SAMPLE_RATE is "
                f"{self._sample_rate}"
            )

    async def _messages(self, body: dict[str, Any]) -> AsyncIterator[dict[str, Any]]:
        buffer = b""
        async with contextlib.aclosing(
            self._http.stream(self._endpoint, path=CLONE_PATH, json=body)
        ) as chunks:
            async for chunk in chunks:
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                for line in lines:
                    if line.strip():
                        yield _ndjson_message(line, self._endpoint)
        if buffer.strip():
            yield _ndjson_message(buffer, self._endpoint)

    async def _whole_file(self, body: dict[str, Any]) -> AsyncIterator[bytes]:
        response = await self._http.post(self._endpoint, path=CLONE_PATH, json=body)
        result = _json(response, self._endpoint)
        wav_bytes = _b64decode(result.get("audio_base64"), "audio_base64", self._endpoint)
        pcm = wav_to_pcm16(wav_bytes, sample_rate=self._sample_rate, endpoint=self._endpoint)
        chunk = int(WAV_CHUNK_SECONDS * self._sample_rate) * PCM16_SAMPLE_WIDTH
        for start in range(0, len(pcm), chunk):
            yield pcm[start : start + chunk]
