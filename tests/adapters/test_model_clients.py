import io
import json
import wave
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    AudioEnginePronClient,
    AudioEngineSttClient,
    VoiceEngineTtsClient,
    parse_assess,
    parse_stt,
)
from voiceagent_engine.config.settings import ModelEndpoint, Settings
from voiceagent_engine.core.models import Lang

AUDIO = ModelEndpoint("stt", "https://a--audio-engine-web.modal.run", api_key=SecretStr("k1"))
TTS = ModelEndpoint("tts", "https://b--voice-engine.modal.run")


def make_http(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[ModelHttp, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    config = Settings(_env_file=None)
    return ModelHttp.from_settings(config, transport=httpx.MockTransport(record)), seen


TRANSCRIPT = {
    "text": " I would like a coffee.",
    "language": "en",
    "duration": 1.8,
    "language_probability": 1.0,
    "words": [
        {"word": " I", "start": 0.0, "end": 0.2, "probability": 0.9},
        {"word": " would", "start": 0.2, "end": 0.5, "probability": 0.5},
    ],
}


async def test_stt_posts_wav_with_language_and_api_key() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, json=TRANSCRIPT))
    result = await AudioEngineSttClient(http, AUDIO).transcribe(b"RIFF....", language=Lang.EN)
    req = seen[0]
    assert req.url.path == "/stt"
    assert req.url.params["language"] == "en"
    assert req.headers["X-API-Key"] == "k1"
    assert b'filename="utterance.wav"' in req.content
    assert result.text == "I would like a coffee."
    assert result.lang == "en"
    assert [w.word for w in result.words] == ["I", "would"]
    assert result.confidence == pytest.approx(0.7)


async def test_stt_without_language_asks_for_auto() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, json={**TRANSCRIPT, "language": "vi"}))
    result = await AudioEngineSttClient(http, AUDIO).transcribe(b"RIFF....")
    assert seen[0].url.params["language"] == "auto"
    assert result.lang == "vi"


def test_parse_stt_words_without_probability() -> None:
    body = {"text": "xin chào", "language": "vi", "words": [{"word": "xin", "probability": None}]}
    assert parse_stt(body).words[0].confidence == 1.0


def test_parse_stt_empty() -> None:
    result = parse_stt({"text": "", "language": "en", "words": []})
    assert (result.text, result.confidence, result.words) == ("", 0.0, ())


async def test_stt_server_error_is_adapter_error() -> None:
    http, _ = make_http(lambda r: httpx.Response(401, json={"detail": "Missing or wrong API key"}))
    with pytest.raises(AdapterError, match="HTTP 401"):
        await AudioEngineSttClient(http, AUDIO).transcribe(b"RIFF")


async def test_assess_sends_target_and_maps_scores() -> None:
    body = {
        "score": 72,
        "words": [
            {"word": "coffee", "ok": True, "tip": "", "score": 95, "error": None},
            {"word": "please", "ok": False, "tip": "...", "score": 30, "error": "heard:peace"},
        ],
    }
    http, seen = make_http(lambda r: httpx.Response(200, json=body))
    result = await AudioEnginePronClient(http, AUDIO).assess(b"RIFF", reference="coffee please")
    assert seen[0].url.path == "/assess"
    assert seen[0].url.params["target"] == "coffee please"
    assert result.accuracy == 72
    assert [(w.word, w.score, w.error) for w in result.words] == [
        ("coffee", 95, None),
        ("please", 30, "heard:peace"),
    ]


def test_parse_assess_older_server_without_word_scores() -> None:
    body = {
        "score": 50,
        "words": [
            {"word": "a", "ok": True, "tip": ""},
            {"word": "b", "ok": False, "tip": "This word was missing."},
            {"word": "c", "ok": False, "tip": "x", "phonemes": {"score": 40}},
        ],
    }
    words = parse_assess(body).words
    assert [(w.score, w.error) for w in words] == [
        (100.0, None),
        (0.0, "This word was missing."),
        (40.0, "x"),
    ]


async def test_tts_streams_pcm_and_keeps_whole_samples() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, content=b"\x01\x02\x03\x04\x05"))
    client = VoiceEngineTtsClient(http, TTS, voices={Lang.VI: "giọng nữ miền Bắc"})
    chunks = [c async for c in client.stream("Xin chào", lang=Lang.VI)]
    body = json.loads(seen[0].content)
    assert seen[0].url.path == "/v1/audio/speech"
    assert body == {
        "input": "Xin chào",
        "language": "vi",
        "response_format": "pcm",
        "stream": True,
        "speed": 1.0,
        "voice": "giọng nữ miền Bắc",
    }
    assert b"".join(chunks) == b"\x01\x02\x03\x04"
    assert all(len(c) % 2 == 0 for c in chunks)


def make_wav(frames: bytes, *, rate: int = 48000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)
    return buffer.getvalue()


async def test_tts_slow_segment_requests_whole_wav_and_yields_its_pcm() -> None:
    # The server ignores speed when streaming, so slowed text must use the WAV path.
    pcm = bytes(range(256)) * 50  # 12800 bytes = 6400 samples, more than one chunk
    http, seen = make_http(lambda r: httpx.Response(200, content=make_wav(pcm)))
    client = VoiceEngineTtsClient(http, TTS)
    chunks = [c async for c in client.stream("I would like a coffee.", lang=Lang.EN, speed=0.75)]
    body = json.loads(seen[0].content)
    assert (body["stream"], body["response_format"], body["speed"]) == (False, "wav", 0.75)
    assert b"".join(chunks) == pcm
    assert len(chunks) > 1
    assert all(len(c) % 2 == 0 for c in chunks)


@pytest.mark.parametrize(
    "content",
    [make_wav(b"\x00\x00", rate=24000), make_wav(b"\x00\x00" * 2, channels=2), b"not a wav"],
)
async def test_tts_slow_segment_rejects_unexpected_wav(content: bytes) -> None:
    http, _ = make_http(lambda r: httpx.Response(200, content=content))
    client = VoiceEngineTtsClient(http, TTS)
    with pytest.raises(AdapterError):
        _ = [c async for c in client.stream("Hello", lang=Lang.EN, speed=0.75)]


def test_tts_body_without_voice_uses_server_default() -> None:
    http, _ = make_http(lambda r: httpx.Response(200))
    body = VoiceEngineTtsClient(http, TTS).request_body("Hello", Lang.EN, 1.0)
    assert "voice" not in body
