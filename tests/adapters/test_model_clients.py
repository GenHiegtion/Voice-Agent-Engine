import base64
import io
import json
import wave
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from pydantic import SecretStr

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    AudioEnginePronClient,
    AudioEngineSttClient,
    VoiceCloneTtsClient,
    parse_assess,
    parse_stt,
)
from voiceagent_engine.config.settings import ModelEndpoint, Settings
from voiceagent_engine.core.models import Lang, TeacherVoice

AUDIO = ModelEndpoint("stt", "https://a--stt.modal.run", api_key=SecretStr("k1"))
TTS = ModelEndpoint("tts", "https://b--tts.modal.run")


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


VOICE = TeacherVoice(ref_audio_base64="Y2xpcA==", prompt_text="Hello, I am your teacher.")


def ndjson(*messages: dict[str, object]) -> bytes:
    return b"".join(json.dumps(m).encode() + b"\n" for m in messages)


def audio(pcm: bytes, index: int = 0) -> dict[str, object]:
    return {"type": "audio", "index": index, "chunk": base64.b64encode(pcm).decode()}


META = {"type": "meta", "sample_rate": 48000, "channels": 1, "format": "pcm_s16le"}
DONE = {"type": "done", "total_chunks": 2, "metrics": {}}


async def test_tts_streams_ndjson_audio_in_the_teacher_voice() -> None:
    body = ndjson(META, audio(b"\x01\x02"), audio(b"\x03\x04\x05\x06", 1), DONE)
    http, seen = make_http(lambda r: httpx.Response(200, content=body))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    chunks = [c async for c in client.stream("Xin chào", lang=Lang.VI)]
    assert seen[0].url.path == "/clone"
    assert json.loads(seen[0].content) == {
        "text": "Xin chào",
        "ref_audio_base64": "Y2xpcA==",
        "prompt_text": "Hello, I am your teacher.",
        "language": "vi",
        "stream": True,
    }
    assert chunks == [b"\x01\x02", b"\x03\x04\x05\x06"]


async def test_tts_parses_lines_split_across_network_chunks() -> None:
    body = ndjson(META, audio(b"\x01\x02\x03\x04"), DONE)

    async def trickle() -> AsyncIterator[bytes]:
        for start in range(0, len(body), 7):
            yield body[start : start + 7]

    http, _ = make_http(lambda r: httpx.Response(200, content=trickle()))
    client = VoiceCloneTtsClient(http, TTS, voice=TeacherVoice("Y2xpcA=="))
    chunks = [c async for c in client.stream("Hello", lang=Lang.EN)]
    assert b"".join(chunks) == b"\x01\x02\x03\x04"


def test_tts_body_without_transcript_or_speed() -> None:
    http, _ = make_http(lambda r: httpx.Response(200))
    body = VoiceCloneTtsClient(http, TTS, voice=TeacherVoice("Y2xpcA==")).request_body(
        "Hello", Lang.EN, 1.0
    )
    assert "prompt_text" not in body
    assert "speed" not in body  # the service rejects speed != 1 when streaming


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (
            ndjson(
                META,
                audio(b"\x01\x02"),
                {"type": "error", "error_code": "CUDA_OOM", "message": "x"},
            ),
            "CUDA_OOM",
        ),
        (ndjson(META, audio(b"\x01\x02")), "without a done"),
        (ndjson({**META, "sample_rate": 24000}, DONE), "24000 Hz"),
        (ndjson(META, audio(b"\x01")), "half sample"),
        (b"not json\n", "not JSON"),
    ],
)
async def test_tts_stream_failures_raise_adapter_error(body: bytes, match: str) -> None:
    http, _ = make_http(lambda r: httpx.Response(200, content=body))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    with pytest.raises(AdapterError, match=match):
        _ = [c async for c in client.stream("Hello", lang=Lang.EN)]


async def test_tts_error_before_audio_is_an_http_error() -> None:
    error = {"type": "error", "error_code": "REF_AUDIO_TOO_SHORT", "message": "clip < 1 s"}
    http, _ = make_http(lambda r: httpx.Response(400, json=error))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    with pytest.raises(AdapterError, match="REF_AUDIO_TOO_SHORT"):
        _ = [c async for c in client.stream("Hello", lang=Lang.EN)]


def make_wav(frames: bytes, *, rate: int = 48000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)
    return buffer.getvalue()


def whole_file(wav: bytes) -> dict[str, object]:
    return {
        "status": "success",
        "audio_base64": base64.b64encode(wav).decode(),
        "format": "wav",
        "sample_rate": 48000,
        "metrics": {},
    }


async def test_tts_slow_segment_requests_whole_file_and_yields_its_pcm() -> None:
    # The service changes speed only for whole-file requests.
    pcm = bytes(range(256)) * 50  # 12800 bytes = 6400 samples, more than one chunk
    http, seen = make_http(lambda r: httpx.Response(200, json=whole_file(make_wav(pcm))))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    chunks = [c async for c in client.stream("I would like a coffee.", lang=Lang.EN, speed=0.75)]
    body = json.loads(seen[0].content)
    assert (body["stream"], body["speed"]) == (False, 0.75)
    assert b"".join(chunks) == pcm
    assert len(chunks) > 1
    assert all(len(c) % 2 == 0 for c in chunks)


async def test_tts_slow_segment_too_long_for_whole_file_streams_at_normal_speed() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, content=ndjson(META, DONE)))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    _ = [c async for c in client.stream("a" * 501, lang=Lang.EN, speed=0.75)]
    body = json.loads(seen[0].content)
    assert body["stream"] is True
    assert "speed" not in body


@pytest.mark.parametrize(
    "result",
    [
        whole_file(make_wav(b"\x00\x00", rate=24000)),
        whole_file(make_wav(b"\x00\x00" * 2, channels=2)),
        whole_file(b"not a wav"),
        {"status": "success", "audio_base64": "%%%"},
        {"status": "success"},
    ],
)
async def test_tts_slow_segment_rejects_unexpected_result(result: dict[str, object]) -> None:
    http, _ = make_http(lambda r: httpx.Response(200, json=result))
    client = VoiceCloneTtsClient(http, TTS, voice=VOICE)
    with pytest.raises(AdapterError):
        _ = [c async for c in client.stream("Hello", lang=Lang.EN, speed=0.75)]
