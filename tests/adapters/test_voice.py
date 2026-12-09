import base64
from pathlib import Path

import httpx
import pytest

from voiceagent_engine.adapters import voice as voice_module
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.voice import (
    describe_source,
    download_clip,
    encode_voice,
    load_voice,
    persona_voice,
)
from voiceagent_engine.config.settings import ConfigError, ModelEndpoint, Settings


def test_encode_voice_base64_and_blank_transcript_is_none() -> None:
    voice = encode_voice(b"clip", "   ")
    assert base64.b64decode(voice.ref_audio_base64) == b"clip"
    assert voice.prompt_text is None


def test_encode_voice_rejects_empty_clip() -> None:
    with pytest.raises(ConfigError, match="empty"):
        encode_voice(b"")


def test_encode_voice_rejects_clip_too_large_for_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_module, "MAX_REF_AUDIO_BASE64_CHARS", 8)
    with pytest.raises(ConfigError, match="at most"):
        encode_voice(b"0123456789")


def test_load_voice_reads_the_file_once(tmp_path: Path) -> None:
    path = tmp_path / "voice.wav"
    path.write_bytes(b"RIFF clip")
    first = load_voice(str(path), "Xin chào")
    path.write_bytes(b"changed")
    assert load_voice(str(path), "Xin chào") is first
    assert first.prompt_text == "Xin chào"


CLIP_URL = "https://voices.example.com/personas/emma.mp3"


def serve(monkeypatch: pytest.MonkeyPatch, handler: httpx.MockTransport) -> None:
    """Route httpx.stream (used by download_clip) through a mock transport."""
    client = httpx.Client(transport=handler)
    monkeypatch.setattr(voice_module.httpx, "stream", client.stream)


def test_load_voice_downloads_a_clip_url_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=b"ID3 clip")

    serve(monkeypatch, httpx.MockTransport(handler))
    first = load_voice(CLIP_URL + "?v=1")
    assert base64.b64decode(first.ref_audio_base64) == b"ID3 clip"
    assert load_voice(CLIP_URL + "?v=1") is first
    assert len(calls) == 1


def test_download_clip_reports_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(403)))
    with pytest.raises(ConfigError, match="HTTP 403"):
        download_clip(CLIP_URL)


def test_download_clip_stops_at_the_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(voice_module, "MAX_REF_AUDIO_BASE64_CHARS", 8)
    chunks = [b"x" * 10] * 100  # 1000 bytes, arriving in pieces as from a real server

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=iter(chunks))

    serve(monkeypatch, httpx.MockTransport(handler))
    assert len(download_clip(CLIP_URL)) < 100


def test_load_voice_error_hides_the_url_query(monkeypatch: pytest.MonkeyPatch) -> None:
    serve(monkeypatch, httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(ConfigError) as error:
        load_voice(CLIP_URL + "?X-Amz-Signature=secret")
    assert "secret" not in str(error.value)
    assert CLIP_URL in str(error.value)


def test_describe_source_keeps_file_paths() -> None:
    assert describe_source("voices/emma.mp3") == "voices/emma.mp3"


def voice_api(handler: object) -> tuple[ModelHttp, ModelEndpoint]:
    """The host's persona-voice API behind a mock transport."""
    settings = Settings(
        _env_file=None, voice_api_url="https://web.example.com/api/personas/", voice_api_key="k"
    )
    http = ModelHttp.from_settings(settings, transport=httpx.MockTransport(handler))
    endpoint = settings.voice_endpoint()
    assert endpoint is not None
    return http, endpoint


async def test_persona_voice_fetches_the_clip_with_the_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"ID3 persona")

    http, endpoint = voice_api(handler)
    voice = await persona_voice(http, endpoint, "lan")
    assert voice is not None and base64.b64decode(voice.ref_audio_base64) == b"ID3 persona"
    assert voice.prompt_text is None  # Voice Cloning, not Ultimate Cloning
    assert str(seen[0].url) == "https://web.example.com/api/personas/lan/clip"
    assert seen[0].headers["X-API-Key"] == "k"


@pytest.mark.parametrize("status", [204, 401, 404, 503])
async def test_persona_voice_falls_back_to_the_default(status: int) -> None:
    http, endpoint = voice_api(lambda request: httpx.Response(status))
    assert await persona_voice(http, endpoint, "lan") is None


async def test_persona_voice_needs_a_persona_and_the_api() -> None:
    http, endpoint = voice_api(lambda request: httpx.Response(200, content=b"clip"))
    assert await persona_voice(http, endpoint, None) is None
    assert await persona_voice(http, None, "lan") is None
