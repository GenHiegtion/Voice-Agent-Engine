from pathlib import Path

import pytest

from voiceagent_engine.adapters.factory import build_clients, check_config
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    HttpPronClient,
    HttpSttClient,
    VoiceCloneTtsClient,
)
from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import Lang, VoiceProfile

TTS_URL = "https://b--tts.modal.run"


@pytest.fixture
def ref_clip(tmp_path: Path) -> str:
    path = tmp_path / "voice.mp3"
    path.write_bytes(b"ID3 fake clip")
    return str(path)


def test_build_clients_without_urls_uses_fakes() -> None:
    config = Settings(_env_file=None)
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, FakeSttClient)
    assert isinstance(clients.pron, FakePronClient)
    assert isinstance(clients.tts, FakeTtsClient)


def test_build_clients_with_urls_uses_real_clients(ref_clip: str) -> None:
    config = Settings(
        _env_file=None,
        stt_url="https://a--stt.modal.run",
        pron_url="https://a--stt.modal.run",
        tts_url=TTS_URL,
        tts_ref_audio=ref_clip,
    )
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, HttpSttClient)
    assert isinstance(clients.pron, HttpPronClient)
    assert isinstance(clients.tts, VoiceCloneTtsClient)


def test_build_clients_prefers_the_session_voice(ref_clip: str) -> None:
    config = Settings(_env_file=None, tts_url=TTS_URL, tts_ref_audio=ref_clip)
    session_voice = VoiceProfile("Y3VzdG9t", "Hello there")
    clients = build_clients(config, ModelHttp.from_settings(config), voice=session_voice)
    assert isinstance(clients.tts, VoiceCloneTtsClient)
    body = clients.tts.request_body("Hi", Lang.EN, 1.0)
    assert (body["ref_audio_base64"], body["prompt_text"]) == ("Y3VzdG9t", "Hello there")


def test_check_config_tts_rate_must_match_server(ref_clip: str) -> None:
    config = Settings(
        _env_file=None, tts_url=TTS_URL, tts_ref_audio=ref_clip, tts_sample_rate=24000
    )
    with pytest.raises(ConfigError, match="VA_TTS_SAMPLE_RATE"):
        check_config(config)


def test_check_config_tts_needs_a_default_voice() -> None:
    with pytest.raises(ConfigError, match="VA_TTS_REF_AUDIO"):
        check_config(Settings(_env_file=None, tts_url=TTS_URL))


def test_check_config_tts_default_voice_must_be_readable(tmp_path: Path) -> None:
    config = Settings(_env_file=None, tts_url=TTS_URL, tts_ref_audio=str(tmp_path / "missing.mp3"))
    with pytest.raises(ConfigError, match="reference clip .*missing.mp3"):
        check_config(config)


def test_check_config_stt_alone_is_fine() -> None:
    check_config(Settings(_env_file=None, stt_url="https://a--stt.modal.run"))
