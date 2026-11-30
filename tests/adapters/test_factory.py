from pathlib import Path

import pytest

from voiceagent_engine.adapters.factory import build_clients, check_config
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    AudioEnginePronClient,
    AudioEngineSttClient,
    VoiceCloneTtsClient,
)
from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import Lang, TeacherVoice

TTS_URL = "https://b--tts.modal.run"


@pytest.fixture
def ref_clip(tmp_path: Path) -> Path:
    path = tmp_path / "teacher.mp3"
    path.write_bytes(b"ID3 fake clip")
    return path


def test_build_clients_without_urls_uses_fakes() -> None:
    config = Settings(_env_file=None)
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, FakeSttClient)
    assert isinstance(clients.pron, FakePronClient)
    assert isinstance(clients.tts, FakeTtsClient)


def test_build_clients_with_urls_uses_real_clients(ref_clip: Path) -> None:
    config = Settings(
        _env_file=None,
        stt_url="https://a--stt.modal.run",
        pron_url="https://a--stt.modal.run",
        tts_url=TTS_URL,
        tts_ref_audio=ref_clip,
    )
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, AudioEngineSttClient)
    assert isinstance(clients.pron, AudioEnginePronClient)
    assert isinstance(clients.tts, VoiceCloneTtsClient)


def test_build_clients_prefers_the_lesson_teacher_voice(ref_clip: Path) -> None:
    config = Settings(_env_file=None, tts_url=TTS_URL, tts_ref_audio=ref_clip)
    teacher = TeacherVoice("dGVhY2hlcg==", "Hello class")
    clients = build_clients(config, ModelHttp.from_settings(config), voice=teacher)
    assert isinstance(clients.tts, VoiceCloneTtsClient)
    body = clients.tts.request_body("Hi", Lang.EN, 1.0)
    assert (body["ref_audio_base64"], body["prompt_text"]) == ("dGVhY2hlcg==", "Hello class")


def test_check_config_tts_rate_must_match_server(ref_clip: Path) -> None:
    config = Settings(
        _env_file=None, tts_url=TTS_URL, tts_ref_audio=ref_clip, tts_sample_rate=24000
    )
    with pytest.raises(ConfigError, match="VA_TTS_SAMPLE_RATE"):
        check_config(config)


def test_check_config_tts_needs_a_default_voice() -> None:
    with pytest.raises(ConfigError, match="VA_TTS_REF_AUDIO"):
        check_config(Settings(_env_file=None, tts_url=TTS_URL))


def test_check_config_tts_default_voice_must_be_readable(tmp_path: Path) -> None:
    config = Settings(_env_file=None, tts_url=TTS_URL, tts_ref_audio=tmp_path / "missing.mp3")
    with pytest.raises(ConfigError, match="cannot read"):
        check_config(config)


def test_check_config_stt_alone_is_fine() -> None:
    check_config(Settings(_env_file=None, stt_url="https://a--stt.modal.run"))
