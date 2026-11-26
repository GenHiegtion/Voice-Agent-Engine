import pytest

from voiceagent_engine.adapters.factory import build_clients, check_config
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    AudioEnginePronClient,
    AudioEngineSttClient,
    VoiceEngineTtsClient,
)
from voiceagent_engine.config.settings import ConfigError, Settings


def test_build_clients_without_urls_uses_fakes() -> None:
    config = Settings(_env_file=None)
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, FakeSttClient)
    assert isinstance(clients.pron, FakePronClient)
    assert isinstance(clients.tts, FakeTtsClient)


def test_build_clients_with_urls_uses_real_clients() -> None:
    config = Settings(
        _env_file=None,
        stt_url="https://a--audio-engine-web.modal.run",
        pron_url="https://a--audio-engine-web.modal.run",
        tts_url="https://b--voice-engine.modal.run",
        tts_sample_rate=48000,
    )
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, AudioEngineSttClient)
    assert isinstance(clients.pron, AudioEnginePronClient)
    assert isinstance(clients.tts, VoiceEngineTtsClient)


def test_check_config_tts_rate_must_match_server() -> None:
    config = Settings(_env_file=None, tts_url="https://b--voice-engine.modal.run")
    with pytest.raises(ConfigError, match="VA_TTS_SAMPLE_RATE"):
        check_config(config)


def test_check_config_stt_alone_is_fine() -> None:
    check_config(Settings(_env_file=None, stt_url="https://a--audio-engine-web.modal.run"))
