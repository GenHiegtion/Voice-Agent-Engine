import pytest

from voiceagent_engine.adapters.factory import build_clients, check_config
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ConfigError, Settings


def test_build_clients_without_urls_uses_fakes() -> None:
    config = Settings(_env_file=None)
    clients = build_clients(config, ModelHttp.from_settings(config))
    assert isinstance(clients.stt, FakeSttClient)
    assert isinstance(clients.pron, FakePronClient)
    assert isinstance(clients.tts, FakeTtsClient)


@pytest.mark.parametrize("field", ["stt_url", "pron_url", "tts_url"])
def test_check_config_url_without_real_client_fails_fast(field: str) -> None:
    config = Settings(_env_file=None, **{field: "https://team--x.modal.run"})
    with pytest.raises(ConfigError, match=f"VA_{field.upper()} set"):
        check_config(config)
