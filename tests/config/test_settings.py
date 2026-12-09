import pytest
from pydantic import ValidationError

from voiceagent_engine.config.settings import ConfigError, Settings


@pytest.mark.parametrize("service", ["stt", "pron", "tts"])
def test_modal_key_without_secret_is_rejected(service: str) -> None:
    env = f"VA_{service.upper()}_MODAL"
    with pytest.raises(ValidationError, match=f"{env}_KEY and {env}_SECRET"):
        Settings(_env_file=None, **{f"{service}_modal_key": "wk-1"})


def test_model_endpoints_carry_their_own_tokens() -> None:
    config = Settings(
        _env_file=None,
        stt_url="https://alice--stt.modal.run",
        stt_modal_key="wk-a",
        stt_modal_secret="ws-a",
        tts_url="https://bob--tts.modal.run",
    )
    stt, tts = config.model_endpoints()
    assert (stt.name, stt.url) == ("stt", "https://alice--stt.modal.run")
    assert stt.token is not None and stt.token.key.get_secret_value() == "wk-a"
    assert (tts.name, tts.token) == ("tts", None)
    assert config.model_endpoint("pron") is None


def test_token_without_url_is_ignored() -> None:
    config = Settings(_env_file=None, tts_modal_key="wk-b", tts_modal_secret="ws-b")
    assert config.model_endpoints() == []


def test_llm_endpoint_has_no_modal_token() -> None:
    config = Settings(_env_file=None, llm_base_url="https://llm.up.railway.app/v1")
    endpoint = config.llm_endpoint()
    assert endpoint is not None and (endpoint.name, endpoint.token) == ("llm", None)


def test_settings_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VA_LLM_BASE_URL", "https://llm.up.railway.app/v1")
    monkeypatch.setenv("VA_STT_URL", "https://alice--stt.modal.run")
    monkeypatch.setenv("VA_STT_MODAL_KEY", "wk-a")
    monkeypatch.setenv("VA_STT_MODAL_SECRET", "ws-a")
    config = Settings(_env_file=None)
    assert config.llm_base_url == "https://llm.up.railway.app/v1"
    endpoint = config.model_endpoint("stt")
    assert endpoint is not None and endpoint.token is not None
    assert endpoint.token.secret.get_secret_value() == "ws-a"


def test_empty_env_values_count_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VA_STT_URL", "")
    monkeypatch.setenv("VA_STT_MODAL_KEY", "")
    monkeypatch.setenv("VA_STT_MODAL_SECRET", "")
    config = Settings(_env_file=None)
    assert config.stt_modal_key is None and config.stt_modal_secret is None
    assert config.model_endpoints() == []


def test_llm_has_no_default_url_so_nothing_is_woken() -> None:
    config = Settings(_env_file=None)
    assert config.llm_base_url is None
    assert config.llm_endpoint() is None


def test_require_llm_endpoint_needs_url_and_key() -> None:
    with pytest.raises(ConfigError, match="VA_LLM_BASE_URL"):
        Settings(_env_file=None).require_llm_endpoint()
    with pytest.raises(ConfigError, match="VA_LLM_API_KEY"):
        Settings(_env_file=None, llm_base_url="https://llm.example").require_llm_endpoint()
    endpoint = Settings(
        _env_file=None, llm_base_url="https://llm.example/", llm_api_key="k"
    ).require_llm_endpoint()
    assert endpoint.url == "https://llm.example"
