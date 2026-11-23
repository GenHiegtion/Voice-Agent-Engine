"""Central configuration, read from environment variables / ``.env`` (prefix ``VA_``)."""

from dataclasses import dataclass
from functools import lru_cache

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from voiceagent_engine.session.turn_context import InputMode


class ConfigError(Exception):
    """Required configuration is missing or inconsistent."""


@dataclass(frozen=True)
class ModalToken:
    """Modal proxy auth token of the workspace that owns an endpoint."""

    key: SecretStr
    secret: SecretStr


@dataclass(frozen=True)
class ModelEndpoint:
    """A remote service: name (for logs), URL and, for Modal, its workspace token."""

    name: str
    url: str
    token: ModalToken | None = None


# Service names, also used as env-var prefixes: VA_<NAME>_URL, VA_<NAME>_MODAL_KEY, ...
MODAL_SERVICES = ("stt", "pron", "tts")


class Settings(BaseSettings):
    """All service URLs, credentials, thresholds and timeouts."""

    # env_ignore_empty: "VA_MODAL_KEY=" in .env means "not set", not an empty secret.
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="VA_", extra="ignore", env_ignore_empty=True
    )

    # HTTP server
    host: str = "0.0.0.0"
    port: int = 7860
    log_level: str = "INFO"
    max_sessions: int = 4

    # LLM gateway on Railway (OpenAI-compatible). Use the public *.up.railway.app
    # domain: a sleeping Railway service is not woken by private-network traffic.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str = "teacher"
    llm_request_timeout_s: float = 10.0
    llm_retry_on_timeout: bool = True

    # Model servers on Modal: one multilingual model per feature, each a full
    # web-endpoint URL, possibly in a different Modal workspace with its own proxy auth
    # token (needed when the endpoint uses requires_proxy_auth=True). An empty URL
    # means "use the fake client".
    stt_url: str | None = None
    stt_modal_key: SecretStr | None = None
    stt_modal_secret: SecretStr | None = None
    pron_url: str | None = None
    pron_modal_key: SecretStr | None = None
    pron_modal_secret: SecretStr | None = None
    tts_url: str | None = None
    tts_modal_key: SecretStr | None = None
    tts_modal_secret: SecretStr | None = None
    model_connect_timeout_s: float = 5.0
    model_request_timeout_s: float = 15.0

    # Wake Modal containers and the Railway service when a new WebRTC offer arrives,
    # so cold starts overlap with connection setup and the greeting.
    warmup_on_offer: bool = True
    warmup_timeout_s: float = 90.0
    warmup_min_interval_s: float = 30.0

    # Audio
    tts_sample_rate: int = 24000
    slow_speech_rate: float = 0.75

    # Turn taking
    input_mode: InputMode = InputMode.PTT
    ptt_tail_s: float = 0.25
    mic_unlock_debounce_s: float = 0.3
    user_turn_stop_timeout_s: float = 8.0

    # Recognition & scoring
    stt_ttfb_timeout_s: float = 6.0
    pron_timeout_s: float = 4.0
    filler_delay_s: float = 0.8
    filler_text: str = "Để cô nghe lại nhé."

    @model_validator(mode="after")
    def _modal_tokens_are_complete(self) -> "Settings":
        for name in MODAL_SERVICES:
            key = getattr(self, f"{name}_modal_key")
            secret = getattr(self, f"{name}_modal_secret")
            if (key is None) != (secret is None):
                env = f"VA_{name.upper()}_MODAL"
                raise ValueError(f"set both {env}_KEY and {env}_SECRET, or neither")
        return self

    def model_endpoint(self, name: str) -> ModelEndpoint | None:
        """Endpoint of a Modal service ("stt", "pron", "tts"), or None if no URL is set."""
        url = getattr(self, f"{name}_url")
        if not url:
            return None
        key = getattr(self, f"{name}_modal_key")
        secret = getattr(self, f"{name}_modal_secret")
        token = ModalToken(key, secret) if key is not None and secret is not None else None
        return ModelEndpoint(name=name, url=url, token=token)

    def model_endpoints(self) -> list[ModelEndpoint]:
        """All configured Modal endpoints."""
        return [ep for name in MODAL_SERVICES if (ep := self.model_endpoint(name))]

    def llm_endpoint(self) -> ModelEndpoint | None:
        """The Railway LLM gateway as an endpoint (used for wake-ups), if configured."""
        return ModelEndpoint(name="llm", url=self.llm_base_url) if self.llm_base_url else None


@lru_cache
def get_settings() -> Settings:
    """Settings loaded once per process."""
    return Settings()
