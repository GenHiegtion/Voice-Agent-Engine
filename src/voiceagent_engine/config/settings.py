"""Central configuration, read from environment variables / ``.env`` (prefix ``VA_``)."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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
    api_key: SecretStr | None = None  # sent as X-API-Key (servers with their own key check)


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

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
    # Origins allowed to call /start and /api/offer from a browser (comma-separated, or *).
    # The web app runs on another domain (Render), so set it to that origin in production.
    cors_origins: str = "*"

    # Daily (hosted WebRTC): POST /start creates a room, the bot and the browser join it.
    # Without a key /start answers 503 and only /api/offer (SmallWebRTC) works.
    daily_api_key: SecretStr | None = None
    daily_room_exp_hours: float = 1.0
    # Region of the rooms Daily creates, e.g. ap-southeast-1 (None = Daily picks).
    daily_room_geo: str | None = None
    # End a session whose client has not connected after this long (frees the slot).
    client_join_timeout_s: float = 60.0

    # LLM: Gemini through its OpenAI-compatible endpoint (streaming + tool calling,
    # which Pipecat Flows needs). VA_LLM_API_KEY is the Gemini API key. Any other
    # OpenAI-compatible gateway works too (set VA_LLM_BASE_URL and VA_LLM_MODEL).
    llm_base_url: str | None = GEMINI_OPENAI_BASE_URL
    llm_api_key: SecretStr | None = None
    # Flash-Lite answers in about a second; full Flash is much slower on a free key.
    llm_model: str = "gemini-flash-lite-latest"
    llm_request_timeout_s: float = 10.0
    llm_retry_on_timeout: bool = True

    # Model servers on Modal: one multilingual model per feature, each a full
    # web-endpoint URL, possibly in a different Modal workspace with its own proxy auth
    # token (needed when the endpoint uses requires_proxy_auth=True), and/or the
    # server's own API key (VA_<NAME>_API_KEY, sent as X-API-Key; the STT server checks
    # one). URLs are base URLs; clients add the path. An empty URL means "use the fake
    # client". STT and pronunciation: POST /stt, /assess. TTS: a voice-cloning service,
    # POST /clone with the teacher's reference clip in every request.
    stt_url: str | None = None
    stt_modal_key: SecretStr | None = None
    stt_modal_secret: SecretStr | None = None
    stt_api_key: SecretStr | None = None
    pron_url: str | None = None
    pron_modal_key: SecretStr | None = None
    pron_modal_secret: SecretStr | None = None
    pron_api_key: SecretStr | None = None
    tts_url: str | None = None
    tts_modal_key: SecretStr | None = None
    tts_modal_secret: SecretStr | None = None
    tts_api_key: SecretStr | None = None
    model_connect_timeout_s: float = 5.0
    model_request_timeout_s: float = 15.0

    # Wake Modal containers (and a self-hosted LLM gateway) when a new session starts,
    # so cold starts overlap with connection setup and the greeting.
    warmup_on_offer: bool = True
    # A cold TTS container (model load on a GPU) takes about 100 s to answer.
    warmup_timeout_s: float = 180.0
    warmup_min_interval_s: float = 30.0
    # While a lesson runs, ping each Modal endpoint that has been idle this long, so its
    # container is not scaled down while the learner thinks (0 = off). Must stay below
    # the endpoint's scale-down window (30 s for the TTS service).
    keep_warm_interval_s: float = 15.0

    # Audio
    # Must equal what the TTS server produces: the voice-cloning service streams 48000.
    tts_sample_rate: int = 48000
    # Default teacher voice, used when a lesson brings none: a reference clip (1–30 s,
    # any format ffmpeg reads) and, optionally, the words spoken in it.
    tts_ref_audio: Path | None = None
    tts_ref_text: str | None = None
    slow_speech_rate: float = 0.75

    # Turn taking
    input_mode: InputMode = InputMode.PTT
    ptt_tail_s: float = 0.25
    # VAD mode: silence that ends a speech segment (each segment is one STT call).
    vad_stop_secs: float = 0.8
    # Listen-only sessions (web chatbot mic) stream to Audio-Engine's WS /stt/stream for
    # live partials; false = one POST /stt per VAD segment. Lessons always use segments.
    stt_stream: bool = True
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
        api_key = getattr(self, f"{name}_api_key")
        return ModelEndpoint(name=name, url=url.rstrip("/"), token=token, api_key=api_key)

    def model_endpoints(self) -> list[ModelEndpoint]:
        """All configured Modal endpoints."""
        return [ep for name in MODAL_SERVICES if (ep := self.model_endpoint(name))]

    def llm_endpoint(self) -> ModelEndpoint | None:
        """A self-hosted LLM gateway as an endpoint (used for wake-ups), if configured.

        None for Google's API: it never sleeps, and an unauthenticated GET only errors.
        """
        if not self.llm_base_url or "googleapis.com" in self.llm_base_url:
            return None
        return ModelEndpoint(name="llm", url=self.llm_base_url)

    def cors_origin_list(self) -> list[str]:
        """``cors_origins`` as a list (``["*"]`` allows any origin)."""
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Settings loaded once per process."""
    return Settings()
