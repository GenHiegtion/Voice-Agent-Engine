"""Central configuration, read from environment variables / ``.env`` (prefix ``VA_``)."""

from dataclasses import dataclass
from functools import lru_cache

from pydantic import SecretStr, ValidationError, model_validator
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
    # A web client on another domain: set this to its origin in production.
    cors_origins: str = "*"

    # Daily (hosted WebRTC): POST /start creates a room, the bot and the browser join it.
    # Without a key /start answers 503 and only /api/offer (SmallWebRTC) works.
    daily_api_key: SecretStr | None = None
    daily_room_exp_hours: float = 1.0
    # Region of the rooms Daily creates, e.g. ap-southeast-1 (None = Daily picks).
    daily_room_geo: str | None = None
    # End a session whose client has not connected after this long (frees the slot).
    client_join_timeout_s: float = 60.0

    # The LLM module on Railway: root URL (it serves /sessions, /personas, ...) and the key
    # it issued to this voice bot (X-API-Key). Conversation turns go to it. Use the public
    # *.up.railway.app domain: a sleeping Railway service is not woken by private traffic.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None

    # Model servers on Modal: one multilingual model per feature, each a full
    # web-endpoint URL, possibly in a different Modal workspace with its own proxy auth
    # token (needed when the endpoint uses requires_proxy_auth=True), and/or the
    # server's own API key (VA_<NAME>_API_KEY, sent as X-API-Key; the STT server checks
    # one). URLs are base URLs; clients add the path. An empty URL means "use the fake
    # client". STT and pronunciation: POST /stt, /assess. TTS: a voice-cloning service,
    # POST /clone with a reference voice clip in every request.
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

    # Wake Modal containers and the LLM gateway when a new session starts,
    # so cold starts overlap with connection setup and the greeting.
    warmup_on_offer: bool = True
    # A cold TTS container (model load on a GPU) takes about 100 s to answer.
    warmup_timeout_s: float = 180.0
    warmup_min_interval_s: float = 30.0
    # While a session runs, ping each Modal endpoint that has been idle this long, so its
    # container is not scaled down while the user thinks (0 = off). Must stay below
    # the endpoint's scale-down window (30 s for the TTS service).
    keep_warm_interval_s: float = 15.0

    # Audio
    # Must equal what the TTS server produces: the voice-cloning service streams 48000.
    tts_sample_rate: int = 48000
    # Default voice, used when a session brings none: a reference clip (1–30 s,
    # any format ffmpeg reads), as a file path or an http(s) URL downloaded at startup.
    tts_ref_audio: str | None = None
    # None: Voice Cloning. The clip's exact transcript, sent as prompt_text, switches the
    # TTS service to Ultimate Cloning (continuation) instead.
    tts_ref_text: str | None = None
    # Personas' own voices, served by the host backend to this engine only: GET
    # <voice_api_url>/<persona id>/clip with X-API-Key. Unset: the default voice for all.
    voice_api_url: str | None = None
    voice_api_key: SecretStr | None = None
    slow_speech_rate: float = 0.75

    # Turn taking
    input_mode: InputMode = InputMode.PTT
    ptt_tail_s: float = 0.25
    # VAD mode: silence that ends a speech segment (each segment is one STT call).
    vad_stop_secs: float = 0.8
    # Listen-only sessions (dictation) stream to the speech service's WS /stt/stream for
    # live partials; false = one POST /stt per VAD segment. Conversations always use segments.
    stt_stream: bool = True
    mic_unlock_debounce_s: float = 0.3
    user_turn_stop_timeout_s: float = 8.0

    # Recognition & scoring
    stt_ttfb_timeout_s: float = 6.0
    pron_timeout_s: float = 4.0
    filler_delay_s: float = 0.8
    filler_text: str = "Để mình nghe lại nhé."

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
        """The LLM module as an endpoint (its key travels as X-API-Key), if configured."""
        if not self.llm_base_url:
            return None
        return ModelEndpoint(
            name="llm", url=self.llm_base_url.rstrip("/"), api_key=self.llm_api_key
        )

    def voice_endpoint(self) -> ModelEndpoint | None:
        """The host's persona-voice API as an endpoint (key sent as X-API-Key), if set."""
        if not self.voice_api_url:
            return None
        return ModelEndpoint(
            name="voice", url=self.voice_api_url.rstrip("/"), api_key=self.voice_api_key
        )

    def require_llm_endpoint(self) -> ModelEndpoint:
        """The LLM module endpoint; ConfigError when its URL or key is missing."""
        endpoint = self.llm_endpoint()
        if endpoint is None:
            raise ConfigError("VA_LLM_BASE_URL is not set; the LLM module is required")
        if endpoint.api_key is None:
            raise ConfigError("VA_LLM_API_KEY is not set (the key the LLM module issued)")
        return endpoint

    def cors_origin_list(self) -> list[str]:
        """``cors_origins`` as a list (``["*"]`` allows any origin)."""
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    """Settings loaded once per process."""
    return Settings()


def describe_validation_error(error: ValidationError) -> str:
    """Field names and reasons only, never the submitted values."""
    problems = []
    for item in error.errors(include_input=False, include_url=False, include_context=False):
        field = ".".join(str(part) for part in item["loc"])
        name = f"VA_{field.upper()}" if field else "settings"
        problems.append(f"{name}: {item['msg']}")
    return "; ".join(problems)
