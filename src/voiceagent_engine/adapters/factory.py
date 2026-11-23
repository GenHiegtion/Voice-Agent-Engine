"""Choose a real or fake client for each model server, based on which URLs are configured."""

import logging
from dataclasses import dataclass

from voiceagent_engine.adapters.base import PronClient, SttClient, TtsClient
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ConfigError, Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelClients:
    """Clients for the team's model servers (one multilingual model per feature)."""

    stt: SttClient
    pron: PronClient
    tts: TtsClient


def check_config(settings: Settings) -> None:
    """Raise ConfigError for a configured service whose real client does not exist yet.

    Called at startup so a bad configuration fails once, not inside every session.
    Remove a service from this check when its real client is plugged into build_clients.
    """
    configured = [ep.name for ep in settings.model_endpoints()]
    if configured:
        names = ", ".join(f"VA_{name.upper()}_URL" for name in configured)
        raise ConfigError(
            f"{names} set but the real client is not implemented yet; unset it to use the fake"
        )


def build_clients(settings: Settings, http: ModelHttp) -> ModelClients:
    """Fake client for every service without a URL; real (Modal) client otherwise.

    Real clients take ``http`` and their ``ModelEndpoint`` (URL + that workspace's
    proxy token) and only map requests and responses, e.g.
    ``ModalSttClient(http, endpoint) if (endpoint := settings.model_endpoint("stt")) else ...``
    """
    check_config(settings)
    clients = ModelClients(
        stt=FakeSttClient(),
        pron=FakePronClient(),
        tts=FakeTtsClient(sample_rate=settings.tts_sample_rate),
    )
    fakes = [
        name
        for name in ("stt", "pron", "tts")
        if isinstance(getattr(clients, name), FakeSttClient | FakePronClient | FakeTtsClient)
    ]
    if fakes:
        logger.warning("Using fake model clients for: %s", ", ".join(fakes))
    return clients
