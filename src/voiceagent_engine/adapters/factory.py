"""Choose a real or fake client for each model server, based on which URLs are configured."""

import logging
from dataclasses import dataclass

from voiceagent_engine.adapters.base import PronClient, SttClient, TtsClient
from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient, FakeTtsClient
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.model_clients import (
    CLONE_SAMPLE_RATE,
    AudioEnginePronClient,
    AudioEngineSttClient,
    VoiceCloneTtsClient,
)
from voiceagent_engine.adapters.voice import default_voice
from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import TeacherVoice

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelClients:
    """Clients for the team's model servers (one multilingual model per feature)."""

    stt: SttClient
    pron: PronClient
    tts: TtsClient


def check_config(settings: Settings) -> None:
    """Raise ConfigError for a configuration that would fail inside every session.

    Called at startup so a bad configuration fails once.
    """
    if not settings.tts_url:
        return
    if settings.tts_sample_rate != CLONE_SAMPLE_RATE:
        raise ConfigError(
            f"VA_TTS_URL is set but VA_TTS_SAMPLE_RATE={settings.tts_sample_rate}; "
            f"the TTS server streams {CLONE_SAMPLE_RATE} Hz, set it to that"
        )
    default_voice(settings)  # the fallback voice must exist and be sendable


def build_clients(
    settings: Settings, http: ModelHttp, *, voice: TeacherVoice | None = None
) -> ModelClients:
    """Fake client for every service without a URL; real client otherwise.

    ``voice`` is the lesson teacher's voice; None uses the configured default.
    """
    check_config(settings)
    stt_ep = settings.model_endpoint("stt")
    pron_ep = settings.model_endpoint("pron")
    tts_ep = settings.model_endpoint("tts")
    clients = ModelClients(
        stt=AudioEngineSttClient(http, stt_ep) if stt_ep else FakeSttClient(),
        pron=AudioEnginePronClient(http, pron_ep) if pron_ep else FakePronClient(),
        tts=(
            VoiceCloneTtsClient(
                http,
                tts_ep,
                voice=voice or default_voice(settings),
                sample_rate=settings.tts_sample_rate,
            )
            if tts_ep
            else FakeTtsClient(sample_rate=settings.tts_sample_rate)
        ),
    )
    fakes = [
        name
        for name in ("stt", "pron", "tts")
        if isinstance(getattr(clients, name), FakeSttClient | FakePronClient | FakeTtsClient)
    ]
    if fakes:
        logger.warning("Using fake model clients for: %s", ", ".join(fakes))
    return clients
