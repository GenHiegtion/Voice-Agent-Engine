"""Build and run the Pipecat pipeline for one voice session."""

import asyncio
import logging

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from voiceagent_engine.adapters.conversation import ConversationClient, SessionRequest
from voiceagent_engine.adapters.factory import build_clients
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.voice import persona_voice
from voiceagent_engine.adapters.warmup import keep_warm
from voiceagent_engine.config.settings import Settings
from voiceagent_engine.core.models import Lang
from voiceagent_engine.processors.conversation_turns import ConversationTurnProcessor
from voiceagent_engine.processors.mic_gate import MicGate
from voiceagent_engine.services.audio_cache import AudioCache
from voiceagent_engine.services.bilingual_tts import BilingualTTSService
from voiceagent_engine.services.listen_stt import ListenSTTService
from voiceagent_engine.services.streaming_stt import StreamingSTTService
from voiceagent_engine.services.turn_stt import TurnSTTService
from voiceagent_engine.session.turn_context import InputMode, TurnContext

logger = logging.getLogger(__name__)


def build_user_params(settings: Settings) -> LLMUserAggregatorParams:
    """Push-to-talk: turns come from MicGate. VAD: Silero + default strategies."""
    if settings.input_mode is InputMode.PTT:
        return LLMUserAggregatorParams(
            user_turn_strategies=ExternalUserTurnStrategies(),
            user_turn_stop_timeout=settings.user_turn_stop_timeout_s,
        )
    return LLMUserAggregatorParams(
        # Each VAD segment is one STT call: a longer stop keeps a sentence in one piece.
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=settings.vad_stop_secs)),
        user_turn_stop_timeout=settings.user_turn_stop_timeout_s,
    )


BOT_NAME = "VoiceAgent"


def smallwebrtc_transport(connection: SmallWebRTCConnection, settings: Settings) -> BaseTransport:
    """Peer-to-peer WebRTC with the browser (local development; needs UDP)."""
    return SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=settings.tts_sample_rate,
        ),
    )


def daily_transport(room_url: str, token: str, settings: Settings) -> BaseTransport:
    """Join a Daily room as the bot; the browser joins the same room."""
    return DailyTransport(
        room_url,
        token,
        BOT_NAME,
        params=DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=settings.tts_sample_rate,
        ),
    )


async def end_if_nobody_joins(
    worker: PipelineWorker, joined: asyncio.Event, settings: Settings
) -> None:
    """Cancel the session if no client connects in time (frees its slot).

    A Daily room exists before the user joins it; they may never do.
    """
    try:
        await asyncio.wait_for(joined.wait(), settings.client_join_timeout_s)
    except TimeoutError:
        logger.warning("No client joined within %.0f s, ending", settings.client_join_timeout_s)
        await worker.cancel()


def keep_warm_tasks(settings: Settings, http: ModelHttp) -> list[asyncio.Task]:
    """Ping idle Modal endpoints during the session (none when the interval is 0).

    Modal scales a container down after a short idle window; the user's thinking
    time must not cost a cold start (about 100 s) on the next sentence.
    """
    if settings.keep_warm_interval_s <= 0:
        return []
    return [
        asyncio.create_task(
            keep_warm(
                http,
                settings.model_endpoints(),
                interval_s=settings.keep_warm_interval_s,
                timeout_s=settings.warmup_timeout_s,
            )
        )
    ]


async def run_listen_bot(
    transport: BaseTransport,
    settings: Settings,
    http: ModelHttp,
    language: Lang | None,
) -> None:
    """Listen-only session (dictation): VAD, STT, transcripts to the client."""
    endpoint = settings.model_endpoint("stt")
    if settings.stt_stream and endpoint is not None:
        # Live partials, and the server decides when a sentence ends (0.6 s of silence).
        processors: list[FrameProcessor] = [
            StreamingSTTService(endpoint=endpoint, language=language)
        ]
    else:
        clients = build_clients(settings, http)
        vad_params = VADParams(stop_secs=settings.vad_stop_secs)
        processors = [
            VADProcessor(vad_analyzer=SileroVADAnalyzer(params=vad_params)),
            ListenSTTService(
                stt=clients.stt, language=language, stt_ttfb_timeout=settings.stt_ttfb_timeout_s
            ),
        ]
    worker = PipelineWorker(
        Pipeline([transport.input(), *processors, transport.output()]),
        params=PipelineParams(enable_metrics=True),
    )
    joined = asyncio.Event()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport: object, client: object) -> None:
        logger.info("Client connected, listen-only (language=%s)", language or "auto")
        joined.set()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: object, client: object) -> None:
        await worker.cancel()

    join_task = asyncio.create_task(end_if_nobody_joins(worker, joined, settings))
    try:
        await WorkerRunner(handle_sigint=False).run(worker)
    finally:
        join_task.cancel()


async def run_conversation_bot(
    transport: BaseTransport,
    settings: Settings,
    http: ModelHttp,
    request: SessionRequest,
) -> None:
    """Conversation session: STT, then the LLM module writes each reply, then TTS."""
    endpoint = settings.require_llm_endpoint()
    turn = TurnContext(input_mode=settings.input_mode)  # stays OPEN: one auto-detect STT call
    voice = await persona_voice(http, settings.voice_endpoint(), request.persona_id)
    logger.info(
        "Conversation session: %s, %s, %s",
        "joining a host session" if request.session_id else "opening a session",
        "greeting" if request.greet else "no greeting",
        "the persona's voice" if voice else "the default voice",
    )
    clients = build_clients(settings, http, voice=voice)
    mic_gate = MicGate(
        turn=turn,
        ptt_tail_s=settings.ptt_tail_s,
        unlock_debounce_s=settings.mic_unlock_debounce_s,
    )
    stt = TurnSTTService(
        turn=turn,
        stt=clients.stt,
        pron=clients.pron,
        pron_timeout_s=settings.pron_timeout_s,
        filler_delay_s=settings.filler_delay_s,
        filler_text=settings.filler_text,
        stt_ttfb_timeout=settings.stt_ttfb_timeout_s,
    )
    # The LLM module keeps the conversation; this context only delimits user turns.
    context_agg = LLMContextAggregatorPair(LLMContext(), user_params=build_user_params(settings))
    conversation = ConversationTurnProcessor(
        client=ConversationClient(http, endpoint),
        request=request,
    )
    tts = BilingualTTSService(
        client=clients.tts,
        cache=AudioCache(),
        slow_rate=settings.slow_speech_rate,
        sample_rate=settings.tts_sample_rate,
    )
    pipeline = Pipeline(
        [
            transport.input(),
            mic_gate,
            stt,
            context_agg.user(),
            conversation,
            tts,
            transport.output(),
            context_agg.assistant(),
        ]
    )
    worker = PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True)
    )
    joined = asyncio.Event()

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport: object, client: object) -> None:
        logger.info("Client connected, starting a conversation")
        joined.set()
        await conversation.start()
        if not request.greet:
            await mic_gate.skip_greeting()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: object, client: object) -> None:
        await worker.cancel()

    background = [
        asyncio.create_task(end_if_nobody_joins(worker, joined, settings)),
        *keep_warm_tasks(settings, http),
    ]
    try:
        await WorkerRunner(handle_sigint=False).run(worker)
    finally:
        for task in background:
            task.cancel()
        await conversation.close()
