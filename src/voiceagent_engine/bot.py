"""Build and run the Pipecat pipeline for one lesson session."""

import asyncio
import logging

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.flows import FlowManager
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from voiceagent_engine.adapters.factory import build_clients
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import Settings
from voiceagent_engine.core.models import Lang, Segment
from voiceagent_engine.flows.lesson_flow import LessonFlow
from voiceagent_engine.processors.lang_tag_parser import LangTagParser
from voiceagent_engine.processors.mic_gate import MicGate
from voiceagent_engine.processors.transcript_annotator import TranscriptAnnotator
from voiceagent_engine.rtvi.messages import server_message
from voiceagent_engine.services.audio_cache import AudioCache
from voiceagent_engine.services.bilingual_tts import BilingualTTSService
from voiceagent_engine.services.lesson_stt import LessonSTTService
from voiceagent_engine.services.llm import create_llm
from voiceagent_engine.session.demo_lesson import demo_lesson
from voiceagent_engine.session.lesson import Lesson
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
        vad_analyzer=SileroVADAnalyzer(),
        user_turn_stop_timeout=settings.user_turn_stop_timeout_s,
    )


async def run_bot(
    connection: SmallWebRTCConnection,
    settings: Settings,
    http: ModelHttp,
    lesson: Lesson | None = None,
) -> None:
    """Run one lesson session until the client disconnects or the lesson ends."""
    lesson = lesson or demo_lesson()  # TODO(backend): load LessonSession from the main backend
    turn = TurnContext(input_mode=settings.input_mode)
    clients = build_clients(settings, http)
    cache = AudioCache()
    # Pre-synthesize in the background: a cold TTS container on Modal can take tens of
    # seconds, and the session must not wait for it. Cache misses fall back to live TTS.
    cache_task = asyncio.create_task(
        cache.warm(
            [Segment(item.text, Lang.EN) for item in lesson.all_items()]
            + [Segment(settings.filler_text, Lang.VI)],
            clients.tts,
            slow_rate=settings.slow_speech_rate,
        )
    )

    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_out_sample_rate=settings.tts_sample_rate,
        ),
    )
    mic_gate = MicGate(
        turn=turn,
        ptt_tail_s=settings.ptt_tail_s,
        unlock_debounce_s=settings.mic_unlock_debounce_s,
    )
    stt = LessonSTTService(
        turn=turn,
        stt=clients.stt,
        pron=clients.pron,
        pron_timeout_s=settings.pron_timeout_s,
        filler_delay_s=settings.filler_delay_s,
        filler_text=settings.filler_text,
        stt_ttfb_timeout=settings.stt_ttfb_timeout_s,
    )
    annotator = TranscriptAnnotator(turn=turn)
    context_agg = LLMContextAggregatorPair(LLMContext(), user_params=build_user_params(settings))
    llm = create_llm(settings)
    lang_parser = LangTagParser()
    tts = BilingualTTSService(
        client=clients.tts,
        cache=cache,
        slow_rate=settings.slow_speech_rate,
        sample_rate=settings.tts_sample_rate,
    )

    pipeline = Pipeline(
        [
            transport.input(),  # RTVIProcessor is prepended automatically by the worker
            mic_gate,
            stt,
            annotator,
            context_agg.user(),
            llm,
            lang_parser,
            tts,
            transport.output(),
            context_agg.assistant(),
        ]
    )
    worker = PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True, enable_usage_metrics=True)
    )
    flow = LessonFlow(lesson=lesson, turn=turn)
    flow_manager = FlowManager(worker=worker, llm=llm, context_aggregator=context_agg)

    @context_agg.assistant().event_handler("on_assistant_turn_stopped")
    async def on_assistant_turn_stopped(aggregator: object, message: object) -> None:
        await flow.on_assistant_turn_stopped(flow_manager)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport: object, client: object) -> None:
        logger.info("Client connected, starting lesson %s", lesson.lesson_id)
        await flow_manager.initialize(flow.initial_node())
        await worker.queue_frame(server_message(flow.lesson_state_event()))

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport: object, client: object) -> None:
        logger.info("Client disconnected, parser stats: %s", lang_parser.stats)
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=False)
    try:
        await runner.run(worker)
    finally:
        cache_task.cancel()
