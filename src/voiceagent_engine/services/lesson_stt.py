"""STT service that picks the model per exercise and scores pronunciation in parallel."""

import asyncio
import logging
from collections.abc import AsyncGenerator

from pipecat.frames.frames import Frame, TranscriptionFrame, TTSSpeakFrame
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from voiceagent_engine.adapters.base import AdapterError, PronClient, SttClient
from voiceagent_engine.core.language_detect import is_vietnamese_turn
from voiceagent_engine.core.models import Lang, Mode, PronResult, RecognitionResult
from voiceagent_engine.session.turn_context import TurnContext

logger = logging.getLogger(__name__)


def to_language(lang: str) -> Language | None:
    """Map an STT language code to Pipecat's Language enum (None if unknown)."""
    try:
        return Language(lang)
    except ValueError:
        return None


class LessonSTTService(SegmentedSTTService):
    """Transcribe one learner utterance according to what the lesson is waiting for.

    The STT server is one multilingual model:

    - OPEN: one call with automatic language detection.
    - REPEAT / QUESTION: two calls in parallel on the same audio, one forced to
      English (the transcript to judge) and one auto-detected (did the learner
      switch to Vietnamese?), plus pronunciation scoring for REPEAT.
    """

    def __init__(
        self,
        *,
        turn: TurnContext,
        stt: SttClient,
        pron: PronClient,
        pron_timeout_s: float,
        filler_delay_s: float,
        filler_text: str,
        **kwargs: object,
    ) -> None:
        """Create the service; extra kwargs go to SegmentedSTTService."""
        super().__init__(**kwargs)
        self._turn = turn
        self._stt = stt
        self._pron = pron
        self._pron_timeout_s = pron_timeout_s
        self._filler_delay_s = filler_delay_s
        self._filler_text = filler_text

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Recognise the utterance and yield one annotated-ready TranscriptionFrame."""
        result = await self.recognize(audio)
        self._turn.last_audio = audio
        yield TranscriptionFrame(
            result.stt.text,
            self._user_id,
            time_now_iso8601(),
            language=to_language(result.stt.lang),
            result=result,
        )

    async def recognize(self, audio: bytes) -> RecognitionResult:
        """Run the STT/scoring calls for the current mode and classify the turn."""
        mode = self._turn.mode
        if mode is Mode.OPEN:
            stt = await self._stt.transcribe(audio, language=None)
            return RecognitionResult(stt=stt, pron=None, mode=mode, effective_mode=Mode.OPEN)

        target = self._turn.target_text if mode is Mode.REPEAT else None
        english, detected, (pron, pron_error) = await asyncio.gather(
            self._stt.transcribe(audio, language=Lang.EN, verbatim=mode is Mode.QUESTION),
            self._stt.transcribe(audio, language=None),
            self._assess_with_filler(audio, target),
        )
        if is_vietnamese_turn(detected=detected, english=english, target=target):
            return RecognitionResult(stt=detected, pron=None, mode=mode, effective_mode=Mode.OPEN)
        return RecognitionResult(
            stt=english, pron=pron, mode=mode, effective_mode=mode, pron_error=pron_error
        )

    async def _assess_with_filler(
        self, audio: bytes, target: str | None
    ) -> tuple[PronResult | None, str | None]:
        """Score pronunciation; say a filler once if it takes longer than filler_delay_s."""
        if target is None:
            return None, None
        # Plain asyncio task: it never outlives this call (cancelled in finally).
        task = asyncio.create_task(
            asyncio.wait_for(self._pron.assess(audio, reference=target), self._pron_timeout_s)
        )
        try:
            done, _ = await asyncio.wait({task}, timeout=self._filler_delay_s)
            if not done:
                await self.push_frame(
                    TTSSpeakFrame(self._filler_text, append_to_context=False, text_type=Lang.VI)
                )
            return await task, None
        except (AdapterError, TimeoutError) as e:
            logger.warning("Pronunciation assessment failed for target %r", target, exc_info=True)
            return None, type(e).__name__
        finally:
            if not task.done():
                task.cancel()
