"""Rewrite learner transcripts into structured lines and update exercise state."""

import logging

from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voiceagent_engine.core.annotation import format_open, format_question, format_repeat
from voiceagent_engine.core.models import Mode, PronResult, RecognitionResult
from voiceagent_engine.rtvi.messages import AssessmentEvent, WordAssessment, server_message
from voiceagent_engine.session.turn_context import TurnContext

logger = logging.getLogger(__name__)


class TranscriptAnnotator(FrameProcessor):
    """Sits between STT and the user aggregator.

    Only REPEAT turns that were really attempts at the model sentence and got a
    score count towards ``attempts``; Vietnamese questions and failed assessments
    do not.
    """

    def __init__(self, *, turn: TurnContext, **kwargs: object) -> None:
        """Bind the annotator to the session's TurnContext."""
        super().__init__(**kwargs)
        self._turn = turn

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Annotate TranscriptionFrames produced by LessonSTTService."""
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and isinstance(frame.result, RecognitionResult):
            await self._annotate(frame, frame.result)
        await self.push_frame(frame, direction)

    async def _annotate(self, frame: TranscriptionFrame, result: RecognitionResult) -> None:
        if result.effective_mode is Mode.OPEN:
            frame.text = format_open(heard=result.stt.text, during=result.mode)
        elif result.effective_mode is Mode.QUESTION:
            frame.text = format_question(expected=self._turn.expected_structure, stt=result.stt)
        else:
            await self._annotate_repeat(frame, result)

    async def _annotate_repeat(self, frame: TranscriptionFrame, result: RecognitionResult) -> None:
        turn = self._turn
        target = turn.target_text or ""
        if result.pron is not None:
            decision = turn.record_attempt(result.pron.accuracy)
            logger.debug("Item %s attempt %d: %s", turn.item_id, turn.attempts, decision.reason)
            await self._push_assessment(target, result.pron)
        else:
            logger.warning(
                "No pronunciation score for item %s (%s); attempt not counted",
                turn.item_id,
                result.pron_error,
            )
        frame.text = format_repeat(
            target=target,
            heard=result.stt.text,
            pron=result.pron,
            attempt=turn.attempts,
            max_attempts=turn.criteria.max_attempts,
            final=turn.must_advance,
        )

    async def _push_assessment(self, target: str, pron: PronResult) -> None:
        event = AssessmentEvent(
            target=target,
            words=[WordAssessment(word=w.word, score=w.score, error=w.error) for w in pron.words],
            accuracy=pron.accuracy,
            attempt=self._turn.attempts,
        )
        await self.push_frame(server_message(event))
