"""Run each user turn through the LLM module and speak its reply.

Takes the place of the LLM in conversation sessions: the user aggregator's
``LLMContextFrame`` marks the end of a learner turn, its last user message is sent to
the LLM module, and the streamed segments go to ``BilingualTTSService`` with their
language in ``text_type`` (they are already split by language, so no tag parser runs).
"""

import asyncio
import logging
from collections.abc import Sequence
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any

from pipecat.frames.frames import (
    AggregatedTextFrame,
    CancelFrame,
    EndFrame,
    EndWorkerFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.conversation import (
    ConversationClient,
    ReplyBoard,
    ReplyEnd,
    ReplyEvent,
    ReplyFailed,
    ReplyMistake,
    ReplySegment,
    ReplyTerminal,
    SessionRequest,
    new_turn_id,
)
from voiceagent_engine.core.models import Lang, segment_text_type
from voiceagent_engine.rtvi.messages import (
    BoardEvent,
    MistakeEvent,
    SubtitleEvent,
    server_message,
)

logger = logging.getLogger(__name__)

END_LESSON_TOOL = "end_lesson"
# Said when a reply fails before any speech (service or model providers down).
ERROR_TEXT = "Xin lỗi, có chút trục trặc. Bạn nói lại giúp mình nhé."


def last_user_text(messages: Sequence[Any]) -> str | None:
    """Text of the last message when it is the learner's (string or text parts)."""
    if not messages:
        return None
    message = messages[-1]
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    content = message.get("content")
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    text = content.strip() if isinstance(content, str) else ""
    return text or None


@dataclass
class _Turn:
    """The turn in progress: what the learner has been sent of it."""

    turn_id: str
    last_seq: int | None = None
    ends_session: bool = False
    failed: bool = False


class ConversationTurnProcessor(FrameProcessor):
    """One LLM-module reply per user turn; barge-in cancels the running turn."""

    def __init__(
        self,
        *,
        client: ConversationClient,
        request: SessionRequest,
        error_text: str = ERROR_TEXT,
        **kwargs: object,
    ) -> None:
        """Talk in the session described by ``request``; ``error_text`` is said on failures."""
        super().__init__(**kwargs)
        self._client = client
        self._request = request
        self._error_text = error_text
        self._session_id: str | None = None
        self._turn: _Turn | None = None
        self._task: asyncio.Task | None = None

    @property
    def session_id(self) -> str | None:
        """The LLM-module session, once opened."""
        return self._session_id

    async def start(self) -> None:
        """Open (or join) the session; the bot speaks first if the request asks it to."""
        self._task = self.create_task(self._open_and_greet())

    async def close(self) -> None:
        """End the session if this engine opened it (a joined one belongs to the host)."""
        if self._session_id is None or self._request.session_id is not None:
            return
        try:
            await self._client.end_session(self._session_id)
        except AdapterError:
            logger.warning("Could not end LLM session %s", self._session_id, exc_info=True)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Start a reply when the user's turn ends; cancel it on barge-in."""
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            if not frame.speculation:  # a provisional turn must not reach the LLM module
                await self._on_learner_turn(frame.context.get_messages())
            return
        if isinstance(frame, (InterruptionFrame, EndFrame, CancelFrame)):
            await self._cancel_turn(report=isinstance(frame, InterruptionFrame))
        await self.push_frame(frame, direction)

    async def _on_learner_turn(self, messages: Sequence[Any]) -> None:
        text = last_user_text(messages)
        if text is None:
            return
        if self._session_id is None:
            logger.warning("User spoke before the LLM session was open; ignored")
            return
        await self._cancel_turn(report=True)
        self._task = self.create_task(self._run_turn(text))

    async def _open_and_greet(self) -> None:
        try:
            self._session_id = await self._client.open_session(self._request)
        except AdapterError:
            logger.error("Could not open the LLM session", exc_info=True)
            await self._push_response([self._error_segment()])
            await self.push_frame(EndWorkerFrame())
            return
        logger.info("LLM session %s ready", self._session_id)
        if self._request.greet:
            await self._run_turn(None)

    async def _run_turn(self, text: str | None) -> None:
        assert self._session_id is not None
        turn = _Turn(new_turn_id())
        self._turn = turn
        await self.push_frame(LLMFullResponseStartFrame())
        try:
            async with aclosing(
                self._client.run_turn(self._session_id, text=text, turn_id=turn.turn_id)
            ) as events:
                async for event in events:
                    await self._on_event(event, turn)
        except AdapterError:
            logger.error(
                "Reply %s of session %s failed",
                turn.turn_id,
                self._session_id,
                exc_info=True,
            )
            turn.failed = True
        if turn.failed and turn.last_seq is None:
            await self._push_segment(self._error_segment())
        await self.push_frame(LLMFullResponseEndFrame())
        self._turn = None
        if turn.ends_session:
            logger.info("LLM module ended session %s", self._session_id)
            await self.push_frame(EndWorkerFrame())

    async def _on_event(self, event: ReplyEvent, turn: _Turn) -> None:
        match event:
            case ReplySegment():
                await self._push_segment(event)
                turn.last_seq = event.seq
            case ReplyBoard():
                board = BoardEvent(
                    text=event.text,
                    ipa=event.ipa,
                    highlights=list(event.highlights),
                    note=event.note,
                )
                await self.push_frame(server_message(board))
            case ReplyMistake():
                mistake = MistakeEvent(
                    kind=event.type,
                    original=event.original,
                    corrected=event.corrected,
                    explanation=event.explanation,
                )
                await self.push_frame(server_message(mistake))
            case ReplyTerminal():
                turn.ends_session = event.tool == END_LESSON_TOOL
            case ReplyFailed():
                logger.error(
                    "Reply %s of session %s failed on the LLM module: %s",
                    turn.turn_id,
                    self._session_id,
                    event.reason,
                )
                turn.failed = True
            case ReplyEnd():
                logger.debug("Reply %s done (ttft %s ms)", turn.turn_id, event.ttft_ms)

    async def _cancel_turn(self, *, report: bool) -> None:
        """Stop the running turn; with ``report`` tell the service what the learner got.

        The last segment sent to TTS counts as heard: it may still have been playing.
        """
        turn, task = self._turn, self._task
        if task is None or task.done():
            return
        if report and turn is not None and turn.last_seq is not None:
            assert self._session_id is not None
            try:
                await self._client.delivered(self._session_id, turn.turn_id, turn.last_seq)
            except AdapterError:
                logger.warning("Could not report delivery of turn %s", turn.turn_id, exc_info=True)
        await self.cancel_task(task)
        self._task: asyncio.Task | None = None
        self._turn = None

    async def _push_response(self, segments: list[ReplySegment]) -> None:
        await self.push_frame(LLMFullResponseStartFrame())
        for segment in segments:
            await self._push_segment(segment)
        await self.push_frame(LLMFullResponseEndFrame())

    async def _push_segment(self, segment: ReplySegment) -> None:
        frame = AggregatedTextFrame(segment.text, segment_text_type(segment.lang, segment.slow))
        subtitle = SubtitleEvent(
            segment_id=frame.id, lang=segment.lang, text=segment.text, slow=segment.slow
        )
        await self.push_frame(server_message(subtitle))
        await self.push_frame(frame)

    def _error_segment(self) -> ReplySegment:
        return ReplySegment(seq=-1, lang=Lang.VI, text=self._error_text)
