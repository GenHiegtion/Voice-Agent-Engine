"""Gate user audio before STT: push-to-talk turns and the optional mic lock."""

import asyncio
import logging

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIClientMessageFrame

from voiceagent_engine.rtvi.messages import ClientMessageType, MicStateEvent, server_message
from voiceagent_engine.session.turn_context import InputMode, TurnContext

logger = logging.getLogger(__name__)

LOCK_REASON_GREETING = "greeting"
LOCK_REASON_BOT_SPEAKING = "bot_speaking"
UNLOCK_REASON = "your_turn"


class MicGate(FrameProcessor):
    """Sits right after the transport input (and RTVI), before STT.

    - Push-to-talk: ``ptt_start`` / ``ptt_end`` client messages become the VAD frames
      SegmentedSTTService segments on, plus proposed turn frames that
      ``ExternalUserTurnStrategies`` resolves (and interrupts the bot on).
      Audio keeps flowing while unlocked so the STT's 1 s rolling buffer gives a
      pre-roll; after release we wait ``ptt_tail_s`` so the last sound is kept.
    - Lock: drops user audio while the bot speaks during the greeting, and
      whenever ``turn.lock_while_bot_speaks`` is on. Unlocks after the bot has
      been silent for ``unlock_debounce_s`` (so short gaps between sentences don't
      reopen the mic). Locking here, before STT, means echo never reaches STT or
      the scorer and never counts as an attempt.
    """

    def __init__(
        self,
        *,
        turn: TurnContext,
        ptt_tail_s: float,
        unlock_debounce_s: float,
        **kwargs: object,
    ) -> None:
        """Start locked until the greeting has been spoken."""
        super().__init__(**kwargs)
        self._turn = turn
        self._ptt_tail_s = ptt_tail_s
        self._unlock_debounce_s = unlock_debounce_s
        self._locked = True
        self._lock_reason = LOCK_REASON_GREETING
        self._greeted = False
        self._bot_speaking = False
        self._ptt_pressed = False
        self._user_turn_open = False
        self._unlock_task: asyncio.Task | None = None
        self._ptt_end_task: asyncio.Task | None = None

    @property
    def locked(self) -> bool:
        """Whether user audio is currently dropped."""
        return self._locked

    async def skip_greeting(self) -> None:
        """Open the mic now: the session starts without a spoken greeting."""
        if self._greeted:
            return
        self._greeted = True
        await self._cancel_unlock()
        await self._set_locked(False, UNLOCK_REASON)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Filter audio, handle PTT messages and track when the bot is speaking."""
        await super().process_frame(frame, direction)

        if isinstance(frame, InputAudioRawFrame):
            if not self._locked:
                await self.push_frame(frame, direction)
            return
        if isinstance(frame, RTVIClientMessageFrame) and frame.type in (
            ClientMessageType.PTT_START,
            ClientMessageType.PTT_END,
        ):
            await self._handle_ptt(pressed=frame.type == ClientMessageType.PTT_START)
            return
        if isinstance(frame, BotStartedSpeakingFrame):
            await self._on_bot_started_speaking()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            await self._on_bot_stopped_speaking()
        await self.push_frame(frame, direction)

    async def cleanup(self) -> None:
        """Cancel pending timers."""
        await super().cleanup()
        for task in (self._unlock_task, self._ptt_end_task):
            if task is not None:
                await self.cancel_task(task)

    # Lock

    async def _on_bot_started_speaking(self) -> None:
        self._bot_speaking = True
        await self._cancel_unlock()
        if self._turn.lock_while_bot_speaks and not self._locked:
            await self._set_locked(True, LOCK_REASON_BOT_SPEAKING)

    async def _on_bot_stopped_speaking(self) -> None:
        self._bot_speaking = False
        if self._locked:
            await self._cancel_unlock()
            self._unlock_task = self.create_task(self._unlock_after_debounce())

    async def _unlock_after_debounce(self) -> None:
        await asyncio.sleep(self._unlock_debounce_s)
        self._unlock_task = None
        if self._bot_speaking:
            return
        self._greeted = True
        await self._set_locked(False, UNLOCK_REASON)

    async def _cancel_unlock(self) -> None:
        if self._unlock_task is not None:
            await self.cancel_task(self._unlock_task)
            self._unlock_task = None

    async def _set_locked(self, locked: bool, reason: str) -> None:
        self._locked = locked
        self._lock_reason = reason
        logger.debug("Mic %s (%s)", "locked" if locked else "unlocked", reason)
        await self._send_mic_state()

    async def _send_mic_state(self) -> None:
        await self.push_frame(
            server_message(MicStateEvent(locked=self._locked, reason=self._lock_reason))
        )

    # Push-to-talk

    async def _handle_ptt(self, *, pressed: bool) -> None:
        if self._turn.input_mode is not InputMode.PTT:
            logger.debug("Ignoring PTT message in %s input mode", self._turn.input_mode)
            return
        if pressed:
            await self._on_ptt_pressed()
        else:
            await self._on_ptt_released()

    async def _on_ptt_pressed(self) -> None:
        if self._locked:
            # The client should have disabled the button; remind it of the state.
            await self._send_mic_state()
            return
        if self._ptt_pressed:
            return
        self._ptt_pressed = True
        if self._ptt_end_task is not None:
            # Pressed again during the tail: keep the same turn open.
            await self.cancel_task(self._ptt_end_task)
            self._ptt_end_task = None
        if not self._user_turn_open:
            self._user_turn_open = True
            await self.push_frame(VADUserStartedSpeakingFrame())
            await self.push_frame(ProposedUserStartedSpeakingFrame())

    async def _on_ptt_released(self) -> None:
        if not self._ptt_pressed:
            return
        self._ptt_pressed = False
        self._ptt_end_task = self.create_task(self._end_turn_after_tail())

    async def _end_turn_after_tail(self) -> None:
        await asyncio.sleep(self._ptt_tail_s)
        self._ptt_end_task = None
        self._user_turn_open = False
        await self.push_frame(VADUserStoppedSpeakingFrame())
        await self.push_frame(ProposedUserStoppedSpeakingFrame())
