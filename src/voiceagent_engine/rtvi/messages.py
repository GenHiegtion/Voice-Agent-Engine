"""Pydantic models for every custom RTVI event exchanged with the client."""

from enum import StrEnum
from typing import Literal

from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pydantic import BaseModel


class ClientMessageType(StrEnum):
    """``type`` of client → server messages (sent with the client's sendClientMessage)."""

    PTT_START = "ptt_start"
    PTT_END = "ptt_end"
    QUICK_ACTION = "quick_action"
    SET_VI_LEVEL = "set_vi_level"
    REPORT_ISSUE = "report_issue"


class SubtitleEvent(BaseModel):
    """A sentence of bot speech, coloured by language on the client."""

    type: Literal["subtitle"] = "subtitle"
    segment_id: int
    lang: str
    text: str
    slow: bool = False


class BoardEvent(BaseModel):
    """What to show on the board."""

    type: Literal["board"] = "board"
    text: str
    ipa: str | None = None
    highlights: list[str] = []
    note: str | None = None


class WordAssessment(BaseModel):
    """Score of one word on the board."""

    word: str
    score: float
    error: str | None = None


class AssessmentEvent(BaseModel):
    """Pronunciation result of a REPEAT attempt."""

    type: Literal["assessment"] = "assessment"
    target: str
    words: list[WordAssessment]
    accuracy: float
    attempt: int


class LessonStateEvent(BaseModel):
    """Lesson progress, sent when entering a node."""

    type: Literal["lesson_state"] = "lesson_state"
    phase: str
    step_id: str
    progress: float


class MicStateEvent(BaseModel):
    """Whether the learner may speak now."""

    type: Literal["mic_state"] = "mic_state"
    locked: bool
    reason: str


class MistakeEvent(BaseModel):
    """A mistake the LLM module noted in the user's last message."""

    type: Literal["mistake"] = "mistake"
    kind: str  # pronunciation, grammar, vocabulary, spelling
    original: str
    corrected: str
    explanation: str


ServerEvent = (
    SubtitleEvent | BoardEvent | AssessmentEvent | LessonStateEvent | MicStateEvent | MistakeEvent
)


def server_message(event: ServerEvent) -> RTVIServerMessageFrame:
    """Wrap an event in the frame RTVI delivers to the client's ``onServerMessage``."""
    return RTVIServerMessageFrame(data=event.model_dump())
