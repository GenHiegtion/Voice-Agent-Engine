"""Per-session state of what the engine waits for from the user: STT mode and mic lock."""

from dataclasses import dataclass
from enum import StrEnum

from voiceagent_engine.core.models import Mode


class InputMode(StrEnum):
    """How the user's turns are delimited."""

    PTT = "ptt"
    VAD = "vad"


@dataclass
class TurnContext:
    """Shared by MicGate and TurnSTTService.

    ``mode`` picks how the next utterance is recognised (OPEN: one auto-detect STT call;
    REPEAT: English STT + auto-detect + pronunciation scoring against ``target_text``;
    QUESTION: verbatim English STT + auto-detect). Conversation sessions stay OPEN.
    """

    mode: Mode = Mode.OPEN
    target_text: str | None = None
    expected_structure: str | None = None
    lock_while_bot_speaks: bool = False
    input_mode: InputMode = InputMode.PTT

    def start_repeat(self, target_text: str) -> None:
        """Wait for the user to repeat ``target_text`` (scored for pronunciation)."""
        self.mode = Mode.REPEAT
        self.target_text = target_text
        self.expected_structure = None

    def start_question(self, expected_structure: str | None) -> None:
        """Wait for an answer to an open question about the target structure."""
        self.mode = Mode.QUESTION
        self.expected_structure = expected_structure
        self.target_text = None

    def start_open(self) -> None:
        """Back to free speech: one auto-detect STT call per utterance."""
        self.mode = Mode.OPEN
        self.target_text = None
        self.expected_structure = None
