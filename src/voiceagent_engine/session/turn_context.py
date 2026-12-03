"""Per-session state of the current exercise: the single source of truth for mode and attempts."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from voiceagent_engine.core.criteria import Decision, PassCriteria, Verdict, evaluate
from voiceagent_engine.core.models import Mode


class InputMode(StrEnum):
    """How the user's turns are delimited."""

    PTT = "ptt"
    VAD = "vad"


class ViLevel(StrEnum):
    """How much Vietnamese the bot uses."""

    MANY = "many"
    MEDIUM = "medium"
    FEW = "few"
    NONE = "none"


@dataclass
class TurnContext:
    """Shared by Flows tools, MicGate, TurnSTTService and TranscriptAnnotator."""

    mode: Mode = Mode.OPEN
    item_id: str | None = None
    target_text: str | None = None
    expected_structure: str | None = None
    criteria: PassCriteria = field(default_factory=PassCriteria)
    attempts: int = 0
    best_score: float | None = None
    must_advance: bool = False
    completed_items: dict[str, Verdict] = field(default_factory=dict)
    lock_while_bot_speaks: bool = False
    input_mode: InputMode = InputMode.PTT
    vi_level: ViLevel = ViLevel.MEDIUM
    learner_level: str = "A1"
    last_audio: bytes | None = field(default=None, repr=False)

    def start_repeat(self, item_id: str, target_text: str, criteria: PassCriteria) -> None:
        """Wait for the learner to repeat a model sentence.

        Attempts are only reset when the item changes, so asking the same item
        again (e.g. after a question in Vietnamese) cannot grant extra attempts.
        """
        if item_id != self.item_id:
            self.attempts = 0
            self.best_score = None
            self.must_advance = False
        self.mode = Mode.REPEAT
        self.item_id = item_id
        self.target_text = target_text
        self.criteria = criteria

    def start_question(self, expected_structure: str | None) -> None:
        """Wait for an answer to an open question about the target structure."""
        self.mode = Mode.QUESTION
        self.expected_structure = expected_structure
        self.target_text = None

    def reset_for_node(self, *, lock_while_bot_speaks: bool) -> None:
        """Clear the exercise when entering a new lesson node."""
        self.mode = Mode.OPEN
        self.item_id = None
        self.target_text = None
        self.expected_structure = None
        self.attempts = 0
        self.best_score = None
        self.must_advance = False
        self.completed_items.clear()
        self.lock_while_bot_speaks = lock_while_bot_speaks

    def record_attempt(self, accuracy: float | None) -> Decision:
        """Count one scored REPEAT attempt and return the resulting decision."""
        self.attempts += 1
        if accuracy is not None and (self.best_score is None or accuracy > self.best_score):
            self.best_score = accuracy
        decision = self.decision()
        if decision.done and self.item_id is not None:
            self.completed_items[self.item_id] = decision.verdict
        self.must_advance = decision.verdict is Verdict.EXHAUSTED
        return decision

    def decision(self) -> Decision:
        """Current verdict for the exercise in progress."""
        return evaluate(self.best_score, self.attempts, self.criteria)

    def to_checkpoint(self) -> dict[str, Any]:
        """Serializable snapshot used to resume after a reconnect."""
        return {
            "mode": self.mode.value,
            "item_id": self.item_id,
            "target_text": self.target_text,
            "expected_structure": self.expected_structure,
            "attempts": self.attempts,
            "best_score": self.best_score,
            "completed_items": {k: v.value for k, v in self.completed_items.items()},
            "lock_while_bot_speaks": self.lock_while_bot_speaks,
            "input_mode": self.input_mode.value,
            "vi_level": self.vi_level.value,
            "learner_level": self.learner_level,
        }
