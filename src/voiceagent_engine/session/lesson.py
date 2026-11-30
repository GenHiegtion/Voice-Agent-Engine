"""Lesson data the voice module needs: steps (PPP phases) and their practice items."""

from dataclasses import dataclass, field
from enum import StrEnum

from voiceagent_engine.core.criteria import PassCriteria
from voiceagent_engine.core.models import TeacherVoice


class Phase(StrEnum):
    """The five lesson phases, in order."""

    WARMUP = "warmup"
    PRESENT = "present"
    PRACTICE = "practice"
    PRODUCE = "produce"
    WRAPUP = "wrapup"


@dataclass(frozen=True)
class PracticeItem:
    """A model sentence the learner repeats."""

    item_id: str
    text: str
    ipa: str | None = None


@dataclass(frozen=True)
class LessonStep:
    """One node of the lesson flow."""

    step_id: str
    phase: Phase
    goal: str
    items: tuple[PracticeItem, ...] = ()
    expected_structure: str | None = None
    criteria: PassCriteria = field(default_factory=PassCriteria)

    def item(self, item_id: str) -> PracticeItem | None:
        """Find a practice item of this step by id."""
        return next((item for item in self.items if item.item_id == item_id), None)


@dataclass(frozen=True)
class Lesson:
    """An ordered list of steps, spoken in the voice of the lesson's teacher."""

    lesson_id: str
    title: str
    steps: tuple[LessonStep, ...]
    # The teacher's own voice (uploaded by an admin); None = the configured default voice.
    teacher_voice: TeacherVoice | None = None

    def first_step(self) -> LessonStep:
        """The step the lesson starts with."""
        return self.steps[0]

    def step_after(self, step_id: str) -> LessonStep | None:
        """The step following ``step_id``, or None at the end of the lesson."""
        ids = [step.step_id for step in self.steps]
        index = ids.index(step_id)
        return self.steps[index + 1] if index + 1 < len(self.steps) else None

    def step(self, step_id: str) -> LessonStep:
        """Look up a step by id."""
        return next(step for step in self.steps if step.step_id == step_id)

    def all_items(self) -> list[PracticeItem]:
        """Every practice item in the lesson (used to warm the audio cache)."""
        return [item for step in self.steps for item in step.items]
