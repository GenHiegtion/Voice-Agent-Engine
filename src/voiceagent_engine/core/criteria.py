"""Pass/advance rules for an exercise, decided in code rather than by the LLM."""

from dataclasses import dataclass
from enum import StrEnum

DEFAULT_MIN_ACCURACY = 70.0
DEFAULT_MAX_ATTEMPTS = 3


class Verdict(StrEnum):
    """Outcome of checking an exercise against its criteria."""

    PASSED = "passed"
    EXHAUSTED = "exhausted"
    CONTINUE = "continue"


@dataclass(frozen=True)
class PassCriteria:
    """When an exercise counts as done."""

    min_accuracy: float = DEFAULT_MIN_ACCURACY
    max_attempts: int = DEFAULT_MAX_ATTEMPTS


@dataclass(frozen=True)
class Decision:
    """A verdict plus a short reason the LLM can read."""

    verdict: Verdict
    reason: str

    @property
    def done(self) -> bool:
        """True when the exercise should not be repeated any more."""
        return self.verdict is not Verdict.CONTINUE


def evaluate(best_score: float | None, attempts: int, criteria: PassCriteria) -> Decision:
    """Check the best score and attempt count of an exercise against its criteria."""
    if best_score is not None and best_score >= criteria.min_accuracy:
        return Decision(
            Verdict.PASSED, f"best accuracy {best_score:.0f} ≥ {criteria.min_accuracy:.0f}"
        )
    if attempts >= criteria.max_attempts:
        return Decision(Verdict.EXHAUSTED, f"used {attempts}/{criteria.max_attempts} attempts")
    best = "none" if best_score is None else f"{best_score:.0f}"
    return Decision(
        Verdict.CONTINUE,
        f"best accuracy {best} < {criteria.min_accuracy:.0f}, "
        f"attempt {attempts}/{criteria.max_attempts}",
    )
