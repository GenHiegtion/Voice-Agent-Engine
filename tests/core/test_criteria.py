import pytest

from voiceagent_engine.core.criteria import PassCriteria, Verdict, evaluate

CRITERIA = PassCriteria(min_accuracy=70, max_attempts=3)


@pytest.mark.parametrize(
    ("best", "attempts", "verdict"),
    [
        (70.0, 1, Verdict.PASSED),
        (69.0, 2, Verdict.CONTINUE),
        (69.0, 3, Verdict.EXHAUSTED),
        (None, 0, Verdict.CONTINUE),
        (None, 3, Verdict.EXHAUSTED),
        (90.0, 3, Verdict.PASSED),
    ],
)
def test_evaluate_verdicts(best: float | None, attempts: int, verdict: Verdict) -> None:
    assert evaluate(best, attempts, CRITERIA).verdict is verdict


def test_evaluate_continue_reason_mentions_attempts() -> None:
    assert "attempt 1/3" in evaluate(50.0, 1, CRITERIA).reason
