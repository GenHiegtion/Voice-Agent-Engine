from voiceagent_engine.core.criteria import PassCriteria, Verdict
from voiceagent_engine.core.models import Mode
from voiceagent_engine.session.turn_context import TurnContext

CRITERIA = PassCriteria(min_accuracy=70, max_attempts=2)


def test_start_repeat_same_item_keeps_attempts() -> None:
    turn = TurnContext()
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    turn.record_attempt(40)
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    assert turn.attempts == 1
    assert turn.mode is Mode.REPEAT


def test_start_repeat_new_item_resets_attempts() -> None:
    turn = TurnContext()
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    turn.record_attempt(40)
    turn.start_repeat("s2", "She has two cats.", CRITERIA)
    assert (turn.attempts, turn.best_score, turn.must_advance) == (0, None, False)


def test_record_attempt_exhausted_sets_must_advance_and_completes_item() -> None:
    turn = TurnContext()
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    turn.record_attempt(40)
    decision = turn.record_attempt(50)
    assert decision.verdict is Verdict.EXHAUSTED
    assert turn.must_advance
    assert turn.completed_items == {"s1": Verdict.EXHAUSTED}
    assert turn.best_score == 50


def test_record_attempt_passed_does_not_force_advance() -> None:
    turn = TurnContext()
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    assert turn.record_attempt(85).verdict is Verdict.PASSED
    assert not turn.must_advance


def test_reset_for_node_clears_exercise() -> None:
    turn = TurnContext()
    turn.start_repeat("s1", "I have three books.", CRITERIA)
    turn.record_attempt(85)
    turn.reset_for_node(lock_while_bot_speaks=True)
    assert turn.mode is Mode.OPEN
    assert turn.completed_items == {}
    assert turn.lock_while_bot_speaks
