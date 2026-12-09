from voiceagent_engine.core.models import Mode
from voiceagent_engine.session.turn_context import TurnContext


def test_new_context_is_open() -> None:
    turn = TurnContext()
    assert (turn.mode, turn.target_text, turn.expected_structure) == (Mode.OPEN, None, None)


def test_start_repeat_sets_target() -> None:
    turn = TurnContext()
    turn.start_question("past simple")
    turn.start_repeat("I have three books.")
    assert turn.mode is Mode.REPEAT
    assert turn.target_text == "I have three books."
    assert turn.expected_structure is None


def test_start_question_clears_target() -> None:
    turn = TurnContext()
    turn.start_repeat("I have three books.")
    turn.start_question("past simple")
    assert turn.mode is Mode.QUESTION
    assert turn.target_text is None
    assert turn.expected_structure == "past simple"


def test_start_open_clears_exercise() -> None:
    turn = TurnContext()
    turn.start_repeat("I have three books.")
    turn.start_open()
    assert (turn.mode, turn.target_text, turn.expected_structure) == (Mode.OPEN, None, None)
