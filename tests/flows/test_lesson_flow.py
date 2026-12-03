from unittest.mock import AsyncMock, MagicMock

import pytest
from pipecat.flows import NO_RESPONSE
from pipecat.frames.frames import LLMMessagesAppendFrame, TTSSpeakFrame
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame

from voiceagent_engine.core.models import Mode
from voiceagent_engine.flows import lesson_flow
from voiceagent_engine.flows.lesson_flow import LessonFlow
from voiceagent_engine.session.demo_lesson import demo_lesson
from voiceagent_engine.session.turn_context import TurnContext


def flow_manager() -> MagicMock:
    fm = MagicMock()
    fm.worker.queue_frame = AsyncMock()
    fm.set_node_from_config = AsyncMock()
    return fm


def queued(fm: MagicMock) -> list[object]:
    return [call.args[0] for call in fm.worker.queue_frame.await_args_list]


async def at_practice() -> tuple[LessonFlow, TurnContext, MagicMock]:
    turn = TurnContext()
    flow = LessonFlow(lesson=demo_lesson(), turn=turn)
    fm = flow_manager()
    flow.initial_node()
    await flow.next_step({"reason": "done"}, fm)  # warmup -> present
    await flow.next_step({"reason": "done"}, fm)  # present -> practice
    fm.worker.queue_frame.reset_mock()
    return flow, turn, fm


async def test_initial_node_is_warmup_with_its_tools() -> None:
    flow = LessonFlow(lesson=demo_lesson(), turn=TurnContext())
    node = flow.initial_node()
    assert node["name"] == "warmup"
    assert [f.name for f in node["functions"]] == ["show_board", "next_step"]


async def test_practice_node_enables_lock_and_restricts_item_ids() -> None:
    flow, turn, _ = await at_practice()
    node = flow.build_node(flow.step)
    assert turn.lock_while_bot_speaks
    ask_repeat = next(f for f in node["functions"] if f.name == "ask_repeat")
    assert ask_repeat.properties["item_id"]["enum"] == ["s1", "s2"]


async def test_ask_repeat_reads_model_sentence_from_lesson() -> None:
    flow, turn, fm = await at_practice()
    result, next_node = await flow.ask_repeat({"item_id": "s1", "focus_words": ["books"]}, fm)

    assert next_node is NO_RESPONSE
    assert (turn.mode, turn.target_text) == (Mode.REPEAT, "I have three books.")
    board, speak = queued(fm)
    assert isinstance(board, RTVIServerMessageFrame) and board.data["highlights"] == ["books"]
    assert isinstance(speak, TTSSpeakFrame)
    assert (speak.text, speak.text_type) == ("I have three books.", "en")


async def test_ask_repeat_unknown_item_without_text_is_an_error() -> None:
    flow, _, fm = await at_practice()
    result, next_node = await flow.ask_repeat({"item_id": "nope"}, fm)
    assert result["status"] == "error" and next_node is None


async def test_next_step_refused_until_all_items_done() -> None:
    flow, turn, fm = await at_practice()
    await flow.ask_repeat({"item_id": "s1"}, fm)
    turn.record_attempt(90)

    result, next_node = await flow.next_step({"reason": "good"}, fm)
    assert result["status"] == "refused" and "s2" in result["reason"]
    assert next_node is None

    await flow.ask_repeat({"item_id": "s2"}, fm)
    for _ in range(3):
        turn.record_attempt(30)
    result, next_node = await flow.next_step({"reason": "done"}, fm)
    assert next_node["name"] == "produce"
    assert [m.original for m in flow.mistakes] == ["She has two cats."]


async def test_forced_progress_moves_to_next_item(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lesson_flow, "FORCED_ADVANCE_GRACE_S", 0)
    flow, turn, fm = await at_practice()
    await flow.ask_repeat({"item_id": "s1"}, fm)
    for _ in range(3):
        turn.record_attempt(30)

    await flow.on_assistant_turn_stopped(fm)
    await flow._forced_task  # noqa: SLF001

    [append] = [f for f in queued(fm) if isinstance(f, LLMMessagesAppendFrame)]
    assert "s2" in append.messages[0]["content"]
    assert not turn.must_advance
    fm.set_node_from_config.assert_not_awaited()


async def test_forced_progress_leaves_step_after_last_item(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lesson_flow, "FORCED_ADVANCE_GRACE_S", 0)
    flow, turn, fm = await at_practice()
    await flow.ask_repeat({"item_id": "s1"}, fm)
    turn.record_attempt(90)
    await flow.ask_repeat({"item_id": "s2"}, fm)
    for _ in range(3):
        turn.record_attempt(30)

    await flow.on_assistant_turn_stopped(fm)
    await flow._forced_task  # noqa: SLF001

    [node] = fm.set_node_from_config.await_args.args
    assert node["name"] == "produce"
    assert flow.step.step_id == "produce"
