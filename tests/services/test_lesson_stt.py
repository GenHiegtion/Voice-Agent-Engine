from unittest.mock import AsyncMock

import pytest
from pipecat.frames.frames import TTSSpeakFrame

from voiceagent_engine.adapters.fakes import FakePronClient, FakeSttClient
from voiceagent_engine.core.criteria import PassCriteria
from voiceagent_engine.core.models import Lang, Mode, SttResult
from voiceagent_engine.services.lesson_stt import LessonSTTService
from voiceagent_engine.session.turn_context import TurnContext

TARGET = "I have three books."
FILLER = "Để cô nghe lại nhé."


def service(
    stt: FakeSttClient,
    pron: FakePronClient,
    *,
    mode: Mode = Mode.REPEAT,
    filler_delay_s: float = 1.0,
) -> LessonSTTService:
    turn = TurnContext()
    if mode is Mode.REPEAT:
        turn.start_repeat("s1", TARGET, PassCriteria())
    elif mode is Mode.QUESTION:
        turn.start_question("past simple")
    svc = LessonSTTService(
        turn=turn,
        stt=stt,
        pron=pron,
        pron_timeout_s=0.5,
        filler_delay_s=filler_delay_s,
        filler_text=FILLER,
    )
    svc.push_frame = AsyncMock()  # type: ignore[method-assign]
    return svc


async def test_recognize_mispronounced_attempt_stays_repeat_and_is_scored() -> None:
    stt = FakeSttClient(
        {
            Lang.EN: SttResult("I have tree book", "en", 0.3),
            None: SttResult("ai hép tri búc", "vi", 0.4),
        }
    )
    result = await service(stt, FakePronClient(accuracy=45)).recognize(b"wav")
    assert result.effective_mode is Mode.REPEAT
    assert result.pron is not None and result.pron.accuracy == 45


async def test_recognize_vietnamese_question_switches_to_open() -> None:
    stt = FakeSttClient(
        {
            Lang.EN: SttResult("Coy oi chew books dock sow", "en", 0.2),
            None: SttResult("Cô ơi chữ books đọc sao ạ", "vi", 0.9),
        }
    )
    result = await service(stt, FakePronClient()).recognize(b"wav")
    assert (result.mode, result.effective_mode) == (Mode.REPEAT, Mode.OPEN)
    assert result.stt.text == "Cô ơi chữ books đọc sao ạ"
    assert result.pron is None


async def test_recognize_open_mode_makes_one_auto_detect_call() -> None:
    stt = FakeSttClient({None: SttResult("Chào cô", "vi", 0.9)})
    result = await service(stt, FakePronClient(), mode=Mode.OPEN).recognize(b"wav")
    assert stt.calls == [(None, False)]
    assert result.effective_mode is Mode.OPEN


async def test_recognize_question_mode_uses_verbatim_and_no_scoring() -> None:
    stt = FakeSttClient({Lang.EN: SttResult("Yesterday I go to market", "en", 0.9)})
    pron = FakePronClient()
    result = await service(stt, pron, mode=Mode.QUESTION).recognize(b"wav")
    assert (Lang.EN, True) in stt.calls
    assert pron.calls == []
    assert result.effective_mode is Mode.QUESTION


@pytest.mark.parametrize(
    ("pron", "error"),
    [(FakePronClient(fail=True), "AdapterError"), (FakePronClient(latency_s=2.0), "TimeoutError")],
)
async def test_recognize_scoring_failure_keeps_turn(pron: FakePronClient, error: str) -> None:
    stt = FakeSttClient({Lang.EN: SttResult(TARGET, "en", 0.9)})
    result = await service(stt, pron).recognize(b"wav")
    assert result.pron is None
    assert result.pron_error == error
    assert result.effective_mode is Mode.REPEAT


async def test_recognize_slow_scoring_plays_filler_once() -> None:
    stt = FakeSttClient({Lang.EN: SttResult(TARGET, "en", 0.9)})
    svc = service(stt, FakePronClient(latency_s=0.1), filler_delay_s=0.02)
    await svc.recognize(b"wav")
    [call] = svc.push_frame.await_args_list
    frame = call.args[0]
    assert isinstance(frame, TTSSpeakFrame)
    assert (frame.text, frame.text_type, frame.append_to_context) == (FILLER, "vi", False)


async def test_recognize_fast_scoring_plays_no_filler() -> None:
    stt = FakeSttClient({Lang.EN: SttResult(TARGET, "en", 0.9)})
    svc = service(stt, FakePronClient())
    await svc.recognize(b"wav")
    svc.push_frame.assert_not_awaited()
