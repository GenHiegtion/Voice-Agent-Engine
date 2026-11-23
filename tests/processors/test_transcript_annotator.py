from pipecat.frames.frames import TranscriptionFrame
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.tests.utils import run_test

from voiceagent_engine.core.criteria import PassCriteria
from voiceagent_engine.core.models import Mode, PronResult, RecognitionResult, SttResult, WordScore
from voiceagent_engine.processors.transcript_annotator import TranscriptAnnotator
from voiceagent_engine.session.turn_context import TurnContext

TARGET = "I have three books."


def repeat_turn() -> TurnContext:
    turn = TurnContext()
    turn.start_repeat("s1", TARGET, PassCriteria(min_accuracy=70, max_attempts=3))
    return turn


def transcription(result: RecognitionResult) -> TranscriptionFrame:
    return TranscriptionFrame(result.stt.text, "", "2026-11-23T00:00:00", result=result)


async def test_repeat_attempt_counts_and_pushes_assessment() -> None:
    turn = repeat_turn()
    pron = PronResult(62, (WordScore("books", 40, "/s/ cuối"),))
    result = RecognitionResult(
        SttResult("I have three book.", "en", 0.8), pron, Mode.REPEAT, Mode.REPEAT
    )

    down, _ = await run_test(TranscriptAnnotator(turn=turn), frames_to_send=[transcription(result)])

    [frame] = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert frame.text.startswith('[REPEAT target="I have three books."')
    assert "attempt=1/3" in frame.text
    assert turn.attempts == 1
    [message] = [f for f in down if isinstance(f, RTVIServerMessageFrame)]
    assert message.data["type"] == "assessment"
    assert message.data["accuracy"] == 62


async def test_vietnamese_question_during_repeat_does_not_count() -> None:
    turn = repeat_turn()
    stt = SttResult("Cô ơi books đọc sao ạ", "vi", 0.9)
    result = RecognitionResult(stt, None, Mode.REPEAT, Mode.OPEN)

    down, _ = await run_test(TranscriptAnnotator(turn=turn), frames_to_send=[transcription(result)])

    [frame] = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert frame.text == '[OPEN heard="Cô ơi books đọc sao ạ" during=REPEAT]'
    assert turn.attempts == 0


async def test_failed_assessment_is_not_an_attempt() -> None:
    turn = repeat_turn()
    stt = SttResult("I have three books.", "en", 0.9)
    result = RecognitionResult(stt, None, Mode.REPEAT, Mode.REPEAT, pron_error="TimeoutError")

    down, _ = await run_test(TranscriptAnnotator(turn=turn), frames_to_send=[transcription(result)])

    [frame] = [f for f in down if isinstance(f, TranscriptionFrame)]
    assert "accuracy=unavailable" in frame.text
    assert turn.attempts == 0
