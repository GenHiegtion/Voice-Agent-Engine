from voiceagent_engine.core.annotation import format_open, format_question, format_repeat
from voiceagent_engine.core.models import Mode, PronResult, SttResult, WordConfidence, WordScore


def test_format_repeat_includes_weak_words_and_final_flag() -> None:
    pron = PronResult(accuracy=58, words=(WordScore("I", 95), WordScore("books", 40, "/s/ cuối")))
    line = format_repeat(
        target="I have three books.",
        heard="I have three book.",
        pron=pron,
        attempt=3,
        max_attempts=3,
        final=True,
    )
    assert line == (
        '[REPEAT target="I have three books." heard="I have three book." accuracy=58 '
        'weak="books:/s/ cuối" attempt=3/3 final=true]'
    )


def test_format_repeat_without_score_marks_unavailable() -> None:
    line = format_repeat(
        target="Hi.", heard="Hi.", pron=None, attempt=1, max_attempts=3, final=False
    )
    assert "accuracy=unavailable" in line


def test_format_question_flags_low_confidence_words() -> None:
    stt = SttResult(
        "I go market",
        "en",
        0.6,
        words=(WordConfidence("I", 0.9), WordConfidence("go", 0.8), WordConfidence("market", 0.3)),
    )
    line = format_question(expected="past simple", stt=stt)
    assert line == '[QUESTION expected="past simple" heard="I go market" low_conf="market"]'


def test_format_open_during_repeat_and_quote_escaping() -> None:
    assert format_open(heard='Cô ơi "books"', during=Mode.REPEAT) == (
        "[OPEN heard=\"Cô ơi 'books'\" during=REPEAT]"
    )
    assert format_open(heard="Chào cô", during=Mode.OPEN) == '[OPEN heard="Chào cô"]'
