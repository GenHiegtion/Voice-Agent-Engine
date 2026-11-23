from voiceagent_engine.core.language_detect import (
    is_vietnamese_turn,
    target_similarity,
    vietnamese_word_ratio,
)
from voiceagent_engine.core.models import SttResult

TARGET = "I have three books."


def stt(text: str, lang: str, confidence: float = 0.9) -> SttResult:
    return SttResult(text=text, lang=lang, confidence=confidence)


def test_is_vietnamese_turn_question_in_vietnamese_returns_true() -> None:
    vi = stt("Cô ơi chữ books đọc sao ạ", "vi")
    en = stt("Coy oi chew books dock sow", "en", confidence=0.2)
    assert is_vietnamese_turn(detected=vi, english=en, target=TARGET)


def test_is_vietnamese_turn_mispronounced_attempt_with_low_confidence_returns_false() -> None:
    # Bad pronunciation: low English confidence, LID even says "vi", but it is an attempt.
    vi = stt("ai hép tri búc", "vi")
    en = stt("I have tree book", "en", confidence=0.3)
    assert not is_vietnamese_turn(detected=vi, english=en, target=TARGET)


def test_is_vietnamese_turn_english_answer_returns_false() -> None:
    vi = stt("Yesterday I go to the market", "en")
    en = stt("Yesterday I go to the market", "en")
    assert not is_vietnamese_turn(detected=vi, english=en, target=None)


def test_is_vietnamese_turn_question_mode_relies_on_language_only() -> None:
    vi = stt("Em không hiểu câu hỏi", "vi")
    en = stt("M come hew cow hoi", "en", confidence=0.1)
    assert is_vietnamese_turn(detected=vi, english=en, target=None)


def test_vietnamese_word_ratio_empty_text_is_zero() -> None:
    assert vietnamese_word_ratio("") == 0.0


def test_target_similarity_ignores_case_and_punctuation() -> None:
    assert target_similarity("i have THREE books", TARGET) == 1.0
