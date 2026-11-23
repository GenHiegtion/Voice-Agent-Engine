"""Decide whether a learner turn was actually Vietnamese (e.g. a question to the teacher).

Low English STT confidence is deliberately NOT used as a signal: A1–A2 learners who
mispronounce get low confidence too, and those are exactly the turns that need scoring.
"""

import re
from difflib import SequenceMatcher

from voiceagent_engine.core.models import Lang, SttResult

VI_SPECIFIC_CHARS = frozenset("ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ")
VI_WORD_RATIO_THRESHOLD = 0.3
TARGET_SIMILARITY_THRESHOLD = 0.5
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    """Lower-case words without punctuation."""
    return _WORD_RE.findall(text.lower())


def vietnamese_word_ratio(text: str) -> float:
    """Share of words that contain a Vietnamese-only letter or tone mark."""
    words = normalize_words(text)
    if not words:
        return 0.0
    vi_words = sum(1 for word in words if VI_SPECIFIC_CHARS.intersection(word))
    return vi_words / len(words)


def target_similarity(heard: str, target: str) -> float:
    """Character-level similarity (0–1) between what STT heard and the model sentence.

    Character level, not word level: a mispronounced "tree" for "three" is still
    mostly the same sentence.
    """
    a, b = " ".join(normalize_words(heard)), " ".join(normalize_words(target))
    return SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def is_vietnamese_turn(
    *,
    detected: SttResult,
    english: SttResult,
    target: str | None,
    vi_ratio_threshold: float = VI_WORD_RATIO_THRESHOLD,
    similarity_threshold: float = TARGET_SIMILARITY_THRESHOLD,
) -> bool:
    """True when the learner spoke Vietnamese instead of attempting the English task.

    Args:
        detected: STT result with automatic language detection.
        english: STT result of the same audio forced to English.
        target: Model sentence in REPEAT mode; None in QUESTION mode.
        vi_ratio_threshold: Minimum share of Vietnamese words to call it Vietnamese.
        similarity_threshold: Below this similarity to the target, the attempt is
            not considered an attempt at the model sentence.
    """
    looks_vietnamese = (
        detected.lang == Lang.VI or vietnamese_word_ratio(detected.text) >= vi_ratio_threshold
    )
    if not looks_vietnamese:
        return False
    if target is None:
        return True
    return target_similarity(english.text, target) < similarity_threshold
