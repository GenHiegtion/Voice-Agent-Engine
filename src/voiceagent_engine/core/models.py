"""Domain types shared by adapters, services and processors (no Pipecat imports)."""

from dataclasses import dataclass
from enum import StrEnum


class Lang(StrEnum):
    """Language of a spoken segment."""

    VI = "vi"
    EN = "en"


class Mode(StrEnum):
    """What the backend is waiting for from the learner."""

    OPEN = "open"
    REPEAT = "repeat"
    QUESTION = "question"


SLOW_SUFFIX = "_slow"


@dataclass(frozen=True)
class TeacherVoice:
    """A teacher's voice for voice-cloning TTS: a reference clip and, optionally, its transcript.

    ``ref_audio_base64`` is the clip file (any common audio format, 1–30 s) in Base64.
    ``prompt_text`` is what is said in the clip; it helps the model match the voice.
    """

    ref_audio_base64: str
    prompt_text: str | None = None


@dataclass(frozen=True)
class WordConfidence:
    """One word recognised by STT with its probability."""

    word: str
    confidence: float


@dataclass(frozen=True)
class SttResult:
    """Result of one STT call for a whole utterance."""

    text: str
    lang: str
    confidence: float
    words: tuple[WordConfidence, ...] = ()


@dataclass(frozen=True)
class WordScore:
    """Pronunciation score of one word (0–100) and the detected error, if any."""

    word: str
    score: float
    error: str | None = None


@dataclass(frozen=True)
class PronResult:
    """Pronunciation assessment of an utterance against a reference sentence."""

    accuracy: float
    words: tuple[WordScore, ...] = ()


@dataclass(frozen=True)
class RecognitionResult:
    """Everything LessonSTTService learned about one learner turn.

    ``mode`` is what the backend was waiting for; ``effective_mode`` is how the
    turn is actually treated (OPEN when the learner switched to Vietnamese).
    """

    stt: SttResult
    pron: PronResult | None
    mode: Mode
    effective_mode: Mode
    pron_error: str | None = None


@dataclass(frozen=True)
class Segment:
    """A piece of teacher speech in a single language."""

    text: str
    lang: Lang
    slow: bool = False
    untagged: bool = False

    @property
    def text_type(self) -> str:
        """Pipecat ``text_type`` that carries the language through the TTS service."""
        return segment_text_type(self.lang, self.slow)


def segment_text_type(lang: Lang, slow: bool = False) -> str:
    """Encode language + speed as a Pipecat text_type, e.g. ``"en_slow"``."""
    return f"{lang}{SLOW_SUFFIX}" if slow else str(lang)


def parse_text_type(text_type: str | None) -> tuple[Lang, bool] | None:
    """Decode a text_type made by :func:`segment_text_type`; None if it is not one."""
    if not text_type:
        return None
    slow = text_type.endswith(SLOW_SUFFIX)
    base = text_type.removesuffix(SLOW_SUFFIX)
    try:
        return Lang(base), slow
    except ValueError:
        return None


def wrap_in_tag(text: str, lang: Lang, slow: bool = False) -> str:
    """Wrap text in the language tag format the LLM is asked to produce."""
    attrs = " slow" if slow else ""
    return f"<{lang}{attrs}>{text}</{lang}>"
