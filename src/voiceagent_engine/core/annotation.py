"""Format learner turns as structured lines the Teacher prompt can read consistently."""

from voiceagent_engine.core.models import Mode, PronResult, SttResult

LOW_CONFIDENCE_THRESHOLD = 0.5
WEAK_WORD_SCORE_THRESHOLD = 60.0


def _quote(value: str) -> str:
    return '"' + value.replace('"', "'") + '"'


def low_confidence_words(stt: SttResult, threshold: float = LOW_CONFIDENCE_THRESHOLD) -> list[str]:
    """Words STT was unsure about, so the LLM does not 'correct' a recognition error."""
    return [w.word for w in stt.words if w.confidence < threshold]


def weak_words(pron: PronResult, threshold: float = WEAK_WORD_SCORE_THRESHOLD) -> list[str]:
    """Words scored below threshold, as ``word:error`` (or just ``word``)."""
    return [f"{w.word}:{w.error}" if w.error else w.word for w in pron.words if w.score < threshold]


def format_repeat(
    *,
    target: str,
    heard: str,
    pron: PronResult | None,
    attempt: int,
    max_attempts: int,
    final: bool,
) -> str:
    """Line for a REPEAT turn; ``accuracy=unavailable`` when assessment failed."""
    parts = [f"target={_quote(target)}", f"heard={_quote(heard)}"]
    if pron is None:
        parts.append("accuracy=unavailable")
    else:
        parts.append(f"accuracy={pron.accuracy:.0f}")
        if weak := weak_words(pron):
            parts.append(f"weak={_quote(', '.join(weak))}")
    parts.append(f"attempt={attempt}/{max_attempts}")
    if final:
        parts.append("final=true")
    return f"[REPEAT {' '.join(parts)}]"


def format_question(*, expected: str | None, stt: SttResult) -> str:
    """Line for a QUESTION turn, flagging words STT was unsure about."""
    parts = []
    if expected:
        parts.append(f"expected={_quote(expected)}")
    parts.append(f"heard={_quote(stt.text)}")
    if unsure := low_confidence_words(stt):
        parts.append(f"low_conf={_quote(', '.join(unsure))}")
    return f"[QUESTION {' '.join(parts)}]"


def format_open(*, heard: str, during: Mode | None = None) -> str:
    """Line for a free turn; ``during`` names the exercise the learner stepped out of."""
    suffix = f" during={during.name}" if during is not None and during is not Mode.OPEN else ""
    return f"[OPEN heard={_quote(heard)}{suffix}]"
