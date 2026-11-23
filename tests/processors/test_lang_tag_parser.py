from pipecat.frames.frames import (
    AggregatedTextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.tests.utils import run_test

from voiceagent_engine.processors.lang_tag_parser import LangTagParser


async def test_parser_emits_language_segments_and_subtitles() -> None:
    frames = [
        LLMFullResponseStartFrame(),
        LLMTextFrame("<vi>Em nghe"),
        LLMTextFrame(" nhé:</vi><e"),
        LLMTextFrame("n slow>Three books.</en>"),
        LLMFullResponseEndFrame(),
    ]
    down, _ = await run_test(LangTagParser(), frames_to_send=frames)

    texts = [(f.text, f.text_type) for f in down if isinstance(f, AggregatedTextFrame)]
    assert texts == [("Em nghe nhé:", "vi"), ("Three books.", "en_slow")]
    assert not [f for f in down if type(f) is LLMTextFrame]

    subtitles = [f.data for f in down if isinstance(f, RTVIServerMessageFrame)]
    assert [(s["lang"], s["text"], s["slow"]) for s in subtitles] == [
        ("vi", "Em nghe nhé:", False),
        ("en", "Three books.", True),
    ]
    segment_ids = [f.id for f in down if isinstance(f, AggregatedTextFrame)]
    assert [s["segment_id"] for s in subtitles] == segment_ids


async def test_parser_passes_skip_tts_text_through() -> None:
    frame = LLMTextFrame("plain chat text")
    frame.skip_tts = True
    down, _ = await run_test(LangTagParser(), frames_to_send=[frame])
    assert [f.text for f in down if isinstance(f, LLMTextFrame)] == ["plain chat text"]
