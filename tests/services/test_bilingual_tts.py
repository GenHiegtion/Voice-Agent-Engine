"""Also guards the Pipecat assumption BilingualTTSService relies on: run_tts runs
inside process_frame for the frame being processed. If an upgrade breaks this, the
language-routing assertions below fail."""

from pipecat.frames.frames import (
    AggregatedTextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSTextFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from voiceagent_engine.adapters.fakes import FakeTtsClient
from voiceagent_engine.core.models import Lang
from voiceagent_engine.services.audio_cache import AudioCache
from voiceagent_engine.services.bilingual_tts import BilingualTTSService

SAMPLE_RATE = 24000


def make_tts(
    cache: AudioCache | None = None,
) -> tuple[BilingualTTSService, FakeTtsClient]:
    client = FakeTtsClient(SAMPLE_RATE)
    tts = BilingualTTSService(
        client=client, cache=cache or AudioCache(), slow_rate=0.75, sample_rate=SAMPLE_RATE
    )
    return tts, client


async def test_llm_segments_are_routed_by_language_in_order() -> None:
    tts, client = make_tts()
    frames = [
        LLMFullResponseStartFrame(),
        AggregatedTextFrame("Bạn nghe mình đọc nhé.", "vi"),
        AggregatedTextFrame("Three books.", "en_slow"),
        AggregatedTextFrame("Bạn thử đi.", "vi"),
        LLMFullResponseEndFrame(),
        SleepFrame(sleep=0.2),
    ]
    down, _ = await run_test(tts, frames_to_send=frames)

    assert client.calls == [
        ("Bạn nghe mình đọc nhé.", Lang.VI, 1.0),
        ("Three books.", Lang.EN, 0.75),
        ("Bạn thử đi.", Lang.VI, 1.0),
    ]
    spoken = [f.text for f in down if isinstance(f, TTSTextFrame)]
    assert spoken == [
        "<vi>Bạn nghe mình đọc nhé.</vi>",
        "<en slow>Three books.</en>",
        "<vi>Bạn thử đi.</vi>",
    ]


async def test_speak_frame_uses_cache_and_its_text_type() -> None:
    cache = AudioCache()
    cache.put(Lang.EN, "I have three books.", False, b"\x01\x00" * 4800)
    tts, client = make_tts(cache)
    frames = [
        TTSSpeakFrame("I have three books!", text_type="en"),
        TTSSpeakFrame("Để mình nghe lại nhé.", text_type="vi", append_to_context=False),
        SleepFrame(sleep=0.2),
    ]
    down, _ = await run_test(tts, frames_to_send=frames)

    # The model sentence is served from the cache despite different punctuation.
    assert client.calls == [("Để mình nghe lại nhé.", Lang.VI, 1.0)]
    assert any(isinstance(f, TTSAudioRawFrame) for f in down)
