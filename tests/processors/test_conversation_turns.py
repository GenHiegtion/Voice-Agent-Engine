import asyncio
from collections.abc import AsyncIterator

from pipecat.frames.frames import (
    AggregatedTextFrame,
    EndWorkerFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.conversation import (
    ReplyEnd,
    ReplyEvent,
    ReplyFailed,
    ReplyMistake,
    ReplySegment,
    ReplyTerminal,
    SessionRequest,
)
from voiceagent_engine.core.models import Lang
from voiceagent_engine.processors.conversation_turns import (
    ConversationTurnProcessor,
    last_user_text,
)

ERROR_TEXT = "Xin lỗi, em nói lại nhé."


class FakeLlmModule:
    """Scripted LLM module; ``hold`` keeps the stream open after the script."""

    def __init__(self, events: list[ReplyEvent], *, hold: bool = False, fail: bool = False):
        self.events = events
        self.hold = hold
        self.fail = fail
        self.turns: list[str | None] = []
        self.deliveries: list[tuple[str, int]] = []
        self.closed_streams = 0

    async def open_session(self, request: SessionRequest) -> str:
        return "s-1"

    async def run_turn(
        self, session_id: str, *, text: str | None, turn_id: str
    ) -> AsyncIterator[ReplyEvent]:
        self.turns.append(text)
        try:
            if self.fail:
                raise AdapterError("llm: cannot reach")
            for event in self.events:
                yield event
            if self.hold:
                await asyncio.Event().wait()
        finally:
            self.closed_streams += 1

    async def delivered(self, session_id: str, turn_id: str, seq: int) -> None:
        self.deliveries.append((session_id, seq))

    async def end_session(self, session_id: str) -> None:
        pass


def processor(fake: FakeLlmModule) -> ConversationTurnProcessor:
    turns = ConversationTurnProcessor(client=fake, request=SessionRequest(), error_text=ERROR_TEXT)
    turns._session_id = "s-1"  # as after start(): the session is open
    return turns


def learner_says(text: str) -> LLMContextFrame:
    return LLMContextFrame(LLMContext(messages=[{"role": "user", "content": text}]))


def spoken(frames: list) -> list[tuple[str, str]]:
    return [(f.text, f.text_type) for f in frames if isinstance(f, AggregatedTextFrame)]


def server_events(frames: list) -> list[dict]:
    return [f.data for f in frames if isinstance(f, RTVIServerMessageFrame)]


def test_last_user_text_reads_strings_and_text_parts() -> None:
    assert last_user_text([{"role": "user", "content": " hi "}]) == "hi"
    parts = [{"type": "text", "text": "I like"}, {"type": "text", "text": "tea"}]
    assert last_user_text([{"role": "user", "content": parts}]) == "I like tea"
    assert last_user_text([{"role": "assistant", "content": "x"}]) is None
    assert last_user_text([]) is None


async def test_learner_turn_is_spoken_with_languages_subtitles_and_mistakes() -> None:
    fake = FakeLlmModule(
        [
            ReplySegment(0, Lang.VI, "Gần đúng rồi!"),
            ReplyMistake("grammar", "I go", "I went", "Quá khứ dùng went."),
            ReplySegment(1, Lang.EN, "I went to school.", slow=True),
            ReplyTerminal("open_turn"),
            ReplyEnd(300),
        ]
    )
    down, _ = await run_test(
        processor(fake), frames_to_send=[learner_says("I go to school"), SleepFrame(0.1)]
    )
    assert fake.turns == ["I go to school"]
    assert spoken(down) == [("Gần đúng rồi!", "vi"), ("I went to school.", "en_slow")]
    events = server_events(down)
    assert [e["type"] for e in events] == ["subtitle", "mistake", "subtitle"]
    assert events[1]["corrected"] == "I went"
    kinds = [type(f) for f in down]
    assert kinds.index(LLMFullResponseStartFrame) < kinds.index(LLMFullResponseEndFrame)
    assert not any(isinstance(f, LLMContextFrame) for f in down)


async def test_failed_turn_says_the_error_line() -> None:
    fake = FakeLlmModule([], fail=True)
    down, _ = await run_test(processor(fake), frames_to_send=[learner_says("hi"), SleepFrame(0.1)])
    assert spoken(down) == [(ERROR_TEXT, "vi")]


async def test_turn_failed_event_without_speech_says_the_error_line() -> None:
    fake = FakeLlmModule([ReplyFailed("providers_down")])
    down, _ = await run_test(processor(fake), frames_to_send=[learner_says("hi"), SleepFrame(0.1)])
    assert spoken(down) == [(ERROR_TEXT, "vi")]


async def test_end_lesson_ends_the_session_after_speaking() -> None:
    fake = FakeLlmModule([ReplySegment(0, Lang.VI, "Tạm biệt!"), ReplyTerminal("end_lesson")])
    down, _ = await run_test(processor(fake), frames_to_send=[learner_says("bye"), SleepFrame(0.1)])
    kinds = [type(f) for f in down]
    assert kinds.index(AggregatedTextFrame) < kinds.index(EndWorkerFrame)


async def test_barge_in_reports_delivery_and_closes_the_stream() -> None:
    fake = FakeLlmModule([ReplySegment(0, Lang.VI, "Một"), ReplySegment(1, Lang.VI, "Hai")])
    fake.hold = True
    frames = [learner_says("hello"), SleepFrame(0.1), InterruptionFrame(), SleepFrame(0.1)]
    await run_test(processor(fake), frames_to_send=frames)
    assert fake.deliveries == [("s-1", 1)]
    assert fake.closed_streams == 1


async def test_speculative_context_does_not_start_a_turn() -> None:
    fake = FakeLlmModule([ReplySegment(0, Lang.VI, "x")])
    frame = learner_says("hel")
    frame.speculation = True
    await run_test(processor(fake), frames_to_send=[frame, SleepFrame(0.05)])
    assert fake.turns == []


async def test_joining_without_greet_opens_the_session_but_says_nothing() -> None:
    fake = FakeLlmModule([ReplySegment(1, Lang.EN, "Hello!")])
    request = SessionRequest(session_id="s-1", greet=False)
    turns = ConversationTurnProcessor(client=fake, request=request)
    await turns._open_and_greet()  # what start() runs as a task
    assert turns.session_id == "s-1"
    assert fake.turns == []
