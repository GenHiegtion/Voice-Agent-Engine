"""Split streamed LLM text into language segments for BilingualTTSService and subtitles."""

import logging

from pipecat.frames.frames import (
    AggregatedTextFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from voiceagent_engine.core.models import Segment
from voiceagent_engine.core.tag_parser import ParserStats, TagParser
from voiceagent_engine.rtvi.messages import SubtitleEvent, server_message

logger = logging.getLogger(__name__)


class LangTagParser(FrameProcessor):
    """Consume ``LLMTextFrame`` tokens and emit one ``AggregatedTextFrame`` per segment.

    The segment's language travels in ``text_type`` (``"vi"``, ``"en"``, ``"en_slow"``).
    The TTS service speaks an ``AggregatedTextFrame`` as-is, skipping its own
    sentence aggregator, so no second round of sentence splitting happens.
    """

    def __init__(self, **kwargs: object) -> None:
        """Create the processor with a fresh tag parser."""
        super().__init__(**kwargs)
        self._parser = TagParser()

    @property
    def stats(self) -> ParserStats:
        """Tag-format counters for this session."""
        return self._parser.stats

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        """Parse LLM text; pass every other frame through unchanged."""
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMTextFrame) and not frame.skip_tts:
            await self._push_segments(self._parser.feed(frame.text))
            return
        if isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
            self._parser.reset()
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._push_segments(self._parser.flush())
        await self.push_frame(frame, direction)

    async def _push_segments(self, segments: list[Segment]) -> None:
        for segment in segments:
            if segment.untagged:
                logger.warning("LLM text outside <vi>/<en> tags, treated as vi: %r", segment.text)
            text_frame = AggregatedTextFrame(segment.text, segment.text_type)
            subtitle = SubtitleEvent(
                segment_id=text_frame.id,
                lang=segment.lang,
                text=segment.text,
                slow=segment.slow,
            )
            await self.push_frame(server_message(subtitle))
            await self.push_frame(text_frame)
