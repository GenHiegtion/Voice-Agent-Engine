"""Streaming parser that splits LLM output into ``<vi>`` / ``<en>`` language segments."""

import re
from dataclasses import dataclass

from voiceagent_engine.core.models import Lang, Segment

SENTENCE_END_CHARS = ".!?…"
MAX_TAG_LENGTH = 32
DEFAULT_LANG = Lang.VI
_TAG_RE = re.compile(r"<\s*(/)?\s*(vi|en)\b([^>]*)>", re.IGNORECASE)
_SLOW_ATTR_RE = re.compile(r"\bslow\b(\s*=\s*[\"']?(true|1)[\"']?)?", re.IGNORECASE)


@dataclass
class ParserStats:
    """Counters used to monitor how well the LLM follows the tag format."""

    total_chars: int = 0
    vi_chars: int = 0
    untagged_chars: int = 0
    unknown_tags: int = 0


class TagParser:
    """Turn a token stream into language segments, one per sentence or closed tag.

    Tags may be split across tokens (``<e`` + ``n slow="true">``). Text outside
    any tag is treated as Vietnamese and marked ``untagged``. Unknown tags are
    dropped and counted.
    """

    def __init__(self) -> None:
        """Create a parser with empty state and zeroed stats."""
        self.stats = ParserStats()
        self.reset()

    def reset(self) -> None:
        """Forget the current response (e.g. on interruption); stats are kept."""
        self._lang = DEFAULT_LANG
        self._slow = False
        self._inside_tag = False
        self._text: list[str] = []
        self._tag_buffer: str | None = None
        self._pending_sentence_end = False

    def feed(self, chunk: str) -> list[Segment]:
        """Consume a chunk of streamed text and return the segments it completed."""
        segments: list[Segment] = []
        for char in chunk:
            segments.extend(self._feed_char(char))
        return segments

    def flush(self) -> list[Segment]:
        """End of response: return whatever text is left and reset the language state."""
        if self._tag_buffer is not None:
            # An unfinished "<..." at the end is plain text, not a tag.
            self._text.append(self._tag_buffer)
            self._tag_buffer = None
        segments = self._emit()
        self.reset()
        return segments

    def _feed_char(self, char: str) -> list[Segment]:
        if self._tag_buffer is not None:
            return self._feed_tag_char(char)
        if char == "<":
            self._tag_buffer = char
            return []

        segments: list[Segment] = []
        if self._pending_sentence_end:
            self._pending_sentence_end = False
            if char.isspace():
                segments = self._emit()
        self._text.append(char)
        if char in SENTENCE_END_CHARS:
            self._pending_sentence_end = True
        return segments

    def _feed_tag_char(self, char: str) -> list[Segment]:
        assert self._tag_buffer is not None
        self._tag_buffer += char
        if char == ">":
            raw, self._tag_buffer = self._tag_buffer, None
            return self._handle_tag(raw)
        if len(self._tag_buffer) > MAX_TAG_LENGTH:
            # Too long to be one of our tags: it was a literal "<" in the text.
            self._text.append(self._tag_buffer)
            self._tag_buffer = None
        return []

    def _handle_tag(self, raw: str) -> list[Segment]:
        match = _TAG_RE.fullmatch(raw)
        if match is None:
            self.stats.unknown_tags += 1
            return []
        closing, name, attrs = match.groups()
        segments = self._emit()
        if closing:
            self._lang, self._slow, self._inside_tag = DEFAULT_LANG, False, False
        else:
            self._lang = Lang(name.lower())
            self._slow = self._lang is Lang.EN and bool(_SLOW_ATTR_RE.search(attrs))
            self._inside_tag = True
        return segments

    def _emit(self) -> list[Segment]:
        text = "".join(self._text).strip()
        self._text.clear()
        self._pending_sentence_end = False
        if not text:
            return []
        untagged = not self._inside_tag
        self.stats.total_chars += len(text)
        if self._lang is Lang.VI:
            self.stats.vi_chars += len(text)
        if untagged:
            self.stats.untagged_chars += len(text)
        return [Segment(text=text, lang=self._lang, slow=self._slow, untagged=untagged)]
