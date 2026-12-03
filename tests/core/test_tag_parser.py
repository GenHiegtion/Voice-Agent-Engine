import random

import pytest

from voiceagent_engine.core.models import Lang, Segment
from voiceagent_engine.core.tag_parser import TagParser

RESPONSE = (
    '<vi>Bạn nghe mình đọc nhé: </vi><en slow="true">I have three books.</en><vi>Bạn thử nhé!</vi>'
)
EXPECTED = [
    Segment("Bạn nghe mình đọc nhé:", Lang.VI),
    Segment("I have three books.", Lang.EN, slow=True),
    Segment("Bạn thử nhé!", Lang.VI),
]


def parse_in_chunks(text: str, sizes: list[int]) -> list[Segment]:
    parser = TagParser()
    segments: list[Segment] = []
    pos = 0
    for size in sizes:
        segments += parser.feed(text[pos : pos + size])
        pos += size
    segments += parser.feed(text[pos:])
    return segments + parser.flush()


@pytest.mark.parametrize("seed", range(50))
def test_feed_random_token_boundaries_gives_same_segments(seed: int) -> None:
    rng = random.Random(seed)
    sizes = [rng.randint(1, 5) for _ in range(len(RESPONSE))]
    assert parse_in_chunks(RESPONSE, sizes) == EXPECTED


def test_feed_splits_sentences_inside_one_tag() -> None:
    parser = TagParser()
    segments = parser.feed("<vi>Giỏi lắm. Mình làm tiếp nhé.</vi>") + parser.flush()
    assert [s.text for s in segments] == ["Giỏi lắm.", "Mình làm tiếp nhé."]


def test_feed_does_not_split_decimal_numbers() -> None:
    parser = TagParser()
    segments = parser.feed("<en>It costs 3.5 dollars.</en>") + parser.flush()
    assert [s.text for s in segments] == ["It costs 3.5 dollars."]


def test_flush_text_outside_tags_is_vietnamese_and_untagged() -> None:
    parser = TagParser()
    segments = parser.feed("Chào bạn") + parser.flush()
    assert segments == [Segment("Chào bạn", Lang.VI, untagged=True)]
    assert parser.stats.untagged_chars == len("Chào bạn")


def test_flush_missing_closing_tag_keeps_language() -> None:
    parser = TagParser()
    segments = parser.feed("<en>Good job") + parser.flush()
    assert segments == [Segment("Good job", Lang.EN)]


def test_feed_unknown_tag_is_dropped_and_counted() -> None:
    parser = TagParser()
    segments = parser.feed("<vi>Xin <b>chào</b></vi>") + parser.flush()
    assert [s.text for s in segments] == ["Xin chào"]
    assert parser.stats.unknown_tags == 2


def test_flush_unfinished_tag_becomes_text() -> None:
    parser = TagParser()
    segments = parser.feed("<en>a <") + parser.flush()
    assert [s.text for s in segments] == ["a <"]


def test_reset_drops_partial_response() -> None:
    parser = TagParser()
    parser.feed("<en>Half a sent")
    parser.reset()
    assert parser.flush() == []
