import json
from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.conversation import (
    DEMO_USER_ID,
    ConversationClient,
    ReplyBoard,
    ReplyEnd,
    ReplyFailed,
    ReplySegment,
    ReplyTerminal,
    SessionRequest,
    SseDecoder,
    parse_event,
    session_request,
)
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModelEndpoint, Settings
from voiceagent_engine.core.models import Lang

LLM_MODULE = ModelEndpoint("llm", "https://llm.example.com", api_key=SecretStr("bot-key"))


def make_client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[ConversationClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    http = ModelHttp.from_settings(Settings(_env_file=None), transport=httpx.MockTransport(record))
    return ConversationClient(http, LLM_MODULE), seen


def sse(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


STREAM = (
    sse("segment", {"kind": "segment", "turn_id": "t", "seq": 0, "lang": "vi", "text": "Chào em!"})
    + sse("board", {"kind": "board", "turn_id": "t", "text": "coffee", "note_vi": "cà phê"})
    + sse("segment", {"kind": "segment", "turn_id": "t", "seq": 1, "lang": "en", "text": "Hi."})
    + sse("terminal", {"kind": "terminal", "turn_id": "t", "tool": "open_turn", "args": {}})
    + sse("turn_end", {"kind": "turn_end", "turn_id": "t", "ttft_ms": 420})
)


def test_sse_decoder_is_chunk_invariant() -> None:
    raw = STREAM.encode()
    whole = SseDecoder().feed(raw)
    decoder = SseDecoder()
    split = [m for i in range(len(raw)) for m in decoder.feed(raw[i : i + 1])]
    assert split == whole
    assert [kind for kind, _ in whole] == ["segment", "board", "segment", "terminal", "turn_end"]
    assert json.loads(whole[0][1])["text"] == "Chào em!"


def test_sse_decoder_ignores_comments_and_crlf() -> None:
    raw = b": keep-alive\r\n\r\nevent: turn_end\r\ndata: {}\r\n\r\n"
    assert SseDecoder().feed(raw) == [("turn_end", "{}")]


def test_parse_event_maps_known_kinds_and_skips_others() -> None:
    assert parse_event("segment", {"seq": 2, "lang": "en", "text": "Hi", "slow": True}) == (
        ReplySegment(seq=2, lang=Lang.EN, text="Hi", slow=True)
    )
    assert parse_event("board", {"text": "a", "highlights": ["a"], "note_vi": "n"}) == (
        ReplyBoard(text="a", highlights=("a",), note="n")
    )
    assert parse_event("turn_failed", {"reason": "providers_down"}) == ReplyFailed("providers_down")
    assert parse_event("something_new", {}) is None


def test_parse_event_rejects_malformed_segment() -> None:
    with pytest.raises(AdapterError):
        parse_event("segment", {"seq": 0, "lang": "fr", "text": "Bonjour"})


def test_session_request_reads_client_fields_but_never_the_user() -> None:
    data = {"scenario": "cafe-order", "level": "a2", "persona_id": "lan", "user_id": "intruder"}
    assert session_request(data) == SessionRequest(
        user_id=DEMO_USER_ID, persona_id="lan", scenario_id="cafe-order", cefr="A2"
    )


def test_session_request_drops_invalid_values() -> None:
    data = {"level": "beginner", "persona_id": "../../x", "scenario": "  "}
    assert session_request(data) == SessionRequest(user_id=DEMO_USER_ID)


def test_session_request_greets_only_in_a_session_it_opens_unless_told() -> None:
    assert session_request({}).greet is True
    assert session_request({"session_id": "s-1"}).greet is False
    assert session_request({"session_id": "s-1", "greet": True}).greet is True
    assert session_request({"greet": "no"}).greet is True  # not a boolean: the default


async def test_open_session_scenario_mode_with_level() -> None:
    client, seen = make_client(lambda r: httpx.Response(201, json={"session_id": "s-1"}))
    request = SessionRequest(user_id="u", persona_id="lan", scenario_id="cafe", cefr="B1")
    assert await client.open_session(request) == "s-1"
    assert seen[0].url == "https://llm.example.com/sessions"
    assert seen[0].headers["X-API-Key"] == "bot-key"
    assert json.loads(seen[0].content) == {
        "user_id": "u",
        "persona_id": "lan",
        "mode": "scenario",
        "scenario_id": "cafe",
        "learner": {"cefr": "B1"},
    }


async def test_open_session_free_chat_without_scenario() -> None:
    client, seen = make_client(lambda r: httpx.Response(201, json={"session_id": "s-2"}))
    await client.open_session(SessionRequest(user_id="u", persona_id="lan"))
    assert json.loads(seen[0].content) == {"user_id": "u", "persona_id": "lan", "mode": "free_chat"}


async def test_open_session_joins_given_session_without_a_request() -> None:
    client, seen = make_client(lambda r: httpx.Response(500))
    assert await client.open_session(SessionRequest(session_id="host-opened")) == "host-opened"
    assert seen == []


async def test_open_session_without_persona_uses_first_published_one() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"items": [{"id": "minh"}, {"id": "lan"}]})
        return httpx.Response(201, json={"session_id": "s-3"})

    client, seen = make_client(handler)
    assert await client.open_session(SessionRequest(user_id="u")) == "s-3"
    assert seen[0].url.path == "/personas" and seen[0].headers["X-API-Key"] == "bot-key"
    assert json.loads(seen[1].content)["persona_id"] == "minh"


async def test_open_session_without_published_persona_fails() -> None:
    client, _ = make_client(lambda r: httpx.Response(200, json={"items": []}))
    with pytest.raises(AdapterError, match="no published persona"):
        await client.open_session(SessionRequest(user_id="u"))


async def test_open_session_error_becomes_adapter_error() -> None:
    body = {"error": {"code": "persona_not_found", "message": "unknown persona"}}
    client, _ = make_client(lambda r: httpx.Response(404, json=body))
    with pytest.raises(AdapterError, match="404"):
        await client.open_session(SessionRequest(user_id="u", persona_id="nobody"))


async def test_run_turn_streams_events() -> None:
    client, seen = make_client(
        lambda r: httpx.Response(200, text=STREAM, headers={"content-type": "text/event-stream"})
    )
    events = [e async for e in client.run_turn("s-1", text="I want coffee", turn_id="t")]
    assert seen[0].url == "https://llm.example.com/sessions/s-1/turns"
    assert json.loads(seen[0].content) == {"turn_id": "t", "text": "I want coffee"}
    assert events == [
        ReplySegment(0, Lang.VI, "Chào em!"),
        ReplyBoard(text="coffee", note="cà phê"),
        ReplySegment(1, Lang.EN, "Hi."),
        ReplyTerminal(tool="open_turn"),
        ReplyEnd(ttft_ms=420),
    ]


async def test_opening_turn_sends_no_text() -> None:
    client, seen = make_client(lambda r: httpx.Response(200, text=""))
    assert [e async for e in client.run_turn("s-1", text=None, turn_id="t")] == []
    assert json.loads(seen[0].content) == {"turn_id": "t"}


async def test_delivered_and_end_session_paths() -> None:
    client, seen = make_client(lambda r: httpx.Response(204))
    await client.delivered("s-1", "t", 3)
    await client.end_session("s-1")
    assert [r.url.path for r in seen] == ["/sessions/s-1/turns/t/delivered", "/sessions/s-1/end"]
    assert json.loads(seen[0].content) == {"seq": 3}
