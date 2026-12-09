"""Client of the LLM module, which writes the bot's side of a conversation.

The service keeps the persona, prompts, safety check and conversation history itself;
this engine only sends the learner's words and speaks what comes back. Its API:

- ``POST /sessions`` opens a session (persona, mode, scenario, user profile).
- ``POST /sessions/{id}/turns`` runs one bot turn and streams Server-Sent Events
  (``event: <kind>`` + ``data: <json>``): ``segment`` (a ``vi`` / ``en`` piece of speech),
  ``board``, ``mistake``, ``terminal``, then ``turn_end`` or ``turn_failed``. Without
  ``text`` the bot opens the session. Closing the stream cancels the turn.
- ``POST /sessions/{id}/turns/{turn_id}/delivered`` reports the last segment the learner
  heard, so a cancelled turn keeps only that part in the history.
- ``POST /sessions/{id}/end`` closes the session.

Every non-2xx answer is ``{"error": {"code": ..., "message": ...}}``.
"""

import json
import logging
import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModelEndpoint
from voiceagent_engine.core.models import Lang

logger = logging.getLogger(__name__)

CEFR_LEVELS = frozenset({"A1", "A2", "B1", "B2", "C1", "C2"})
# The service accepts ids of 1-40 letters, digits, "_" and "-".
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
END_SESSION_TIMEOUT_S = 5.0
# Owner of the sessions the engine opens itself (local development and demos). In
# production the host backend opens the session for the signed-in learner and the client
# passes its session_id.
DEMO_USER_ID = "voice-demo"


@dataclass(frozen=True)
class ReplySegment:
    """A piece of the bot's reply in one language."""

    seq: int
    lang: Lang
    text: str
    slow: bool = False


@dataclass(frozen=True)
class ReplyBoard:
    """What the reply shows on the board."""

    text: str
    ipa: str | None = None
    highlights: tuple[str, ...] = ()
    note: str | None = None


@dataclass(frozen=True)
class ReplyMistake:
    """A mistake noted in the user's message."""

    type: str
    original: str
    corrected: str
    explanation: str


@dataclass(frozen=True)
class ReplyTerminal:
    """How the turn ends: ``open_turn`` (the learner may answer), ``end_lesson``, ..."""

    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplyEnd:
    """The turn finished; ``ttft_ms`` is the model's time to first token."""

    ttft_ms: int | None = None


@dataclass(frozen=True)
class ReplyFailed:
    """The turn failed on the service side (``providers_down``, ``internal_error``, ...)."""

    reason: str


ReplyEvent = ReplySegment | ReplyBoard | ReplyMistake | ReplyTerminal | ReplyEnd | ReplyFailed


def parse_event(kind: str, data: dict[str, Any]) -> ReplyEvent | None:
    """Map one SSE message to an event; None for kinds this engine does not use."""
    try:
        match kind:
            case "segment":
                return ReplySegment(
                    seq=int(data["seq"]),
                    lang=Lang(data["lang"]),
                    text=str(data["text"]),
                    slow=bool(data.get("slow", False)),
                )
            case "board":
                return ReplyBoard(
                    text=str(data["text"]),
                    ipa=data.get("ipa"),
                    highlights=tuple(data.get("highlights") or ()),
                    note=data.get("note_vi"),
                )
            case "mistake":
                return ReplyMistake(
                    type=str(data["type"]),
                    original=str(data["original"]),
                    corrected=str(data["corrected"]),
                    explanation=str(data.get("explanation_vi", "")),
                )
            case "terminal":
                return ReplyTerminal(tool=str(data["tool"]), args=dict(data.get("args") or {}))
            case "turn_end":
                return ReplyEnd(ttft_ms=data.get("ttft_ms"))
            case "turn_failed":
                return ReplyFailed(reason=str(data.get("reason", "unknown")))
    except (KeyError, TypeError, ValueError) as e:
        raise AdapterError(f"llm: malformed {kind!r} event ({type(e).__name__})") from e
    return None


class SseDecoder:
    """Incremental Server-Sent Events decoder: bytes in, ``(event, data)`` pairs out.

    Chunks may split a message, a line or a UTF-8 character anywhere.
    """

    def __init__(self) -> None:
        """Start with an empty buffer."""
        self._buffer = b""

    def feed(self, chunk: bytes) -> list[tuple[str, str]]:
        """Add a chunk; return every message it completed."""
        self._buffer += chunk.replace(b"\r\n", b"\n")
        messages = []
        while b"\n\n" in self._buffer:
            raw, self._buffer = self._buffer.split(b"\n\n", 1)
            if (message := _decode_message(raw.decode())) is not None:
                messages.append(message)
        return messages


def _decode_message(raw: str) -> tuple[str, str] | None:
    event, data = "message", []
    for line in raw.split("\n"):
        if not line or line.startswith(":"):
            continue
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "event":
            event = value
        elif name == "data":
            data.append(value)
    return (event, "\n".join(data)) if data else None


@dataclass(frozen=True)
class SessionRequest:
    """Which LLM-module session a voice session talks in, and how it starts.

    ``session_id`` joins a session the host backend opened for the signed-in learner
    (production). Without it the engine opens one itself for ``user_id``. ``greet`` lets
    the bot speak first. ``persona_id`` also picks the persona's voice.
    """

    session_id: str | None = None
    user_id: str | None = None
    persona_id: str | None = None
    scenario_id: str | None = None
    cefr: str | None = None
    greet: bool = True


def session_request(data: dict[str, Any]) -> SessionRequest:
    """Read the client's request data (``session_id``, ``persona_id``, ``scenario``,
    ``level``, ``greet``).

    The user never comes from the client: the request is not authenticated yet, and the
    engine's key may act for any user. ``greet`` defaults to true for a session the
    engine opens and to false for a joined one, whose opening the host already showed.
    """
    session_id = _text(data.get("session_id"))
    persona_id = _text(data.get("persona_id"))
    level = (_text(data.get("level")) or "").upper()
    greet = data.get("greet")
    return SessionRequest(
        session_id=session_id,
        user_id=DEMO_USER_ID,
        persona_id=persona_id if persona_id and ID_PATTERN.match(persona_id) else None,
        scenario_id=_text(data.get("scenario")),
        cefr=level if level in CEFR_LEVELS else None,
        greet=greet if isinstance(greet, bool) else session_id is None,
    )


def _text(value: object) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def new_turn_id() -> str:
    """A fresh idempotency key for one turn."""
    return uuid.uuid4().hex


class ConversationClient:
    """Calls the LLM module through the shared ``ModelHttp`` transport."""

    def __init__(self, http: ModelHttp, endpoint: ModelEndpoint) -> None:
        """Use ``endpoint`` (URL + X-API-Key) for every call."""
        self._http = http
        self._endpoint = endpoint

    async def open_session(self, request: SessionRequest) -> str:
        """Open a session (or join ``request.session_id``) and return its id."""
        if request.session_id is not None:
            return request.session_id
        if request.user_id is None:
            raise AdapterError("llm: no session_id and no user for a new session")
        persona_id = request.persona_id or await self.default_persona_id()
        body: dict[str, Any] = {"user_id": request.user_id, "persona_id": persona_id}
        if request.scenario_id is not None:
            body |= {"mode": "scenario", "scenario_id": request.scenario_id}
        else:
            body["mode"] = "free_chat"
        if request.cefr is not None:
            body["learner"] = {"cefr": request.cefr}
        response = await self._http.post(self._endpoint, path="/sessions", json=body)
        try:
            return str(response.json()["session_id"])
        except (ValueError, KeyError, TypeError) as e:
            raise AdapterError("llm: session opened without a session_id") from e

    async def default_persona_id(self) -> str:
        """The first published persona (``GET /personas``), for requests that name none."""
        response = await self._http.get(self._endpoint, path="/personas")
        try:
            return str(response.json()["items"][0]["id"])
        except (ValueError, KeyError, IndexError, TypeError) as e:
            raise AdapterError("llm: no published persona to open a session with") from e

    async def run_turn(
        self, session_id: str, *, text: str | None, turn_id: str
    ) -> AsyncIterator[ReplyEvent]:
        """Stream one bot turn; ``text=None`` lets the bot open the session.

        Closing the iterator early cancels the turn on the service.
        """
        body: dict[str, Any] = {"turn_id": turn_id}
        if text is not None:
            body["text"] = text
        decoder = SseDecoder()
        async for chunk in self._http.stream(
            self._endpoint, path=f"/sessions/{session_id}/turns", json=body
        ):
            for kind, data in decoder.feed(chunk):
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError as e:
                    raise AdapterError(f"llm: {kind!r} event is not JSON") from e
                if (event := parse_event(kind, payload)) is not None:
                    yield event

    async def delivered(self, session_id: str, turn_id: str, seq: int) -> None:
        """Report the last segment the learner heard of a turn that is being cancelled."""
        await self._http.post(
            self._endpoint,
            path=f"/sessions/{session_id}/turns/{turn_id}/delivered",
            json={"seq": seq},
        )

    async def end_session(self, session_id: str) -> None:
        """Close the session (idempotent on the service)."""
        await self._http.post(
            self._endpoint, path=f"/sessions/{session_id}/end", timeout_s=END_SESSION_TIMEOUT_S
        )
