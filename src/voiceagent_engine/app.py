"""FastAPI entrypoint: start voice sessions (Daily or SmallWebRTC) and a health check."""

import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.request_handler import (
    IceCandidate,
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)
from pydantic import BaseModel, ValidationError

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.conversation import SessionRequest, session_request
from voiceagent_engine.adapters.daily_rooms import RoomFactory, daily_room_factory
from voiceagent_engine.adapters.factory import check_config
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.warmup import Warmer
from voiceagent_engine.bot import (
    daily_transport,
    run_bot,
    run_conversation_bot,
    run_listen_bot,
    smallwebrtc_transport,
)
from voiceagent_engine.config.settings import ConfigError, Settings, get_settings
from voiceagent_engine.core.models import Lang
from voiceagent_engine.services.listen_stt import parse_language
from voiceagent_engine.services.llm import create_llm

logger = logging.getLogger(__name__)

SessionRunner = Callable[[BaseTransport, Settings, ModelHttp], Awaitable[None]]
# Listen-only session (dictation, request mode "stt"): also gets the STT language.
ListenRunner = Callable[[BaseTransport, Settings, ModelHttp, Lang | None], Awaitable[None]]
# Conversation through the LLM module: also gets which session to talk in.
ConversationRunner = Callable[[BaseTransport, Settings, ModelHttp, SessionRequest], Awaitable[None]]

# Request mode that asks for the PPP lesson flow instead of a conversation.
LESSON_MODE = "lesson"

# Development page that talks to this engine over SmallWebRTC (GET /client).
CLIENT_PAGE = Path(__file__).parent / "static" / "client.html"


class CapacityError(Exception):
    """All session slots are taken."""


class SessionLimiter:
    """Caps concurrent sessions in this process (all run in one event loop)."""

    def __init__(self, max_sessions: int) -> None:
        """Allow up to ``max_sessions`` concurrent sessions."""
        self.max_sessions = max_sessions
        self.active = 0

    @property
    def full(self) -> bool:
        """True when no new session can start."""
        return self.active >= self.max_sessions

    def reserve(self) -> None:
        """Take a slot as soon as the connection exists, before the session starts."""
        if self.full:
            raise CapacityError(f"all {self.max_sessions} session slots are in use")
        self.active += 1

    async def run(self, session: Awaitable[None]) -> None:
        """Run a session on a reserved slot and release it when the session ends."""
        try:
            await session
        except Exception:
            logger.exception("Session crashed")
        finally:
            self.active -= 1


class OfferRequest(BaseModel):
    """SDP offer sent by @pipecat-ai/client-js SmallWebRTC transport."""

    sdp: str
    type: str
    pc_id: str | None = None
    restart_pc: bool | None = None
    request_data: dict[str, Any] | None = None


class StartRequest(BaseModel):
    """Body of POST /start, as sent by @pipecat-ai/client-js ``startBotAndConnect``."""

    transport: str | None = None
    createDailyRoom: bool = True  # camelCase: field name fixed by the client SDK
    body: dict[str, Any] = {}


class IceCandidateModel(BaseModel):
    """One trickled ICE candidate."""

    candidate: str
    sdp_mid: str
    sdp_mline_index: int


class PatchRequest(BaseModel):
    """ICE candidates for an existing peer connection."""

    pc_id: str
    candidates: list[IceCandidateModel]


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(
    settings: Settings | None = None,
    session_runner: SessionRunner = run_bot,
    http_transport: httpx.AsyncBaseTransport | None = None,
    room_factory: RoomFactory | None = None,
    listen_runner: ListenRunner = run_listen_bot,
    conversation_runner: ConversationRunner = run_conversation_bot,
) -> FastAPI:
    """Build the FastAPI app (the arguments after ``settings`` are for tests)."""
    settings = settings or get_settings()
    create_room = room_factory or daily_room_factory(settings)

    def make_session(transport: BaseTransport, data: dict[str, Any] | None) -> Awaitable[None]:
        """Pick the session kind from the client's request data.

        Mode "stt": listen only. Mode "lesson": the PPP lesson flow (it needs an
        OpenAI-compatible LLM with tool calling). Anything else: a conversation whose
        turns the LLM module writes.
        """
        data = data or {}
        mode = data.get("mode")
        if mode == "stt":
            return listen_runner(transport, settings, http, parse_language(data.get("language")))
        if mode != LESSON_MODE:
            return conversation_runner(transport, settings, http, session_request(data))
        return session_runner(transport, settings, http)

    webrtc = SmallWebRTCRequestHandler()
    limiter = SessionLimiter(settings.max_sessions)
    http = ModelHttp.from_settings(settings, transport=http_transport)
    warmer = Warmer.from_settings(settings, http)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        yield
        await warmer.aclose()
        await webrtc.close()
        await http.aclose()

    app = FastAPI(title="VoiceAgent Engine", lifespan=lifespan)
    app.state.limiter = limiter
    origins = settings.cors_origin_list()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials="*" not in origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.warmer = warmer

    @app.exception_handler(CapacityError)
    async def on_capacity_error(request: Request, exc: CapacityError) -> JSONResponse:
        return _error(503, "capacity_exceeded", str(exc))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "active_sessions": limiter.active,
            "max_sessions": limiter.max_sessions,
        }

    @app.get("/client", include_in_schema=False)
    async def client_page() -> FileResponse:
        """Test page: connect over SmallWebRTC, push-to-talk, subtitles by language."""
        return FileResponse(CLIENT_PAGE, media_type="text/html")

    # The /start contract (body and answer shape) is fixed by the Pipecat client SDK:
    # the browser gets {dailyRoom, dailyToken, sessionId} and joins the room itself.
    @app.post("/start", response_model=None)
    async def start(
        body: StartRequest, background: BackgroundTasks
    ) -> dict[str, str] | JSONResponse:
        # TODO(auth): verify the session token signed by the main backend (body.body).
        # TODO(backend): load the lesson from body.body (level, scenario, ui_lang, pace).
        transport = body.transport or ("daily" if body.createDailyRoom else None)
        if transport != "daily":
            return _error(400, "unsupported_transport", "only the daily transport is served here")
        if create_room is None:
            return _error(503, "daily_not_configured", "VA_DAILY_API_KEY is not set")
        if limiter.full:
            raise CapacityError(f"all {limiter.max_sessions} session slots are in use")
        if settings.warmup_on_offer:
            warmer.trigger()
        try:
            room = await create_room()
        except AdapterError as e:
            logger.error("%s", e)
            return _error(502, "daily_unavailable", "could not create a Daily room")
        limiter.reserve()
        session_id = str(uuid.uuid4())
        logger.info(
            "Session %s starting in a Daily room (fields: %s)", session_id, sorted(body.body)
        )
        session = make_session(daily_transport(room.url, room.token, settings), body.body)
        background.add_task(limiter.run, session)
        return {"dailyRoom": room.url, "dailyToken": room.token, "sessionId": session_id}

    # The /api/offer contract (body and answer shape) is fixed by the Pipecat client SDK.
    @app.post("/api/offer")
    async def offer(body: OfferRequest, background: BackgroundTasks) -> dict[str, str] | None:
        # TODO(auth): verify the session token signed by the main backend (request_data).
        if body.pc_id is None:
            if limiter.full:
                raise CapacityError(f"all {limiter.max_sessions} session slots are in use")
            if settings.warmup_on_offer:
                # Modal cold starts overlap with WebRTC setup and the greeting.
                warmer.trigger()

        async def on_connection(connection: SmallWebRTCConnection) -> None:
            limiter.reserve()
            transport = smallwebrtc_transport(connection, settings)
            background.add_task(limiter.run, make_session(transport, body.request_data))

        request = SmallWebRTCRequest.from_dict(body.model_dump())
        return await webrtc.handle_web_request(request, on_connection)

    @app.patch("/api/offer")
    async def ice_candidates(body: PatchRequest) -> dict[str, str]:
        candidates = [IceCandidate(**c.model_dump()) for c in body.candidates]
        await webrtc.handle_patch_request(
            SmallWebRTCPatchRequest(pc_id=body.pc_id, candidates=candidates)
        )
        return {"status": "success"}

    return app


def describe_validation_error(error: ValidationError) -> str:
    """Field names and reasons only, never the submitted values."""
    problems = []
    for item in error.errors(include_input=False, include_url=False, include_context=False):
        field = ".".join(str(part) for part in item["loc"])
        name = f"VA_{field.upper()}" if field else "settings"
        problems.append(f"{name}: {item['msg']}")
    return "; ".join(problems)


def main() -> None:
    """Run the HTTP server (``uv run voiceagent-engine``)."""
    try:
        settings = get_settings()
    except ValidationError as e:
        # Pydantic's default message echoes every input value, secrets included.
        raise SystemExit(f"Configuration error: {describe_validation_error(e)}") from None
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        # Fail at startup, not inside every session, when the configuration is incomplete.
        create_llm(settings)
        check_config(settings)
    except ConfigError as e:
        raise SystemExit(f"Configuration error: {e}") from e
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
