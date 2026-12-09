from fastapi.testclient import TestClient
from pipecat.transports.daily.transport import DailyTransport
from pydantic import ValidationError

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.daily_rooms import DailyRoom
from voiceagent_engine.app import create_app, describe_validation_error
from voiceagent_engine.config.settings import Settings


async def never_called(connection: object, settings: Settings, http: object) -> None:
    raise AssertionError("session must not start")


def client(max_sessions: int) -> TestClient:
    settings = Settings(_env_file=None, max_sessions=max_sessions)
    return TestClient(create_app(settings, session_runner=never_called))


def test_health_reports_capacity() -> None:
    with client(max_sessions=2) as c:
        response = c.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "active_sessions": 0, "max_sessions": 2}


def test_client_page_is_served_and_posts_offers_to_this_engine() -> None:
    with client(max_sessions=1) as c:
        response = c.get("/client")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "endpoint: '/api/offer'" in response.text
    assert "endpoint: '/start'" in response.text
    assert "ptt_start" in response.text and "ptt_end" in response.text


def test_offer_when_full_returns_503_error_envelope() -> None:
    with client(max_sessions=0) as c:
        response = c.post("/api/offer", json={"sdp": "v=0", "type": "offer"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "capacity_exceeded"


def test_describe_validation_error_hides_secret_values() -> None:
    try:
        Settings(_env_file=None, tts_modal_key="wk-super-secret", llm_api_key="sk-also-secret")
    except ValidationError as e:
        message = describe_validation_error(e)
    else:
        raise AssertionError("expected a validation error")
    assert "VA_TTS_MODAL_KEY and VA_TTS_MODAL_SECRET" in message
    assert "super" not in message and "also" not in message


ROOM = DailyRoom(url="https://team.daily.co/abc", token="tok")


async def make_room() -> DailyRoom:
    return ROOM


async def failing_room() -> DailyRoom:
    raise AdapterError("daily: could not create a room: ClientError")


def daily_client(room_factory, runner, max_sessions: int = 2) -> TestClient:
    settings = Settings(_env_file=None, max_sessions=max_sessions, warmup_on_offer=False)
    return TestClient(create_app(settings, session_runner=runner, room_factory=room_factory))


def test_start_creates_room_and_starts_bot_in_it() -> None:
    started: list[object] = []

    async def runner(transport: object, settings: Settings, http: object) -> None:
        started.append(transport)

    body = {"transport": "daily", "createDailyRoom": True, "body": {"mode": "lesson"}}
    with daily_client(make_room, runner) as c:
        response = c.post("/start", json=body)
        health = c.get("/health").json()
    assert response.status_code == 200
    data = response.json()
    assert (data["dailyRoom"], data["dailyToken"]) == (ROOM.url, ROOM.token)
    assert data["sessionId"]
    assert len(started) == 1 and isinstance(started[0], DailyTransport)
    assert health["active_sessions"] == 0  # the slot is released when the session ends


def test_start_without_daily_key_returns_503() -> None:
    with client(max_sessions=2) as c:
        response = c.post("/start", json={"transport": "daily", "createDailyRoom": True})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "daily_not_configured"


def test_start_rejects_other_transports() -> None:
    with daily_client(make_room, never_called) as c:
        response = c.post("/start", json={"transport": "livekit"})
    assert response.status_code == 400


def test_start_when_full_returns_503_without_creating_a_room() -> None:
    async def no_room() -> DailyRoom:
        raise AssertionError("room must not be created")

    with daily_client(no_room, never_called, max_sessions=0) as c:
        response = c.post("/start", json={"transport": "daily", "createDailyRoom": True})
    assert response.json()["error"]["code"] == "capacity_exceeded"


def test_start_daily_api_failure_returns_502() -> None:
    with daily_client(failing_room, never_called) as c:
        response = c.post("/start", json={"transport": "daily", "createDailyRoom": True})
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "daily_unavailable"


def test_cors_allows_the_web_origin() -> None:
    settings = Settings(_env_file=None, cors_origins="https://app.example.com")
    with TestClient(create_app(settings, session_runner=never_called)) as c:
        response = c.options(
            "/start",
            headers={
                "Origin": "https://app.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert response.headers["access-control-allow-origin"] == "https://app.example.com"


def test_start_mode_stt_runs_listen_only_session_with_language() -> None:
    from voiceagent_engine.core.models import Lang

    heard: list[object] = []

    async def listen(transport: object, settings: Settings, http: object, language: object) -> None:
        heard.append(language)

    settings = Settings(_env_file=None, warmup_on_offer=False)
    app = create_app(
        settings, session_runner=never_called, room_factory=make_room, listen_runner=listen
    )
    with TestClient(app) as c:
        for language in ("en", "auto"):
            body = {"mode": "stt", "level": "B1", "ui_lang": "vi", "language": language}
            response = c.post("/start", json={"transport": "daily", "body": body})
            assert response.status_code == 200
    assert heard == [Lang.EN, None]


def test_start_goes_to_llm_module_unless_lesson_or_stt_is_asked() -> None:
    from voiceagent_engine.adapters.conversation import DEMO_USER_ID, SessionRequest

    conversations: list[object] = []
    lessons: list[object] = []

    async def run_conversation(
        transport: object, settings: Settings, http: object, request
    ) -> None:
        conversations.append(request)

    async def run_lesson(transport: object, settings: Settings, http: object) -> None:
        lessons.append(transport)

    settings = Settings(_env_file=None, warmup_on_offer=False)
    app = create_app(
        settings,
        session_runner=run_lesson,
        room_factory=make_room,
        conversation_runner=run_conversation,
    )
    with TestClient(app) as c:
        body = {"level": "A2", "scenario": "cafe-order", "ui_lang": "vi", "user_id": "other"}
        assert c.post("/start", json={"transport": "daily", "body": body}).status_code == 200
        lesson = {"mode": "lesson"}
        assert c.post("/start", json={"transport": "daily", "body": lesson}).status_code == 200
    assert conversations == [
        SessionRequest(user_id=DEMO_USER_ID, scenario_id="cafe-order", cefr="A2")
    ]
    assert len(lessons) == 1
