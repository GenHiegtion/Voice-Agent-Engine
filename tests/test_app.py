from fastapi.testclient import TestClient
from pydantic import ValidationError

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
