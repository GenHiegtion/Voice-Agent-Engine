from collections.abc import Callable

import httpx
import pytest
from pydantic import SecretStr

from voiceagent_engine.adapters import http as http_module
from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModalToken, ModelEndpoint, Settings

STT = ModelEndpoint(
    "stt", "https://alice--stt.modal.run", ModalToken(SecretStr("wk-a"), SecretStr("ws-a"))
)
TTS = ModelEndpoint(
    "tts", "https://bob--tts.modal.run", ModalToken(SecretStr("wk-b"), SecretStr("ws-b"))
)
PUBLIC = ModelEndpoint("pron", "https://carol--pron.modal.run")


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http_module, "RETRY_BACKOFF_S", 0)


def make_http(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[ModelHttp, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    config = Settings(_env_file=None)
    return ModelHttp.from_settings(config, transport=httpx.MockTransport(record)), seen


async def test_each_endpoint_sends_its_own_workspace_token() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, json={}))
    await http.post(STT, json={})
    await http.post(TTS, json={})
    assert (seen[0].headers["Modal-Key"], seen[0].headers["Modal-Secret"]) == ("wk-a", "ws-a")
    assert (seen[1].headers["Modal-Key"], seen[1].headers["Modal-Secret"]) == ("wk-b", "ws-b")


async def test_public_endpoint_sends_no_auth_headers() -> None:
    http, seen = make_http(lambda r: httpx.Response(200))
    await http.post(PUBLIC)
    assert "Modal-Key" not in seen[0].headers


async def test_post_appends_path_to_endpoint_url() -> None:
    http, seen = make_http(lambda r: httpx.Response(200))
    await http.post(STT, path="/transcribe")
    assert str(seen[0].url) == "https://alice--stt.modal.run/transcribe"


async def test_post_retries_gateway_error_then_succeeds() -> None:
    statuses = iter([503, 200])
    http, seen = make_http(lambda r: httpx.Response(next(statuses)))
    response = await http.post(STT)
    assert response.status_code == 200
    assert len(seen) == 2


async def test_post_client_error_raises_adapter_error_without_retry() -> None:
    http, seen = make_http(lambda r: httpx.Response(422, text="bad audio"))
    with pytest.raises(AdapterError, match="stt: HTTP 422"):
        await http.post(STT)
    assert len(seen) == 1


async def test_post_connection_error_after_retries_raises_adapter_error() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http, seen = make_http(refuse)
    with pytest.raises(AdapterError, match="cannot reach"):
        await http.post(STT)
    assert len(seen) == 2


async def test_post_read_timeout_is_not_retried() -> None:
    def slow(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    http, seen = make_http(slow)
    with pytest.raises(AdapterError, match="timed out"):
        await http.post(PUBLIC)
    assert len(seen) == 1


async def test_stream_yields_body_chunks_with_auth() -> None:
    http, seen = make_http(lambda r: httpx.Response(200, content=b"\x01\x02" * 1000))
    chunks = [c async for c in http.stream(TTS, json={}, chunk_size=500)]
    assert b"".join(chunks) == b"\x01\x02" * 1000
    assert len(chunks) == 4
    assert seen[0].headers["Modal-Key"] == "wk-b"


async def test_stream_error_status_raises_adapter_error() -> None:
    http, _ = make_http(lambda r: httpx.Response(500, content=b"boom"))
    with pytest.raises(AdapterError, match="HTTP 500"):
        _ = [c async for c in http.stream(TTS)]


async def test_wake_counts_app_response_as_awake_and_sends_token() -> None:
    http, seen = make_http(lambda r: httpx.Response(405))
    assert await http.wake(STT, timeout_s=1) is not None
    assert seen[0].method == "GET"
    assert seen[0].headers["Modal-Key"] == "wk-a"


async def test_wake_rejected_token_returns_none() -> None:
    http, _ = make_http(lambda r: httpx.Response(401))
    assert await http.wake(STT, timeout_s=1) is None


async def test_wake_connection_failure_returns_none() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    http, _ = make_http(refuse)
    assert await http.wake(STT, timeout_s=1) is None
