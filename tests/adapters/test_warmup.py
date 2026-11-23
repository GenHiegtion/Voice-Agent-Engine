import asyncio

import httpx

from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.warmup import Warmer
from voiceagent_engine.config.settings import ModelEndpoint, Settings


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def recording_http(seen: list[httpx.Request]) -> ModelHttp:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    return ModelHttp.from_settings(settings(), transport=httpx.MockTransport(handler))


def test_from_settings_wakes_configured_modal_endpoints_and_llm() -> None:
    config = settings(
        stt_url="https://alice--stt.modal.run",
        tts_url="https://bob--tts.modal.run",
        llm_base_url="https://llm.up.railway.app/v1",
    )
    warmer = Warmer.from_settings(config, recording_http([]))
    assert [(ep.name, ep.url) for ep in warmer.endpoints] == [
        ("stt", "https://alice--stt.modal.run"),
        ("tts", "https://bob--tts.modal.run"),
        ("llm", "https://llm.up.railway.app/v1"),
    ]


async def test_warm_up_uses_each_endpoints_token() -> None:
    seen: list[httpx.Request] = []
    config = settings(
        stt_url="https://alice--stt.modal.run",
        stt_modal_key="wk-a",
        stt_modal_secret="ws-a",
        tts_url="https://bob--tts.modal.run",
        tts_modal_key="wk-b",
        tts_modal_secret="ws-b",
    )
    warmer = Warmer.from_settings(config, recording_http(seen))
    results = await warmer.warm_up()
    assert set(results) == {"stt", "tts"}
    keys = {r.url.host: r.headers["Modal-Key"] for r in seen}
    assert keys == {"alice--stt.modal.run": "wk-a", "bob--tts.modal.run": "wk-b"}


async def test_trigger_is_rate_limited() -> None:
    seen: list[httpx.Request] = []
    endpoint = ModelEndpoint("stt", "https://alice--stt.modal.run/")
    warmer = Warmer(recording_http(seen), [endpoint], timeout_s=1, min_interval_s=30)
    assert warmer.trigger()
    assert not warmer.trigger()
    await asyncio.sleep(0.05)
    assert len(seen) == 1
    await warmer.aclose()


async def test_trigger_without_endpoints_does_nothing() -> None:
    warmer = Warmer(recording_http([]), [], timeout_s=1, min_interval_s=0)
    assert not warmer.trigger()
