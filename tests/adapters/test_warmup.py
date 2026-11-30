import asyncio

import httpx

from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.adapters.warmup import Warmer, keep_warm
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


async def test_idle_s_is_zero_while_a_request_is_in_flight() -> None:
    release = asyncio.Event()

    async def slow(request: httpx.Request) -> httpx.Response:
        await release.wait()
        return httpx.Response(200)

    http = ModelHttp.from_settings(settings(), transport=httpx.MockTransport(slow))
    ep = ModelEndpoint("tts", "https://bob--tts.modal.run")
    assert http.idle_s(ep) == float("inf")
    task = asyncio.create_task(http.post(ep, json={}))
    await asyncio.sleep(0.01)
    assert http.idle_s(ep) == 0.0
    release.set()
    await task
    assert 0.0 < http.idle_s(ep) < 1.0


async def test_keep_warm_pings_idle_endpoints_and_skips_busy_ones() -> None:
    seen: list[httpx.Request] = []
    busy = ModelEndpoint("tts", "https://bob--tts.modal.run")
    idle = ModelEndpoint("stt", "https://alice--stt.modal.run")
    hold = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            await hold.wait()  # a long synthesis on the busy endpoint
        return httpx.Response(200)

    http = ModelHttp.from_settings(settings(), transport=httpx.MockTransport(handler))
    synthesis = asyncio.create_task(http.post(busy, json={}))
    pinger = asyncio.create_task(keep_warm(http, [busy, idle], interval_s=0.02, timeout_s=1.0))
    await asyncio.sleep(0.1)
    pinger.cancel()
    hold.set()
    await synthesis
    pings = [r.url.host for r in seen if r.method == "GET"]
    assert pings and set(pings) == {"alice--stt.modal.run"}
