from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.fakes import FakeSttClient
from voiceagent_engine.core.models import Lang, SttResult
from voiceagent_engine.services.listen_stt import ListenSTTService, parse_language


def test_parse_language() -> None:
    assert parse_language("en") is Lang.EN
    assert parse_language("VI") is Lang.VI
    assert parse_language("auto") is None
    assert parse_language(None) is None


async def test_listen_stt_yields_text_with_requested_language() -> None:
    fake = FakeSttClient(
        results={Lang.EN: SttResult(text="how are you", lang="en", confidence=0.9)}
    )
    service = ListenSTTService(stt=fake, language=Lang.EN)
    frames = [f async for f in service.run_stt(b"RIFF")]
    assert [f.text for f in frames] == ["how are you"]
    assert fake.calls == [(Lang.EN, False)]


async def test_listen_stt_drops_empty_and_failed_results() -> None:
    class Failing:
        async def transcribe(self, audio, *, language=None, verbatim=False):
            raise AdapterError("down")

    assert [
        f async for f in ListenSTTService(stt=FakeSttClient(), language=None).run_stt(b"")
    ] == []
    assert [f async for f in ListenSTTService(stt=Failing(), language=None).run_stt(b"")] == []
