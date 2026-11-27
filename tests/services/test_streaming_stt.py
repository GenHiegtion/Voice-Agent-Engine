import json

from pipecat.frames.frames import InterimTranscriptionFrame, TranscriptionFrame
from pydantic import SecretStr

from voiceagent_engine.config.settings import ModelEndpoint
from voiceagent_engine.core.models import Lang
from voiceagent_engine.services.streaming_stt import AudioEngineStreamingSTTService, stream_url

EP = ModelEndpoint("stt", "https://a--audio-engine-web.modal.run", api_key=SecretStr("k"))


def test_stream_url() -> None:
    assert stream_url(EP, Lang.EN) == "wss://a--audio-engine-web.modal.run/stt/stream?language=en"
    local = ModelEndpoint("stt", "http://localhost:8000")
    assert stream_url(local, None) == "ws://localhost:8000/stt/stream?language=auto"


async def test_events_become_interim_and_final_frames(monkeypatch) -> None:
    service = AudioEngineStreamingSTTService(endpoint=EP, language=Lang.EN)
    pushed = []

    async def capture(frame, direction=None):
        pushed.append(frame)

    monkeypatch.setattr(service, "push_frame", capture)
    for event in (
        {"type": "ready", "engine": "turbo"},
        {"type": "partial", "text": "what does"},
        {"type": "partial", "text": ""},
        {"type": "final", "text": "What does resilient mean?", "language": "en"},
        {"type": "final", "text": "  "},
    ):
        await service.handle_event(json.loads(json.dumps(event)))
    assert [type(f) for f in pushed] == [InterimTranscriptionFrame, TranscriptionFrame]
    assert pushed[0].text == "what does"
    assert pushed[1].text == "What does resilient mean?" and pushed[1].finalized
