import base64
from pathlib import Path

import pytest

from voiceagent_engine.adapters import voice as voice_module
from voiceagent_engine.adapters.voice import encode_voice, load_voice
from voiceagent_engine.config.settings import ConfigError


def test_encode_voice_base64_and_blank_transcript_is_none() -> None:
    voice = encode_voice(b"clip", "   ")
    assert base64.b64decode(voice.ref_audio_base64) == b"clip"
    assert voice.prompt_text is None


def test_encode_voice_rejects_empty_clip() -> None:
    with pytest.raises(ConfigError, match="empty"):
        encode_voice(b"")


def test_encode_voice_rejects_clip_too_large_for_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(voice_module, "MAX_REF_AUDIO_BASE64_CHARS", 8)
    with pytest.raises(ConfigError, match="at most"):
        encode_voice(b"0123456789")


def test_load_voice_reads_the_file_once(tmp_path: Path) -> None:
    path = tmp_path / "teacher.wav"
    path.write_bytes(b"RIFF clip")
    first = load_voice(path, "Xin chào")
    path.write_bytes(b"changed")
    assert load_voice(path, "Xin chào") is first
    assert first.prompt_text == "Xin chào"
