"""Load a teacher's reference clip for the voice-cloning TTS service."""

import base64
from functools import lru_cache
from pathlib import Path

from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import TeacherVoice

# The TTS service rejects a reference clip whose Base64 text is larger than this.
MAX_REF_AUDIO_BASE64_CHARS = 6 * 1024 * 1024


def encode_voice(clip: bytes, prompt_text: str | None = None) -> TeacherVoice:
    """Wrap clip bytes as a TeacherVoice; ConfigError if empty or too large to send."""
    if not clip:
        raise ConfigError("the reference clip is empty")
    encoded = base64.b64encode(clip).decode("ascii")
    if len(encoded) > MAX_REF_AUDIO_BASE64_CHARS:
        raise ConfigError(
            f"the reference clip is {len(clip) / 1e6:.1f} MB; the TTS service accepts at "
            f"most {MAX_REF_AUDIO_BASE64_CHARS * 3 // 4 / 1e6:.1f} MB (use a shorter or "
            "compressed clip, 1–30 s)"
        )
    return TeacherVoice(ref_audio_base64=encoded, prompt_text=(prompt_text or "").strip() or None)


@lru_cache(maxsize=4)
def load_voice(path: Path, prompt_text: str | None = None) -> TeacherVoice:
    """Read and encode a clip file once (cached per path and transcript)."""
    try:
        clip = path.read_bytes()
    except OSError as e:
        raise ConfigError(f"cannot read the reference clip {path}: {e.strerror}") from e
    try:
        return encode_voice(clip, prompt_text)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from e


def default_voice(settings: Settings) -> TeacherVoice:
    """The configured fallback teacher voice; ConfigError if VA_TTS_REF_AUDIO is unset."""
    if settings.tts_ref_audio is None:
        raise ConfigError(
            "VA_TTS_URL is set but VA_TTS_REF_AUDIO is not: the voice-cloning TTS service "
            "needs a default teacher voice for lessons that bring none"
        )
    return load_voice(settings.tts_ref_audio, settings.tts_ref_text)
