"""Load a reference voice clip for the voice-cloning TTS service."""

import base64
import logging
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ConfigError, ModelEndpoint, Settings
from voiceagent_engine.core.models import VoiceProfile

logger = logging.getLogger(__name__)

# The TTS service rejects a reference clip whose Base64 text is larger than this.
MAX_REF_AUDIO_BASE64_CHARS = 6 * 1024 * 1024
# A clip at a URL is downloaded once, at startup; give a slow storage server some time.
REF_AUDIO_DOWNLOAD_TIMEOUT_S = 30.0


def encode_voice(clip: bytes, prompt_text: str | None = None) -> VoiceProfile:
    """Wrap clip bytes as a VoiceProfile; ConfigError if empty or too large to send."""
    if not clip:
        raise ConfigError("the reference clip is empty")
    encoded = base64.b64encode(clip).decode("ascii")
    if len(encoded) > MAX_REF_AUDIO_BASE64_CHARS:
        raise ConfigError(
            f"the reference clip is {len(clip) / 1e6:.1f} MB; the TTS service accepts at "
            f"most {MAX_REF_AUDIO_BASE64_CHARS * 3 // 4 / 1e6:.1f} MB (use a shorter or "
            "compressed clip, 1–30 s)"
        )
    return VoiceProfile(ref_audio_base64=encoded, prompt_text=(prompt_text or "").strip() or None)


def is_url(source: str) -> bool:
    """Whether a clip source is an http(s) URL rather than a file path."""
    return urlsplit(source).scheme in ("http", "https")


def describe_source(source: str) -> str:
    """The clip source for messages: a URL without its query (it may hold a signature)."""
    if not is_url(source):
        return source
    parts = urlsplit(source)
    return f"{parts.scheme}://{parts.netloc}{parts.path}"


def download_clip(url: str, *, timeout_s: float = REF_AUDIO_DOWNLOAD_TIMEOUT_S) -> bytes:
    """GET a clip, stopping early once it is too large to send; ConfigError on failure."""
    limit = MAX_REF_AUDIO_BASE64_CHARS * 3 // 4 + 1
    clip = bytearray()
    try:
        with httpx.stream("GET", url, timeout=timeout_s, follow_redirects=True) as response:
            if response.status_code != httpx.codes.OK:
                raise ConfigError(f"HTTP {response.status_code}")
            for chunk in response.iter_bytes():
                clip += chunk
                if len(clip) > limit:
                    break
    except httpx.HTTPError as e:
        raise ConfigError(f"download failed ({type(e).__name__})") from e
    return bytes(clip)


def read_clip(source: str) -> bytes:
    """The bytes of a clip given as a file path or an http(s) URL; ConfigError if unreadable."""
    if is_url(source):
        clip = download_clip(source)
        logger.info(
            "Downloaded the reference clip %s (%d bytes)", describe_source(source), len(clip)
        )
        return clip
    try:
        return Path(source).read_bytes()
    except OSError as e:
        raise ConfigError(e.strerror or "cannot read the file") from e


@lru_cache(maxsize=4)
def load_voice(source: str, prompt_text: str | None = None) -> VoiceProfile:
    """Read (or download) and encode a clip once, cached per source and transcript."""
    try:
        return encode_voice(read_clip(source), prompt_text)
    except ConfigError as e:
        raise ConfigError(f"reference clip {describe_source(source)}: {e}") from e


def default_voice(settings: Settings) -> VoiceProfile:
    """The configured fallback voice; ConfigError if VA_TTS_REF_AUDIO is unset."""
    if settings.tts_ref_audio is None:
        raise ConfigError(
            "VA_TTS_URL is set but VA_TTS_REF_AUDIO is not: the voice-cloning TTS service "
            "needs a default voice for sessions that bring none"
        )
    return load_voice(settings.tts_ref_audio, settings.tts_ref_text)


async def persona_voice(
    http: ModelHttp, endpoint: ModelEndpoint | None, persona_id: str | None
) -> VoiceProfile | None:
    """The persona's own voice from the host backend; None means the default voice.

    The host answers 200 with the clip, or 204 when the persona has none. The clip goes
    from the host to this engine only, never through the user's browser.
    """
    if persona_id is None or endpoint is None:
        return None
    try:
        response = await http.get(endpoint, path=f"/{persona_id}/clip")
    except AdapterError as e:
        logger.warning(
            "Voice of persona %s unavailable, using the default voice: %s", persona_id, e
        )
        return None
    if response.status_code == httpx.codes.NO_CONTENT or not response.content:
        logger.info("Persona %s has no voice of their own; using the default voice", persona_id)
        return None
    try:
        return encode_voice(response.content)
    except ConfigError as e:
        logger.warning(
            "Voice of persona %s is unusable, using the default voice: %s", persona_id, e
        )
        return None
