"""Speak a few sentences through the configured TTS service and save them as WAV files.

Usage:
    uv run python scripts/tts_smoke.py [--out logs/tts-smoke]

Reads VA_TTS_URL, the Modal proxy token and VA_TTS_REF_AUDIO from .env, wakes the
service (a cold start can take minutes), then synthesizes a Vietnamese sentence, an
English one and a slowed-down English one, reporting time to first audio for each.
"""

import argparse
import asyncio
import logging
import time
import wave
from pathlib import Path

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.factory import build_clients
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import Lang

logger = logging.getLogger("tts_smoke")

SAMPLES = [
    ("vi", "Chào em, hôm nay chúng ta sẽ học cách gọi đồ uống bằng tiếng Anh.", Lang.VI, 1.0),
    ("en", "I would like a cup of coffee, please.", Lang.EN, 1.0),
    ("en_slow", "I would like a cup of coffee, please.", Lang.EN, 0.75),
]
PCM16_BYTES = 2


def save_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Write PCM16 mono audio to ``path``."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(PCM16_BYTES)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)


async def run(out: Path) -> int:
    """Synthesize every sample; exit code 1 if any failed."""
    settings = Settings()
    endpoint = settings.model_endpoint("tts")
    if endpoint is None:
        logger.error("VA_TTS_URL is not set in .env")
        return 1
    http = ModelHttp.from_settings(settings)
    try:
        clients = build_clients(settings, http)
        logger.info("Waking the TTS service (up to %.0f s)...", settings.warmup_timeout_s)
        woke = await http.wake(endpoint, timeout_s=settings.warmup_timeout_s)
        if woke is None:
            return 1
        failures = 0
        for name, text, lang, speed in SAMPLES:
            start = time.monotonic()
            first: float | None = None
            pcm = bytearray()
            try:
                async for chunk in clients.tts.stream(text, lang=lang, speed=speed):
                    first = first if first is not None else time.monotonic() - start
                    pcm += chunk
            except AdapterError:
                logger.exception("Sample %s failed", name)
                failures += 1
                continue
            total = time.monotonic() - start
            seconds = len(pcm) / PCM16_BYTES / settings.tts_sample_rate
            path = out / f"{name}.wav"
            save_wav(path, bytes(pcm), settings.tts_sample_rate)
            logger.info(
                "%-8s first audio %.2f s, total %.2f s, %.2f s of audio -> %s",
                name,
                first or total,
                total,
                seconds,
                path,
            )
        return 1 if failures else 0
    except ConfigError as e:
        logger.error("Configuration error: %s", e)
        return 1
    finally:
        await http.aclose()


def main() -> None:
    """Parse arguments and run the smoke test."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("logs/tts-smoke"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    raise SystemExit(asyncio.run(run(args.out)))


if __name__ == "__main__":
    main()
