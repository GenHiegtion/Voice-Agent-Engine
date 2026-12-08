"""Run one spoken turn through STT, the LLM module and TTS, without a browser.

Usage:
    uv run python scripts/pipeline_smoke.py [--input clip.wav | --say "text"]
        [--session-id ID | --user-id ID --scenario ID --level A2]
        [--no-opening] [--out logs/pipeline-smoke]

Reads every endpoint and key from .env, wakes the services (a cold TTS start can take
minutes), then:

1. opens a conversation in the LLM module (or joins ``--session-id``) and speaks the
   bot's opening turn into ``opening.wav``. A deployed module only knows the host's
   users: give ``--user-id`` (a learner id from the host) or ``--session-id`` there; the
   demo user is accepted by a module running locally only;
2. transcribes the learner's clip (``--input``, a 16-bit PCM WAV) or, without one, a
   sentence (``--say``) synthesized by the TTS service and saved as ``input.wav``;
3. sends the transcript as a learner turn and speaks the streamed reply into
   ``reply.wav``, reporting the time of each stage.

The time to first audio after the learner stops speaking is STT + the LLM module's first
segment + TTS's first chunk; the realtime pipeline overlaps nothing more than this.
"""

import argparse
import asyncio
import io
import logging
import time
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.adapters.conversation import (
    ConversationClient,
    ReplyBoard,
    ReplyEnd,
    ReplyFailed,
    ReplyMistake,
    ReplySegment,
    ReplyTerminal,
    SessionRequest,
    new_turn_id,
    session_request,
)
from voiceagent_engine.adapters.factory import ModelClients, build_clients
from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ConfigError, Settings
from voiceagent_engine.core.models import Lang

logger = logging.getLogger("pipeline_smoke")

PCM16_BYTES = 2
STT_SAMPLE_RATE = 16_000  # what the realtime pipeline hands to STT
DEFAULT_SAY = "Yesterday I go to the park with my friends and we play football."


def save_wav(path: Path, pcm: bytes, sample_rate: int) -> None:
    """Write PCM16 mono audio to ``path``."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(PCM16_BYTES)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    """PCM16 mono as an in-memory WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(PCM16_BYTES)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def resample(pcm: bytes, rate_in: int, rate_out: int) -> bytes:
    """Linear-interpolation resampling of PCM16 mono (good enough for a smoke test)."""
    if rate_in == rate_out or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    count = int(len(samples) * rate_out / rate_in)
    positions = np.linspace(0, len(samples) - 1, count)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.int16).tobytes()


def read_wav(path: Path) -> tuple[bytes, int]:
    """PCM16 mono samples and sample rate of a WAV file (stereo is mixed down)."""
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != PCM16_BYTES:
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        rate, channels = wav.getframerate(), wav.getnchannels()
        pcm = wav.readframes(wav.getnframes())
    if channels > 1:
        frames = np.frombuffer(pcm, dtype=np.int16).reshape(-1, channels)
        pcm = frames.mean(axis=1).astype(np.int16).tobytes()
    return pcm, rate


@dataclass
class Spoken:
    """The audio of one bot turn and when its parts arrived (seconds from the start)."""

    pcm: bytearray = field(default_factory=bytearray)
    first_segment_s: float | None = None
    first_audio_s: float | None = None
    total_s: float = 0.0
    failed: str | None = None
    terminal: str | None = None


async def speak_turn(
    conversation: ConversationClient,
    clients: ModelClients,
    settings: Settings,
    session_id: str,
    text: str | None,
) -> Spoken:
    """Stream one bot turn from the LLM module and synthesize each segment as it arrives."""
    spoken = Spoken()
    start = time.monotonic()
    async for event in conversation.run_turn(session_id, text=text, turn_id=new_turn_id()):
        match event:
            case ReplySegment(seq=seq, lang=lang, text=segment, slow=slow):
                if spoken.first_segment_s is None:
                    spoken.first_segment_s = time.monotonic() - start
                logger.info("  bot [%d %s%s] %s", seq, lang.value, " slow" if slow else "", segment)
                speed = settings.slow_speech_rate if slow else 1.0
                async for chunk in clients.tts.stream(segment, lang=lang, speed=speed):
                    if spoken.first_audio_s is None:
                        spoken.first_audio_s = time.monotonic() - start
                    spoken.pcm += chunk
            case ReplyMistake(type=kind, original=original, corrected=corrected):
                logger.info("  mistake (%s): %r -> %r", kind, original, corrected)
            case ReplyBoard(text=board):
                logger.info("  board: %s", board)
            case ReplyTerminal(tool=tool):
                spoken.terminal = tool
            case ReplyFailed(reason=reason):
                spoken.failed = reason
            case ReplyEnd():
                pass
    spoken.total_s = time.monotonic() - start
    return spoken


def report_turn(name: str, spoken: Spoken, settings: Settings, out: Path) -> bool:
    """Log a turn's timings and save its audio; False if it failed or said nothing."""
    if spoken.failed:
        logger.error("%s: the LLM module failed the turn (%s)", name, spoken.failed)
        return False
    if not spoken.pcm:
        logger.error("%s: no audio (the reply had no segments)", name)
        return False
    path = out / f"{name}.wav"
    save_wav(path, bytes(spoken.pcm), settings.tts_sample_rate)
    seconds = len(spoken.pcm) / PCM16_BYTES / settings.tts_sample_rate
    logger.info(
        "%s: first segment %.2f s, first audio %.2f s, done %.2f s, %.1f s of audio%s -> %s",
        name,
        spoken.first_segment_s or 0.0,
        spoken.first_audio_s or 0.0,
        spoken.total_s,
        seconds,
        f", ends with {spoken.terminal}" if spoken.terminal else "",
        path,
    )
    return True


async def synthesize(clients: ModelClients, text: str) -> bytes:
    """English speech for ``text`` from the TTS service."""
    pcm = bytearray()
    async for chunk in clients.tts.stream(text, lang=Lang.EN):
        pcm += chunk
    return bytes(pcm)


async def wake_all(settings: Settings, http: ModelHttp) -> bool:
    """Wake STT, TTS and the LLM module together; False if any stays unreachable."""
    endpoints = [ep for ep in (*settings.model_endpoints(), settings.llm_endpoint()) if ep]
    logger.info(
        "Waking %s (up to %.0f s)...",
        ", ".join(ep.name for ep in endpoints),
        settings.warmup_timeout_s,
    )
    results = await asyncio.gather(
        *(http.wake(ep, timeout_s=settings.warmup_timeout_s) for ep in endpoints)
    )
    return all(seconds is not None for seconds in results)


async def run(args: argparse.Namespace) -> int:
    """Run the whole turn; exit code 1 if any stage failed."""
    settings = Settings()
    llm = settings.llm_endpoint()
    missing = [name for name in ("stt", "tts") if settings.model_endpoint(name) is None]
    if llm is None:
        missing.append("llm")
    if missing:
        logger.error("Not configured in .env: %s (the fakes cannot test the pipeline)", missing)
        return 1
    http = ModelHttp.from_settings(settings)
    conversation = ConversationClient(http, llm)
    session_id: str | None = None
    opened_here = False
    try:
        clients = build_clients(settings, http)
        if not await wake_all(settings, http):
            return 1

        request: SessionRequest = session_request(
            {"session_id": args.session_id, "scenario": args.scenario, "level": args.level}
        )
        if args.user_id is not None:
            request = replace(request, user_id=args.user_id)
        session_id = await conversation.open_session(request)
        opened_here = args.session_id is None
        logger.info("%s session %s", "Opened" if opened_here else "Joined", session_id)

        ok = True
        if not args.no_opening:
            logger.info("Opening turn:")
            opening = await speak_turn(conversation, clients, settings, session_id, None)
            ok &= report_turn("opening", opening, settings, args.out)

        if args.input is not None:
            pcm, rate = read_wav(args.input)
            logger.info("Learner clip: %s (%.1f s at %d Hz)", args.input, len(pcm) / 2 / rate, rate)
        else:
            logger.info("Learner clip: synthesizing %r", args.say)
            pcm, rate = await synthesize(clients, args.say), settings.tts_sample_rate
            save_wav(args.out / "input.wav", pcm, rate)
        clip = wav_bytes(resample(pcm, rate, STT_SAMPLE_RATE), STT_SAMPLE_RATE)

        start = time.monotonic()
        heard = await clients.stt.transcribe(clip)
        stt_s = time.monotonic() - start
        logger.info(
            "STT: %.2f s, lang=%s, confidence=%.2f: %r",
            stt_s,
            heard.lang,
            heard.confidence,
            heard.text,
        )
        if not heard.text.strip():
            logger.error("STT heard nothing; check the clip and the speech service")
            return 1

        logger.info("Reply turn:")
        reply = await speak_turn(conversation, clients, settings, session_id, heard.text)
        ok &= report_turn("reply", reply, settings, args.out)
        if reply.first_audio_s is not None:
            logger.info(
                "Learner stops -> first bot audio: %.2f s (STT %.2f + LLM %.2f + TTS %.2f)",
                stt_s + reply.first_audio_s,
                stt_s,
                reply.first_segment_s or 0.0,
                reply.first_audio_s - (reply.first_segment_s or 0.0),
            )
        return 0 if ok else 1
    except AdapterError as e:
        logger.error("%s", e)
        return 1
    except ConfigError as e:
        logger.error("Configuration error: %s", e)
        return 1
    finally:
        if opened_here and session_id is not None:
            try:
                await conversation.end_session(session_id)
            except AdapterError as e:
                logger.warning("Could not close session %s: %s", session_id, e)
        await http.aclose()


def main() -> None:
    """Parse arguments and run the smoke test."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="learner clip, 16-bit PCM WAV")
    source.add_argument("--say", default=DEFAULT_SAY, help="learner sentence to synthesize")
    parser.add_argument("--session-id", help="join this LLM-module session instead of opening one")
    parser.add_argument("--user-id", help="learner id for a new session (default: demo user)")
    parser.add_argument("--scenario", help="scenario id for a new session (default: free chat)")
    parser.add_argument("--level", help="learner CEFR level for a new session, e.g. A2")
    parser.add_argument("--no-opening", action="store_true", help="skip the bot's opening turn")
    parser.add_argument("--out", type=Path, default=Path("logs/pipeline-smoke"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.out.mkdir(parents=True, exist_ok=True)
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
