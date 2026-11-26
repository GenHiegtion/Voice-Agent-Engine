"""Streaming STT over Audio-Engine's ``WS /stt/stream`` (Whisper, live partials).

Audio goes out as 16 kHz mono PCM16 in ~100 ms frames; the server sends ``partial``
events while the person talks and one ``final`` per sentence after its own 0.6 s
silence endpoint. Partials become InterimTranscriptionFrames, finals
TranscriptionFrames, which the RTVI processor forwards to the client.
"""

import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

from pipecat.frames.frames import (
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.services.stt_service import WebsocketSTTService
from pipecat.utils.time import time_now_iso8601
from websockets.protocol import State

from voiceagent_engine.adapters.http import auth_headers
from voiceagent_engine.config.settings import ModelEndpoint
from voiceagent_engine.core.models import Lang
from voiceagent_engine.services.lesson_stt import to_language

logger = logging.getLogger(__name__)

STREAM_PATH = "/stt/stream"
SAMPLE_RATE = 16000
# The server wants 100–250 ms frames; Pipecat delivers 10–20 ms, so batch them.
FRAME_BYTES = SAMPLE_RATE * 2 // 10


def stream_url(endpoint: ModelEndpoint, language: Lang | None) -> str:
    """``https://host`` -> ``wss://host/stt/stream?language=...``."""
    base = endpoint.url.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    return f"{base}{STREAM_PATH}?language={language.value if language else 'auto'}"


class AudioEngineStreamingSTTService(WebsocketSTTService):
    """Live transcription through Audio-Engine's streaming endpoint."""

    def __init__(self, *, endpoint: ModelEndpoint, language: Lang | None, **kwargs: Any) -> None:
        """``language=None`` lets the server detect the language."""
        super().__init__(**kwargs)
        self._endpoint = endpoint
        self._language = language
        self._url = stream_url(endpoint, language)
        self._buffer = bytearray()
        self._receive_task: Any = None

    async def start(self, frame: StartFrame) -> None:
        """Connect once the pipeline's input sample rate is known."""
        await super().start(frame)
        if self.sample_rate != SAMPLE_RATE:
            logger.warning("Audio-Engine streams 16 kHz but input is %d Hz", self.sample_rate)
        await self._connect()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Queue audio and send it in ~100 ms frames; results arrive on the socket."""
        self._buffer += audio
        if len(self._buffer) >= FRAME_BYTES and self._is_open():
            data, self._buffer = bytes(self._buffer), bytearray()
            try:
                await self._websocket.send(data)
            except Exception as e:  # the receive loop reconnects
                logger.warning("Audio-Engine stream send failed: %s", e)
        yield None

    def _is_open(self) -> bool:
        return self._websocket is not None and self._websocket.state is State.OPEN

    async def _connect(self) -> None:
        await self._connect_websocket()
        await super()._connect()
        if not self._receive_task:
            self._receive_task = self.create_task(self._receive_task_handler(self._report_error))

    async def _disconnect(self) -> None:
        await super()._disconnect()
        if self._receive_task:
            await self.cancel_task(self._receive_task)
            self._receive_task = None
        await self._disconnect_websocket()

    async def _connect_websocket(self) -> None:
        if self._is_open():
            return
        try:
            self._websocket = await self._websocket_connect(
                self._url,
                additional_headers=auth_headers(self._endpoint),
                # A cold Modal container can take tens of seconds to accept.
                open_timeout=60,
            )
            logger.info("Connected to Audio-Engine stream (%s)", self._language or "auto")
        except Exception as e:
            self._websocket = None
            await self.push_error(error_msg=f"Cannot open Audio-Engine stream: {e}", exception=e)

    async def _disconnect_websocket(self) -> None:
        try:
            if self._is_open():
                await self._websocket.send(json.dumps({"type": "end"}))
            if self._websocket:
                await self._websocket.close()
        except Exception as e:
            logger.debug("Closing Audio-Engine stream: %s", e)
        finally:
            self._websocket = None
            self._buffer = bytearray()

    async def _receive_messages(self) -> None:
        if self._websocket is None:
            raise ConnectionError("Audio-Engine stream is not connected")
        async for message in self._websocket:
            await self.handle_event(json.loads(message))

    async def handle_event(self, event: dict[str, Any]) -> None:
        """Turn one server event into a transcription frame (or a log line)."""
        kind = event.get("type")
        text = str(event.get("text") or "").strip()
        if kind == "partial" and text:
            await self.push_frame(
                InterimTranscriptionFrame(
                    text, self._user_id, time_now_iso8601(), language=self._lang()
                )
            )
        elif kind == "final" and text:
            logger.info("Stream final (%d words)", len(text.split()))
            await self.push_frame(
                TranscriptionFrame(
                    text,
                    self._user_id,
                    time_now_iso8601(),
                    language=to_language(str(event.get("language") or "")) or self._lang(),
                    finalized=True,
                )
            )
        elif kind == "error":
            logger.warning("Audio-Engine stream error: %s", event.get("message"))
        elif kind == "ready":
            logger.debug("Audio-Engine stream ready: %s", event.get("engine"))

    def _lang(self) -> Any:
        return to_language(self._language.value) if self._language else None
