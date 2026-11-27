"""Create a temporary Daily room (and a meeting token) for one lesson session."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import aiohttp
from pipecat.runner.daily import configure

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.config.settings import Settings


@dataclass(frozen=True)
class DailyRoom:
    """A room URL and the token both the bot and the browser join it with."""

    url: str
    token: str


RoomFactory = Callable[[], Awaitable[DailyRoom]]


def daily_room_factory(settings: Settings) -> RoomFactory | None:
    """A factory that creates rooms with the configured key, or None without a key."""
    if settings.daily_api_key is None:
        return None
    api_key = settings.daily_api_key

    async def create() -> DailyRoom:
        try:
            async with aiohttp.ClientSession() as session:
                room_url, token = await configure(
                    session,
                    api_key=api_key.get_secret_value(),
                    room_exp_duration=settings.daily_room_exp_hours,
                    token_exp_duration=settings.daily_room_exp_hours,
                    room_geo=settings.daily_room_geo,
                )
        except Exception as e:  # the helper raises plain Exception on API errors
            raise AdapterError(f"daily: could not create a room: {type(e).__name__}") from e
        return DailyRoom(url=room_url, token=token)

    return create
