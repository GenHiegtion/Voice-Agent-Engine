"""Wake scaled-to-zero services (Modal model servers, a self-hosted LLM) ahead of a session."""

import asyncio
import logging
import time

from voiceagent_engine.adapters.http import ModelHttp
from voiceagent_engine.config.settings import ModelEndpoint, Settings

logger = logging.getLogger(__name__)


class Warmer:
    """Fire-and-forget wake-up of every configured remote service, rate-limited."""

    def __init__(
        self,
        http: ModelHttp,
        endpoints: list[ModelEndpoint],
        *,
        timeout_s: float,
        min_interval_s: float,
    ) -> None:
        """Wake ``endpoints`` (each with its own auth) when triggered."""
        self._http = http
        self._endpoints = endpoints
        self._timeout_s = timeout_s
        self._min_interval_s = min_interval_s
        self._last_trigger: float | None = None
        self._tasks: set[asyncio.Task] = set()

    @classmethod
    def from_settings(cls, settings: Settings, http: ModelHttp) -> "Warmer":
        """Wake every configured Modal endpoint and the LLM gateway."""
        endpoints = settings.model_endpoints()
        if (llm := settings.llm_endpoint()) is not None:
            endpoints.append(llm)
        return cls(
            http,
            endpoints,
            timeout_s=settings.warmup_timeout_s,
            min_interval_s=settings.warmup_min_interval_s,
        )

    @property
    def endpoints(self) -> list[ModelEndpoint]:
        """Services this warmer wakes."""
        return list(self._endpoints)

    def trigger(self) -> bool:
        """Start a wake-up in the background unless one ran recently; True if started."""
        now = time.monotonic()
        if not self._endpoints or (
            self._last_trigger is not None and now - self._last_trigger < self._min_interval_s
        ):
            return False
        self._last_trigger = now
        task = asyncio.create_task(self.warm_up())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return True

    async def warm_up(self) -> dict[str, float | None]:
        """Wake all services concurrently; seconds per service, None when it failed."""
        results = await asyncio.gather(
            *(self._http.wake(ep, timeout_s=self._timeout_s) for ep in self._endpoints)
        )
        return {ep.name: result for ep, result in zip(self._endpoints, results, strict=True)}

    async def aclose(self) -> None:
        """Cancel wake-ups still in flight."""
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)


# Idle endpoints are checked this many times per interval, so the longest gap between
# two requests to an endpoint is about 1.5 intervals.
KEEP_WARM_CHECKS_PER_INTERVAL = 2


async def keep_warm(
    http: ModelHttp, endpoints: list[ModelEndpoint], *, interval_s: float, timeout_s: float
) -> None:
    """Ping every endpoint idle for ``interval_s`` until cancelled (run during a session).

    A busy endpoint is skipped: with one request per container, a ping arriving during
    synthesis could make Modal start a second container. Several sessions share the
    idle check (it lives in ``ModelHttp``), so they do not ping the same endpoint twice.
    """
    while True:
        await asyncio.sleep(interval_s / KEEP_WARM_CHECKS_PER_INTERVAL)
        idle = [ep for ep in endpoints if http.idle_s(ep) >= interval_s]
        if idle:
            await asyncio.gather(*(http.wake(ep, timeout_s=timeout_s, quiet=True) for ep in idle))
