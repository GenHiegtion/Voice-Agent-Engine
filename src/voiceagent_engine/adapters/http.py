"""Shared HTTP transport for the model servers deployed on Modal.

Real STT / pronunciation / TTS clients only build the request body and parse the
response; per-endpoint auth, timeouts, retries during cold starts and error mapping
live here. One instance (one connection pool) is shared by every session in the
process. Each endpoint may live in a different Modal workspace, so the proxy auth
token travels with the endpoint, not with the client.
"""

import asyncio
import contextlib
import logging
import math
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import httpx

from voiceagent_engine.adapters.base import AdapterError
from voiceagent_engine.config.settings import ModelEndpoint, Settings

logger = logging.getLogger(__name__)

MODAL_KEY_HEADER = "Modal-Key"
MODAL_SECRET_HEADER = "Modal-Secret"
API_KEY_HEADER = "X-API-Key"
# Gateway errors Modal (or a proxy) returns while a container is starting or busy.
RETRYABLE_STATUSES = frozenset({502, 503, 504})
DEFAULT_MAX_RETRIES = 1
RETRY_BACKOFF_S = 0.5


def auth_headers(endpoint: ModelEndpoint) -> dict[str, str]:
    """Modal proxy auth and/or the server's API key for the endpoint (empty if public)."""
    headers: dict[str, str] = {}
    if endpoint.token is not None:
        headers[MODAL_KEY_HEADER] = endpoint.token.key.get_secret_value()
        headers[MODAL_SECRET_HEADER] = endpoint.token.secret.get_secret_value()
    if endpoint.api_key is not None:
        headers[API_KEY_HEADER] = endpoint.api_key.get_secret_value()
    return headers


@dataclass
class _Activity:
    in_flight: int = 0
    last_end: float = -math.inf


class ModelHttp:
    """POST / stream / wake requests with per-endpoint auth, timeouts and retries.

    Also records when each endpoint was last used, so keep-warm pings can skip an
    endpoint that is busy or was just called (see ``idle_s``).
    """

    def __init__(self, client: httpx.AsyncClient, *, max_retries: int = DEFAULT_MAX_RETRIES):
        """Wrap an AsyncClient that carries the default timeouts."""
        self._client = client
        self._max_retries = max_retries
        self._activity: dict[str, _Activity] = {}

    @contextlib.contextmanager
    def _track(self, endpoint: ModelEndpoint) -> Iterator[None]:
        activity = self._activity.setdefault(endpoint.url, _Activity())
        activity.in_flight += 1
        try:
            yield
        finally:
            activity.in_flight -= 1
            activity.last_end = time.monotonic()

    def idle_s(self, endpoint: ModelEndpoint) -> float:
        """Seconds since the last request to ``endpoint`` ended: 0 while one is in flight."""
        activity = self._activity.get(endpoint.url)
        if activity is None:
            return math.inf
        if activity.in_flight:
            return 0.0
        return time.monotonic() - activity.last_end

    @classmethod
    def from_settings(
        cls, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> "ModelHttp":
        """Build the shared client; ``transport`` is injectable for tests."""
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                settings.model_request_timeout_s, connect=settings.model_connect_timeout_s
            ),
            # Modal answers requests running past its HTTP limit with a redirect.
            follow_redirects=True,
            transport=transport,
        )
        return cls(client)

    async def aclose(self) -> None:
        """Close the connection pool."""
        await self._client.aclose()

    async def post(
        self,
        endpoint: ModelEndpoint,
        *,
        path: str = "",
        json: Any | None = None,
        content: bytes | None = None,
        files: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
    ) -> httpx.Response:
        """POST to ``endpoint.url + path``; return a successful response or raise AdapterError.

        Connection errors and 502/503/504 are retried (a cold container); read
        timeouts are not, since retrying would double the learner's wait.
        """
        with self._track(endpoint):
            return await self._post(
                endpoint,
                path=path,
                json=json,
                content=content,
                files=files,
                data=data,
                params=params,
                headers=headers,
                timeout_s=timeout_s,
            )

    async def _post(
        self,
        endpoint: ModelEndpoint,
        *,
        path: str,
        json: Any | None,
        content: bytes | None,
        files: Mapping[str, Any] | None,
        data: Mapping[str, Any] | None,
        params: Mapping[str, Any] | None,
        headers: Mapping[str, str] | None,
        timeout_s: float | None,
    ) -> httpx.Response:
        url = endpoint.url + path
        all_headers = {**auth_headers(endpoint), **(headers or {})}
        timeout = httpx.USE_CLIENT_DEFAULT if timeout_s is None else timeout_s
        for attempt in range(self._max_retries + 1):
            last_try = attempt == self._max_retries
            try:
                response = await self._client.post(
                    url,
                    json=json,
                    content=content,
                    files=files,
                    data=data,
                    params=params,
                    headers=all_headers,
                    timeout=timeout,
                )
            except (httpx.ConnectError, httpx.RemoteProtocolError) as e:
                if last_try:
                    raise AdapterError(f"{endpoint.name}: cannot reach {url}: {e!r}") from e
                logger.warning("%s: %r on attempt %d, retrying", endpoint.name, e, attempt + 1)
                await asyncio.sleep(RETRY_BACKOFF_S)
                continue
            except httpx.TimeoutException as e:
                raise AdapterError(f"{endpoint.name}: timed out calling {url}") from e
            except httpx.HTTPError as e:
                raise AdapterError(f"{endpoint.name}: request to {url} failed: {e!r}") from e

            if response.status_code in RETRYABLE_STATUSES and not last_try:
                logger.warning(
                    "%s: HTTP %d on attempt %d, retrying",
                    endpoint.name,
                    response.status_code,
                    attempt + 1,
                )
                await asyncio.sleep(RETRY_BACKOFF_S)
                continue
            if response.is_error:
                raise AdapterError(
                    f"{endpoint.name}: HTTP {response.status_code} from {url}: "
                    f"{response.text[:200]}"
                )
            return response
        raise AssertionError("unreachable")  # the loop always returns or raises

    async def get(self, endpoint: ModelEndpoint, *, path: str = "") -> httpx.Response:
        """GET ``endpoint.url + path``; return a successful response or raise AdapterError."""
        url = endpoint.url + path
        try:
            with self._track(endpoint):
                response = await self._client.get(url, headers=auth_headers(endpoint))
        except httpx.HTTPError as e:
            raise AdapterError(f"{endpoint.name}: GET {url} failed: {e!r}") from e
        if response.is_error:
            raise AdapterError(f"{endpoint.name}: HTTP {response.status_code} from GET {url}")
        return response

    async def stream(
        self,
        endpoint: ModelEndpoint,
        *,
        path: str = "",
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        chunk_size: int | None = None,
    ) -> AsyncIterator[bytes]:
        """POST and yield the response body as it arrives (e.g. PCM from TTS).

        Closing the iterator early (barge-in) closes the connection, which is how
        the server learns it should stop generating. Not retried.
        """
        url = endpoint.url + path
        with self._track(endpoint):
            # aclosing: an early stop closes the connection now, not when garbage-collected.
            async with contextlib.aclosing(
                self._stream(endpoint, url, json, params, chunk_size)
            ) as chunks:
                async for chunk in chunks:
                    yield chunk

    async def _stream(
        self,
        endpoint: ModelEndpoint,
        url: str,
        json: Any | None,
        params: Mapping[str, Any] | None,
        chunk_size: int | None,
    ) -> AsyncIterator[bytes]:
        try:
            async with self._client.stream(
                "POST", url, json=json, params=params, headers=auth_headers(endpoint)
            ) as response:
                if response.is_error:
                    body = (await response.aread())[:200]
                    raise AdapterError(
                        f"{endpoint.name}: HTTP {response.status_code} from {url}: {body!r}"
                    )
                async for chunk in response.aiter_bytes(chunk_size):
                    yield chunk
        except httpx.TimeoutException as e:
            raise AdapterError(f"{endpoint.name}: timed out streaming from {url}") from e
        except httpx.HTTPError as e:
            raise AdapterError(f"{endpoint.name}: streaming from {url} failed: {e!r}") from e

    async def wake(
        self, endpoint: ModelEndpoint, *, timeout_s: float, quiet: bool = False
    ) -> float | None:
        """GET the endpoint to start a scaled-to-zero container; seconds taken or None.

        Sends the endpoint's proxy token: without it Modal rejects the request at the
        proxy and the container never starts. Any HTTP response (even 404/405) from the
        app means it is up; 401/403 means the token is wrong. ``quiet`` logs success at
        debug level (keep-warm pings repeat every few seconds).
        """
        start = time.monotonic()
        try:
            with self._track(endpoint):
                response = await self._client.get(
                    endpoint.url, headers=auth_headers(endpoint), timeout=timeout_s
                )
        except httpx.HTTPError as e:
            logger.warning("%s: wake-up request to %s failed: %r", endpoint.name, endpoint.url, e)
            return None
        if response.status_code in (401, 403):
            logger.error(
                "%s: wake-up rejected with HTTP %d; check its Modal proxy token",
                endpoint.name,
                response.status_code,
            )
            return None
        elapsed = time.monotonic() - start
        logger.log(
            logging.DEBUG if quiet else logging.INFO,
            "%s: awake after %.1f s",
            endpoint.name,
            elapsed,
        )
        return elapsed
