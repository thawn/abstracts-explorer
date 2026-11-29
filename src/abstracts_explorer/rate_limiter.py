"""
Thread-safe and async-compatible token bucket rate limiter.

Provides accurate global rate limiting that works correctly with
Waitress's multi-threaded WSGI server and async agents (Pydantic AI).

``RateLimitedTransport`` adapts the shared limiter to ``httpx2`` clients so
sync and async OpenAI clients are throttled transparently.
"""

import asyncio
import logging
import math
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx2

logger = logging.getLogger(__name__)

_global_rate_limiter: Optional["TokenBucketRateLimiter"] = None
_global_cooldown: Optional["RateLimitCooldown"] = None
_global_lock = threading.Lock()

_last_rate_limit_lock = threading.Lock()
_last_rate_limit_at: Optional[float] = None
_last_rate_limit_delay: float = 0.0


def _get_or_create_global_rate_limiter(
    requests_per_minute: int,
    burst: int,
    adaptive: bool,
    min_requests_per_minute: int,
) -> "TokenBucketRateLimiter":
    """Return the shared limiter, creating it once under a module lock."""
    global _global_rate_limiter
    with _global_lock:
        if _global_rate_limiter is None:
            _global_rate_limiter = TokenBucketRateLimiter(
                requests_per_minute=requests_per_minute,
                burst=burst,
                adaptive=adaptive,
                min_requests_per_minute=min_requests_per_minute,
            )
        else:
            _global_rate_limiter.settings_requested(
                requests_per_minute,
                adaptive=adaptive,
                min_requests_per_minute=min_requests_per_minute,
            )
        return _global_rate_limiter


class TokenBucketRateLimiter:
    """
    Thread-safe token bucket rate limiter.

    Tokens are added at a constant rate up to a maximum bucket capacity.
    Each request consumes one token. If no tokens available, request waits.

    The rate limiter is designed to be shared across multiple threads,
    providing accurate global rate limiting rather than per-thread limits.
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        burst: Optional[int] = None,
        adaptive: bool = False,
        min_requests_per_minute: int = 6,
    ) -> None:
        """
        Initialize rate limiter.

        Args:
            requests_per_minute: Maximum requests allowed per minute.
            burst: Maximum number of tokens that can accumulate. Defaults to
                ``requests_per_minute``. Set to ``1`` for smooth pacing
                without an initial burst.
            adaptive: Whether to reduce the effective rate after ``429``
                responses and recover it after successful requests.
            min_requests_per_minute: Lower bound for the adaptive effective
                rate (when ``requests_per_minute`` is positive).
        """
        if requests_per_minute < 0:
            raise ValueError("requests_per_minute must be non-negative")

        if burst is None:
            burst = requests_per_minute
        if burst < 0:
            raise ValueError("burst must be non-negative")
        if requests_per_minute > 0 and burst == 0:
            burst = 1

        self._rpm = requests_per_minute
        self._base_rate = requests_per_minute / 60.0  # configured tokens per second
        self._rate = self._base_rate  # current (possibly throttled) tokens per second
        self._adaptive = adaptive and requests_per_minute > 0
        self._min_rpm = max(1, min_requests_per_minute) if requests_per_minute > 0 else 0
        self._rate_factor = 1.0
        self._successes_since_decrease = 0
        self._burst = burst
        self._max_tokens = float(burst)
        self._tokens = self._max_tokens
        self._last_update = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0) -> None:
        """
        Acquire tokens from the bucket. Blocks if not enough tokens available.

        Args:
            tokens: Number of tokens to acquire (default: 1).
        """
        with self._lock:
            self._refill()

            while self._tokens < tokens:
                needed = tokens - self._tokens
                wait_time = needed / self._rate

                self._lock.release()
                try:
                    time.sleep(wait_time)
                finally:
                    self._lock.acquire()

                self._refill()

            self._tokens -= tokens
            self._record_token_grant(self._last_update)

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """
        Try to acquire tokens without blocking.

        Parameters
        ----------
        tokens : float, optional
            Number of tokens to acquire (default: 1).

        Returns
        -------
        bool
            ``True`` when the tokens were acquired, ``False`` otherwise.
        """
        with self._lock:
            self._refill()
            if self._tokens < tokens:
                return False
            self._tokens -= tokens
            return True

    def time_until_available(self, tokens: float = 1.0) -> float:
        """
        Return the seconds until the requested tokens are available.

        Parameters
        ----------
        tokens : float, optional
            Number of tokens required (default: 1).

        Returns
        -------
        float
            Non-negative wait time in seconds.
        """
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                return 0.0
            if self._rate <= 0:
                return float("inf")
            return (tokens - self._tokens) / self._rate

    async def async_acquire(self, tokens: float = 1.0) -> None:
        """
        Acquire tokens from the bucket asynchronously.

        Args:
            tokens: Number of tokens to acquire (default: 1).
        """
        with self._lock:
            self._refill()

            while self._tokens < tokens:
                needed = tokens - self._tokens
                wait_time = needed / self._rate

                self._lock.release()
                try:
                    await asyncio.sleep(wait_time)
                finally:
                    self._lock.acquire()

                self._refill()

            self._tokens -= tokens
            self._record_token_grant(self._last_update)

    def _refill(self) -> None:
        """
        Refill tokens based on elapsed time.

        Must be called with lock held.
        """
        now = time.monotonic()
        elapsed = now - self._last_update
        self._tokens = min(self._max_tokens, self._tokens + elapsed * self._rate)
        self._last_update = now

    def _record_token_grant(self, now: float) -> None:
        """
        Record the instant a token was granted.

        Called with the bucket lock held after tokens are consumed. Subclasses
        can override this to observe precise grant times without altering the
        rate-limiting algorithm. The default implementation does nothing.

        Parameters
        ----------
        now : float
            Monotonic timestamp of the token grant.
        """

    @property
    def requests_per_minute(self) -> int:
        """Return the configured requests per minute."""
        return self._rpm

    @property
    def burst(self) -> int:
        """Return the configured burst capacity."""
        return self._burst

    def reset(self) -> None:
        """Reset the rate limiter to full capacity."""
        with self._lock:
            self._tokens = self._max_tokens
            self._last_update = time.monotonic()

    @property
    def adaptive(self) -> bool:
        """Return whether adaptive throttling is enabled."""
        return self._adaptive

    @property
    def effective_requests_per_minute(self) -> float:
        """Return the current (possibly throttled) requests per minute."""
        with self._lock:
            return self._rpm * self._rate_factor

    def refund(self, tokens: float = 1.0) -> None:
        """
        Return previously acquired tokens to the bucket.

        Used when a token was acquired but the request was not sent because a
        cooldown became active.

        Parameters
        ----------
        tokens : float, optional
            Number of tokens to return (default: 1).
        """
        with self._lock:
            self._refill()
            self._tokens = min(self._max_tokens, self._tokens + max(0.0, tokens))

    def note_rate_limited(self) -> None:
        """
        Reduce the effective rate after a ``429`` response.

        Applies a multiplicative decrease (halving) clamped to
        ``min_requests_per_minute``. No-op when adaptive throttling is disabled.
        """
        if not self._adaptive:
            return
        with self._lock:
            floor = self._min_rpm / self._rpm if self._rpm > 0 else 0.0
            if self._rate_factor <= floor:
                return
            self._rate_factor = max(floor, self._rate_factor * 0.5)
            self._rate = self._base_rate * self._rate_factor
            self._successes_since_decrease = 0

    def note_success(self) -> None:
        """
        Nudge the effective rate back up after a successful request.

        Recovery is additive (``+0.1`` factor) once a number of consecutive
        successes equal to the current effective RPM has occurred. No-op when
        adaptive throttling is disabled or the limiter is already at its base
        rate.
        """
        if not self._adaptive:
            return
        with self._lock:
            if self._rate_factor >= 1.0:
                return
            self._successes_since_decrease += 1
            threshold = max(1, int(round(self._rpm * self._rate_factor)))
            if self._successes_since_decrease < threshold:
                return
            self._successes_since_decrease = 0
            self._rate_factor = min(1.0, self._rate_factor + 0.1)
            self._rate = self._base_rate * self._rate_factor

    def settings_requested(
        self,
        requests_per_minute: int,
        *,
        adaptive: bool,
        min_requests_per_minute: int,
    ) -> None:
        """
        Reconcile settings when the shared limiter is reused by another client.

        The configured rate is immutable, but a caller that requested adaptive
        throttling can enable it on the shared instance.

        Parameters
        ----------
        requests_per_minute : int
            Rate requested by the new caller.
        adaptive : bool
            Whether the new caller wants adaptive throttling.
        min_requests_per_minute : int
            Floor requested by the new caller.
        """
        if requests_per_minute != self._rpm:
            logger.warning(
                "Reusing existing global rate limiter with %d requests/minute; "
                "requested rate of %d requests/minute is ignored",
                self._rpm,
                requests_per_minute,
            )
        if adaptive and self._rpm > 0:
            self._adaptive = True
            self._min_rpm = max(1, min_requests_per_minute)
            with self._lock:
                floor = self._min_rpm / self._rpm if self._rpm > 0 else 0.0
                if self._rate_factor < floor:
                    self._rate_factor = floor
                    self._rate = self._base_rate * self._rate_factor


class RateLimitedTransport(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    """
    An httpx2 transport that enforces a maximum requests-per-minute rate.

    Supports both synchronous and asynchronous clients.  Wraps an existing
    transport and acquires tokens from a shared token bucket rate limiter before
    forwarding requests.  This provides thread-safe, global rate limiting that
    works correctly under Waitress's multi-threaded WSGI server as well as with
    Pydantic AI's async OpenAI provider.

    Parameters
    ----------
    transport : httpx2.BaseTransport or httpx2.AsyncBaseTransport
        The underlying transport to delegate requests to.
    requests_per_minute : int
        Maximum number of requests per minute. Must be > 0.
    burst : int, optional
        Maximum number of tokens that can accumulate (default: 1). A burst of
        one paces requests smoothly so per-minute provider quotas are not
        exhausted by an initial burst.
    """

    def __init__(
        self,
        transport: httpx2.BaseTransport | httpx2.AsyncBaseTransport,
        requests_per_minute: int,
        burst: int = 1,
        adaptive: bool = False,
        min_requests_per_minute: int = 6,
        cooldown: Optional["RateLimitCooldown"] = None,
    ) -> None:
        self._transport = transport
        self._rate_limiter = _get_or_create_global_rate_limiter(
            requests_per_minute,
            burst,
            adaptive,
            min_requests_per_minute,
        )
        self._cooldown = cooldown or get_global_cooldown()

    @property
    def rate_limiter(self) -> "TokenBucketRateLimiter":
        """Return the shared token-bucket limiter used by this transport."""
        return self._rate_limiter

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send *request* after acquiring a rate-limit token."""
        if not isinstance(self._transport, httpx2.BaseTransport):
            raise TypeError("Cannot use a synchronous client with an async transport.")
        while True:
            self._cooldown.wait()
            self._rate_limiter.acquire(tokens=1.0)
            if not self._cooldown.is_active():
                return self._transport.handle_request(request)
            self._rate_limiter.refund(tokens=1.0)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send *request* after acquiring a rate-limit token asynchronously."""
        if not isinstance(self._transport, httpx2.AsyncBaseTransport):
            raise TypeError("Cannot use an async client with a synchronous transport.")
        while True:
            await self._cooldown.async_wait()
            await self._rate_limiter.async_acquire(tokens=1.0)
            if not self._cooldown.is_active():
                return await self._transport.handle_async_request(request)
            self._rate_limiter.refund(tokens=1.0)

    def close(self) -> None:
        """Close the underlying sync transport."""
        if isinstance(self._transport, httpx2.BaseTransport):
            self._transport.close()

    async def aclose(self) -> None:
        """Close the underlying async transport."""
        if isinstance(self._transport, httpx2.AsyncBaseTransport):
            await self._transport.aclose()


def get_global_rate_limiter() -> Optional["TokenBucketRateLimiter"]:
    """Get or create the global shared rate limiter instance."""
    global _global_rate_limiter
    return _global_rate_limiter


def set_global_rate_limiter(
    limiter: Optional["TokenBucketRateLimiter"],
) -> None:
    """Set or reset the global shared rate limiter instance."""
    global _global_rate_limiter
    _global_rate_limiter = limiter


class RateLimitCooldown:
    """Thread-safe shared cooldown window after a rate-limit response."""

    def __init__(self) -> None:
        self._until = 0.0
        self._lock = threading.Lock()

    def remaining(self) -> float:
        """Return the seconds left in the current cooldown (0 when inactive)."""
        with self._lock:
            return max(0.0, self._until - time.monotonic())

    def is_active(self) -> bool:
        """Return whether a cooldown window is currently active."""
        return self.remaining() > 0.0

    def wait(self) -> None:
        """Sleep until the current cooldown expires."""
        with self._lock:
            remaining = self._until - time.monotonic()
            if remaining <= 0:
                self._until = 0.0
                return
        time.sleep(remaining)
        with self._lock:
            if self._until <= time.monotonic():
                self._until = 0.0

    async def async_wait(self) -> None:
        """Sleep until the current cooldown expires without blocking the event loop."""
        with self._lock:
            remaining = self._until - time.monotonic()
            if remaining <= 0:
                self._until = 0.0
                return
        await asyncio.sleep(remaining)
        with self._lock:
            if self._until <= time.monotonic():
                self._until = 0.0

    def defer(self, delay: float) -> None:
        """Extend the cooldown by at least *delay* seconds."""
        with self._lock:
            self._until = max(self._until, time.monotonic() + max(0.0, delay))


def parse_retry_after_seconds(headers: Optional[httpx2.Headers]) -> Optional[float]:
    """
    Parse a ``Retry-After`` header into a non-negative delay in seconds.

    ``retry-after-ms`` takes precedence over ``Retry-After`` (matching the
    OpenAI SDK). Numeric values are treated as seconds; HTTP-date values are
    converted to the remaining time. The server-provided delay is honored as
    given, without an upper bound.

    Parameters
    ----------
    headers : httpx2.Headers or None
        Response headers.

    Returns
    -------
    float or None
        Delay in seconds, or ``None`` when no valid header is present.
    """
    if not headers:
        return None

    for header, divisor in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value) / divisor
        except (TypeError, ValueError):
            continue
        if not math.isfinite(delay):
            return None
        return max(0.0, delay)

    value = headers.get("retry-after")
    if not value:
        return None
    try:
        retry_at = parsedate_to_datetime(str(value))
    except (TypeError, ValueError, OverflowError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
    if not math.isfinite(delay):
        return None
    return max(0.0, delay)


class CooldownAwareTransport(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    """
    Transport that pauses all LLM requests after a rate-limit response.

    Wraps another transport (typically :class:`RateLimitedTransport`) and:

    - waits for the shared :class:`RateLimitCooldown` before sending;
    - on ``429``, parses ``Retry-After`` / ``retry-after-ms`` and extends the
      shared cooldown so parallel requests pause too.

    Retrying itself is left to the OpenAI SDK, which already implements
    retryable statuses, exponential backoff, ``Retry-After`` and attempt limits.

    Parameters
    ----------
    transport : httpx2.BaseTransport or httpx2.AsyncBaseTransport
        Underlying transport.
    rate_limit_delay : float, optional
        Cooldown used for a ``429`` without a usable ``Retry-After`` header
        (default 60 seconds).
    cooldown : RateLimitCooldown, optional
        Shared cooldown instance. Defaults to the process-global cooldown.
    rate_limiter : TokenBucketRateLimiter, optional
        Shared limiter to notify about ``429`` responses (adaptive throttle) and
        successful requests (recovery). Defaults to ``None`` (no adaptation).
    """

    def __init__(
        self,
        transport: httpx2.BaseTransport | httpx2.AsyncBaseTransport,
        *,
        rate_limit_delay: float = 60.0,
        cooldown: Optional[RateLimitCooldown] = None,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
    ) -> None:
        self._transport = transport
        self._rate_limit_delay = max(0.0, rate_limit_delay)
        self._cooldown = cooldown or get_global_cooldown()
        self._rate_limiter = rate_limiter

    def _handle_response(self, response: httpx2.Response) -> None:
        """Extend the shared cooldown when *response* is a rate-limit response."""
        if response.status_code == 429:
            delay = parse_retry_after_seconds(response.headers)
            if delay is None:
                delay = self._rate_limit_delay
            self._cooldown.defer(delay)
            record_rate_limit(delay)
            if self._rate_limiter is not None:
                self._rate_limiter.note_rate_limited()
            logger.warning(
                "LLM request rate-limited; pausing all LLM requests for %.1fs " "(effective rate now %.1f req/min)",
                delay,
                self._rate_limiter.effective_requests_per_minute if self._rate_limiter is not None else 0.0,
            )
            return
        if 200 <= response.status_code < 300 and self._rate_limiter is not None:
            self._rate_limiter.note_success()

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send *request* after waiting for any active cooldown."""
        if not isinstance(self._transport, httpx2.BaseTransport):
            raise TypeError("Cannot use a synchronous client with an async transport.")
        self._cooldown.wait()
        response = self._transport.handle_request(request)
        self._handle_response(response)
        return response

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        """Send *request* asynchronously after waiting for any active cooldown."""
        if not isinstance(self._transport, httpx2.AsyncBaseTransport):
            raise TypeError("Cannot use an async client with a synchronous transport.")
        await self._cooldown.async_wait()
        response = await self._transport.handle_async_request(request)
        self._handle_response(response)
        return response

    def close(self) -> None:
        """Close the underlying sync transport."""
        if isinstance(self._transport, httpx2.BaseTransport):
            self._transport.close()

    async def aclose(self) -> None:
        """Close the underlying async transport."""
        if isinstance(self._transport, httpx2.AsyncBaseTransport):
            await self._transport.aclose()


def get_global_cooldown() -> RateLimitCooldown:
    """Return the process-global cooldown shared by all LLM transports."""
    global _global_cooldown
    with _global_lock:
        if _global_cooldown is None:
            _global_cooldown = RateLimitCooldown()
        return _global_cooldown


def set_global_cooldown(cooldown: Optional[RateLimitCooldown]) -> None:
    """Replace or reset the process-global LLM rate-limit cooldown."""
    global _global_cooldown
    _global_cooldown = cooldown or RateLimitCooldown()


def record_rate_limit(delay: float) -> None:
    """
    Remember the most recent backend rate-limit response.

    The web API uses this to explain timeouts that were caused by prolonged
    ``429`` backoff, instead of reporting a bare timeout.

    Parameters
    ----------
    delay : float
        Cooldown in seconds applied for this rate-limit response.
    """
    global _last_rate_limit_at, _last_rate_limit_delay
    with _last_rate_limit_lock:
        _last_rate_limit_at = time.monotonic()
        _last_rate_limit_delay = max(0.0, float(delay))


def get_last_rate_limit(max_age: Optional[float] = None) -> Optional[tuple[float, float]]:
    """
    Return the most recent rate-limit delay and its age.

    Parameters
    ----------
    max_age : float, optional
        When given, return ``None`` if the recorded event is older than this
        many seconds.

    Returns
    -------
    tuple of (float, float) or None
        ``(delay_seconds, age_seconds)`` for the most recent ``429`` response,
        or ``None`` when nothing was recorded (or it is too old).
    """
    with _last_rate_limit_lock:
        if _last_rate_limit_at is None:
            return None
        age = time.monotonic() - _last_rate_limit_at
        if max_age is not None and age > max_age:
            return None
        return _last_rate_limit_delay, age


def reset_last_rate_limit() -> None:
    """Clear the most recent rate-limit record (used by tests)."""
    global _last_rate_limit_at, _last_rate_limit_delay
    with _last_rate_limit_lock:
        _last_rate_limit_at = None
        _last_rate_limit_delay = 0.0


__all__ = [
    "TokenBucketRateLimiter",
    "RateLimitedTransport",
    "get_global_rate_limiter",
    "set_global_rate_limiter",
    "RateLimitCooldown",
    "parse_retry_after_seconds",
    "CooldownAwareTransport",
    "get_global_cooldown",
    "set_global_cooldown",
    "record_rate_limit",
    "get_last_rate_limit",
    "reset_last_rate_limit",
]
