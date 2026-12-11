import math
import os
import random
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import monotonic, sleep, time
from typing import Generic, TypeVar

import litellm
from openai import APIError as ProviderAPIError

from app.quota import QuotaExceededError
from app.routing import ProviderCandidate

T = TypeVar("T")
_RETRYABLE_EXCEPTION_TYPES = (
    ProviderAPIError,
    litellm.exceptions.APIError,
    TimeoutError,
    ConnectionError,
)


@dataclass(frozen=True)
class ResilienceSettings:
    max_attempts: int = 4
    failure_threshold: int = 3
    cooldown_seconds: float = 30.0
    backoff_base_seconds: float = 0.5
    backoff_max_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("PROVIDER_MAX_ATTEMPTS must be at least 1.")
        if self.failure_threshold < 1:
            raise ValueError("PROVIDER_FAILURE_THRESHOLD must be at least 1.")
        if not math.isfinite(self.cooldown_seconds) or self.cooldown_seconds <= 0:
            raise ValueError("PROVIDER_COOLDOWN_SECONDS must be positive.")
        if (
            not math.isfinite(self.backoff_base_seconds)
            or self.backoff_base_seconds <= 0
        ):
            raise ValueError("PROVIDER_BACKOFF_BASE_SECONDS must be positive.")
        if (
            not math.isfinite(self.backoff_max_seconds)
            or self.backoff_max_seconds < self.backoff_base_seconds
        ):
            raise ValueError(
                "PROVIDER_BACKOFF_MAX_SECONDS must be at least the backoff base."
            )

    @classmethod
    def from_environment(cls) -> "ResilienceSettings":
        return cls(
            max_attempts=_positive_int("PROVIDER_MAX_ATTEMPTS", 4),
            failure_threshold=_positive_int("PROVIDER_FAILURE_THRESHOLD", 3),
            cooldown_seconds=_positive_float("PROVIDER_COOLDOWN_SECONDS", 30.0),
            backoff_base_seconds=_positive_float(
                "PROVIDER_BACKOFF_BASE_SECONDS",
                0.5,
            ),
            backoff_max_seconds=_positive_float(
                "PROVIDER_BACKOFF_MAX_SECONDS",
                8.0,
            ),
        )


def _positive_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return parsed


def _positive_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number.") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return parsed


@dataclass
class _ProviderState:
    consecutive_failures: int = 0
    last_error: str | None = None
    cooldown_until: float | None = None


@dataclass(frozen=True)
class ProviderHealthSnapshot:
    status: str
    consecutive_failures: int
    last_error: str | None
    cooldown_seconds_remaining: float
    cooldown_expires_at: datetime | None


@dataclass(frozen=True)
class ProviderInvocationResult(Generic[T]):
    candidate: ProviderCandidate
    response: T | None
    attempts: int
    error: Exception | None


class NoAvailableProviderError(RuntimeError):
    pass


class ProviderHealthRegistry:
    def __init__(
        self,
        settings: ResilienceSettings,
        *,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], None] | None = None,
        jitter: Callable[[float, float], float] | None = None,
    ) -> None:
        self.settings = settings
        self._clock = clock or monotonic
        self._wall_clock = wall_clock or time
        self._sleeper = sleeper or sleep
        self._jitter = jitter or random.uniform
        self._lock = threading.Lock()
        self._states: dict[str, _ProviderState] = {}

    def can_attempt(self, provider_name: str) -> bool:
        return self.snapshot(provider_name).status != "cooldown"

    def snapshot(self, provider_name: str) -> ProviderHealthSnapshot:
        now = self._clock()
        with self._lock:
            state = self._states.setdefault(provider_name, _ProviderState())
            if state.cooldown_until is not None and state.cooldown_until <= now:
                state.cooldown_until = None
                state.consecutive_failures = 0

            remaining = (
                max(0.0, state.cooldown_until - now)
                if state.cooldown_until is not None
                else 0.0
            )
            expires_at = (
                datetime.fromtimestamp(self._wall_clock() + remaining, UTC)
                if remaining > 0
                else None
            )
            return ProviderHealthSnapshot(
                status="cooldown" if remaining > 0 else "healthy",
                consecutive_failures=state.consecutive_failures,
                last_error=state.last_error,
                cooldown_seconds_remaining=remaining,
                cooldown_expires_at=expires_at,
            )

    def record_success(self, provider_name: str) -> None:
        with self._lock:
            self._states[provider_name] = _ProviderState()

    def record_failure(self, provider_name: str, error_code: str) -> None:
        now = self._clock()
        with self._lock:
            state = self._states.setdefault(provider_name, _ProviderState())
            if state.cooldown_until is not None and state.cooldown_until <= now:
                state.cooldown_until = None
                state.consecutive_failures = 0
            state.consecutive_failures += 1
            state.last_error = error_code
            if state.consecutive_failures >= self.settings.failure_threshold:
                state.cooldown_until = now + self.settings.cooldown_seconds

    def retry_delay(self, error: Exception, failed_attempt: int) -> float:
        if _status_code(error) == 429:
            retry_after = _retry_after_seconds(error)
            if retry_after is not None:
                return retry_after

        ceiling = min(
            self.settings.backoff_max_seconds,
            self.settings.backoff_base_seconds * (2 ** (failed_attempt - 1)),
        )
        return self._jitter(0.0, ceiling)

    def wait_before_retry(self, delay_seconds: float) -> None:
        self._sleeper(delay_seconds)


def _status_code(error: Exception) -> int | None:
    status_code = getattr(error, "status_code", None)
    if type(status_code) is int:
        return status_code
    response = getattr(error, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code if type(status_code) is int else None


def _retry_after_seconds(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    header_sources = (
        getattr(error, "headers", None),
        getattr(response, "headers", None),
    )
    for headers in header_sources:
        if not isinstance(headers, Mapping):
            continue
        value = next(
            (
                str(header_value).strip()
                for key, header_value in headers.items()
                if str(key).casefold() == "retry-after"
            ),
            None,
        )
        if value is None:
            continue
        try:
            seconds = float(value)
        except ValueError:
            try:
                retry_time = parsedate_to_datetime(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if retry_time.tzinfo is None:
                retry_time = retry_time.replace(tzinfo=UTC)
            seconds = retry_time.timestamp() - time()
        if math.isfinite(seconds):
            return max(0.0, seconds)
    return None


def is_retryable_provider_error(error: Exception) -> bool:
    status_code = _status_code(error)
    if status_code == 429 or (
        status_code is not None and 500 <= status_code <= 599
    ):
        return True
    return isinstance(
        error,
        (
            litellm.exceptions.Timeout,
            litellm.exceptions.APIConnectionError,
            TimeoutError,
            ConnectionError,
        ),
    )


def sanitized_provider_error_code(error: Exception) -> str:
    status_code = _status_code(error)
    if status_code == 429:
        return "rate_limited"
    if status_code is not None and 500 <= status_code <= 599:
        return "server_error"
    if isinstance(error, (TimeoutError, litellm.exceptions.Timeout)):
        return "timeout"
    if isinstance(error, (ConnectionError, litellm.exceptions.APIConnectionError)):
        return "connection_error"
    return "provider_error"


def invoke_with_resilience(
    candidates: Sequence[ProviderCandidate],
    operation: Callable[[ProviderCandidate], T],
    health: ProviderHealthRegistry,
    *,
    defer_success: bool = False,
    reserve_attempt: Callable[[ProviderCandidate], bool] | None = None,
) -> ProviderInvocationResult[T]:
    cursor = 0
    attempts = 0
    quota_blocked: set[str] = set()
    last_candidate: ProviderCandidate | None = None
    last_error: Exception | None = None

    while attempts < health.settings.max_attempts:
        candidate: ProviderCandidate | None = None
        for offset in range(len(candidates)):
            index = (cursor + offset) % len(candidates)
            possible_candidate = candidates[index]
            if (
                possible_candidate.name in quota_blocked
                or not health.can_attempt(possible_candidate.name)
            ):
                continue
            if (
                reserve_attempt is not None
                and not reserve_attempt(possible_candidate)
            ):
                quota_blocked.add(possible_candidate.name)
                continue
            candidate = possible_candidate
            cursor = (index + 1) % len(candidates)
            break

        if candidate is None:
            if last_candidate is None or last_error is None:
                if quota_blocked:
                    raise QuotaExceededError(
                        "All eligible providers have exhausted configured quotas."
                    )
                raise NoAvailableProviderError("All eligible providers are in cooldown.")
            break

        attempts += 1
        last_candidate = candidate
        try:
            response = operation(candidate)
        except _RETRYABLE_EXCEPTION_TYPES as exc:
            last_error = exc
            if not is_retryable_provider_error(exc):
                return ProviderInvocationResult(
                    candidate=candidate,
                    response=None,
                    attempts=attempts,
                    error=exc,
                )

            health.record_failure(
                candidate.name,
                sanitized_provider_error_code(exc),
            )
            if attempts >= health.settings.max_attempts:
                break
            if not any(health.can_attempt(item.name) for item in candidates):
                break
            health.wait_before_retry(health.retry_delay(exc, attempts))
        else:
            if not defer_success:
                health.record_success(candidate.name)
            return ProviderInvocationResult(
                candidate=candidate,
                response=response,
                attempts=attempts,
                error=None,
            )

    if last_candidate is None or last_error is None:
        raise NoAvailableProviderError("No eligible provider could be attempted.")
    return ProviderInvocationResult(
        candidate=last_candidate,
        response=None,
        attempts=attempts,
        error=last_error,
    )
