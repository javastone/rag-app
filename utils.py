"""
Shared utilities: retry with exponential backoff for external API calls.
"""
import time
import logging
from functools import wraps

logger = logging.getLogger(__name__)


def with_retry(max_attempts: int = 3, base_delay: float = 1.0, max_delay: float = 30.0):
    """
    Decorator factory — wrap a function with exponential-backoff retry logic.

    Usage:
        @with_retry(max_attempts=3)
        def call_llm(...): ...
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc: Exception | None = None
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exc = e
                    if attempt < max_attempts - 1:
                        delay = min(base_delay * (2 ** attempt), max_delay)
                        logger.warning(
                            "%s attempt %d/%d failed: %s — retrying in %.1fs…",
                            func.__name__, attempt + 1, max_attempts, e, delay,
                        )
                        time.sleep(delay)
                    else:
                        logger.error(
                            "%s failed after %d attempts: %s",
                            func.__name__, max_attempts, e,
                        )
            raise last_exc  # type: ignore[misc]
        return wrapper
    return decorator
