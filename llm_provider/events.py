from contextlib import contextmanager
from contextvars import ContextVar
import logging
from typing import Awaitable, Callable, Optional

logger = logging.getLogger("llm_provider.events")

EventCallback = Callable[[dict], Awaitable[None]]

_EVENT_CALLBACK: ContextVar[Optional[EventCallback]] = ContextVar("llm_event_callback", default=None)


def get_event_callback() -> Optional[EventCallback]:
    return _EVENT_CALLBACK.get()


@contextmanager
def bind_event_callback(callback: Optional[EventCallback]):
    if callback is None:
        yield
        return
    token = _EVENT_CALLBACK.set(callback)
    try:
        yield
    finally:
        _EVENT_CALLBACK.reset(token)


async def emit_llm_event(event: dict) -> None:
    callback = _EVENT_CALLBACK.get()
    if callback is None:
        return
    try:
        await callback(event)
    except Exception:
        logger.debug("failed to emit llm event %s", event.get("type"), exc_info=True)
