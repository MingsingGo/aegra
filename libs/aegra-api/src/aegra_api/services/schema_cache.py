"""Process-local cache for assistant graph schema extraction results.

``/assistants/{id}/schemas`` re-runs schema extraction on every request. For
complex graphs (many tools/middleware, deep ``$defs``) each extraction builds
Pydantic models via ``create_model()`` and recursively renders JSON schemas,
which can take tens of seconds. Schemas are static per compiled graph object,
so results are cached keyed by graph instance identity (weakref-validated):
static graphs share one cached base graph instance and always hit, while
factory graphs produce a fresh instance per request and naturally miss —
correct, because factories may customize the graph per user.
"""

from __future__ import annotations

import copy
import threading
import weakref
from collections import OrderedDict
from typing import Any

import structlog

from aegra_api.settings import settings

logger = structlog.get_logger(__name__)

_lock = threading.Lock()
_cache: OrderedDict[str, tuple[weakref.ReferenceType[Any], dict[str, Any]]] = OrderedDict()


def _cache_key(graph: Any) -> str:
    """``id()`` is only a fast discriminator; ``get()`` re-validates identity via weakref."""
    return f"{id(graph)}:{getattr(graph, 'name', '')}"


def get(graph: Any) -> dict[str, Any] | None:
    """Return cached schemas for this exact graph instance, or ``None`` on miss."""
    key = _cache_key(graph)
    with _lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        graph_ref, schemas = entry
        if graph_ref() is not graph:
            # id() was reused by a new object — drop the stale entry.
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
    return copy.deepcopy(schemas)


def put(graph: Any, schemas: dict[str, Any]) -> None:
    """Cache schemas for this graph instance; non-weakref-able graphs are skipped."""
    try:
        graph_ref = weakref.ref(graph)
    except TypeError:
        logger.debug("schema_cache_skip_non_weakrefable", graph_type=type(graph).__name__)
        return

    key = _cache_key(graph)
    max_size = settings.schema_cache.SCHEMA_CACHE_MAX_SIZE
    with _lock:
        _cache[key] = (graph_ref, copy.deepcopy(schemas))
        _cache.move_to_end(key)
        while len(_cache) > max_size:
            evicted_key, _ = _cache.popitem(last=False)
            logger.debug("schema_cache_evicted", key=evicted_key)


def clear() -> None:
    """Drop all cached schemas (used by graph hot-reload invalidation)."""
    with _lock:
        _cache.clear()


def size() -> int:
    """Number of cached entries (stale weakref entries included until touched)."""
    with _lock:
        return len(_cache)
