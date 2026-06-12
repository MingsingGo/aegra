"""Unit tests for the assistant schema cache and startup warmup."""

import weakref
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from aegra_api.services import assistant_service, schema_cache
from aegra_api.services.assistant_service import (
    extract_graph_schemas_cached,
    warmup_schema_cache,
)
from aegra_api.settings import settings


class FakeGraph:
    """Minimal weakref-able stand-in for a compiled Pregel graph."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name


SCHEMAS: dict[str, Any] = {
    "input_schema": {"type": "object"},
    "output_schema": {"type": "object"},
    "state_schema": None,
    "config_schema": {},
    "context_schema": None,
}


@pytest.fixture(autouse=True)
def clean_schema_cache() -> Any:
    schema_cache.clear()
    yield
    schema_cache.clear()


class TestSchemaCacheStore:
    """Behavior of the identity-keyed cache store."""

    def test_put_then_get_returns_deep_copy(self) -> None:
        graph = FakeGraph()

        schema_cache.put(graph, SCHEMAS)
        first = schema_cache.get(graph)
        assert first == SCHEMAS

        first["input_schema"]["mutated"] = True
        second = schema_cache.get(graph)
        assert second == SCHEMAS

    def test_get_misses_for_unknown_graph(self) -> None:
        assert schema_cache.get(FakeGraph()) is None

    def test_get_drops_entry_when_identity_does_not_match(self) -> None:
        graph = FakeGraph()
        other = FakeGraph()
        schema_cache.put(graph, SCHEMAS)

        # Simulate id() reuse: same key, weakref pointing at a different object.
        key = schema_cache._cache_key(graph)
        schema_cache._cache[key] = (weakref.ref(other), SCHEMAS)

        assert schema_cache.get(graph) is None
        assert schema_cache.size() == 0

    def test_eviction_respects_max_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_MAX_SIZE", 2)
        graphs = [FakeGraph(f"g{i}") for i in range(3)]

        for graph in graphs:
            schema_cache.put(graph, SCHEMAS)

        assert schema_cache.size() == 2
        assert schema_cache.get(graphs[0]) is None
        assert schema_cache.get(graphs[1]) is not None
        assert schema_cache.get(graphs[2]) is not None

    def test_put_skips_non_weakrefable_graph(self) -> None:
        schema_cache.put(42, SCHEMAS)
        assert schema_cache.size() == 0

    def test_clear_empties_cache(self) -> None:
        schema_cache.put(FakeGraph(), SCHEMAS)
        schema_cache.clear()
        assert schema_cache.size() == 0


class TestExtractGraphSchemasCached:
    """Cached wrapper around ``_extract_graph_schemas``."""

    def test_second_call_hits_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[Any] = []

        def fake_extract(graph: Any) -> dict[str, Any]:
            calls.append(graph)
            return SCHEMAS

        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", fake_extract)
        graph = FakeGraph()

        first = extract_graph_schemas_cached(graph)
        second = extract_graph_schemas_cached(graph)

        assert first == SCHEMAS
        assert second == SCHEMAS
        assert len(calls) == 1

    def test_distinct_instances_do_not_share_entries(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[Any] = []

        def fake_extract(graph: Any) -> dict[str, Any]:
            calls.append(graph)
            return SCHEMAS

        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", fake_extract)

        extract_graph_schemas_cached(FakeGraph("a"))
        extract_graph_schemas_cached(FakeGraph("a"))

        assert len(calls) == 2

    def test_disabled_cache_always_extracts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_ENABLED", False)
        calls: list[Any] = []

        def fake_extract(graph: Any) -> dict[str, Any]:
            calls.append(graph)
            return SCHEMAS

        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", fake_extract)
        graph = FakeGraph()

        extract_graph_schemas_cached(graph)
        extract_graph_schemas_cached(graph)

        assert len(calls) == 2
        assert schema_cache.size() == 0


def _make_langgraph_service(
    available: dict[str, str],
    graphs: dict[str, FakeGraph],
    factory_ids: set[str] | None = None,
) -> Mock:
    factories = factory_ids or set()
    service = Mock()
    service.list_graphs = Mock(return_value=available)
    service.is_factory_graph = Mock(side_effect=lambda graph_id: graph_id in factories)
    service.get_graph_for_validation = AsyncMock(side_effect=lambda graph_id: graphs[graph_id])
    return service


class TestWarmupSchemaCache:
    """Startup warmup behavior."""

    async def test_warms_configured_static_graphs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "g1,g2")
        graphs = {"g1": FakeGraph("g1"), "g2": FakeGraph("g2")}
        service = _make_langgraph_service({"g1": "a.py", "g2": "b.py"}, graphs)
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)
        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", lambda graph: SCHEMAS)

        await warmup_schema_cache()

        assert schema_cache.get(graphs["g1"]) == SCHEMAS
        assert schema_cache.get(graphs["g2"]) == SCHEMAS

    async def test_skips_factory_and_unknown_graphs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "static,factory,missing")
        graphs = {"static": FakeGraph("static"), "factory": FakeGraph("factory")}
        service = _make_langgraph_service(
            {"static": "a.py", "factory": "b.py"},
            graphs,
            factory_ids={"factory"},
        )
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)
        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", lambda graph: SCHEMAS)

        await warmup_schema_cache()

        service.get_graph_for_validation.assert_awaited_once_with("static")
        assert schema_cache.get(graphs["static"]) == SCHEMAS
        assert schema_cache.get(graphs["factory"]) is None

    async def test_star_warms_all_static_graphs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "*")
        graphs = {"g1": FakeGraph("g1"), "g2": FakeGraph("g2"), "factory": FakeGraph("factory")}
        service = _make_langgraph_service(
            {"g1": "a.py", "g2": "b.py", "factory": "c.py"},
            graphs,
            factory_ids={"factory"},
        )
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)
        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", lambda graph: SCHEMAS)

        await warmup_schema_cache()

        assert schema_cache.get(graphs["g1"]) == SCHEMAS
        assert schema_cache.get(graphs["g2"]) == SCHEMAS
        assert schema_cache.get(graphs["factory"]) is None

    async def test_noop_when_no_graphs_configured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "")
        service = Mock()
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)

        await warmup_schema_cache()

        service.list_graphs.assert_not_called()

    async def test_noop_when_cache_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_ENABLED", False)
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "g1")
        service = Mock()
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)

        await warmup_schema_cache()

        service.list_graphs.assert_not_called()

    async def test_continues_after_single_graph_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "bad,good")
        good_graph = FakeGraph("good")

        async def get_graph(graph_id: str) -> FakeGraph:
            if graph_id == "bad":
                raise ValueError("boom")
            return good_graph

        service = Mock()
        service.list_graphs = Mock(return_value={"bad": "a.py", "good": "b.py"})
        service.is_factory_graph = Mock(return_value=False)
        service.get_graph_for_validation = AsyncMock(side_effect=get_graph)
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)
        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", lambda graph: SCHEMAS)

        await warmup_schema_cache()

        assert schema_cache.get(good_graph) == SCHEMAS

    async def test_skips_extraction_when_already_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings.schema_cache, "SCHEMA_CACHE_WARMUP_GRAPHS", "g1")
        graph = FakeGraph("g1")
        schema_cache.put(graph, SCHEMAS)
        service = _make_langgraph_service({"g1": "a.py"}, {"g1": graph})
        monkeypatch.setattr(assistant_service, "get_langgraph_service", lambda: service)

        def fail_extract(graph: Any) -> dict[str, Any]:
            raise AssertionError("must not re-extract a warm graph")

        monkeypatch.setattr(assistant_service, "_extract_graph_schemas", fail_extract)

        await warmup_schema_cache()

        assert schema_cache.get(graph) == SCHEMAS
