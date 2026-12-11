from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import cast

import pytest

import xpool.integrations.sglang.devkit.graph_observer as observer
from xtest.harness.support.sglang.graph_observer import FakeDecodeCudaGraphRunnerState, reset_graph_observer

pytestmark = pytest.mark.usefixtures(reset_graph_observer.__name__)
Boundary = observer.Boundary
Phase = observer.Phase
Mode = observer.Mode


@pytest.fixture
def emitted(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int, int]]:
    events: list[tuple[int, int, int, int]] = []
    identities = itertools.count(10)

    def record(kind: int, phase: int, backend: str, identity: int, template: int, time_ns: int, mode: int) -> int:
        assigned = identity or next(identities)
        events.append((kind, assigned, template, mode))
        return assigned

    device = observer.xpool.native.devkit.graph_observer
    monkeypatch.setattr(device, "record_host", record)
    monkeypatch.setattr(device, "begin_device", lambda *args: False, raising=False)
    return events


def test_replay_uses_actual_shape_and_fresh_execution(emitted: list[tuple[int, int, int, int]]) -> None:
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    compact = observer.ShapeKey(size=1)
    expanded = observer.ShapeKey(size=2)
    capture = observer.wrap_capture(Phase.DECODE, lambda backend, key: "captured")
    replay = observer.wrap_replay(Phase.DECODE, lambda backend, key: "result")
    cleanup = observer.wrap_cleanup(Phase.DECODE, lambda backend: None)

    assert capture(backend, compact) == capture(backend, expanded) == "captured"
    assert replay(backend, compact) == replay(backend, expanded) == replay(backend, compact) == "result"
    cleanup(backend)
    assert emitted[6:] == [
        (Boundary.CALL_BEGIN, 12, 10, Mode.REPLAY),
        (Boundary.CALL_END, 12, 10, Mode.REPLAY),
        (Boundary.CALL_BEGIN, 13, 11, Mode.REPLAY),
        (Boundary.CALL_END, 13, 11, Mode.REPLAY),
        (Boundary.CALL_BEGIN, 14, 10, Mode.REPLAY),
        (Boundary.CALL_END, 14, 10, Mode.REPLAY),
        (Boundary.TEMPLATE_RETIRED, 10, 0, Mode.REPLAY),
        (Boundary.TEMPLATE_RETIRED, 11, 0, Mode.REPLAY),
    ]


def test_eager_has_no_template_and_capture_warmup_is_excluded(emitted: list[tuple[int, int, int, int]]) -> None:
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    runner = cast(observer.EagerRunner, FakeDecodeCudaGraphRunnerState())
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    eager = observer.wrap_eager(lambda runner, batch: "result")
    capture = observer.wrap_capture(Phase.DECODE, lambda backend, key: eager(runner, batch))

    assert capture(backend, observer.ShapeKey(size=1)) == eager(runner, batch) == "result"
    assert emitted == [
        (Boundary.CAPTURE_BEGIN, 10, 0, Mode.REPLAY),
        (Boundary.CAPTURE_END, 10, 0, Mode.REPLAY),
        (Boundary.TEMPLATE_INSTALLED, 10, 0, Mode.REPLAY),
        (Boundary.CALL_BEGIN, 11, 0, Mode.EAGER),
        (Boundary.CALL_END, 11, 0, Mode.EAGER),
    ]


def test_break_callbacks_share_parent_replay(emitted: list[tuple[int, int, int, int]]) -> None:
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    runner = cast(observer.EagerRunner, FakeDecodeCudaGraphRunnerState())
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    eager = observer.wrap_eager(lambda runner, batch: "callback")
    replay = observer.wrap_replay(Phase.PREFILL, lambda backend, key: (eager(runner, batch), eager(runner, batch)))

    assert replay(backend, observer.ShapeKey(size=1)) == ("callback", "callback")
    assert emitted == [(Boundary.CALL_BEGIN, 10, 0, Mode.REPLAY), (Boundary.CALL_END, 10, 0, Mode.REPLAY)]


def test_capture_failure_preserves_original_error(emitted: list[tuple[int, int, int, int]]) -> None:
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    error = ValueError("backend failed")

    def fail(backend: observer.GraphBackend, shape: observer.ShapeKey) -> None:
        raise error

    with pytest.raises(ValueError) as caught:
        observer.wrap_capture(Phase.PREFILL, fail)(backend, observer.ShapeKey(size=1))
    assert caught.value is error
    assert emitted == [(Boundary.CAPTURE_BEGIN, 10, 0, Mode.REPLAY), (Boundary.CAPTURE_ERROR, 10, 0, Mode.REPLAY)]


def test_enqueue_failure_keeps_serving_result_and_reports_failure(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: object) -> int:
        raise RuntimeError("Source unavailable")

    monkeypatch.setattr(observer.xpool.native.devkit.graph_observer, "record_host", fail)
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    assert observer.wrap_replay(Phase.DECODE, lambda backend, key: "ok")(backend, observer.ShapeKey(size=1)) == "ok"
    assert observer.enqueue_failures == 1
    assert not observer.close()
    assert "Source unavailable" in caplog.text


def test_device_context_closes_after_original_error(
    emitted: list[tuple[int, int, int, int]], monkeypatch: pytest.MonkeyPatch
) -> None:
    device = observer.xpool.native.devkit.graph_observer
    operations: list[tuple[str, int]] = []
    failure = RuntimeError("original failed")

    def begin(execution: int, template: int, phase: int, mode: int) -> bool:
        operations.append(("begin", execution))
        return True

    def original() -> None:
        operations.append(("execute", 10))
        raise failure

    monkeypatch.setattr(device, "begin_device", begin)
    monkeypatch.setattr(device, "end_device", lambda execution: operations.append(("end", execution)), raising=False)
    backend = cast(observer.GraphBackend, FakeDecodeCudaGraphRunnerState())
    with pytest.raises(RuntimeError) as error:
        observer.wrap_call(backend, Phase.DECODE, Mode.EAGER, 0, original)
    assert error.value is failure
    assert operations == [("begin", 10), ("execute", 10), ("end", 10)]
    assert emitted[-1] == (Boundary.CALL_ERROR, 10, 0, Mode.EAGER)


@pytest.mark.parametrize("reject_observed_update", [False, True])
def test_dedup_updates_selected_template_and_replays_once(
    monkeypatch: pytest.MonkeyPatch, reject_observed_update: bool
) -> None:
    from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import GraphExecGroup

    registry = observer.DedupedCudaGraphRegistry()
    group = GraphExecGroup(graph_exec=7, current_raw_graph=11)
    first = observer.DedupedCudaGraph(raw_graph=11, original_graph=None, registry=registry, group=group)
    second = observer.DedupedCudaGraph(raw_graph=12, original_graph=None, registry=registry, group=group)
    parameters = {11: False, 12: False}
    launch_arguments: list[tuple[int, int, bool]] = []
    executable_arguments = False
    observing = True

    def bind(raw: int, executable: int, stream: int, install: bool) -> bool:
        assert executable == 0
        assert stream == 19
        if install and not observing:
            return False
        parameters[raw] = install
        return True

    def update(executable: int, raw: int) -> tuple[bool, str]:
        nonlocal executable_arguments
        assert executable == 7
        if reject_observed_update and parameters[raw]:
            return False, "injected rejection"
        executable_arguments = parameters[raw]
        return True, ""

    def launch(owner: observer.DedupedCudaGraphRegistry, graph: observer.DedupedCudaGraph, stream: int) -> None:
        assert registry is owner
        if group.current_raw_graph != graph.raw_graph:
            assert update(group.graph_exec, graph.raw_graph)[0]
            group.current_raw_graph = graph.raw_graph
        launch_arguments.append((graph.raw_graph, stream, executable_arguments))

    monkeypatch.setattr(observer.xpool.native.devkit.graph_observer, "bind_replay", bind, raising=False)
    monkeypatch.setattr(observer, "dedup_update", update)
    replay = observer.wrap_dedup_launch(launch)
    replay(registry, second, 19)
    replay(registry, first, 19)
    observing = False
    replay(registry, first, 19)

    assert launch_arguments == [
        (12, 19, not reject_observed_update),
        (11, 19, not reject_observed_update),
        (11, 19, False),
    ]
    assert parameters == {11: False, 12: False}
